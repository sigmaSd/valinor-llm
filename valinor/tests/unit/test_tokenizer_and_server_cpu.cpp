#include <doctest.h>

#include "valinor/core/gguf.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"
#include "valinor/server/api_keys.hpp"
#include "valinor/server/chat_template.hpp"
#include "valinor/server/memd_client.hpp"
#include "valinor/server/output_parser.hpp"
#include "valinor/server/protocol.hpp"
#include "valinor/server/reconfigure.hpp"
#include "valinor/server/scheduler.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace {

using namespace valinor;
using namespace valinor::engine::vocab;
using namespace valinor::server;

// Deterministic in-memory clock & filesystem for Zone 1 unit tests (ADR-0010)
class FakeClock final : public core::IClock {
public:
    int64_t steady = 1'000'000'000LL;
    int64_t epoch  = 1'772'000'000'000'000'000LL;

    int64_t steady_ns() const override { return steady; }
    int64_t system_epoch_ns() const override { return epoch; }
};

class FakeFs final : public core::IFileSystem {
public:
    struct Entry {
        std::vector<uint8_t> bytes;
        int64_t              mtime = 1000;
    };
    std::map<std::string, Entry> files;

    void put(const std::filesystem::path& p, std::string_view text, int64_t mtime) {
        Entry e;
        e.bytes.assign(text.begin(), text.end());
        e.mtime          = mtime;
        files[p.string()] = std::move(e);
    }

    bool exists(const std::filesystem::path& p) const override {
        return files.contains(p.string());
    }
    bool is_regular_file(const std::filesystem::path& p) const override {
        return files.contains(p.string());
    }
    core::Result<uint64_t> file_size(const std::filesystem::path& p) const override {
        auto it = files.find(p.string());
        if (it == files.end()) return core::Status::Error(core::ErrorCode::NotFound, "not found");
        return static_cast<uint64_t>(it->second.bytes.size());
    }
    core::Result<int64_t> mtime_ns(const std::filesystem::path& p) const override {
        auto it = files.find(p.string());
        if (it == files.end()) return core::Status::Error(core::ErrorCode::NotFound, "not found");
        return it->second.mtime;
    }
    core::Result<std::vector<uint8_t>> read_all(const std::filesystem::path& p) const override {
        auto it = files.find(p.string());
        if (it == files.end()) return core::Status::Error(core::ErrorCode::NotFound, "not found");
        return it->second.bytes;
    }
    core::Result<std::vector<uint8_t>> read_range(
        const std::filesystem::path& p, uint64_t off, size_t sz) const override {
        auto it = files.find(p.string());
        if (it == files.end()) return core::Status::Error(core::ErrorCode::NotFound, "not found");
        if (off >= it->second.bytes.size()) return std::vector<uint8_t>{};
        const size_t take = std::min<size_t>(sz, it->second.bytes.size() - static_cast<size_t>(off));
        return std::vector<uint8_t>(
            it->second.bytes.begin() + static_cast<ptrdiff_t>(off),
            it->second.bytes.begin() + static_cast<ptrdiff_t>(off + take));
    }
    core::Status write_all(const std::filesystem::path& p, std::span<const uint8_t> d) const override {
        (void)p; (void)d;
        return core::Status::Ok();
    }
    core::Status create_directories(const std::filesystem::path&) const override {
        return core::Status::Ok();
    }
    bool remove_file(const std::filesystem::path&) const override {
        return false;
    }
};

// Build a complete byte-level GPT-2 BPE test vocabulary covering all 256 bytes + merges + Muse specials
Tokenizer make_test_bpe_tokenizer(PreTokenizerKind pre = PreTokenizerKind::Inkling2) {
    TokenizerSpec spec{};
    spec.model         = TokenizerModel::ByteBpe;
    spec.pre_tokenizer = pre;

    // 0..255: all 256 GPT-2 byte-unicode base tokens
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
    add_merged("h", "e");           // 256: "he"
    add_merged("l", "l");           // 257: "ll"
    add_merged("he", "ll");         // 258: "hell"
    add_merged("hell", "o");        // 259: "hello"
    add_merged(g_sp, "w");          // 260: "Ġw"
    add_merged(g_sp + "w", "o");    // 261: "Ġwo"
    add_merged(g_sp + "wo", "r");   // 262: "Ġwor"
    add_merged(g_sp + "wor", "l");  // 263: "Ġworl"
    add_merged(g_sp + "worl", "d"); // 264: "Ġworld"
    add_merged("'", "s");           // 265: "'s"
    add_merged("1", "2");           // 266: "12"
    add_merged("12", "3");          // 267: "123"

    auto add_ctrl = [&](const std::string& s) -> int32_t {
        const int32_t id = static_cast<int32_t>(spec.tokens.size());
        spec.tokens.push_back(s);
        spec.token_types.push_back(static_cast<int32_t>(TokenType::Control));
        return id;
    };
    spec.bos_token_id     = add_ctrl("<|begin_of_text|>");
    spec.eos_token_id     = add_ctrl("<|end_of_text|>");
    spec.eom_token_id     = add_ctrl("<|eom|>");
    spec.eot_token_id     = add_ctrl("<|eot|>");
    (void)add_ctrl("<|start|>");
    (void)add_ctrl("<|message|>");
    spec.padding_token_id = add_ctrl("<|pad|>");
    spec.add_bos_token    = true;

    auto res = Tokenizer::from_spec(std::move(spec));
    REQUIRE(res.ok());
    return std::move(res.value());
}

// Fast CPU mock IModelRunner emitting a scripted token sequence for Zone 1 scheduler tests
class MockRunner final : public engine::IModelRunner {
public:
    explicit MockRunner(std::vector<int32_t> scripted_tokens)
        : scripted_(std::move(scripted_tokens)) {
        spec_.architecture = "muse-glimmer";
        spec_.model_name   = "mock-muse";
        spec_.vocab_size   = 512u;
        spec_.max_ctx      = 1024u;
        spec_.n_layers     = 2u;
    }

    core::Status load(const engine::EngineLoadConfig&) override { return core::Status::Ok(); }

    core::Result<engine::StepOutput> prefill(const engine::ForwardRequest& req) override {
        if (on_prefill_hook) {
            on_prefill_hook();
        }
        if (fail_prefill) {
            return core::Status::Error(core::ErrorCode::InternalError, "mock prefill failure");
        }
        cursor_ = 0u;
        last_prompt.assign(req.tokens.begin(), req.tokens.end());
        engine::StepOutput out{};
        out.prefilled_tokens = static_cast<uint32_t>(req.tokens.size());
        out.next_token       = scripted_.empty() ? 0 : scripted_[cursor_++];
        return out;
    }

    core::Result<engine::StepOutput> decode_step(const engine::ForwardRequest&) override {
        if (on_decode_hook) {
            on_decode_hook();
        }
        if (fail_decode) {
            return core::Status::Error(core::ErrorCode::InternalError, "mock decode failure");
        }
        engine::StepOutput out{};
        out.next_token = (cursor_ < scripted_.size()) ? scripted_[cursor_++] : 0;
        return out;
    }

    core::Result<engine::StepOutput> verify_tree(
        uint32_t, const engine::DraftTree&, const engine::SamplingConfig&, bool) override {
        return engine::StepOutput{};
    }

    core::Result<std::vector<float>> get_last_logits_f32() const override {
        return std::vector<float>(spec_.vocab_size, 0.0f);
    }

    void reset_graphs() noexcept override { ++reset_graphs_calls; }
    void clear_kv() noexcept override { ++clear_kv_calls; }
    void clear_prefix_cache() noexcept override { ++clear_prefix_calls; }
    void free_seq(uint32_t) noexcept override { ++free_seq_calls; }
    void set_graphs_enabled(bool enabled) noexcept override { graphs_enabled = enabled; }
    core::Status set_loop_count(uint32_t lc) override {
        if (lc == 0u) return core::Status::Error(core::ErrorCode::InvalidArgument, "bad loop_count");
        loop_count = lc;
        return core::Status::Ok();
    }

    const engine::ModelSpec& spec() const noexcept override { return spec_; }
    engine::RunnerTelemetry  telemetry() const noexcept override {
        engine::RunnerTelemetry t{};
        t.kv_blocks_used       = 2u;
        t.kv_blocks_total      = 64u;
        t.spec_steps           = spec_steps_val;
        t.spec_accepted_tokens = spec_accepted_val;
        t.rank_vram            = mock_rank_vram;
        return t;
    }

    std::vector<int32_t>                         scripted_;
    size_t                                       cursor_            = 0u;
    std::vector<int32_t>                         last_prompt;
    engine::ModelSpec                            spec_{};
    bool                                         graphs_enabled     = true;
    uint32_t                                     loop_count         = 1u;
    uint32_t                                     reset_graphs_calls = 0u;
    uint32_t                                     clear_kv_calls     = 0u;
    uint32_t                                     clear_prefix_calls = 0u;
    uint32_t                                     free_seq_calls     = 0u;
    bool                                         fail_prefill       = false;
    bool                                         fail_decode        = false;
    uint64_t                                     spec_steps_val     = 0u;
    uint64_t                                     spec_accepted_val  = 0u;
    std::vector<engine::runtime::VramTelemetry>  mock_rank_vram;
    std::function<void()>                        on_prefill_hook;
    std::function<void()>                        on_decode_hook;
};

class MockDrafter final : public engine::IDrafter {
public:
    std::span<const uint32_t> target_tap_layers() const noexcept override { return {}; }
    void reset_state() noexcept override { ++reset_calls; }
    core::Status propose_tree(
        const engine::runtime::HipStream&, int32_t, const void*, const engine::TreeConfig&, engine::DraftTree&) override {
        return core::Status::Ok();
    }
    core::Status commit_accepted(std::span<const int32_t>, std::span<const int32_t>) override {
        return core::Status::Ok();
    }
    core::Status evict_for_prefill() override { return core::Status::Ok(); }
    core::Status restore_after_prefill(const engine::runtime::HipStream&, engine::runtime::VramArena&) override {
        return core::Status::Ok();
    }
    bool is_evicted() const noexcept override { return false; }

    std::atomic<uint32_t> reset_calls{0u};
};

} // namespace

// ===========================================================================
// 1. Clean-Room DFA UTF-8 BPE Tokenizer & Streaming Detokenizer Tests
// ===========================================================================
TEST_CASE("WP1.8: GPT-2 byte-unicode bijection and UTF-8 decoder edge cases") {
    // Bijection over ALL 256 byte values
    std::string all_bytes(256u, '\0');
    for (int i = 0; i < 256; ++i) {
        all_bytes[static_cast<size_t>(i)] = static_cast<char>(i);
    }
    const std::string encoded = gpt2_bytes_to_unicode(all_bytes);
    const std::string decoded = gpt2_unicode_to_bytes(encoded);
    CHECK(decoded == all_bytes);
    CHECK(gpt2_bytes_to_unicode(" ") == "\xC4\xA0");  // U+0120 'Ġ'
    CHECK(gpt2_bytes_to_unicode("\n") == "\xC4\x8A"); // U+010A 'Ċ'

    // Non-GPT2 raw Unicode passthrough in gpt2_unicode_to_bytes
    CHECK(gpt2_unicode_to_bytes("\xE4\xB8\xAD") == "\xE4\xB8\xAD");

    // UTF-8 valid 1/2/3/4-byte codepoints
    {
        auto r1 = decode_utf8_at("A", 0u);
        CHECK(r1.valid);
        CHECK(r1.codepoint == 'A');
        CHECK(r1.length == 1u);

        auto r2 = decode_utf8_at("\xC3\xA9", 0u); // 'é'
        CHECK(r2.valid);
        CHECK(r2.codepoint == 0xE9u);
        CHECK(r2.length == 2u);

        auto r3 = decode_utf8_at("\xE4\xB8\xAD", 0u); // '中'
        CHECK(r3.valid);
        CHECK(r3.codepoint == 0x4E2Du);
        CHECK(r3.length == 3u);

        auto r4 = decode_utf8_at("\xF0\x9F\x9A\x80", 0u); // '🚀'
        CHECK(r4.valid);
        CHECK(r4.codepoint == 0x1F680u);
        CHECK(r4.length == 4u);
    }

    // Invalid UTF-8: overlong, surrogate, > U+10FFFF, stray continuation, truncated, OOB
    CHECK_FALSE(decode_utf8_at("", 0u).valid);
    CHECK_FALSE(decode_utf8_at("\x80", 0u).valid);
    CHECK_FALSE(decode_utf8_at("\xC0\xAF", 0u).valid);
    CHECK_FALSE(decode_utf8_at("\xE0\x80\x80", 0u).valid);
    CHECK_FALSE(decode_utf8_at("\xED\xA0\x80", 0u).valid); // surrogate
    CHECK_FALSE(decode_utf8_at("\xF0\x80\x80\x80", 0u).valid);
    CHECK_FALSE(decode_utf8_at("\xF4\x90\x80\x80", 0u).valid); // > U+10FFFF
    CHECK_FALSE(decode_utf8_at("\xF0\x9F", 0u).valid);
}

TEST_CASE("WP1.8: Hand-written DFA UTF-8 pre-tokenizer (Inkling2 / Llama3 / Qwen2 / DefaultGpt2)") {
    CHECK(pretokenize_dfa("", PreTokenizerKind::Inkling2).empty());

    // Llama3: standalone contractions (case-insensitive), 3-digit chunking, punct+newline, whitespace lookahead
    {
        const auto p = pretokenize_dfa("Don't  stop! 1234567\n\n  hello'RE\t\t(foo)", PreTokenizerKind::Llama3);
        std::string joined;
        for (auto sv : p) joined.append(sv);
        CHECK(joined == "Don't  stop! 1234567\n\n  hello'RE\t\t(foo)");
        CHECK(p[0] == "Don");
        CHECK(p[1] == "'t");
        CHECK(p[2] == " ");
        CHECK(p[3] == " stop");
        CHECK(p[4] == "!");
        CHECK(p[5] == " ");
        CHECK(p[6] == "123");
        CHECK(p[7] == "456");
        CHECK(p[8] == "7");
        CHECK(p[9] == "\n\n");
    }

    // Inkling2: attaches English contractions to the preceding word ("Don't", " It's", " we're")
    {
        const auto p = pretokenize_dfa("Don't stop! It's 2026 and we're ready.", PreTokenizerKind::Inkling2);
        std::string joined;
        for (auto sv : p) joined.append(sv);
        CHECK(joined == "Don't stop! It's 2026 and we're ready.");
        CHECK(p[0] == "Don't");
        CHECK(p[1] == " stop");
        CHECK(p[2] == "!");
        CHECK(p[3] == " It's");
        CHECK(p[4] == " ");
        CHECK(p[5] == "202");
        CHECK(p[6] == "6");
        CHECK(p[7] == " and");
        CHECK(p[8] == " we're");
    }

    // Qwen2: 1-digit chunking
    {
        const auto p = pretokenize_dfa("987", PreTokenizerKind::Qwen2);
        REQUIRE(p.size() == 3u);
        CHECK(p[0] == "9");
        CHECK(p[1] == "8");
        CHECK(p[2] == "7");
    }

    // DefaultGpt2: unbounded digit chunking, space-only letter prefix, case-sensitive contractions
    {
        const auto p = pretokenize_dfa("123456 (hello) 've 'VE", PreTokenizerKind::DefaultGpt2);
        CHECK(p[0] == "123456");
        bool saw_ve = false;
        for (auto sv : p) {
            if (sv == "'ve") saw_ve = true;
        }
        CHECK(saw_ve);
    }

    // Multilingual Unicode + emojis + trailing whitespace + invalid UTF-8 bytes
    {
        const std::string text = "caf\xC3\xA9 \xD0\xBF\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 "
                                 "\xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x9A\x80  \xFF ";
        const auto p = pretokenize_dfa(text, PreTokenizerKind::Llama3);
        std::string joined;
        for (auto sv : p) joined.append(sv);
        CHECK(joined == text);
    }

    // Tekken V7 (Cascade-3): single-digit \p{N}, no trailing contraction suffix,
    // optional leading punctuation before letters, trailing [\r\n/]* on punct, whitespace lookahead.
    {
        const auto p = pretokenize_dfa(
            "Don't stop! It's 2026, HTMLParser HTTP 200 OK.\n/foo.bar   baz\n\n",
            PreTokenizerKind::Tekken);
        std::string joined;
        for (auto sv : p) joined.append(sv);
        CHECK(joined == "Don't stop! It's 2026, HTMLParser HTTP 200 OK.\n/foo.bar   baz\n\n");
        CHECK(p[0] == "Don");
        CHECK(p[1] == "'t");
        CHECK(p[2] == " stop");
        CHECK(p[3] == "!");
        CHECK(p[4] == " It");
        CHECK(p[5] == "'s");
        CHECK(p[6] == " ");
        CHECK(p[7] == "2");
        CHECK(p[8] == "0");
        CHECK(p[9] == "2");
        CHECK(p[10] == "6");
        CHECK(p[11] == ",");
        CHECK(p[12] == " HTMLParser");
        CHECK(p[13] == " HTTP");
        CHECK(p[14] == " ");
        CHECK(p[15] == "2");
        CHECK(p[16] == "0");
        CHECK(p[17] == "0");
        CHECK(p[18] == " OK");
        CHECK(p[19] == ".\n/");
        CHECK(p[20] == "foo");
        CHECK(p[21] == ".bar");
        CHECK(p[22] == "  ");
        CHECK(p[23] == " baz");
        CHECK(p[24] == "\n\n");
    }

    // Tekken uppercase contractions, Unicode digits, CJK, combining marks, and space+punct
    {
        const std::string text = "DON'T I've \xD9\xA1\xD9\xA2 \xE4\xB8\xAD\xE6\x96\x87 !\xCC\x81! ???\r\n/";
        const auto p = pretokenize_dfa(text, PreTokenizerKind::Tekken);
        std::string joined;
        for (auto sv : p) joined.append(sv);
        CHECK(joined == text);
        CHECK(p[0] == "DON");
        CHECK(p[1] == "'T");
        CHECK(p[2] == " I");
        CHECK(p[3] == "'ve");
        CHECK(p[4] == " ");
        CHECK(p[5] == "\xD9\xA1"); // U+0661 single digit
        CHECK(p[6] == "\xD9\xA2"); // U+0662 single digit
        CHECK(p[7] == " \xE4\xB8\xAD\xE6\x96\x87");
        CHECK(p[8] == " !\xCC\x81!"); // space + punct+combining-mark run (Branch 4)
        CHECK(p[9] == " ???\r\n/");
        CHECK(p.size() == 10u);
    }

    // Tekken single punct prefix + combining mark (Branch 1) vs multi-punct + combining mark (Branch 4)
    {
        const std::string text1 = "!\xCC\x81!";
        const auto p1 = pretokenize_dfa(text1, PreTokenizerKind::Tekken);
        REQUIRE(p1.size() == 2u);
        CHECK(p1[0] == "!\xCC\x81");
        CHECK(p1[1] == "!");

        const std::string text2 = "!!\xCC\x81!";
        const auto p2 = pretokenize_dfa(text2, PreTokenizerKind::Tekken);
        REQUIRE(p2.size() == 1u);
        CHECK(p2[0] == text2);
    }
}

TEST_CASE("WP2.2A: PreTokenizerKind::Tekken GGUF loading & special tokens") {
    // Construct a minimal in-memory GgufFile with tokenizer.pre = "tekken"
    // and omitted add_bos_token to exercise the Tekken default add_bos_token=true path.
    core::GgufFile gguf{};
    auto put_str = [&](const std::string& k, const std::string& v) {
        core::GgufValue gv{};
        gv.type    = core::GgufValueType::String;
        gv.data    = v;
        gguf.kv[k] = std::move(gv);
    };
    auto put_u32 = [&](const std::string& k, uint32_t v) {
        core::GgufValue gv{};
        gv.type    = core::GgufValueType::Uint32;
        gv.data    = v;
        gguf.kv[k] = std::move(gv);
    };

    put_str("tokenizer.model", "gpt2");
    put_str("tokenizer.pre", "tekken");
    put_u32("tokenizer.bos_token_id", 1u);
    put_u32("tokenizer.eos_token_id", 11u);
    put_u32("tokenizer.unknown_token_id", 0u);
    put_u32("tokenizer.padding_token_id", 11u);

    core::GgufArray tok_arr{};
    tok_arr.element_type = core::GgufValueType::String;
    core::GgufArray tt_arr{};
    tt_arr.element_type = core::GgufValueType::Int32;

    auto push_tok = [&](const std::string& s, int32_t tt) {
        core::GgufValue tv{};
        tv.type = core::GgufValueType::String;
        tv.data = s;
        tok_arr.elements.push_back(std::move(tv));
        core::GgufValue ttv{};
        ttv.type = core::GgufValueType::Int32;
        ttv.data = tt;
        tt_arr.elements.push_back(std::move(ttv));
    };

    // 0..19: Cascade-3-style control & user-defined specials
    push_tok("<unk>", 3);
    push_tok("<s>", 3);
    push_tok("</s>", 3);
    push_tok("[INST]", 3);
    push_tok("[/INST]", 3);
    push_tok("[AVAILABLE_TOOLS]", 3);
    push_tok("[/AVAILABLE_TOOLS]", 3);
    push_tok("[TOOL_RESULTS]", 3);
    push_tok("[/TOOL_RESULTS]", 3);
    push_tok("[TOOL_CALLS]", 3);
    push_tok("<|im_start|>", 3);
    push_tok("<|im_end|>", 3);
    push_tok("<think>", 4);
    push_tok("</think>", 4);
    push_tok("<tool_call>", 4);
    push_tok("</tool_call>", 4);
    push_tok("<tool_response>", 4);
    push_tok("</tool_response>", 4);
    push_tok("<SPECIAL_18>", 3);
    push_tok("<SPECIAL_19>", 3);

    // 20..275: all 256 GPT-2 byte-unicode base tokens
    for (int b = 0; b < 256; ++b) {
        const char ch = static_cast<char>(b);
        push_tok(gpt2_bytes_to_unicode(std::string_view(&ch, 1u)), 1);
    }
    // Add a couple of merges
    push_tok("12", 1);
    tok_arr.element_count = tok_arr.elements.size();
    tt_arr.element_count  = tt_arr.elements.size();

    core::GgufArray mg_arr{};
    mg_arr.element_type = core::GgufValueType::String;
    {
        core::GgufValue mv{};
        mv.type = core::GgufValueType::String;
        mv.data = std::string("1 2");
        mg_arr.elements.push_back(std::move(mv));
    }
    mg_arr.element_count = mg_arr.elements.size();

    auto put_arr = [&](const std::string& k, core::GgufArray arr) {
        core::GgufValue gv{};
        gv.type    = core::GgufValueType::Array;
        gv.data    = std::move(arr);
        gguf.kv[k] = std::move(gv);
    };
    put_arr("tokenizer.tokens", std::move(tok_arr));
    put_arr("tokenizer.token_type", std::move(tt_arr));
    put_arr("tokenizer.merges", std::move(mg_arr));

    auto res = Tokenizer::from_gguf_file(gguf);
    REQUIRE(res.ok());
    const Tokenizer& tok = res.value();
    CHECK(tok.pre_tokenizer() == PreTokenizerKind::Tekken);
    CHECK(tok.bos_token_id() == 1);
    CHECK(tok.eos_token_id() == 11);
    CHECK(tok.default_add_bos());
    CHECK(tok.is_eog(11, false));
    CHECK(tok.is_eog(2, false));

    // Even though "1 2" is in merges, Tekken single-digit pre-tokenization MUST keep "1" and "2" separate!
    auto enc_num = tok.encode("12", EncodeOptions{false, false, false});
    REQUIRE(enc_num.ok());
    REQUIRE(enc_num.value().size() == 2u);
    CHECK(tok.decode(enc_num.value(), false) == "12");

    // Control & UserDefined specials split cleanly around normal text
    const std::string chat = "<|im_start|>user\nHi <SPECIAL_18><|im_end|>\n<|im_start|>assistant\n<think>42</think>";
    auto enc_chat = tok.encode_prompt(chat, true);
    REQUIRE(enc_chat.ok());
    CHECK(enc_chat.value().front() == 1); // BOS auto-prepended
    CHECK(enc_chat.value()[1] == 10);     // <|im_start|>
    CHECK(tok.decode(enc_chat.value(), false) == "<s>" + chat);

    // With parse_special=false, Control tokens stay literal bytes while UserDefined tokens (<think>) still match
    auto enc_ud = tok.encode("<|im_start|> <think>1</think>", EncodeOptions{false, false, false});
    REQUIRE(enc_ud.ok());
    bool has_ctrl_start = false;
    bool has_ud_think   = false;
    for (int32_t id : enc_ud.value()) {
        if (id == 10) has_ctrl_start = true;
        if (id == 12) has_ud_think = true;
    }
    CHECK_FALSE(has_ctrl_start);
    CHECK(has_ud_think);

    // Optional live GGUF parity check against external reference JSON (env-gated, 0 hardcoded host paths)
    const char* tekken_gguf_env = std::getenv("VALINOR_TEST_TEKKEN_MODEL_PATH");
    const char* tekken_ref_env  = std::getenv("VALINOR_TEST_TEKKEN_REF_JSON");
    if (tekken_gguf_env != nullptr && tekken_gguf_env[0] != '\0' &&
        std::filesystem::exists(tekken_gguf_env)) {
        auto real_res = Tokenizer::load_from_gguf_path(tekken_gguf_env);
        REQUIRE_MESSAGE(real_res.ok(), real_res.status().to_string());
        const Tokenizer& real_tok = real_res.value();
        CHECK(real_tok.pre_tokenizer() == PreTokenizerKind::Tekken);
        CHECK(real_tok.vocab_size() == 131072u);
        CHECK(real_tok.bos_token_id() == 1);
        CHECK(real_tok.eos_token_id() == 11);

        if (tekken_ref_env != nullptr && tekken_ref_env[0] != '\0' &&
            std::filesystem::exists(tekken_ref_env)) {
            core::RealFileSystem osfs;
            auto raw_json = osfs.read_all(tekken_ref_env);
            REQUIRE(raw_json.ok());
            const std::string js_str(raw_json.value().begin(), raw_json.value().end());
            const auto cases = nlohmann::json::parse(js_str);
            REQUIRE(cases.is_array());
            for (const auto& c : cases) {
                const std::string name          = c.at("name").get<std::string>();
                const std::string text          = c.at("text").get<std::string>();
                const bool        add_special   = c.at("add_special").get<bool>();
                const bool        parse_special = c.at("parse_special").get<bool>();
                const auto        expected_ids  = c.at("tokens").get<std::vector<int32_t>>();
                EncodeOptions eo{};
                eo.add_bos       = add_special;
                eo.add_eos       = false;
                eo.parse_special = parse_special;
                auto got = real_tok.encode(text, eo);
                const std::string err_msg = name + ": " + got.status().to_string();
                REQUIRE_MESSAGE(got.ok(), err_msg);
                std::string diff_msg = "Tekken token mismatch on case '" + name + "'";
                if (got.value() != expected_ids) {
                    diff_msg += " got_len=" + std::to_string(got.value().size()) +
                                " exp_len=" + std::to_string(expected_ids.size());
                    const size_t lim = std::min(got.value().size(), expected_ids.size());
                    for (size_t i = 0; i < lim; ++i) {
                        if (got.value()[i] != expected_ids[i]) {
                            diff_msg += " first_diff@" + std::to_string(i) +
                                        " got=" + std::to_string(got.value()[i]) +
                                        "('" + std::string(real_tok.token_text(got.value()[i])) + "')" +
                                        " exp=" + std::to_string(expected_ids[i]) +
                                        "('" + std::string(real_tok.token_text(expected_ids[i])) + "')";
                            break;
                        }
                    }
                }
                CHECK_MESSAGE(got.value() == expected_ids, diff_msg);
            }
        }
    }
}

TEST_CASE("WP1.8: BPE merge engine, special-token trie, EOG/EOM, and SentencePiece fallback") {
    Tokenizer tok = make_test_bpe_tokenizer();
    CHECK(tok.valid());
    CHECK(tok.uses_gpt2_byte_encoding());
    CHECK(tok.is_eog(tok.eos_token_id(), false));
    CHECK(tok.is_eog(tok.eot_token_id(), false));
    CHECK_FALSE(tok.is_eog(tok.eom_token_id(), false)); // Critical ATEM invariant!
    CHECK(tok.is_eog(tok.eom_token_id(), true));
    CHECK(tok.is_special(tok.bos_token_id()));
    CHECK_FALSE(tok.is_special(0));
    CHECK(tok.eog_token_ids(false).size() == 2u);
    CHECK(tok.eog_token_ids(true).size() == 3u);

    // BPE merges: "hello world" -> BOS + ["hello", " world"]
    auto enc = tok.encode("hello world", EncodeOptions{true, false, true});
    REQUIRE(enc.ok());
    REQUIRE(enc.value().size() == 3u);
    CHECK(enc.value()[0] == tok.bos_token_id());
    CHECK(enc.value()[1] == 259); // "hello"
    CHECK(enc.value()[2] == 264); // "Ġworld"
    CHECK(tok.decode(enc.value(), true) == "hello world");

    // Special token splitting (parse_special=true vs false) + non-duplicated BOS!
    const std::string atem = "<|begin_of_text|><|start|>assistant to=self<|message|>hello<|eom|><|eot|>";
    auto enc_sp = tok.encode(atem, EncodeOptions{true, true, true});
    REQUIRE(enc_sp.ok());
    CHECK(enc_sp.value().front() == tok.bos_token_id());
    // BOS must NOT be duplicated when input already begins with <|begin_of_text|>
    CHECK(enc_sp.value()[1] == tok.find_token_id("<|start|>"));
    CHECK(enc_sp.value().back() == tok.eos_token_id());
    CHECK(tok.decode(enc_sp.value(), false) == atem + "<|end_of_text|>");

    // parse_special=false encodes `<|start|>` as ordinary subword bytes instead of control token ID
    auto enc_no_sp = tok.encode("<|start|>hello", EncodeOptions{false, false, false});
    REQUIRE(enc_no_sp.ok());
    const int32_t start_id = tok.find_token_id("<|start|>");
    for (int32_t id : enc_no_sp.value()) {
        CHECK(id != start_id);
    }
    CHECK(tok.decode(enc_no_sp.value(), false) == "<|start|>hello");

    // Partial special prefix `<|star` must NOT stall or lose bytes
    auto enc_partial = tok.encode("<|star hello", EncodeOptions{false, false, true});
    REQUIRE(enc_partial.ok());
    CHECK(tok.decode(enc_partial.value(), false) == "<|star hello");

    // SentencePiece / Unigram Viterbi fallback (model == "llama")
    TokenizerSpec spm{};
    spm.model = TokenizerModel::SentencePiece;
    spm.tokens = {"<unk>", "<s>", "</s>", "\xE2\x96\x81", "\xE2\x96\x81hello", "\xE2\x96\x81world", "h", "e", "l", "o", "<0x21>"};
    spm.scores = {-100.0f, 0.0f, 0.0f, -5.0f, -1.0f, -1.0f, -4.0f, -4.0f, -4.0f, -4.0f, -10.0f};
    spm.bos_token_id  = 1;
    spm.eos_token_id  = 2;
    spm.unk_token_id  = 0;
    spm.add_bos_token = true;
    auto spm_res = Tokenizer::from_spec(std::move(spm));
    REQUIRE(spm_res.ok());
    auto spm_enc = spm_res.value().encode_prompt("hello world!", true);
    REQUIRE(spm_enc.ok());
    CHECK(spm_enc.value()[0] == 1);
    CHECK(spm_enc.value()[1] == 4); // ▁hello
    CHECK(spm_enc.value()[2] == 5); // ▁world
    CHECK(spm_enc.value()[3] == 10); // <0x21> '!'
    CHECK(spm_res.value().decode(spm_enc.value(), true) == "hello world!");

    // Error paths: empty vocab & uninitialized tokenizer
    Tokenizer empty;
    CHECK_FALSE(empty.encode("hi").ok());
    CHECK(empty.token_text(999).empty());
    CHECK(empty.decode_token_bytes(-1).empty());
    CHECK_FALSE(Tokenizer::from_spec(TokenizerSpec{}).ok());
}

TEST_CASE("WP1.8: StreamingDetokenizer 1-byte-at-a-time UTF-8 boundary fuzzing") {
    Tokenizer tok = make_test_bpe_tokenizer();
    const std::string sample = "Hi caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x9A\x80\xF0\x9F\x94\xA5 end!";

    // Feed 1 raw byte token at a time (splitting every 2-, 3-, and 4-byte UTF-8 sequence!)
    StreamingDetokenizer detok(&tok);
    std::string reassembled;
    for (unsigned char b : sample) {
        const std::string chunk = detok.push_token(static_cast<int32_t>(b), false);
        // Every emitted chunk MUST be 100% valid complete UTF-8!
        size_t pos = 0u;
        while (pos < chunk.size()) {
            const auto d = decode_utf8_at(chunk, pos);
            CHECK(d.valid);
            pos += d.length;
        }
        reassembled += chunk;
    }
    CHECK_FALSE(detok.has_pending_bytes());
    reassembled += detok.flush();
    CHECK(reassembled == sample);

    // Truncated trailing 4-byte emoji (only first 2 bytes) -> buffered until flush(), emits U+FFFD!
    detok.reset();
    CHECK(detok.push_bytes("\xF0\x9F").empty());
    CHECK(detok.has_pending_bytes());
    CHECK(detok.flush() == "\xEF\xBF\xBD");
    CHECK_FALSE(detok.has_pending_bytes());

    // Definitely invalid byte in middle -> emits U+FFFD immediately without stalling valid following ASCII
    detok.reset();
    CHECK(detok.push_bytes("\xFF""ok") == "\xEF\xBF\xBD""ok");
    CHECK(detok.push_bytes("\xE0\x80""a") == "\xEF\xBF\xBD\xEF\xBF\xBD""a");
}

TEST_CASE("WP1.8: Synthetic Muse-style inkling2 ATEM tokenizer & Jinja template (+ optional VALINOR_TEST_MODEL_PATH)") {
    // 1. Deterministic host-independent synthetic inkling2 tokenizer + Muse ATEM Jinja template
    //    (covers control tokens, multilingual UTF-8, emoji, JSON-string tool arg coercion, namespace tools,
    //     reasoning_effort, and response_format on both Windows and Linux CI with zero external files!)
    {
        auto tok = make_test_bpe_tokenizer(PreTokenizerKind::Inkling2);
        CHECK(tok.is_eog(tok.eos_token_id(), false));
        CHECK(tok.is_eog(tok.eot_token_id(), false));
        CHECK_FALSE(tok.is_eog(tok.eom_token_id(), false));
        CHECK(tok.is_eog(tok.eom_token_id(), true));

        const std::string probe =
            "<|begin_of_text|><|start|>assistant to=self<|message|>"
            "Let's check {\"x\": 123456, \"msg\": \"caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x9A\x80\"}!"
            "<|eom|><|start|>assistant to=user<|message|>All good.<|eot|>";
        auto ids = tok.encode(probe, EncodeOptions{true, false, true});
        REQUIRE(ids.ok());
        CHECK(ids.value().front() == tok.bos_token_id());
        CHECK(ids.value().back() == tok.eot_token_id());
        CHECK(tok.decode(ids.value(), false) == probe);

        // Synthetic Muse ATEM template exercising reasoning_effort, namespace tools, tool_calls
        // with JSON-string arguments (coerced to object!), tool_output, and response_format.
        const std::string muse_atem_tmpl =
            "{{ bos_token }}<|start|>system<|message|>"
            "{%- if reasoning_effort == 'medium' %}Reasoning strength: 32.{% endif %}"
            "{%- for t in tools %}[tool:{{ t.type }}:{{ t.name if t.name is defined else t.function.name }}]{% endfor %}"
            "{%- if response_format is defined and response_format %}[rf:{{ response_format.type }}]{% endif %}"
            "<|eot|>"
            "{%- for m in messages %}"
            "{%- if m.role == 'assistant' and m.tool_calls is defined %}"
            "<|start|>assistant<|message|><atem:function_calls>"
            "{%- for tc in m.tool_calls %}"
            "<atem:invoke name=\"{{ tc.function.name }}\">"
            "{%- for k, v in tc.function.arguments | items %}"
            "<atem:parameter name=\"{{ k }}\">{{ v }}</atem:parameter>"
            "{%- endfor %}"
            "</atem:invoke>"
            "{%- endfor %}"
            "</atem:function_calls><|eom|>"
            "{%- elif m.role == 'tool' %}"
            "<|start|>tool<|message|><tool_output>{{ m.content }}</tool_output><|eot|>"
            "{%- elif m.role != 'system' %}"
            "<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>"
            "{%- endif %}"
            "{%- endfor %}"
            "{%- if add_generation_prompt %}<|start|>assistant{% endif %}";

        auto eng_res = ChatTemplateEngine::create(
            muse_atem_tmpl,
            std::string(tok.token_text(tok.bos_token_id())),
            std::string(tok.token_text(tok.eos_token_id())));
        REQUIRE(eng_res.ok());
        CHECK(eng_res.value().is_muse_atem());
        CHECK(eng_res.value().recommended_parser_format() == ParserFormat::MuseAtem);

        ChatTemplateInput ci{};
        ci.epoch_seconds_override = 1772000000LL;
        ci.reasoning_effort       = "medium";
        ci.add_generation_prompt  = true;
        ci.messages = nlohmann::ordered_json::array({
            {{"role", "system"}, {"content", "Be concise."}},
            {{"role", "user"}, {"content", "Weather in Seattle?"}},
            {
                {"role", "assistant"},
                {"reasoning_content", "Need to query weather tool."},
                {"content", "Checking now."},
                {"tool_calls", nlohmann::ordered_json::array({
                    {
                        {"id", "call_w1"},
                        {"type", "function"},
                        {"function", {
                            {"name", "get_weather"},
                            {"arguments", "{\"city\":\"Seattle\",\"units\":\"metric\"}"},
                        }},
                    },
                })},
            },
            {
                {"role", "tool"},
                {"tool_call_id", "call_w1"},
                {"content", "58F and rainy"},
            },
        });
        ci.tools = nlohmann::ordered_json::array({
            {
                {"type", "function"},
                {"function", {
                    {"name", "get_weather"},
                    {"description", "Fetch weather"},
                    {"parameters", {
                        {"type", "object"},
                        {"properties", {{"city", {{"type", "string"}}}}},
                        {"required", nlohmann::ordered_json::array({"city"})},
                    }},
                }},
            },
            {
                {"type", "namespace"},
                {"name", "fs"},
                {"description", "Filesystem ops"},
                {"defer_loading", true},
                {"tools", nlohmann::ordered_json::array({
                    {
                        {"type", "function"},
                        {"function", {
                            {"name", "read"},
                            {"description", "Read file"},
                            {"defer_loading", false},
                            {"parameters", {{"type", "object"}}},
                        }},
                    },
                })},
            },
        });
        ci.response_format = {
            {"type", "json_schema"},
            {"json_schema", {{"schema", {{"type", "object"}}}}},
        };

        auto rendered = eng_res.value().render(ci);
        REQUIRE(rendered.ok());
        const std::string& out = rendered.value();
        CHECK(out.find("<|begin_of_text|><|start|>system<|message|>") == 0u);
        CHECK(out.find("Reasoning strength: 32.") != std::string::npos);
        CHECK(out.find("<atem:function_calls>") != std::string::npos);
        CHECK(out.find("<atem:parameter name=\"city\">Seattle</atem:parameter>") != std::string::npos);
        CHECK(out.find("<tool_output>58F and rainy</tool_output>") != std::string::npos);
        CHECK(out.ends_with("<|start|>assistant"));

        // Exercise UTF-8 boundary codepoints (U+00D7, U+00F7), English contractions ('re/'ve/'ll),
        // malformed UTF-8 sequences (overlong 3-byte, surrogate U+D800, >U+10FFFF, bad continuation),
        // StreamingDetokenizer incomplete UTF-8 rejection, and byte-fallback token variants.
        {
            const std::string utf8_edge =
                "They're we've you'll 3\xC3\x97" "4\xC3\xB7" "2 "
                "\xE0\x80\x80" "\xED\xA0\x80" "\xF4\x90\x80\x80"
                "\xE2\x20\x80" "\xF0\x90\x20\x80" "\xC2\x20" "\xFF";
            auto edge_ids = tok.encode(utf8_edge, EncodeOptions{false, false, false});
            REQUIRE(edge_ids.ok());
            std::string raw_roundtrip;
            for (int32_t id : edge_ids.value()) {
                raw_roundtrip += tok.decode_token_bytes(id, false);
            }
            CHECK(raw_roundtrip == utf8_edge);
            // decode() replaces invalid UTF-8 bytes with U+FFFD while preserving valid prefix text
            const std::string clean_dec = tok.decode(edge_ids.value(), false);
            CHECK(clean_dec.find("They're we've you'll 3\xC3\x97" "4\xC3\xB7" "2 ") == 0u);
            CHECK(clean_dec.find("\xEF\xBF\xBD") != std::string::npos);

            // StreamingDetokenizer on invalid 2-byte prefixes of 3/4-byte UTF-8 sequences (flushes U+FFFD immediately)
            {
                StreamingDetokenizer sdet(&tok);
                const std::string bad_prefixes[] = {
                    std::string("\xE2\x20", 2u),       // bad continuation byte
                    std::string("\xE0\x80", 2u),       // overlong 3-byte prefix
                    std::string("\xED\xA0", 2u),       // UTF-16 surrogate prefix
                    std::string("\xF4\x90", 2u),       // > U+10FFFF prefix
                    std::string("\xF0\x90\x20", 3u),   // bad 3rd byte in 4-byte seq
                };
                for (const auto& bp : bad_prefixes) {
                    sdet.reset();
                    std::string emitted = sdet.push_bytes(bp);
                    emitted += sdet.flush();
                    CHECK(emitted.find("\xEF\xBF\xBD") != std::string::npos);
                }
            }

            // Also test Llama3 pre-tokenizer contraction branches ('re/'ve/'ll) & U+00D7/U+00F7
            auto tok_l3 = make_test_bpe_tokenizer(PreTokenizerKind::Llama3);
            auto l3_ids = tok_l3.encode("We're they've I'll don't 2\xC3\x97" "3\xC3\xB7" "1", EncodeOptions{false, false, false});
            REQUIRE(l3_ids.ok());
            CHECK(tok_l3.decode(l3_ids.value(), false) == "We're they've I'll don't 2\xC3\x97" "3\xC3\xB7" "1");

            // Byte-fallback vocabulary tokens (valid lowercase/uppercase hex + malformed near-misses)
            // + empty token_types so eot_token_id, eom_token_id, and <|...|> auto-inference are exercised.
            TokenizerSpec bf_spec{};
            bf_spec.model         = TokenizerModel::SentencePiece;
            bf_spec.pre_tokenizer = PreTokenizerKind::DefaultGpt2;
            bf_spec.tokens        = {"<unk>", "<s>", "</s>", "<0x0A>", "<0XFF>", "<0x0f>", "<0xZZ>", "<0x12!>", "<1x00>", "custom_eot", "custom_eom", "<|x|>", "<|bad"};
            bf_spec.bos_token_id  = 1;
            bf_spec.eos_token_id  = 2;
            bf_spec.eot_token_id  = 9;
            bf_spec.eom_token_id  = 10;
            auto bf_res = Tokenizer::from_spec(std::move(bf_spec));
            REQUIRE(bf_res.ok());
            CHECK(bf_res.value().decode_token_bytes(3, false) == std::string("\x0A", 1u));
            CHECK(bf_res.value().decode_token_bytes(4, false) == std::string("\xFF", 1u));
            CHECK(bf_res.value().decode_token_bytes(5, false) == std::string("\x0F", 1u));
            CHECK(bf_res.value().is_special(9));
            CHECK(bf_res.value().is_special(10));
            CHECK(bf_res.value().is_special(11));
            CHECK_FALSE(bf_res.value().is_special(12));
        }
    }

    // 2. Optional env-gated real GGUF tokenizer smoke test (zero hardcoded personal paths!)
    const char* env_path = std::getenv("VALINOR_TEST_MODEL_PATH");
    if (env_path == nullptr || env_path[0] == '\0') {
        return;
    }
    const std::filesystem::path model_path(env_path);
    if (!std::filesystem::exists(model_path)) {
        MESSAGE("Skipping optional VALINOR_TEST_MODEL_PATH tokenizer test (file not present)");
        return;
    }

    auto tok_res = Tokenizer::load_from_gguf_path(model_path);
    REQUIRE(tok_res.ok());
    const auto& tok = tok_res.value();
    CHECK(tok.vocab_size() > 0u);
    auto ids = tok.encode("Hello Valinor!", EncodeOptions{true, false, true});
    REQUIRE(ids.ok());
    CHECK_FALSE(ids.value().empty());
}

// ===========================================================================
// 2. ChatTemplateEngine Unit Tests (Synthetic + Fallback + Extensions)
// ===========================================================================
TEST_CASE("WP1.8: ChatTemplateEngine preprocessing, filters, tool-call arg coercion & fallback") {
    // Generation tags & sameas preprocessing
    const std::string pre = preprocess_jinja_template(
        "{%- generation %}hello{%- endgeneration %} "
        "{% if a is sameas false and b is not sameas false and c is sameas true and d is not sameas none %}ok{% endif %}");
    CHECK(pre.find("generation") == std::string::npos);
    CHECK(pre.find("sameas") == std::string::npos);

    // Fallback ChatML when template source is empty
    {
        auto fb = ChatTemplateEngine::create("", "<|bos|>", "<|eos|>");
        REQUIRE(fb.ok());
        CHECK(fb.value().uses_fallback());
        CHECK(fb.value().recommended_parser_format() == ParserFormat::Plain);
        ChatTemplateInput ci{};
        ci.messages = nlohmann::ordered_json::array({
            {{"role", "system"}, {"content", "Sys"}},
            {{"role", "user"}, {"content", nlohmann::ordered_json::array({{{"type", "text"}, {"text", "Hi"}}})}},
        });
        auto r = fb.value().render(ci);
        REQUIRE(r.ok());
        CHECK(r.value() == "<|bos|><|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    }

    // Custom Jinja template exercising replace, unique(case_sensitive), sort, strftime_now, object tool args
    {
        FakeClock clk;
        const std::string tmpl =
            "{{ bos_token }}"
            "{%- set items = ['b', 'A', 'a', 'b'] | unique(case_sensitive=true) | sort(case_sensitive=true) -%}"
            "{{ items | join(',') }}|{{ 'x<|y' | replace('<|', '< |') }}|{{ strftime_now('%Y') }}|"
            "{%- for m in messages -%}"
            "{%- if m.tool_calls is defined -%}"
            "{%- for tc in m.tool_calls -%}"
            "{{ tc.function.name }}:{{ tc.function.arguments.k }}"
            "{%- endfor -%}"
            "{%- endif -%}"
            "{%- endfor -%}";
        auto eng = ChatTemplateEngine::create(tmpl, "<BOS>", "<EOS>", &clk);
        REQUIRE(eng.ok());
        ChatTemplateInput ci{};
        ci.messages = nlohmann::ordered_json::array({
            {
                {"role", "assistant"},
                {"tool_calls", nlohmann::ordered_json::array({
                    {{"id", "c0"}, {"type", "function"}, {"function", {{"name", "fn"}, {"arguments", "{\"k\":\"val\"}"}}}},
                })},
            },
        });
        auto r = eng.value().render(ci);
        REQUIRE(r.ok());
        CHECK(r.value() == "<BOS>A,a,b|x< |y|2026|fn:val");
    }

    // Invalid Jinja template returns CorruptFormat
    CHECK_FALSE(ChatTemplateEngine::create("{% if unclosed").ok());
}

// ===========================================================================
// 3. Streaming ATEM & <think> Output Parsers — 1-Byte-At-A-Time Fuzzing!
// ===========================================================================
TEST_CASE("WP1.8: StreamingOutputParser ATEM & <think> 1-byte-at-a-time streaming invariance") {
    CHECK(parser_format_name(ParserFormat::Plain) == "plain");
    CHECK(parser_format_name(ParserFormat::MuseAtem) == "muse_atem");
    CHECK(parser_format_name(ParserFormat::GenericThink) == "generic_think");
    CHECK(unescape_xml_entities("A &amp; B &lt;C&gt; &quot;D&quot; &#39;E&#39; &apos;F&apos; &#65; &#x42; &unknown;") ==
          "A & B <C> \"D\" 'E' 'F' A B &unknown;");

    const std::string atem_stream =
        " to=self<|message|>Let me check the weather.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Looking it up!<|eom|>"
        "<|start|>assistant to=get_weather<|message|>"
        "<atem:function_calls>\n"
        "<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\">San &amp; Francisco</atem:parameter>\n"
        "<atem:parameter name=\"padded\">  keep spaces  </atem:parameter>\n"
        "<atem:parameter name=\"days\">3</atem:parameter>\n"
        "<atem:parameter name=\"zip\">007</atem:parameter>\n"
        "<atem:parameter name=\"metric\">true</atem:parameter>\n"
        "<atem:parameter name=\"raw\">false</atem:parameter>\n"
        "<atem:parameter name=\"extra\">null</atem:parameter>\n"
        "<atem:parameter name=\"meta\">{\"k\":[1,2]}</atem:parameter>\n"
        "</atem:invoke>\n"
        "</atem:function_calls><|eom|>"
        "<|start|>assistant to=calc<|message|>{\"a\":10,\"b\":20}<|eom|>"
        "<|start|>assistant to=user<|message|>It is sunny!<|eot|>";

    auto run_atem = [&](size_t step_size) {
        StreamingOutputParser p(OutputParserConfig{ParserFormat::MuseAtem, -1, true});
        std::string content;
        std::string reasoning;
        std::vector<ToolCallDelta> tools;
        auto collect = [&](const std::vector<OutputDelta>& ds) {
            for (const auto& d : ds) {
                if (d.kind == DeltaKind::Content) content += d.text;
                else if (d.kind == DeltaKind::Reasoning) reasoning += d.text;
                else tools.push_back(d.tool_call);
            }
        };
        for (size_t i = 0u; i < atem_stream.size(); i += step_size) {
            collect(p.feed(std::string_view(atem_stream).substr(i, std::min(step_size, atem_stream.size() - i))));
        }
        collect(p.finish());
        return std::tuple{content, reasoning, tools};
    };

    const auto [c_full, r_full, t_full] = run_atem(atem_stream.size());
    const auto [c_1b,   r_1b,   t_1b]   = run_atem(1u);
    const auto [c_3b,   r_3b,   t_3b]   = run_atem(3u);

    CHECK(r_full == "Let me check the weather.");
    CHECK(c_full == "Looking it up!It is sunny!");
    REQUIRE(t_full.size() == 2u);
    CHECK(t_full[0].id == "call_0");
    CHECK(t_full[0].name == "get_weather");
    const auto args0 = nlohmann::json::parse(t_full[0].arguments);
    CHECK(args0["city"] == "San & Francisco");
    CHECK(args0["padded"] == "  keep spaces  ");
    CHECK(args0["days"] == 3);
    CHECK(args0["zip"] == "007");
    CHECK(args0["metric"] == true);
    CHECK(args0["raw"] == false);
    CHECK(args0["extra"].is_null());
    CHECK(args0["meta"]["k"][1] == 2);
    CHECK(t_full[1].id == "call_1");
    CHECK(t_full[1].name == "calc");
    CHECK(nlohmann::json::parse(t_full[1].arguments)["b"] == 20);

    // Exact 1-byte and 3-byte chunk invariance!
    CHECK(c_1b == c_full);
    CHECK(r_1b == r_full);
    REQUIRE(t_1b.size() == t_full.size());
    CHECK(t_1b[0].arguments == t_full[0].arguments);
    CHECK(t_1b[1].arguments == t_full[1].arguments);
    CHECK(c_3b == c_full);
    CHECK(r_3b == r_full);

    // Plain fallback on non-ATEM text (e.g. Toy-Muse) + reasoning_budget_tokens enforcement
    {
        StreamingOutputParser p(OutputParserConfig{ParserFormat::MuseAtem, -1, true});
        std::string out;
        for (char ch : std::string("testing plain text")) {
            for (const auto& d : p.feed(std::string_view(&ch, 1u))) out += d.text;
        }
        for (const auto& d : p.finish()) out += d.text;
        CHECK(out == "testing plain text");
    }
    {
        StreamingOutputParser p(OutputParserConfig{ParserFormat::MuseAtem, 2, true});
        (void)p.feed(" to=self<|message|>");
        CHECK(p.in_reasoning());
        CHECK_FALSE(p.note_token_generated());
        auto d1 = p.feed("tok1 ");
        CHECK(p.note_token_generated()); // Hits budget of 2
        CHECK(p.reasoning_budget_exceeded());
        auto d2 = p.feed("suppressed");
        CHECK(d2.empty());
        CHECK(d1.size() == 1u);
    }

    // Generic <think>...</think> + <tool_call>{...}</tool_call> 1-byte-at-a-time invariance
    const std::string think_stream =
        "<think>step 1</think>Hello <tool_call>{\"name\":\"search\",\"arguments\":{\"q\":\"rocm\"}}</tool_call> world!";
    StreamingOutputParser gt(OutputParserConfig{ParserFormat::GenericThink, -1, true});
    std::string gc, gr;
    std::vector<ToolCallDelta> gtools;
    for (char ch : think_stream) {
        for (const auto& d : gt.feed(std::string_view(&ch, 1u))) {
            if (d.kind == DeltaKind::Content) gc += d.text;
            else if (d.kind == DeltaKind::Reasoning) gr += d.text;
            else gtools.push_back(d.tool_call);
        }
    }
    for (const auto& d : gt.finish()) {
        if (d.kind == DeltaKind::Content) gc += d.text;
        else if (d.kind == DeltaKind::Reasoning) gr += d.text;
        else gtools.push_back(d.tool_call);
    }
    CHECK(gr == "step 1");
    CHECK(gc == "Hello  world!");
    REQUIRE(gtools.size() == 1u);
    CHECK(gtools[0].name == "search");
    CHECK(nlohmann::json::parse(gtools[0].arguments)["q"] == "rocm");
}

// ===========================================================================
// 4. Live ApiKeyStore, RuntimeConfigStore & MemdClient Tests
// ===========================================================================
TEST_CASE("WP1.8: ApiKeyStore parsing, auth headers & live hot-reload via FakeFs/FakeClock") {
    FakeFs    fs;
    FakeClock clk;
    const std::filesystem::path kf = "/etc/valinor/keys.txt";
    fs.put(kf, "# comment\n\nalice:sk-alice-123\nsk-bob-456 # bob\nsk-bare-789\n", 100);

    ApiKeyStore store(&fs, &clk);
    CHECK_FALSE(store.auth_enabled());
    CHECK(store.authorize("", "").allowed);

    REQUIRE(store.configure_key_file(kf, 0).ok());
    CHECK(store.auth_enabled());
    CHECK(store.key_count() == 3u);
    CHECK(store.reload_count() == 1u);

    // Authorization: Bearer (case-insensitive) & Anthropic x-api-key
    auto a1 = store.authorize("Bearer sk-alice-123", "");
    CHECK(a1.allowed);
    CHECK(a1.key_name == "alice");

    auto a2 = store.authorize("", "sk-bob-456");
    CHECK(a2.allowed);
    CHECK(a2.key_name == "bob");

    auto a3 = store.authorize("bearer sk-bare-789", "");
    CHECK(a3.allowed);
    CHECK(a3.key_name == "key_1");

    CHECK_FALSE(store.authorize("", "").allowed);
    CHECK_FALSE(store.authorize("Bearer wrong", "").allowed);

    // Hot-add charlie & revoke alice without recreating store!
    fs.put(kf, "charlie:sk-charlie-999\n", 200);
    auto a_revoked = store.authorize("Bearer sk-alice-123", "");
    CHECK_FALSE(a_revoked.allowed);
    CHECK(store.reload_count() == 2u);

    auto a_added = store.authorize("Bearer sk-charlie-999", "");
    CHECK(a_added.allowed);
    CHECK(a_added.key_name == "charlie");

    // Inline key fallback
    store.set_inline_key("sk-inline-000", "cli");
    CHECK(store.authorize("Bearer sk-inline-000", "").key_name == "cli");

    // B4 & L3 regression: comment-only --api-key-file -> open access (auth_enabled == false),
    // hot-add Launcher `# <name>\n<key>\n` -> auth enabled with real name, hot-remove -> open access again!
    {
        const std::filesystem::path lkf = "/etc/valinor/api-keys.active.txt";
        fs.put(lkf, "# Valinor Managed API Keys (open access - authentication disabled)\n", 300);
        ApiKeyStore lstore(&fs, &clk);
        REQUIRE(lstore.configure_key_file(lkf, 0).ok());
        CHECK_FALSE(lstore.auth_enabled());
        CHECK(lstore.key_count() == 0u);
        auto open_res = lstore.authorize("", "");
        CHECK(open_res.allowed);
        CHECK(open_res.key_name == "anonymous");

        // Hot-add Launcher-formatted named keys
        fs.put(lkf,
               "# Valinor Managed API Keys (auto-generated by valinor-launcher)\n"
               "# Workstation Key\n"
               "sk-workstation-001\n"
               "# Tablet Key\n"
               "sk-tablet-002\n",
               400);
        CHECK_FALSE(lstore.authorize("", "").allowed);
        CHECK(lstore.auth_enabled());
        CHECK(lstore.key_count() == 2u);
        auto ws_auth = lstore.authorize("Bearer sk-workstation-001", "");
        CHECK(ws_auth.allowed);
        CHECK(ws_auth.key_name == "Workstation Key");
        auto tab_auth = lstore.authorize("", "sk-tablet-002");
        CHECK(tab_auth.allowed);
        CHECK(tab_auth.key_name == "Tablet Key");

        // Hot-remove all keys (back to comment-only open access)
        fs.put(lkf, "# Valinor Managed API Keys (open access - authentication disabled)\n", 500);
        auto open_again = lstore.authorize("", "");
        CHECK(open_again.allowed);
        CHECK(open_again.key_name == "anonymous");
        CHECK_FALSE(lstore.auth_enabled());

        // Clearing key file path cleanly resets auth
        REQUIRE(lstore.configure_key_file({}).ok());
        CHECK_FALSE(lstore.auth_enabled());
    }
}

TEST_CASE("WP1.8: RuntimeConfigStore /dev/reconfigure validation & actions") {
    RuntimeConfigStore store;
    CHECK_FALSE(store.dev_reconfigure_enabled());
    auto denied = store.apply_json({{"no_graphs", true}});
    CHECK_FALSE(denied.ok());
    CHECK(denied.error_code() == core::ErrorCode::PermissionDenied);

    store.set_dev_reconfigure_enabled(true);
    auto act = store.apply_json({
        {"no_graphs", true},
        {"reasoning_effort", "xhigh"},
        {"reasoning_budget", 512},
        {"default_temp", 0.4},
        {"default_top_p", 0.9},
        {"default_top_k", 40},
        {"default_min_p", 0.05},
        {"draft_n_max", 12},
        {"tree_alpha", 0.8},
        {"tree_min_p", 0.01},
        {"decode_deadline_ms", 25},
        {"loop_count", 2},
        {"profile_roofline", true},
        {"env", {{"FOO", "bar"}, {"NUM", 7}, {"FLAG", true}}},
        {"reset_graphs", true},
        {"clear_kv", true},
        {"clear_prompt_cache", true},
        {"reset_metrics", true},
    });
    REQUIRE(act.ok());
    CHECK(act.value().graphs_toggled);
    CHECK(act.value().tree_config_changed);
    CHECK(act.value().loop_count_changed);
    CHECK(act.value().reset_graphs);
    CHECK(act.value().clear_kv);
    CHECK(act.value().clear_prompt_cache);
    CHECK(act.value().reset_metrics);

    const auto j = store.to_json();
    CHECK(j["generation"] == 1);
    CHECK(j["no_graphs"] == true);
    CHECK(j["reasoning_effort"] == "xhigh");
    CHECK(j["loop_count"] == 2);
    CHECK(j["env"]["FOO"] == "bar");
    CHECK(j["env"]["NUM"] == "7");
    CHECK(j["env"]["FLAG"] == "1");

    // Delete env key via null
    REQUIRE(store.apply_json({{"env", {{"FOO", nullptr}}}}).ok());
    CHECK_FALSE(store.to_json()["env"].contains("FOO"));

    // Invalid field rejections
    CHECK_FALSE(store.apply_json({{"reasoning_effort", "invalid"}}).ok());
    CHECK_FALSE(store.apply_json({{"draft_n_max", 99}}).ok());
    CHECK_FALSE(store.apply_json({{"loop_count", 0}}).ok());
    CHECK_FALSE(store.apply_json({{"default_temp", -1.0}}).ok());
    CHECK_FALSE(store.apply_json({{"default_top_p", 0.0}}).ok());
    CHECK_FALSE(store.apply_json({{"default_min_p", 2.0}}).ok());
    CHECK_FALSE(store.apply_json(nlohmann::json::array()).ok());
}

TEST_CASE("WP1.8: valinor-memd wire protocol framing & parsers") {
    auto req = format_memd_open_request("/models/muse.gguf");
    REQUIRE(req.ok());
    CHECK(req.value() == "OPEN /models/muse.gguf\n");
    CHECK_FALSE(format_memd_open_request("").ok());
    CHECK_FALSE(format_memd_open_request("/bad\npath").ok());
    CHECK(format_memd_status_request() == "STATUS\n");

    auto ok_rep = parse_memd_open_response("OK 12345678\r\n");
    REQUIRE(ok_rep.ok());
    CHECK(ok_rep.value().ok);
    CHECK(ok_rep.value().size_bytes == 12345678u);

    auto err_rep = parse_memd_open_response("ERR not cached\n");
    REQUIRE(err_rep.ok());
    CHECK_FALSE(err_rep.value().ok);
    CHECK(err_rep.value().error_reason == "not cached");
    CHECK_FALSE(parse_memd_open_response("GARBAGE").ok());

    auto st_rep = parse_memd_status_response("OK\nFILE 1048576 /models/a.gguf\n2097152 /models/b.gguf\n");
    REQUIRE(st_rep.ok());
    CHECK(st_rep.value().files.size() == 2u);
    CHECK(st_rep.value().total_resident_bytes == 3145728u);
    CHECK_FALSE(parse_memd_status_response("ERR daemon busy\n").ok());
    CHECK_FALSE(parse_memd_status_response("").ok());

    MappedMemdFile mf;
    CHECK_FALSE(mf.valid());
    MappedMemdFile mf2(std::move(mf));
    CHECK_FALSE(mf2.valid());
#if !defined(__linux__)
    CHECK_FALSE(MemdClient::is_supported_platform());
    CHECK(MemdClient::open_file("/run/valinor-memd.sock", "/m.gguf").error_code() ==
          core::ErrorCode::UnsupportedHardware);
    CHECK(MemdClient::query_status("/run/valinor-memd.sock").error_code() ==
          core::ErrorCode::UnsupportedHardware);
#endif
}

// ===========================================================================
// 5. Multi-Protocol JSON Translation & CPU ServerScheduler End-to-End Tests
// ===========================================================================
TEST_CASE("WP1.8: OpenAI, Anthropic, Responses & Control-Plane protocol formatters") {
    RuntimeConfigSnapshot defaults{};

    // OpenAI completions
    {
        auto r = parse_openai_completions_request({
            {"prompt", nlohmann::json::array({1, 2, 3})},
            {"max_tokens", 16},
            {"temperature", 0.0},
            {"seed", 42},
            {"logprobs", 3},
            {"logit_bias", {{"5", 1.5}}},
            {"stop", "END"},
            {"loop_count", 2},
        }, defaults, "toy-muse");
        REQUIRE(r.ok());
        CHECK(r.value().raw_prompt_tokens.size() == 3u);
        CHECK(r.value().sampling.top_logprobs == 3u);
        CHECK(r.value().sampling.logit_bias.at(5) == doctest::Approx(1.5f));
        CHECK(r.value().loop_count_override.value() == 2u);
    }

    // Anthropic /v1/messages (system array + cache_control + thinking + tool_use + tool_result)
    {
        auto r = parse_anthropic_messages_request({
            {"model", "muse-1.5"},
            {"max_tokens", 128},
            {"system", nlohmann::json::array({
                {{"type", "text"}, {"text", "You are Valinor."}, {"cache_control", {{"type", "ephemeral"}}}},
            })},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 512}}},
            {"tools", nlohmann::json::array({
                {{"name", "ping"}, {"description", "Ping host"}, {"input_schema", {{"type", "object"}}}},
            })},
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", "ping localhost"}},
                {{"role", "assistant"}, {"content", nlohmann::json::array({
                    {{"type", "thinking"}, {"thinking", "Need ping"}},
                    {{"type", "tool_use"}, {"id", "tu_1"}, {"name", "ping"}, {"input", {{"host", "localhost"}}}},
                })}},
                {{"role", "user"}, {"content", nlohmann::json::array({
                    {{"type", "tool_result"}, {"tool_use_id", "tu_1"}, {"tool_call_id", "tu_1"}, {"content", "ok"}},
                })}},
            })},
            {"stop_sequences", nlohmann::json::array({"HALT"})},
        }, defaults, "muse-1.5");
        REQUIRE(r.ok());
        CHECK(r.value().has_ephemeral_cache_hint);
        CHECK(r.value().reasoning_budget_tokens == 512);
        CHECK(r.value().chat_input.reasoning_effort == "medium");
        CHECK(r.value().chat_input.tools.size() == 1u);
        CHECK(r.value().stop_sequences.size() == 1u);
    }

    // OpenAI /v1/responses (instructions + input items + text.format json_schema + reasoning.effort)
    {
        auto r = parse_openai_responses_request({
            {"instructions", "Return JSON."},
            {"input", nlohmann::json::array({
                {{"type", "message"}, {"role", "user"}, {"content", nlohmann::json::array({
                    {{"type", "input_text"}, {"text", "Give status"}},
                })}},
            })},
            {"reasoning", {{"effort", "low"}}},
            {"text", {{"format", {{"type", "json_schema"}, {"schema", {{"type", "object"}}}}}}},
            {"max_output_tokens", 64},
        }, defaults, "muse-1.5");
        REQUIRE(r.ok());
        CHECK(r.value().chat_input.reasoning_effort == "low");
        CHECK(r.value().grammar_spec.has_value());
        CHECK(r.value().max_tokens == 64u);
    }

    // Response & control-plane formatting
    InferenceResult ir{};
    ir.request_id        = "req_1";
    ir.model             = "toy-muse";
    ir.created_unix      = 1772000000LL;
    ir.reasoning_content = "thought";
    ir.content           = "answer";
    ir.tool_calls.push_back(ToolCallDelta{0u, "call_0", "fn", "{\"a\":1}"});
    ir.finish_reason     = "tool_calls";
    ir.prompt_tokens     = 10u;
    ir.completion_tokens = 5u;
    ir.prompt_ms         = 10.0;
    ir.predicted_ms      = 20.0;
    ir.logprobs.push_back(TokenLogprobEntry{"ans", 42, -0.25f, {{"ans", -0.25f}}});

    const auto j_cmpl = format_openai_completions_json(ir);
    CHECK(j_cmpl["choices"][0]["text"] == "answer");
    CHECK(j_cmpl["timings"]["predicted_n"] == 5);
    const auto j_chat = format_openai_chat_json(ir);
    CHECK(j_chat["choices"][0]["message"]["reasoning_content"] == "thought");
    CHECK(j_chat["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "fn");
    const auto j_anth = format_anthropic_message_json(ir);
    CHECK(j_anth["stop_reason"] == "tool_use");
    CHECK(j_anth["content"].size() == 3u);
    const auto j_resp = format_openai_responses_json(ir);
    CHECK(j_resp["object"] == "response");
    CHECK(j_resp["output"].size() == 3u);

    ServerMetricsSnapshot ms{};
    ms.model_id     = "toy-muse";
    ms.architecture = "muse-glimmer";
    ms.world_size   = 2u;
    SlotSnapshot s0{};
    s0.slot_id          = 0u;
    s0.phase            = SlotPhase::Decode;
    s0.request_id       = "req_1";
    s0.api_key_name     = "alice";
    s0.prompt_tokens    = 10u;
    s0.prompt_processed = 10u;
    s0.generated_tokens = 5u;
    s0.prompt_tok_per_s = 100.0;
    s0.decode_tok_per_s = 50.0;
    s0.spec_tok_per_upd = 3.2;
    s0.has_vision       = false;
    ms.slots.push_back(std::move(s0));
    ms.elastic_kv_blocks_downquantized = 7u;
    ms.elastic_kv_bytes_saved          = 32768u;
    ms.elastic_kv_active_far_blocks    = 5u;
    ms.elastic_kv_pressure_events      = 2u;
    const std::string prom = format_prometheus_metrics(ms);
    CHECK(prom.find("valinor:engine_info{engine=\"valinor-native\"") != std::string::npos);
    CHECK(prom.find("valinor:requests_total") != std::string::npos);
    CHECK(prom.find("valinor_elastic_kv_blocks_downquantized_total 7") != std::string::npos);
    const auto snap_j = format_snapshot_json(ms);
    CHECK(snap_j["engine"] == "valinor-native");
    CHECK(snap_j["slots"][0]["state"] == "decode");
    CHECK(snap_j["active_slots"][0]["api_key_name"] == "alice");
    CHECK(snap_j["elastic_kv_blocks_downquantized"] == 7);
    CHECK(snap_j["elastic_kv_bytes_saved"] == 32768);
    CHECK(snap_j["elastic_kv_active_far_blocks"] == 5);
    CHECK(snap_j["elastic_kv_pressure_events"] == 2);
    CHECK(api_key_name_json("anonymous").is_null());
    CHECK(api_key_name_json("").is_null());
    CHECK(format_health_json("toy-muse", "muse-glimmer", 1u)["engine"] == "valinor-native");
    CHECK(format_models_json("toy-muse", "muse-glimmer", 2048u, 100)["data"][0]["owned_by"] == "valinor-native");
}

TEST_CASE("WP1.8: ServerScheduler CPU end-to-end streaming, ATEM parsing, cancel & reconfigure") {
    Tokenizer tok = make_test_bpe_tokenizer();
    const std::string scripted_text =
        " to=self<|message|>hello<|eom|><|start|>assistant to=user<|message|>hello world<|eot|>";
    auto scripted_ids = tok.encode(scripted_text, EncodeOptions{false, false, true});
    REQUIRE(scripted_ids.ok());

    auto mock_runner = std::make_unique<MockRunner>(scripted_ids.value());
    MockRunner* raw_runner = mock_runner.get();

    auto tmpl = ChatTemplateEngine::create("{{ bos_token }}<|start|>assistant", "<|begin_of_text|>", "<|end_of_text|>");
    REQUIRE(tmpl.ok());
    RuntimeConfigStore rcfg;
    rcfg.set_dev_reconfigure_enabled(true);

    SchedulerConfig scfg{};
    scfg.model_id             = "mock-muse";
    scfg.enable_grammar_cache = false;
    scfg.auto_detect_parser   = false;
    scfg.forced_parser_format = ParserFormat::MuseAtem;

    ServerScheduler sched(scfg, std::move(mock_runner), nullptr, std::move(tok), std::move(tmpl.value()), &rcfg);
    sched.start();

    InferenceRequest req{};
    req.protocol            = ApiProtocol::OpenAiChatCompletions;
    req.is_chat             = true;
    req.stream              = true;
    req.max_tokens          = 64u;
    req.chat_input.messages = nlohmann::ordered_json::array({{{"role", "user"}, {"content", "hi"}}});
    req.loop_count_override = 2u;

    auto handle = sched.submit(req);
    std::string streamed_content;
    std::string streamed_reasoning;
    bool completed = false;
    StreamEvent ev{};
    while (handle.pop_event(ev)) {
        if (ev.kind == StreamEvent::Kind::Delta) {
            if (ev.delta.kind == DeltaKind::Content) streamed_content += ev.delta.text;
            if (ev.delta.kind == DeltaKind::Reasoning) streamed_reasoning += ev.delta.text;
        } else if (ev.kind == StreamEvent::Kind::Completed) {
            completed = true;
            CHECK(ev.result.content == "hello world");
            CHECK(ev.result.reasoning_content == "hello");
            CHECK(ev.result.finish_reason == "stop");
        }
    }
    CHECK(completed);
    CHECK(streamed_content == "hello world");
    CHECK(streamed_reasoning == "hello");
    CHECK(raw_runner->loop_count == 1u); // Restored after per-request override!

    // Apply live reconfigure actions via worker thread
    auto act = rcfg.apply_json({
        {"no_graphs", true},
        {"reset_graphs", true},
        {"clear_kv", true},
        {"loop_count", 3},
        {"reset_metrics", true},
    });
    REQUIRE(act.ok());
    REQUIRE(sched.apply_reconfigure(act.value()).ok());
    CHECK_FALSE(raw_runner->graphs_enabled);
    CHECK(raw_runner->reset_graphs_calls >= 1u);
    CHECK(raw_runner->clear_kv_calls >= 1u);
    CHECK(raw_runner->loop_count == 3u);
    CHECK(sched.metrics_snapshot().requests_total == 0u);

    // clear_prompt_cache reconfigure path + stop-sequence + length finish + non-streaming wait_for_result
    auto act_pc = rcfg.apply_json({{"clear_prompt_cache", true}, {"draft_n_max", 10}});
    REQUIRE(act_pc.ok());
    REQUIRE(sched.apply_reconfigure(act_pc.value()).ok());
    CHECK(raw_runner->clear_prefix_calls >= 1u);

    // Non-streaming raw prompt with stop sequence
    {
        InferenceRequest r_stop{};
        r_stop.protocol       = ApiProtocol::OpenAiCompletions;
        r_stop.is_chat        = false;
        r_stop.stream         = false;
        r_stop.raw_prompt     = "hi";
        r_stop.max_tokens     = 32u;
        r_stop.stop_sequences = {"world"};
        auto res = sched.submit(r_stop).wait_for_result();
        REQUIRE(res.ok());
        CHECK(res.value().finish_reason == "stop");
    }

    // M5 regression: streaming multi-token stop_sequences MUST hold back partial stop prefixes
    // and NEVER leak them to SSE clients!
    {
        auto m5_ids = make_test_bpe_tokenizer().encode("ok END_NOW trailing", EncodeOptions{false, false, true});
        REQUIRE(m5_ids.ok());
        auto m5_runner = std::make_unique<MockRunner>(m5_ids.value());
        auto m5_tmpl   = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(m5_tmpl.ok());
        ServerScheduler m5_sched(scfg, std::move(m5_runner), nullptr, make_test_bpe_tokenizer(), std::move(m5_tmpl.value()), &rcfg);
        m5_sched.start();

        InferenceRequest r_m5{};
        r_m5.protocol       = ApiProtocol::OpenAiCompletions;
        r_m5.is_chat        = false;
        r_m5.stream         = true;
        r_m5.raw_prompt     = "hi";
        r_m5.max_tokens     = 64u;
        r_m5.stop_sequences = {"END_NOW"};
        auto h_m5 = m5_sched.submit(r_m5);
        std::string emitted;
        StreamEvent ev{};
        while (h_m5.pop_event(ev)) {
            if (ev.kind == StreamEvent::Kind::Delta && ev.delta.kind == DeltaKind::Content) {
                emitted += ev.delta.text;
            } else if (ev.kind == StreamEvent::Kind::Completed) {
                CHECK(ev.result.finish_reason == "stop");
                CHECK(ev.result.content == "ok ");
            }
        }
        CHECK(emitted == "ok ");
        m5_sched.stop();
    }

    // Raw token array prompt hitting max_tokens length limit + ephemeral cache hint
    {
        InferenceRequest r_len{};
        r_len.protocol                 = ApiProtocol::OpenAiCompletions;
        r_len.is_chat                  = false;
        r_len.stream                   = false;
        r_len.raw_prompt_tokens        = {10, 11, 12};
        r_len.max_tokens               = 2u;
        r_len.has_ephemeral_cache_hint = true;
        auto res = sched.submit(r_len).wait_for_result();
        REQUIRE(res.ok());
        CHECK(res.value().finish_reason == "length");
        CHECK(sched.metrics_snapshot().ephemeral_cache_hints >= 1u);
    }

    // Empty prompt fallback & prompt > max_ctx error & bad loop_count_override error
    {
        InferenceRequest r_empty{};
        r_empty.protocol   = ApiProtocol::OpenAiCompletions;
        r_empty.is_chat    = false;
        r_empty.raw_prompt = "";
        r_empty.max_tokens = 1u;
        CHECK(sched.submit(r_empty).wait_for_result().ok());

        InferenceRequest r_big{};
        r_big.protocol = ApiProtocol::OpenAiCompletions;
        r_big.is_chat  = false;
        r_big.raw_prompt_tokens.assign(2000u, 10);
        r_big.max_tokens = 1u;
        CHECK_FALSE(sched.submit(r_big).wait_for_result().ok());

        InferenceRequest r_bad_lc{};
        r_bad_lc.protocol            = ApiProtocol::OpenAiCompletions;
        r_bad_lc.is_chat             = false;
        r_bad_lc.raw_prompt          = "hi";
        r_bad_lc.max_tokens          = 1u;
        r_bad_lc.loop_count_override = 0u;
        CHECK_FALSE(sched.submit(r_bad_lc).wait_for_result().ok());

        // Grammar requested when cache disabled -> error
        InferenceRequest r_gram{};
        r_gram.protocol     = ApiProtocol::OpenAiCompletions;
        r_gram.is_chat      = false;
        r_gram.raw_prompt   = "hi";
        r_gram.max_tokens   = 1u;
        r_gram.grammar_spec = engine::spec::GrammarSpec::json_builtin();
        CHECK_FALSE(sched.submit(r_gram).wait_for_result().ok());
    }

    // Cancel handle before / during processing & submit when stopped
    sched.stop();
    CHECK(sched.apply_reconfigure(ReconfigureActions{}).ok());
    {
        InferenceRequest r_stopped{};
        r_stopped.protocol   = ApiProtocol::OpenAiCompletions;
        r_stopped.is_chat    = false;
        r_stopped.raw_prompt = "hi";
        auto h = sched.submit(r_stopped);
        h.cancel();
        CHECK(h.is_cancelled());
        CHECK_FALSE(h.wait_for_result().ok());
    }
    JobHandle null_h(nullptr);
    StreamEvent dummy_ev{};
    CHECK_FALSE(null_h.pop_event(dummy_ev));
    null_h.cancel();
}

// ===========================================================================
// 6. Exhaustive Zone 1 Branch & Edge-Case Coverage Suite (ADR-0010 >=95%/90%)
// ===========================================================================
TEST_CASE("WP1.8 Zone 1: Tokenizer GGUF loading variants, malformed merges, Unicode digits & UTF-8 errors") {
    // Direct GgufFile construction covering all model/pre branches, scores, merges, chat_template, add_eos
    auto make_gguf = [](std::string model, std::string pre) {
        core::GgufFile g{};
        auto str_kv = [](std::string s) {
            core::GgufValue v;
            v.type = core::GgufValueType::String;
            v.data = std::move(s);
            return v;
        };
        auto i32_kv = [](int32_t x) {
            core::GgufValue v;
            v.type = core::GgufValueType::Int32;
            v.data = x;
            return v;
        };
        auto bool_kv = [](bool b) {
            core::GgufValue v;
            v.type = core::GgufValueType::Bool;
            v.data = b;
            return v;
        };
        g.kv["tokenizer.model"]          = str_kv(std::move(model));
        g.kv["tokenizer.pre"]            = str_kv(std::move(pre));
        g.kv["tokenizer.bos_token_id"]   = i32_kv(0);
        g.kv["tokenizer.eos_token_id"]   = i32_kv(1);
        g.kv["tokenizer.padding_token_id"] = i32_kv(2);
        g.kv["tokenizer.mask_token_id"]  = i32_kv(3);
        g.kv["tokenizer.unknown_token_id"] = i32_kv(4);
        g.kv["tokenizer.add_bos_token"]  = bool_kv(true);
        g.kv["tokenizer.add_eos_token"]  = bool_kv(true);
        g.kv["tokenizer.chat_template"]  = str_kv("{{ bos_token }}hi");

        core::GgufArray toks;
        toks.element_type = core::GgufValueType::String;
        for (const char* s : {"<|bos|>", "<|eos|>", "<|eom_id|>", "<|eot_id|>", "<unk>", "a", "b", "ab", " ", "<0xab>", "<0xAB>", "<0xZZ>"}) {
            toks.elements.push_back(str_kv(s));
        }
        toks.element_count = toks.elements.size();
        g.kv["tokenizer.tokens"] = core::GgufValue{core::GgufValueType::Array, toks};

        core::GgufArray tts;
        tts.element_type = core::GgufValueType::Int32;
        for (int32_t t : {3, 3, 3, 3, 2, 1, 1, 1, 1, 6, 6, 1}) {
            tts.elements.push_back(i32_kv(t));
        }
        tts.element_count = tts.elements.size();
        g.kv["tokenizer.token_type"] = core::GgufValue{core::GgufValueType::Array, tts};

        core::GgufArray scs;
        scs.element_type = core::GgufValueType::Float32;
        for (size_t i = 0; i < toks.elements.size(); ++i) {
            scs.elements.push_back(core::GgufValue{core::GgufValueType::Float32, -1.0f});
        }
        scs.element_count = scs.elements.size();
        g.kv["tokenizer.scores"] = core::GgufValue{core::GgufValueType::Array, scs};

        core::GgufArray mgs;
        mgs.element_type = core::GgufValueType::String;
        // Include valid merge + malformed merges (no space, missing operand, missing merged result)
        for (const char* m : {"a b", "nospace", "missing b", "b a"}) {
            mgs.elements.push_back(str_kv(m));
        }
        mgs.element_count = mgs.elements.size();
        g.kv["tokenizer.merges"] = core::GgufValue{core::GgufValueType::Array, mgs};
        return g;
    };

    {
        auto t_l3 = Tokenizer::from_gguf_file(make_gguf("gpt2", "llama3"));
        REQUIRE(t_l3.ok());
        CHECK(t_l3.value().pre_tokenizer() == PreTokenizerKind::Llama3);
        CHECK(t_l3.value().eom_token_id() == 2);
        CHECK(t_l3.value().eot_token_id() == 3);
        CHECK(t_l3.value().padding_token_id() == 2);
        CHECK(t_l3.value().mask_token_id() == 3);
        CHECK(t_l3.value().unk_token_id() == 4);
        CHECK(t_l3.value().default_add_bos());
        CHECK(t_l3.value().default_add_eos());
        CHECK(t_l3.value().model_type() == TokenizerModel::ByteBpe);
        CHECK_FALSE(t_l3.value().uses_gpt2_byte_encoding());
        CHECK(t_l3.value().decode_token_bytes(9, false) == std::string(1, '\xAB'));
        // Encode repeated merge pairs "abab" (tests priority queue left_idx tie-break!) + unknown/byte fallback
        auto enc_unk = t_l3.value().encode("abab z \xAB", EncodeOptions{false, false, false});
        REQUIRE(enc_unk.ok());
        CHECK(t_l3.value().decode(enc_unk.value(), false).find("abab") != std::string::npos);

        // Also test <|eot|> auto-discovery and punct + newline run ("!\n\r")
        TokenizerSpec eot_spec{};
        eot_spec.tokens = {"a", "<|eot|>"};
        auto t_eot = Tokenizer::from_spec(std::move(eot_spec));
        REQUIRE(t_eot.ok());
        CHECK(t_eot.value().eot_token_id() == 1);
        CHECK(pretokenize_dfa("!\n\r", PreTokenizerKind::Inkling2).size() == 1u);
    }
    {
        auto t_q2 = Tokenizer::from_gguf_file(make_gguf("llama", "qwen2"));
        REQUIRE(t_q2.ok());
        CHECK(t_q2.value().model_type() == TokenizerModel::SentencePiece);
        CHECK(t_q2.value().pre_tokenizer() == PreTokenizerKind::Qwen2);
    }
    {
        auto t_unk = Tokenizer::from_gguf_file(make_gguf("custom_unknown", "other"));
        REQUIRE(t_unk.ok());
        CHECK(t_unk.value().model_type() == TokenizerModel::Unknown);
        CHECK(t_unk.value().pre_tokenizer() == PreTokenizerKind::DefaultGpt2);
    }

    // GgufShardedModel + missing tokens + missing path errors
    core::GgufShardedModel sharded;
    CHECK_FALSE(Tokenizer::from_gguf_sharded(sharded).ok());
    sharded.shards.push_back(core::GgufFile{});
    CHECK_FALSE(Tokenizer::from_gguf_sharded(sharded).ok());
    FakeFs empty_fs;
    CHECK_FALSE(Tokenizer::load_from_gguf_path("/nonexistent.gguf", &empty_fs).ok());

    // Pre-tokenizer edge cases: Unicode digits (Arabic/Devanagari/Fullwidth), Unicode whitespace, punct->contraction
    const std::string uni =
        "\xD9\xA1\xE0\xA5\xA8\xEF\xBC\x93"          // Arabic 1, Devanagari 2, Fullwidth 3
        "\xC2\xA0\xE3\x80\x80"                      // NBSP + Ideographic space
        "foo,'s bar!!'ll \n\r  "
        "A'm B'd C're D've";
    const auto pieces = pretokenize_dfa(uni, PreTokenizerKind::Inkling2);
    std::string joined;
    for (auto sv : pieces) joined.append(sv);
    CHECK(joined == uni);

    // StreamingDetokenizer edge cases: nullptr tokenizer, empty push, incomplete 2/3/4-byte prefixes & bad continuations
    StreamingDetokenizer null_detok(nullptr);
    CHECK(null_detok.push_token(0).empty());
    CHECK(null_detok.push_bytes("").empty());
    CHECK(null_detok.flush().empty());

    StreamingDetokenizer d2;
    CHECK(d2.push_bytes("\xC3").empty()); // Incomplete 2-byte -> flush gives U+FFFD
    CHECK(d2.flush() == "\xEF\xBF\xBD");
    CHECK(d2.push_bytes("\xE4\xB8").empty()); // Incomplete 3-byte
    CHECK(d2.push_bytes("\xAD") == "\xE4\xB8\xAD");
    CHECK(d2.push_bytes("\xF0\x9F\x9A").empty()); // Incomplete 4-byte
    CHECK(d2.flush() == "\xEF\xBF\xBD");
    CHECK(d2.push_bytes("\xED\xA0""x") == "\xEF\xBF\xBD\xEF\xBF\xBD""x");
    CHECK(d2.push_bytes("\xF0\x80""x") == "\xEF\xBF\xBD\xEF\xBF\xBD""x");
    CHECK(d2.push_bytes("\xF4\x90""x") == "\xEF\xBF\xBD\xEF\xBF\xBD""x");
    CHECK(d2.push_bytes("\xF0\x9F\x20") == "\xEF\xBF\xBD\xEF\xBF\xBD ");
}

TEST_CASE("WP1.8 Zone 1: ChatTemplateEngine filters, errors & edge branches") {
    // replace with count limit & empty needle, unique case-insensitive + non-string, sort reverse + attribute, strftime_now default
    const std::string tmpl =
        "{{ 'aaa' | replace('a', 'b', 2) }}|"
        "{{ 'abc' | replace('', 'x') }}|"
        "{{ ['A', 'a', 1, 1] | unique | join(',') }}|"
        "{{ [{'k':'b'}, {'k':'a'}] | sort(attribute='k', reverse=true) | map(attribute='k') | join(',') }}|"
        "{{ strftime_now() }}|{{ extra_v }}<think>";
    auto eng_res = ChatTemplateEngine::create(tmpl, "<B>", "<E>");
    REQUIRE(eng_res.ok());
    CHECK(eng_res.value().recommended_parser_format() == ParserFormat::GenericThink);
    CHECK(eng_res.value().bos_token() == "<B>");
    CHECK(eng_res.value().eos_token() == "<E>");
    CHECK_FALSE(eng_res.value().source().empty());

    ChatTemplateInput ci{};
    ci.messages = nlohmann::ordered_json::array({
        nlohmann::ordered_json("non_object_ignored"),
        {
            {"role", "assistant"},
            {"tool_calls", nlohmann::ordered_json::array({
                nlohmann::ordered_json("bad_tc"),
                {{"id", "1"}, {"type", "function"}, {"function", {{"name", "f1"}}}}, // missing args -> {}
                {{"id", "2"}, {"type", "function"}, {"function", {{"name", "f2"}, {"arguments", "{bad json"}}}}, // invalid -> {}
            })},
        },
    });
    ci.extra_context = {{"extra_v", "OK"}};
    auto r = eng_res.value().render(ci);
    REQUIRE(r.ok());
    CHECK(r.value().find("bba|abc|A,1|b,a|") == 0u);
    CHECK(r.value().find("|OK<think>") != std::string::npos);

    // Non-array messages + runtime raise_exception + filter errors (caught as InvalidArgument)
    ChatTemplateInput bad_msgs{};
    bad_msgs.messages = "not_an_array";
    CHECK(eng_res.value().render(bad_msgs).ok());

    auto e_raise = ChatTemplateEngine::create("{{ raise_exception('boom') }}");
    REQUIRE(e_raise.ok());
    CHECK_FALSE(e_raise.value().render(ci).ok());

    auto e_bad_repl = ChatTemplateEngine::create("{{ 'a' | replace('a') }}");
    REQUIRE(e_bad_repl.ok());
    CHECK_FALSE(e_bad_repl.value().render(ci).ok());

    auto e_bad_uniq = ChatTemplateEngine::create("{{ 123 | unique }}");
    REQUIRE(e_bad_uniq.ok());
    CHECK_FALSE(e_bad_uniq.value().render(ci).ok());

    auto e_bad_sort = ChatTemplateEngine::create("{{ 123 | sort }}");
    REQUIRE(e_bad_sort.ok());
    CHECK_FALSE(e_bad_sort.value().render(ci).ok());

    // Fallback with non-object message & add_generation_prompt=false + move assignment + generation right-strip
    auto fb = ChatTemplateEngine::create("", "", "");
    REQUIRE(fb.ok());
    ChatTemplateEngine fb_moved;
    fb_moved = std::move(fb.value());
    ChatTemplateInput fb_in{};
    fb_in.add_generation_prompt = false;
    fb_in.messages = nlohmann::ordered_json::array({nlohmann::ordered_json(42), {{"role", "user"}, {"content", "x"}}});
    CHECK(fb_moved.render(fb_in).value() == "<|im_start|>user\nx<|im_end|>\n");
    CHECK(preprocess_jinja_template("{% generation -%}  hi{% endgeneration %} () is sameas false").find("hi") != std::string::npos);
    auto e_u0 = ChatTemplateEngine::create("{{ unique() }}");
    REQUIRE(e_u0.ok());
    CHECK_FALSE(e_u0.value().render(ci).ok());
    auto e_s0 = ChatTemplateEngine::create("{{ sort() }}");
    REQUIRE(e_s0.ok());
    CHECK_FALSE(e_s0.value().render(ci).ok());
}

TEST_CASE("WP1.8 Zone 1: OutputParser exhaustive ATEM, GenericThink, Plain & XML entity edge cases") {
    // 2/3/4-byte numeric XML entities, out-of-range (>U+10FFFF -> U+FFFD) & malformed entities
    CHECK(unescape_xml_entities("&#233;&#20013;&#x1F680;&#xZZ;&#abc;&#x99999999;&unclosed") ==
          "\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x9A\x80&#xZZ;&#abc;\xEF\xBF\xBD&unclosed");

    // Plain format
    {
        StreamingOutputParser p(OutputParserConfig{ParserFormat::Plain});
        CHECK(p.format() == ParserFormat::Plain);
        CHECK_FALSE(p.in_reasoning());
        CHECK_FALSE(p.note_token_generated());
        CHECK(p.feed("").empty());
        auto d = p.feed("abc");
        REQUIRE(d.size() == 1u);
        CHECK(d[0].text == "abc");
        CHECK(p.finish().empty());
    }

    // ATEM edge cases: commentary as reasoning, floats/exponents/invalid numbers, single quotes, stray tags,
    // oversized header, 64+ spaces, <|start|> mid-body, JSON {"name":...,"arguments":...}, finish in all states!
    {
        StreamingOutputParser p(OutputParserConfig{ParserFormat::MuseAtem, -1, false});
        const std::string s =
            "<|eom|> to=commentary<|message|>comm<|start|>assistant to=tool<|message|>"
            "<atem:function_calls><atem:invoke name='f'>"
            "<atem:parameter name='neg'>-3.14e-2</atem:parameter>"
            "<atem:parameter name='pos'>1e+5</atem:parameter>"
            "<atem:parameter name='dash'>-</atem:parameter>"
            "<atem:parameter name='badf'>1.</atem:parameter>"
            "<atem:parameter name='bade'>1e</atem:parameter>"
            "<atem:parameter name='bade2'>1e+</atem:parameter>"
            "<atem:parameter name='empty'></atem:parameter>"
            "</atem:invoke></atem:function_calls><|eom|>"
            "<|start|>assistant to=t2<|message|>{\"name\":\"explicit\",\"arguments\":{\"k\":1}}<|eom|>"
            "<|start|>assistant to=user<|message|>done<|end_of_text|>ignored_after_done";
        std::string rsn, cnt;
        std::vector<ToolCallDelta> tcs;
        for (const auto& d : p.feed(s)) {
            if (d.kind == DeltaKind::Reasoning) rsn += d.text;
            else if (d.kind == DeltaKind::Content) cnt += d.text;
            else tcs.push_back(d.tool_call);
        }
        for (const auto& d : p.finish()) {
            if (d.kind == DeltaKind::Content) cnt += d.text;
        }
        CHECK(rsn == "comm");
        CHECK(cnt == "done");
        REQUIRE(tcs.size() == 2u);
        CHECK(tcs[1].name == "explicit");
        CHECK(p.tool_calls_emitted() == 2u);
        CHECK(p.reasoning_tokens_used() == 0u);
        p.reset();
        CHECK(p.tool_calls_emitted() == 0u);
    }

    // ATEM oversized malformed header (>256B) + >64 leading spaces + finish() in Self/Commentary/Tool/ExpectHeader
    {
        StreamingOutputParser p1(OutputParserConfig{ParserFormat::MuseAtem});
        const std::string huge_hdr = "to=" + std::string(260u, 'x');
        CHECK_FALSE(p1.feed(huge_hdr).empty());

        StreamingOutputParser p2(OutputParserConfig{ParserFormat::MuseAtem});
        CHECK_FALSE(p2.feed(std::string(70u, ' ')).empty());

        StreamingOutputParser p3(OutputParserConfig{ParserFormat::MuseAtem});
        (void)p3.feed("to");
        auto f3 = p3.finish();
        REQUIRE(f3.size() == 1u);
        CHECK(f3[0].text == "to");

        StreamingOutputParser p4(OutputParserConfig{ParserFormat::MuseAtem});
        (void)p4.feed(" to=self<|message|>partial_<|e");
        CHECK(p4.in_reasoning());
        const auto f4 = p4.finish();
        REQUIRE(f4.size() == 1u);
        CHECK(f4[0].kind == DeltaKind::Reasoning);
        CHECK(f4[0].text == "<|e");

        StreamingOutputParser p4c(OutputParserConfig{ParserFormat::MuseAtem});
        (void)p4c.feed(" to=commentary<|message|>comm_<|e");
        const auto f4c = p4c.finish();
        REQUIRE(f4c.size() == 1u);
        CHECK(f4c[0].kind == DeltaKind::Content);

        StreamingOutputParser p4u(OutputParserConfig{ParserFormat::MuseAtem});
        (void)p4u.feed(" to=user<|message|>usr_<|e");
        const auto f4u = p4u.finish();
        REQUIRE(f4u.size() == 1u);
        CHECK(f4u[0].kind == DeltaKind::Content);

        StreamingOutputParser p5(OutputParserConfig{ParserFormat::MuseAtem});
        (void)p5.feed(" to=tool<|message|>{\"x\":9}");
        auto f5 = p5.finish();
        REQUIRE(f5.size() == 1u);
        CHECK(f5[0].kind == DeltaKind::ToolCall);

        StreamingOutputParser p6(OutputParserConfig{ParserFormat::MuseAtem});
        (void)p6.feed("<|eot|>");
        CHECK(p6.finish().empty());
        StreamingOutputParser p7(OutputParserConfig{ParserFormat::MuseAtem});
        (void)p7.feed("<|end_of_text|>");
        CHECK(p7.finish().empty());
    }

    // GenericThink edge cases: nested function JSON, bad JSON tool fallback, missing name fallback,
    // finish() inside <think> and <tool_call>, and reasoning budget
    {
        StreamingOutputParser g(OutputParserConfig{ParserFormat::GenericThink, 1, true});
        (void)g.feed("<think>a");
        CHECK(g.in_reasoning());
        CHECK(g.note_token_generated());
        CHECK(g.feed("suppressed").empty());
        (void)g.feed("</think><tool_call>{\"function\":{\"name\":\"nf\",\"arguments\":\"{}\"}}</tool_call>"
                     "<tool_call>not_json</tool_call><tool_call>{}</tool_call>");
        auto f = g.finish();
        CHECK(g.tool_calls_emitted() == 1u);

        StreamingOutputParser g2(OutputParserConfig{ParserFormat::GenericThink});
        (void)g2.feed("<think>unclosed</th");
        REQUIRE(g2.finish().size() == 1u);

        StreamingOutputParser g3(OutputParserConfig{ParserFormat::GenericThink});
        (void)g3.feed("<tool_call>{\"name\":\"late\",\"arguments\":{}}");
        auto f3 = g3.finish();
        REQUIRE(f3.size() == 1u);
        CHECK(f3[0].kind == DeltaKind::ToolCall);
    }
}

TEST_CASE("WP1.8 Zone 1: ApiKeyStore, RuntimeConfigStore, MemdClient & Protocol error/edge coverage") {
    // ApiKeyStore: CRLF, no trailing NL, throttled poll interval, missing file, non-Bearer header
    {
        FakeFs    fs;
        FakeClock clk;
        ApiKeyStore store(&fs, &clk);
        CHECK(store.reload_if_changed(false).value() == false);
        CHECK_FALSE(store.configure_key_file("/missing.txt", 1000).ok());

        const std::filesystem::path kf = "/keys_crlf.txt";
        fs.put(kf, "k1 # comment1\r\n:empty_lhs\r\nempty_rhs:\r\n# just comment\r\n  # \r\nnamed:secret", 10);
        REQUIRE(store.configure_key_file(kf, 500).ok());
        // Within poll interval -> skips reload
        fs.put(kf, "named:secret2", 20);
        CHECK(store.reload_if_changed(false).value() == false);
        // Advance clock past poll interval -> reloads!
        clk.steady += 1000;
        CHECK(store.reload_if_changed(false).value() == true);
        CHECK_FALSE(store.authorize("Basic dXNlcjpwYXNz", "").allowed);
        CHECK(store.authorize("Bearer secret2", "").allowed);
    }

    // RuntimeConfigStore: reset() + all invalid type/range branches
    {
        RuntimeConfigStore store;
        RuntimeConfigSnapshot s{};
        s.dev_reconfigure_enabled = true;
        store.reset(s);
        for (const auto& bad : std::vector<nlohmann::json>{
                 {{"no_graphs", "yes"}},
                 {{"reasoning_effort", 123}},
                 {{"reasoning_budget", -2}},
                 {{"default_temp", "hot"}},
                 {{"default_top_p", "high"}},
                 {{"default_top_k", -5}},
                 {{"default_min_p", "low"}},
                 {{"draft_n_max", "five"}},
                 {{"tree_alpha", "half"}},
                 {{"tree_alpha", 0.0}},
                 {{"tree_min_p", "zero"}},
                 {{"tree_min_p", -0.5}},
                 {{"decode_deadline_ms", -1}},
                 {{"profile_roofline", 1}},
                 {{"env", nlohmann::json::array()}},
                 {{"env", {{"k", nlohmann::json::array()}}}},
                 {{"reset_graphs", "true"}},
             }) {
            CHECK_FALSE(store.apply_json(bad).ok());
        }
    }

    // MemdClient: remaining reply/status branches & move assignment
    {
        CHECK_FALSE(parse_memd_open_response("").ok());
        CHECK(parse_memd_open_response("OK").value().ok);
        CHECK_FALSE(parse_memd_open_response("OK abc").ok());
        CHECK_FALSE(parse_memd_open_response("ERR").value().ok);

        auto st1 = parse_memd_status_response("OK 4096\n\nbadline\nnotnum /a\n1024 /b\n");
        REQUIRE(st1.ok());
        CHECK(st1.value().total_resident_bytes == 4096u);
        CHECK_FALSE(parse_memd_status_response("BADHDR\n").ok());

        MappedMemdFile a(-1, nullptr, 0u, "x"), b;
        b = std::move(a);
        CHECK(b.fd() == -1);
        CHECK(b.data() == nullptr);
        CHECK(b.size() == 0u);
        CHECK(b.path() == "x");
    }

    // Protocol parsers & formatters: all remaining valid + error paths + SSE chunks
    {
        RuntimeConfigSnapshot defs{};
        CHECK(slot_phase_name(SlotPhase::Idle) == "idle");
        CHECK(slot_phase_name(SlotPhase::Prefill) == "prefill");
        CHECK(slot_phase_name(SlotPhase::Decode) == "decode");

        // Completions variants & errors
        CHECK_FALSE(parse_openai_completions_request(nlohmann::json::array(), defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request(nlohmann::json::object(), defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request({{"prompt", nlohmann::json::array()}}, defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request({{"prompt", nlohmann::json::array({1, "x"})}}, defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request({{"prompt", nlohmann::json::array({true})}}, defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request({{"prompt", "x"}, {"loop_count", 0}}, defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request({{"prompt", "x"}, {"logit_bias", {{"bad", 1.0}}}}, defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request({{"prompt", "x"}, {"response_format", {{"type", "json_schema"}}}}, defs, "m").ok());

        auto c_full = parse_openai_completions_request({
            {"prompt", nlohmann::json::array({"hello"})},
            {"n_predict", 32},
            {"top_p", 0.8},
            {"top_k", 20},
            {"min_p", 0.05},
            {"repeat_penalty", 1.1},
            {"presence_penalty", 0.2},
            {"frequency_penalty", 0.3},
            {"stream", true},
            {"logprobs", true},
            {"top_logprobs", 5},
            {"stop", nlohmann::json::array({"A", "B"})},
            {"response_format", {{"type", "json_object"}}},
        }, defs, "m");
        REQUIRE(c_full.ok());
        CHECK(c_full.value().grammar_spec.has_value());
        CHECK(c_full.value().stop_sequences.size() == 2u);

        auto c_js = parse_openai_completions_request({
            {"prompt", "hi"},
            {"json_schema", {{"type", "object"}}},
        }, defs, "m");
        REQUIRE(c_js.ok());
        CHECK(c_js.value().grammar_spec.has_value());

        // Chat variants & errors
        CHECK_FALSE(parse_openai_chat_request(nlohmann::json::array(), defs, "m").ok());
        CHECK_FALSE(parse_openai_chat_request(nlohmann::json::object(), defs, "m").ok());
        auto ch = parse_openai_chat_request({
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"tools", nlohmann::json::array()},
            {"tool_choice", "none"},
            {"max_completion_tokens", 50},
            {"reasoning_budget", 100},
            {"response_format", {{"type", "json_schema"}, {"schema", {{"type", "object"}}}}},
        }, defs, "m");
        REQUIRE(ch.ok());
        CHECK(ch.value().max_tokens == 50u);
        CHECK(ch.value().tool_choice == "none");

        // Anthropic variants & errors
        CHECK_FALSE(parse_anthropic_messages_request(nlohmann::json::array(), defs, "m").ok());
        CHECK_FALSE(parse_anthropic_messages_request(nlohmann::json::object(), defs, "m").ok());
        auto anth = parse_anthropic_messages_request({
            {"system", "plain system"},
            {"thinking", {{"type", "disabled"}}},
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", nlohmann::json::array({
                    {{"type", "text"}, {"text", "hi"}, {"cache_control", {{"type", "ephemeral"}}}},
                    {{"type", "tool_result"}, {"tool_call_id", "c1"}, {"content", nlohmann::json::array({{{"type", "text"}, {"text", "r"}}})}},
                    {{"type", "tool_result"}, {"tool_call_id", "c2"}, {"content", {{"k", 1}}}},
                })}},
            })},
        }, defs, "m");
        REQUIRE(anth.ok());
        CHECK(anth.value().has_ephemeral_cache_hint);

        auto anth_low = parse_anthropic_messages_request({
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 128}}},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
        }, defs, "m");
        REQUIRE(anth_low.ok());
        CHECK(anth_low.value().chat_input.reasoning_effort == "low");

        auto anth_high = parse_anthropic_messages_request({
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 2048}}},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
        }, defs, "m");
        REQUIRE(anth_high.ok());
        CHECK(anth_high.value().chat_input.reasoning_effort == "high");

        // Responses variants & errors
        CHECK_FALSE(parse_openai_responses_request(nlohmann::json::array(), defs, "m").ok());
        CHECK_FALSE(parse_openai_responses_request(nlohmann::json::object(), defs, "m").ok());
        CHECK_FALSE(parse_openai_responses_request({{"input", 123}}, defs, "m").ok());
        CHECK_FALSE(parse_openai_responses_request({{"input", nlohmann::json::array()}}, defs, "m").ok());
        auto rsp = parse_openai_responses_request({
            {"input", nlohmann::json::array({
                "plain str item",
                {{"type", "function_call_output"}, {"call_id", "c1"}, {"output", "42"}},
                {{"type", "message"}, {"role", "user"}, {"content", "direct str"}},
            })},
            {"tools", nlohmann::json::array({
                {{"type", "function"}, {"name", "flat_fn"}, {"description", "d"}, {"parameters", {{"type", "object"}}}},
                {{"type", "function"}, {"function", {{"name", "nested_fn"}}}},
            })},
        }, defs, "m");
        REQUIRE(rsp.ok());
        CHECK(rsp.value().chat_input.tools.size() == 2u);

        // SSE helpers & Anthropic length/stop + malformed tool args fallback
        InferenceResult ir2{};
        ir2.request_id        = "r2";
        ir2.model             = "m";
        ir2.finish_reason     = "length";
        ir2.prompt_tokens     = 5u;
        ir2.completion_tokens = 2u;
        ir2.tool_calls.push_back(ToolCallDelta{0u, "c0", "fn", "not_json"});
        CHECK(format_anthropic_message_json(ir2)["stop_reason"] == "max_tokens");
        CHECK(format_openai_completion_chunk("id", "m", 1, "hi", std::string("stop"), &ir2).find("timings") != std::string::npos);
        CHECK(format_openai_chat_chunk("id", "m", 1, {{"content", "hi"}}, std::string("stop"), &ir2).find("usage") != std::string::npos);
        CHECK(format_openai_completion_chunk("id", "m", 1, "hi").find("timings") == std::string::npos);
        CHECK(format_openai_chat_chunk("id", "m", 1, {{"content", "hi"}}).find("usage") == std::string::npos);
        CHECK(format_sse_event("ping", {{"ok", true}}).find("event: ping\n") == 0u);
        CHECK(format_error_json("bad", "msg")["error"]["type"] == "bad");

        // Real-world OpenAI SDK payloads often explicitly send `null` for unset optional fields!
        auto c_nulls = parse_openai_completions_request({
            {"prompt", "hi"},
            {"max_tokens", nullptr},
            {"n_predict", nullptr},
            {"temperature", nullptr},
            {"top_p", nullptr},
            {"top_k", nullptr},
            {"min_p", nullptr},
            {"repeat_penalty", nullptr},
            {"presence_penalty", nullptr},
            {"frequency_penalty", nullptr},
            {"seed", nullptr},
            {"stream", nullptr},
            {"loop_count", nullptr},
            {"logit_bias", {{"1", "not_num"}}},
            {"logprobs", false},
            {"top_logprobs", 0},
            {"stop", nlohmann::json::array({123, ""})},
            {"response_format", nullptr},
            {"json_schema", nullptr},
        }, defs, "m");
        REQUIRE(c_nulls.ok());

        auto c_null_stop = parse_openai_completions_request({
            {"prompt", "hi"},
            {"stop", ""},
            {"logprobs", 0},
            {"logit_bias", nullptr},
            {"response_format", {{"type", "text"}}},
        }, defs, "m");
        REQUIRE(c_null_stop.ok());

        auto ch_nulls = parse_openai_chat_request({
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"tools", nullptr},
            {"tool_choice", nullptr},
            {"max_completion_tokens", nullptr},
            {"max_tokens", nullptr},
            {"reasoning_budget", -5},
            {"response_format", {{"type", "json_schema"}, {"json_schema", {{"schema", {{"type", "object"}}}}}}},
        }, defs, "m");
        REQUIRE(ch_nulls.ok());
        CHECK(ch_nulls.value().grammar_spec.has_value());
        CHECK_FALSE(parse_openai_chat_request({
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"loop_count", 0},
        }, defs, "m").ok());
        CHECK_FALSE(parse_openai_chat_request({
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"response_format", {{"type", "json_schema"}}},
        }, defs, "m").ok());

        // Anthropic & Responses malformed/optional null field handling
        auto anth_edge = parse_anthropic_messages_request({
            {"max_tokens", nullptr},
            {"system", nlohmann::json::array({42, {{"type", "text"}, {"text", "s1"}}, {{"type", "text"}, {"text", "s2"}}})},
            {"tools", nlohmann::json::array({42, {{"name", "t"}}})},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 0}}},
            {"stop_sequences", nlohmann::json::array({42, ""})},
            {"messages", nlohmann::json::array({
                42,
                {{"role", "user"}, {"content", 99}},
                {{"role", "user"}, {"content", nlohmann::json::array({
                    42,
                    {{"type", "text"}, {"text", "a"}},
                    {{"type", "tool_result"}, {"tool_call_id", "c1"}, {"content", nlohmann::json::array({42})}},
                })}},
            })},
        }, defs, "m");
        REQUIRE(anth_edge.ok());
        CHECK_FALSE(parse_anthropic_messages_request({
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"loop_count", 0},
        }, defs, "m").ok());

        auto rsp_edge = parse_openai_responses_request({
            {"instructions", ""},
            {"reasoning", {{"effort", nullptr}}},
            {"tools", nlohmann::json::array({42})},
            {"text", {{"format", {{"type", "text"}}}}},
            {"max_output_tokens", nullptr},
            {"input", nlohmann::json::array({
                42,
                {{"type", "message"}, {"role", "user"}, {"content", nlohmann::json::array({42, {{"type", "input_text"}, {"text", "ok"}}})}},
            })},
        }, defs, "m");
        REQUIRE(rsp_edge.ok());
        CHECK_FALSE(parse_openai_responses_request({
            {"input", "hi"},
            {"text", {{"format", {{"type", "json_schema"}}}}},
        }, defs, "m").ok());
        CHECK_FALSE(parse_openai_responses_request({
            {"input", "hi"},
            {"loop_count", 0},
        }, defs, "m").ok());

        // Non-streaming formatters with empty logprobs, empty content/reasoning, and stop finish_reason
        InferenceResult ir3{};
        ir3.request_id    = "r3";
        ir3.model         = "m";
        ir3.finish_reason = "stop";
        CHECK(format_openai_completions_json(ir3)["choices"][0]["logprobs"].is_null());
        CHECK(format_anthropic_message_json(ir3)["stop_reason"] == "end_turn");
        CHECK(format_openai_responses_json(ir3)["output"].size() == 1u);

        // Partial-UTF-8 tokens in logprobs: sanitize before JSON map insertion so /v1/completions
        // top_logprobs never emits duplicate U+FFFD keys and deterministically keeps the highest
        // logprob on collision; SSE helpers also replace invalid UTF-8 bytes rather than throwing.
        InferenceResult ir_utf8{};
        ir_utf8.request_id    = "r_utf8";
        ir_utf8.model         = "m";
        ir_utf8.content       = "\xF0\x9F\xA6\x9C";
        ir_utf8.finish_reason = "stop";
        ir_utf8.logprobs.push_back(TokenLogprobEntry{
            "\xF0", 1, -0.1f, {{"\x9F", -1.5f}, {"\xA6", -0.2f}, {"ok", -2.0f}}});
        ir_utf8.logprobs.push_back(TokenLogprobEntry{
            "\x9F", 2, -0.1f, {{"\x9F", -0.2f}, {"\xA6", -1.5f}}});

        const auto j_cmpl_utf8 = format_openai_completions_json(ir_utf8);
        const std::string cmpl_wire = j_cmpl_utf8.dump();
        CHECK(j_cmpl_utf8["choices"][0]["logprobs"]["tokens"][0] == "\xEF\xBF\xBD");
        CHECK(j_cmpl_utf8["choices"][0]["logprobs"]["top_logprobs"][0].size() == 2u);
        CHECK(j_cmpl_utf8["choices"][0]["logprobs"]["top_logprobs"][0]["\xEF\xBF\xBD"].get<float>() == doctest::Approx(-0.2f));
        CHECK(j_cmpl_utf8["choices"][0]["logprobs"]["top_logprobs"][1].size() == 1u);
        CHECK(j_cmpl_utf8["choices"][0]["logprobs"]["top_logprobs"][1]["\xEF\xBF\xBD"].get<float>() == doctest::Approx(-0.2f));
        // Confirm wire JSON has no duplicate U+FFFD keys in top_logprobs[1]
        const std::string top1_wire = j_cmpl_utf8["choices"][0]["logprobs"]["top_logprobs"][1].dump();
        const size_t first_fffd = top1_wire.find("\xEF\xBF\xBD");
        REQUIRE(first_fffd != std::string::npos);
        CHECK(top1_wire.find("\xEF\xBF\xBD", first_fffd + 3u) == std::string::npos);
        CHECK(!cmpl_wire.empty());

        const auto j_chat_utf8 = format_openai_chat_json(ir_utf8);
        CHECK(!j_chat_utf8.dump().empty());
        CHECK(j_chat_utf8["choices"][0]["logprobs"]["content"][0]["token"] == "\xEF\xBF\xBD");
        CHECK(j_chat_utf8["choices"][0]["logprobs"]["content"][0]["top_logprobs"].size() == 3u);
        CHECK(j_chat_utf8["choices"][0]["logprobs"]["content"][0]["top_logprobs"][0]["token"] == "\xEF\xBF\xBD");
        CHECK(j_chat_utf8["choices"][0]["logprobs"]["content"][0]["top_logprobs"][1]["token"] == "\xEF\xBF\xBD");

        const std::string sse_data_utf8 = format_sse_data(nlohmann::json{{"raw", "\xF0"}});
        CHECK(sse_data_utf8.find("\xEF\xBF\xBD") != std::string::npos);
        const std::string sse_ev_utf8 = format_sse_event("delta", nlohmann::json{{"raw", "\x9F"}});
        CHECK(sse_ev_utf8.find("\xEF\xBF\xBD") != std::string::npos);

        // ATEM malformed XML attributes edge cases (prefix collision `xname`, unquoted, unclosed, missing `>`)
        StreamingOutputParser px(OutputParserConfig{ParserFormat::MuseAtem});
        const auto dx = px.feed(
            " to=fallback_fn<|message|><atem:function_calls>"
            "<atem:invoke xname=\"ignored\" name = 'good_fn'>"
            "<atem:parameter xname=\"a\" name = unquoted>v1</atem:parameter>"
            "<atem:parameter name=\"unclosed>v2</atem:parameter>"
            "<atem:parameter name=\"ok\">1.5e2</atem:parameter>"
            "<atem:parameter name=\"bad_n\">0.a</atem:parameter>"
            "<atem:parameter name=\"zero\">0</atem:parameter>"
            "</atem:invoke>"
            "<atem:invoke name=\"unclosed_inv\"><atem:parameter name=\"k\">v</atem:parameter>"
            "<|eom|>");
        REQUIRE(dx.size() >= 1u);
        CHECK(dx[0].tool_call.name == "good_fn");
    }
}

TEST_CASE("WP1.10B Zone 1: MemdClient POSIX loopback SCM_RIGHTS + wire edge cases") {
    // Pure wire-protocol edge cases (Windows & Linux)
    CHECK_FALSE(format_memd_open_request("/bad\rpath").ok());
    CHECK_FALSE(format_memd_open_request(std::string_view("/bad\0path", 9u)).ok());
    CHECK_FALSE(parse_memd_open_response("OK ").ok());
    CHECK_FALSE(parse_memd_open_response("OK 123xyz").ok());

    auto st_no_nl = parse_memd_status_response("OK badtotal\n /leading_space\n1024 \nFILE 2048 /ok.gguf");
    REQUIRE(st_no_nl.ok());
    CHECK(st_no_nl.value().files.size() == 1u);
    CHECK(st_no_nl.value().total_resident_bytes == 2048u);

    auto st_short = parse_memd_status_response("OK\n128 /a.gguf");
    REQUIRE(st_short.ok());
    CHECK(st_short.value().total_resident_bytes == 128u);

    // Self-move assignment safety
    {
        MappedMemdFile self(-1, nullptr, 0u, "self");
        MappedMemdFile* p_self = &self;
        *p_self = std::move(self);
        CHECK(self.path() == "self");
    }

#if defined(__linux__)
    CHECK(MemdClient::is_supported_platform());

    // Invalid path / socket length / connect failure branches
    CHECK_FALSE(MemdClient::open_file("/tmp/nonexistent_valinor_memd.sock", "").ok());
    CHECK_FALSE(MemdClient::open_file("", "/m.gguf").ok());
    CHECK_FALSE(MemdClient::open_file(std::string(200u, 'a'), "/m.gguf").ok());
    CHECK_FALSE(MemdClient::open_file("/tmp/nonexistent_valinor_memd_12345.sock", "/m.gguf").ok());
    CHECK_FALSE(MemdClient::query_status("").ok());
    CHECK_FALSE(MemdClient::query_status(std::string(200u, 'a')).ok());
    CHECK_FALSE(MemdClient::query_status("/tmp/nonexistent_valinor_memd_12345.sock").ok());

    // Real AF_UNIX loopback server testing SCM_RIGHTS fd passing, mmap, move/reset, & error modes
    const std::string sock_path = "/tmp/valinor_test_memd_" + std::to_string(::getpid()) + ".sock";
    ::unlink(sock_path.c_str());

    const int listen_fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    REQUIRE(listen_fd >= 0);

    struct ListenGuard {
        int         fd;
        std::string path;
        ~ListenGuard() {
            if (fd >= 0) ::close(fd);
            ::unlink(path.c_str());
        }
    } lguard{listen_fd, sock_path};

    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, sock_path.data(), sock_path.size() + 1u);
    REQUIRE(::bind(listen_fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);
    REQUIRE(::listen(listen_fd, 16) == 0);

    auto make_temp_fd = [](std::string_view payload) -> int {
        char tmpl[] = "/tmp/valinor_memd_fd_XXXXXX";
        const int fd = ::mkstemp(tmpl);
        if (fd >= 0) {
            ::unlink(tmpl);
            if (!payload.empty()) {
                (void)::write(fd, payload.data(), payload.size());
                (void)::lseek(fd, 0, SEEK_SET);
            }
        }
        return fd;
    };

    auto send_reply = [](int cfd, std::string_view text, int pass_fd) {
        iovec iov{};
        iov.iov_base = const_cast<char*>(text.data());
        iov.iov_len  = text.size();
        msghdr msg{};
        msg.msg_iov    = &iov;
        msg.msg_iovlen = 1u;
        union {
            char    buf[CMSG_SPACE(sizeof(int))];
            cmsghdr align;
        } cmsg_buf{};
        if (pass_fd >= 0) {
            msg.msg_control    = cmsg_buf.buf;
            msg.msg_controllen = sizeof(cmsg_buf.buf);
            cmsghdr* cm        = CMSG_FIRSTHDR(&msg);
            cm->cmsg_level     = SOL_SOCKET;
            cm->cmsg_type      = SCM_RIGHTS;
            cm->cmsg_len       = CMSG_LEN(sizeof(int));
            std::memcpy(CMSG_DATA(cm), &pass_fd, sizeof(int));
        }
        (void)::sendmsg(cfd, &msg, MSG_NOSIGNAL);
    };

    // 10 deterministic scripted client connections on loopback server thread
    std::thread srv([&]() {
        for (int req_i = 0; req_i < 10; ++req_i) {
            const int cfd = ::accept(listen_fd, nullptr, nullptr);
            if (cfd < 0) break;
            char req_buf[256]{};
            const ssize_t n = ::recv(cfd, req_buf, sizeof(req_buf) - 1u, 0);
            const std::string req_s(req_buf, n > 0 ? static_cast<size_t>(n) : 0u);
            if (req_s.find("/close_eof") != std::string::npos) {
                // Close immediately -> client recvmsg <= 0
            } else if (req_s.find("/bad_reply_with_fd") != std::string::npos) {
                const int fd = make_temp_fd("abc");
                send_reply(cfd, "GARBAGE\n", fd);
                if (fd >= 0) ::close(fd);
            } else if (req_s.find("/err_with_fd") != std::string::npos) {
                const int fd = make_temp_fd("abc");
                send_reply(cfd, "ERR not cached\n", fd);
                if (fd >= 0) ::close(fd);
            } else if (req_s.find("/ok_no_fd") != std::string::npos) {
                send_reply(cfd, "OK 16\n", -1);
            } else if (req_s.find("/ok_zero_fd") != std::string::npos) {
                const int fd = make_temp_fd("");
                send_reply(cfd, "OK 0\n", fd);
                if (fd >= 0) ::close(fd);
            } else if (req_s.find("/ok_valid1") != std::string::npos) {
                const int fd = make_temp_fd("VALINOR_MEMD_OK!");
                send_reply(cfd, "OK 16\n", fd);
                if (fd >= 0) ::close(fd);
            } else if (req_s.find("/ok_valid2") != std::string::npos) {
                const int fd = make_temp_fd("SECOND_MAPPED_FD");
                send_reply(cfd, "OK 16\n", fd);
                if (fd >= 0) ::close(fd);
            } else if (req_s == "STATUS\n" && req_i == 7) {
                const char* rep = "OK 4096\nFILE 4096 /models/muse.gguf\n";
                (void)::send(cfd, rep, std::strlen(rep), MSG_NOSIGNAL);
            } else if (req_s == "STATUS\n" && req_i == 8) {
                const char* rep = "ERR busy\n";
                (void)::send(cfd, rep, std::strlen(rep), MSG_NOSIGNAL);
            } else if (req_s.find("/err_no_fd") != std::string::npos) {
                send_reply(cfd, "ERR missing\n", -1);
            }
            ::close(cfd);
        }
    });

    CHECK_FALSE(MemdClient::open_file(sock_path, "/close_eof").ok());          // 0
    CHECK_FALSE(MemdClient::open_file(sock_path, "/bad_reply_with_fd").ok());  // 1
    CHECK_FALSE(MemdClient::open_file(sock_path, "/err_with_fd").ok());        // 2
    CHECK_FALSE(MemdClient::open_file(sock_path, "/ok_no_fd").ok());           // 3
    CHECK_FALSE(MemdClient::open_file(sock_path, "/ok_zero_fd").ok());         // 4

    auto m1 = MemdClient::open_file(sock_path, "/ok_valid1");                  // 5
    REQUIRE(m1.ok());
    CHECK(m1.value().valid());
    CHECK(m1.value().size() == 16u);
    CHECK(std::string_view(reinterpret_cast<const char*>(m1.value().data()), 16u) == "VALINOR_MEMD_OK!");

    auto m2 = MemdClient::open_file(sock_path, "/ok_valid2");                  // 6
    REQUIRE(m2.ok());
    CHECK(m2.value().valid());
    // Move-assign over an active mapping -> triggers munmap + close on old mapping cleanly!
    m1.value() = std::move(m2.value());
    CHECK(m1.value().valid());
    CHECK_FALSE(m2.value().valid());
    CHECK(std::string_view(reinterpret_cast<const char*>(m1.value().data()), 16u) == "SECOND_MAPPED_FD");
    m1.value().reset();
    CHECK_FALSE(m1.value().valid());

    auto st_ok = MemdClient::query_status(sock_path);                          // 7
    REQUIRE(st_ok.ok());
    CHECK(st_ok.value().total_resident_bytes == 4096u);
    REQUIRE(st_ok.value().files.size() == 1u);
    CHECK(st_ok.value().files[0].path == "/models/muse.gguf");

    CHECK_FALSE(MemdClient::query_status(sock_path).ok());                     // 8
    CHECK_FALSE(MemdClient::open_file(sock_path, "/err_no_fd").ok());          // 9

    srv.join();
#endif
}

TEST_CASE("WP1.10B Zone 1: ServerScheduler exhaustive branches (null runner, drafter, grammar, errors, cancel)") {
    // 1. Null runner + null runtime_config + empty model_id fallback
    {
        Tokenizer tok = make_test_bpe_tokenizer();
        auto tmpl = ChatTemplateEngine::create("{{ bos_token }}", "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl.ok());
        SchedulerConfig scfg{};
        scfg.enable_grammar_cache = false;
        ServerScheduler null_sched(scfg, nullptr, nullptr, std::move(tok), std::move(tmpl.value()), nullptr, nullptr);
        CHECK_FALSE(null_sched.is_model_loaded());
        CHECK(null_sched.model_id().empty());
        CHECK(null_sched.architecture() == "none");
        CHECK(null_sched.max_ctx() == 0u);
        CHECK(null_sched.world_size() == 0u);

        ReconfigureActions ra{};
        ra.reset_metrics = true;
        CHECK(null_sched.apply_reconfigure(ra).ok());

        null_sched.start();
        null_sched.start(); // Idempotent second start()
        InferenceRequest r{};
        r.protocol   = ApiProtocol::AnthropicMessages;
        r.is_chat    = false;
        r.raw_prompt = "hi";
        CHECK_FALSE(null_sched.submit(r).wait_for_result().ok());
        null_sched.stop();
    }

    // 2. Full scheduler with FakeClock, MockDrafter, auto_detect_parser, grammar cache,
    //    ToolCall finish, prefill/decode errors, max_tokens=0, cancel pre-start/mid-decode, & stop() with queued job
    {
        Tokenizer tok = make_test_bpe_tokenizer();
        const std::string tool_script =
            " to=tool<|message|><atem:function_calls>"
            "<atem:invoke name=\"ping\"><atem:parameter name=\"n\">1</atem:parameter></atem:invoke>"
            "</atem:function_calls><|eom|><|eot|>";
        auto tool_ids = tok.encode(tool_script, EncodeOptions{false, false, true});
        REQUIRE(tool_ids.ok());

        auto mock_runner = std::make_unique<MockRunner>(tool_ids.value());
        MockRunner* raw_runner = mock_runner.get();
        engine::runtime::VramTelemetry rvs{};
        rvs.total_vram_used_bytes     = 1024u;
        rvs.total_vram_capacity_bytes = 4096u;
        raw_runner->mock_rank_vram.push_back(rvs);
        raw_runner->spec_steps_val    = 10u;
        raw_runner->spec_accepted_val = 40u;

        auto mock_drafter = std::make_unique<MockDrafter>();
        MockDrafter* raw_drafter = mock_drafter.get();

        auto tmpl = ChatTemplateEngine::create("{{ bos_token }}<|start|>assistant to=", "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl.ok());
        RuntimeConfigStore rcfg;
        rcfg.set_dev_reconfigure_enabled(true);
        FakeClock clk;

        SchedulerConfig scfg{};
        scfg.model_id             = ""; // Auto-populates from runner_->spec().model_name
        scfg.enable_grammar_cache = true;
        scfg.auto_detect_parser   = true;

        ServerScheduler sched(scfg, std::move(mock_runner), std::move(mock_drafter),
                              std::move(tok), std::move(tmpl.value()), &rcfg, &clk);
        CHECK(sched.model_id() == "mock-muse");
        CHECK(sched.max_ctx() == 1024u);
        sched.start();

        // ToolCall streaming + explicit request_id & model + OpenAiResponses protocol
        {
            InferenceRequest req{};
            req.protocol            = ApiProtocol::OpenAiResponses;
            req.request_id          = "explicit-req-1";
            req.model               = "explicit-model";
            req.is_chat             = true;
            req.stream              = true;
            req.max_tokens          = 128u;
            req.chat_input.messages = nlohmann::ordered_json::array({{{"role", "user"}, {"content", "ping"}}});
            auto h = sched.submit(req);
            bool saw_tool_delta = false;
            bool done           = false;
            StreamEvent ev{};
            while (h.pop_event(ev)) {
                if (ev.kind == StreamEvent::Kind::Delta && ev.delta.kind == DeltaKind::ToolCall) {
                    saw_tool_delta = true;
                } else if (ev.kind == StreamEvent::Kind::Completed) {
                    done = true;
                    CHECK(ev.result.request_id == "explicit-req-1");
                    CHECK(ev.result.model == "explicit-model");
                    CHECK(ev.result.finish_reason == "tool_calls");
                    CHECK(ev.result.tool_calls.size() == 1u);
                }
            }
            CHECK(saw_tool_delta);
            CHECK(done);
        }

        // OpenAiResponses auto-id + valid grammar_spec + invalid grammar_spec
        {
            InferenceRequest r_gram_ok{};
            r_gram_ok.protocol     = ApiProtocol::OpenAiResponses;
            r_gram_ok.is_chat      = false;
            r_gram_ok.raw_prompt   = "hi";
            r_gram_ok.max_tokens   = 2u;
            r_gram_ok.grammar_spec = engine::spec::GrammarSpec::json_builtin();
            CHECK(sched.submit(r_gram_ok).wait_for_result().ok());

            InferenceRequest r_gram_bad{};
            r_gram_bad.protocol     = ApiProtocol::AnthropicMessages;
            r_gram_bad.is_chat      = false;
            r_gram_bad.raw_prompt   = "hi";
            r_gram_bad.max_tokens   = 2u;
            r_gram_bad.grammar_spec = engine::spec::GrammarSpec::ebnf("!!!invalid_ebnf$$$");
            CHECK_FALSE(sched.submit(r_gram_bad).wait_for_result().ok());
        }

        // Reconfigure with clear_kv (resets drafter!) + profile_roofline_changed + reset_metrics underflow check
        {
            ReconfigureActions ra{};
            ra.clear_kv                 = true;
            ra.profile_roofline_changed = true;
            ra.reset_metrics            = true;
            REQUIRE(sched.apply_reconfigure(ra).ok());
            CHECK(raw_drafter->reset_calls.load() >= 1u);

            // Force spec counters lower than offset to exercise underflow guard in metrics_snapshot()
            raw_runner->spec_steps_val    = 2u;
            raw_runner->spec_accepted_val = 5u;
            REQUIRE(sched.apply_reconfigure(ReconfigureActions{}).ok()); // Refreshes cached_tel_
            const auto ms = sched.metrics_snapshot();
            CHECK(ms.vram_used_bytes == 1024u);
            CHECK(ms.vram_total_bytes == 4096u);
            CHECK(ms.spec_steps_total == 2u);
            CHECK(ms.spec_accepted_tokens_total == 5u);
        }

        // max_tokens == 0 -> t_first_ns == 0 & finish_reason == "stop"
        {
            InferenceRequest r0{};
            r0.protocol   = ApiProtocol::OpenAiCompletions;
            r0.is_chat    = false;
            r0.raw_prompt = "hi";
            r0.max_tokens = 0u;
            auto res = sched.submit(r0).wait_for_result();
            REQUIRE(res.ok());
            CHECK(res.value().finish_reason == "stop");
            CHECK(res.value().completion_tokens == 0u);
        }

        // Prefill error & decode error
        {
            raw_runner->fail_prefill = true;
            InferenceRequest rp{};
            rp.is_chat    = false;
            rp.raw_prompt = "hi";
            rp.max_tokens = 2u;
            CHECK_FALSE(sched.submit(rp).wait_for_result().ok());
            raw_runner->fail_prefill = false;

            raw_runner->fail_decode = true;
            CHECK_FALSE(sched.submit(rp).wait_for_result().ok());
            raw_runner->fail_decode = false;
        }

        // Synchronized mid-decode cancel, pre-start cancel, & stop() with queued job (100% TSan-clean)
        {
            std::mutex              gate_mu;
            std::condition_variable gate_cv;
            bool                    entered_prefill = false;
            bool                    release_prefill = false;
            std::atomic<int>        decode_count{0};
            std::atomic<JobHandle*> active_handle_ptr{nullptr};

            raw_runner->on_prefill_hook = [&]() {
                std::unique_lock<std::mutex> lk(gate_mu);
                entered_prefill = true;
                gate_cv.notify_all();
                gate_cv.wait(lk, [&]() { return release_prefill; });
            };
            raw_runner->on_decode_hook = [&]() {
                JobHandle* hp = active_handle_ptr.load(std::memory_order_acquire);
                if (decode_count.fetch_add(1) == 0 && hp != nullptr) {
                    hp->cancel();
                }
            };

            InferenceRequest r_slow{};
            r_slow.is_chat    = false;
            r_slow.raw_prompt = "hi";
            r_slow.max_tokens = 16u;
            auto h1 = sched.submit(r_slow);
            active_handle_ptr.store(&h1, std::memory_order_release);

            // Wait until worker is inside h1's prefill
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait(lk, [&]() { return entered_prefill; });
            }

            // Enqueue h2 and cancel it BEFORE worker picks it up -> hits pre-start cancel branch!
            auto h2 = sched.submit(r_slow);
            h2.cancel();

            // Release h1 so it runs decode_step (cancels itself mid-decode!) and then processes cancelled h2
            {
                std::lock_guard<std::mutex> lk(gate_mu);
                release_prefill = true;
            }
            gate_cv.notify_all();

            CHECK(h1.wait_for_result().ok());
            CHECK_FALSE(h2.wait_for_result().ok());

            // Now test stop() draining a still-queued job cleanly (100% deterministic, zero sleep race)
            entered_prefill = false;
            release_prefill = false;
            active_handle_ptr.store(nullptr, std::memory_order_release);
            raw_runner->on_decode_hook = nullptr;
            raw_runner->on_prefill_hook = [&]() {
                std::unique_lock<std::mutex> lk(gate_mu);
                entered_prefill = true;
                gate_cv.notify_all();
                gate_cv.wait(lk, [&]() { return release_prefill; });
            };

            auto h3 = sched.submit(r_slow);
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait(lk, [&]() { return entered_prefill; });
            }
            auto h4 = sched.submit(r_slow);
            std::thread releaser([&]() {
                while (!h4.is_cancelled()) {
                    std::this_thread::yield();
                }
                std::lock_guard<std::mutex> lk(gate_mu);
                release_prefill = true;
                gate_cv.notify_all();
            });
            sched.stop();
            releaser.join();
            CHECK_FALSE(h4.wait_for_result().ok());
            (void)h3.wait_for_result();
        }
    }

    // 3. Chat template error, empty prompt fallback (bos < 0 & bos >= 0), trailing partial UTF-8 flush, & raw vocab grammar cache
    {
        TokenizerSpec sp{};
        sp.model         = TokenizerModel::SentencePiece;
        sp.tokens        = {"a", "\xC3"}; // Incomplete 2-byte UTF-8 sequence to trigger detok.flush()!
        sp.token_types   = {1, 1};
        sp.bos_token_id  = -1;
        sp.add_bos_token = false;
        auto tok_res = Tokenizer::from_spec(std::move(sp));
        REQUIRE(tok_res.ok());

        auto bad_tmpl = ChatTemplateEngine::create("{{ raise_exception('render_boom') }}");
        REQUIRE(bad_tmpl.ok());

        auto mr = std::make_unique<MockRunner>(std::vector<int32_t>{1});
        SchedulerConfig scfg{};
        scfg.enable_grammar_cache = true;
        ServerScheduler sched(scfg, std::move(mr), nullptr, std::move(tok_res.value()), std::move(bad_tmpl.value()), nullptr);
        sched.start();

        // Chat template render failure
        InferenceRequest r_chat{};
        r_chat.is_chat             = true;
        r_chat.chat_input.messages = nlohmann::ordered_json::array({{{"role", "user"}, {"content", "hi"}}});
        CHECK_FALSE(sched.submit(r_chat).wait_for_result().ok());

        // Empty raw_prompt with add_bos=false & bos_token_id=-1 -> fallback token 0 + partial UTF-8 detok.flush()!
        InferenceRequest r_empty{};
        r_empty.is_chat    = false;
        r_empty.raw_prompt = "";
        r_empty.max_tokens = 1u;
        auto res = sched.submit(r_empty).wait_for_result();
        REQUIRE(res.ok());
        CHECK(res.value().content == "\xEF\xBF\xBD");

        sched.stop();
    }
}

TEST_CASE("WP1.10B Zone 1: Tokenizer, ChatTemplate, OutputParser, ApiKeys & Reconfigure branch sweep") {
    // 1. Tokenizer: primary GGUF wire namespace keys, all model/pre variants, <0x..> edge cases, contractions, invalid UTF-8
    {
        auto make_wire_kv = [](std::string model, std::string pre) {
            static constexpr char kWireNs[4] = {'g', 'g', 'm', 'l'};
            const std::string pfx = std::string("tokenizer.") + std::string(kWireNs, 4u) + ".";
            core::GgufFile g{};
            auto str_kv = [](std::string s) { return core::GgufValue{core::GgufValueType::String, std::move(s)}; };
            auto i32_kv = [](int32_t x) { return core::GgufValue{core::GgufValueType::Int32, x}; };
            g.kv[pfx + "model"]        = str_kv(std::move(model));
            g.kv[pfx + "pre"]          = str_kv(std::move(pre));
            g.kv[pfx + "bos_token_id"] = i32_kv(0);
            g.kv[pfx + "eos_token_id"] = i32_kv(1);
            core::GgufArray toks;
            toks.element_type = core::GgufValueType::String;
            for (const char* s : {"<s>", "</s>", "<|eom|>", "<|eot|>", "<0X0a>", "<0x1G>", "<0xG1>", "<0x123>", "<0x12", "a"}) {
                toks.elements.push_back(str_kv(s));
            }
            toks.element_count     = toks.elements.size();
            g.kv[pfx + "tokens"]   = core::GgufValue{core::GgufValueType::Array, toks};
            return g;
        };

        auto t1 = Tokenizer::from_gguf_file(make_wire_kv("bpe", "inkling2"));
        REQUIRE(t1.ok());
        CHECK(t1.value().model_type() == TokenizerModel::ByteBpe);
        CHECK(t1.value().pre_tokenizer() == PreTokenizerKind::O200k);
        CHECK(t1.value().decode_token_bytes(4, false) == "\n");
        CHECK(t1.value().is_eog(2, true));  // eom_token_id
        CHECK(t1.value().is_eog(3, false)); // eot_token_id

        auto t2 = Tokenizer::from_gguf_file(make_wire_kv("", "llama4"));
        REQUIRE(t2.ok());
        CHECK(t2.value().model_type() == TokenizerModel::ByteBpe);
        CHECK(t2.value().pre_tokenizer() == PreTokenizerKind::O200k);

        for (const char* o200k_name : {"gpt-4o", "gpt4o", "o200k", "o200k_base"}) {
            auto to = Tokenizer::from_gguf_file(make_wire_kv("gpt2", o200k_name));
            REQUIRE(to.ok());
            CHECK(to.value().pre_tokenizer() == PreTokenizerKind::O200k);
        }

        auto t3 = Tokenizer::from_gguf_file(make_wire_kv("spm", "llama-bpe"));
        REQUIRE(t3.ok());
        CHECK(t3.value().model_type() == TokenizerModel::SentencePiece);
        CHECK(t3.value().pre_tokenizer() == PreTokenizerKind::Llama3);

        auto t4 = Tokenizer::from_gguf_file(make_wire_kv("unigram", "smaug-bpe"));
        REQUIRE(t4.ok());
        CHECK(t4.value().model_type() == TokenizerModel::SentencePiece);
        CHECK(t4.value().pre_tokenizer() == PreTokenizerKind::Llama3);

        auto t5 = Tokenizer::from_gguf_file(make_wire_kv("bpe", "deepseek-r1-qwen"));
        REQUIRE(t5.ok());
        CHECK(t5.value().model_type() == TokenizerModel::ByteBpe);
        CHECK(t5.value().pre_tokenizer() == PreTokenizerKind::Qwen2);

        // Contractions at end of string + uppercase + invalid UTF-8 sequences in pretokenize_dfa
        for (const std::string& sample : {
                 std::string("a'"),
                 std::string("a'r"),
                 std::string("a'v"),
                 std::string("a'l"),
                 std::string("I'S I'T I'M I'D WE'RE THEY'VE YOU'LL"),
                 std::string("\xC2\x20\xE0\x80\x80\xED\xA0\x80\xE2\x82\x20\xF0\x80\x80\x80\xF4\x90\x80\x80\xF0\x9F\x98\x20\x80"),
             }) {
            const auto pcs = pretokenize_dfa(sample, PreTokenizerKind::Inkling2);
            std::string joined;
            for (auto sv : pcs) joined.append(sv);
            CHECK(joined == sample);
        }
    }

    // 2. ChatTemplateEngine: Muse ATEM detection, tools/reasoning_effort/response_format/epoch_override,
    //    sameas spacing, {%- generation %} / {%- endgeneration -%}, fallback array content & object tool args
    {
        CHECK(preprocess_jinja_template("x   is sameas true {%- generation %}a{%- endgeneration -%}").find("a") != std::string::npos);

        auto atem_t = ChatTemplateEngine::create(
            "{{ bos_token }}<|start|>assistant to={{ reasoning_effort }}|{{ tools | length }}|{{ strftime_now('%Y') }}",
            "<B>", "<E>");
        REQUIRE(atem_t.ok());
        CHECK(atem_t.value().recommended_parser_format() == ParserFormat::MuseAtem);

        ChatTemplateInput ci{};
        ci.messages = nlohmann::ordered_json::array({
            {
                {"role", "assistant"},
                {"tool_calls", nlohmann::ordered_json::array({
                    {{"id", "1"}, {"function", "not_obj"}},
                    {{"id", "2"}, {"function", {{"name", "f"}, {"arguments", {{"x", 1}}}}}},
                })},
            },
        });
        ci.tools                  = nlohmann::ordered_json::array({{{"type", "function"}, {"function", {{"name", "f"}}}}});
        ci.reasoning_effort       = "high";
        ci.response_format        = {{"type", "json_object"}};
        ci.epoch_seconds_override = 1704067200LL; // 2024-01-01T00:00:00Z
        auto r = atem_t.value().render(ci);
        REQUIRE(r.ok());
        CHECK(r.value().find("to=high|1|2024") != std::string::npos);

        // Fallback renderer with array content (including non-object & non-string parts) + missing content
        auto fb = ChatTemplateEngine::create("", "", "");
        REQUIRE(fb.ok());
        ChatTemplateInput fci{};
        fci.messages = nlohmann::ordered_json::array({
            {{"role", "user"}},
            {{"role", "user"}, {"content", nlohmann::ordered_json::array({
                42, {{"no_text", 1}}, {{"text", 99}}, {{"text", "hello"}},
            })}},
        });
        CHECK(fb.value().render(fci).value().find("hello") != std::string::npos);
    }

    // 3. OutputParser: lowercase hex, invalid entities, malformed ATEM XML/JSON, commentary-as-reasoning
    {
        CHECK(unescape_xml_entities("&#x1f600;&#x110000;&#x;&#9a;&#;&lt;&gt;&amp;&quot;&apos;") ==
              "\xF0\x9F\x98\x80\xEF\xBF\xBD&#x;&#9a;&#;<>&\"'");

        StreamingOutputParser p_comm(OutputParserConfig{ParserFormat::MuseAtem, -1, false});
        (void)p_comm.feed(" to=commentary<|message|>thinking");
        CHECK(p_comm.in_reasoning());

        StreamingOutputParser p_bad(OutputParserConfig{ParserFormat::MuseAtem});
        const auto d_empty = p_bad.feed(" to=tool<|message|><|eom|>");
        CHECK(d_empty.empty());
        const auto d_bad_xml = p_bad.feed(
            "<|start|>assistant to=tool<|message|><atem:function_calls>"
            "<atem:invoke _name=\"skip\" name><atem:parameter name=\"a\">[1,2]</atem:parameter>"
            "<atem:parameter name=\"b\">{bad</atem:parameter>"
            "<atem:parameter name=\"c\">1E+2</atem:parameter>"
            "<atem:parameter name=\"d\">unclosed"
            "<atem:parameter name=\"e\""
            "</atem:invoke><atem:invoke name=\"unclosed_hdr\"<|eom|>"
            "<|start|>assistant to=tool<|message|>[1,2]<|eom|>"
            "<|start|>assistant to=tool<|message|>{\"only_key\":1}<|eom|>");
        CHECK(d_bad_xml.size() >= 1u);
    }

    // 4. ApiKeyStore: default clock/fs fallback, empty inline name, file deleted between checks
    {
        ApiKeyStore default_store;
        default_store.set_inline_key("sk-def", "");
        CHECK(default_store.auth_enabled());
        CHECK(default_store.key_count() == 1u);
        CHECK(default_store.authorize("Bearer sk-def", "").key_name == "default");
        default_store.set_inline_key("", "");
        CHECK_FALSE(default_store.auth_enabled());

        FakeFs    fs;
        FakeClock clk;
        const std::filesystem::path kf = "/vanish.txt";
        fs.put(kf, "k1:v1\n\n  \n", 10);
        ApiKeyStore store(&fs, &clk);
        REQUIRE(store.configure_key_file(kf, 0).ok());
        fs.files.erase(kf.string()); // Disappears -> mtime_ns fails!
        CHECK_FALSE(store.reload_if_changed(false).ok());
    }

    // 5. RuntimeConfigStore: all valid reasoning_effort values, unchanged fields, bool false env, bad action flags
    {
        RuntimeConfigStore store;
        store.set_dev_reconfigure_enabled(true);
        for (const char* eff : {"low", "medium", "high", "xhigh"}) {
            REQUIRE(store.apply_json({{"reasoning_effort", eff}}).ok());
        }
        // Apply identical values to exercise false branch of != checks + false bool env
        REQUIRE(store.apply_json({
            {"no_graphs", false},
            {"draft_n_max", 15},
            {"tree_alpha", 0.7},
            {"tree_min_p", 0.02},
            {"loop_count", 1},
            {"env", {{"OFF_FLAG", false}}},
        }).ok());
        CHECK(store.to_json()["env"]["OFF_FLAG"] == "0");

        // All remaining invalid validation branches
        for (const auto& bad : std::vector<nlohmann::json>{
                 {{"reasoning_budget", "bad"}},
                 {{"default_top_p", 1.5}},
                 {{"default_top_k", "bad"}},
                 {{"default_min_p", -0.1}},
                 {{"draft_n_max", -1}},
                 {{"draft_n_max", 16}},
                 {{"tree_alpha", 1.5}},
                 {{"tree_min_p", 1.5}},
                 {{"decode_deadline_ms", "bad"}},
                 {{"loop_count", "bad"}},
                 {{"clear_kv", "yes"}},
                 {{"clear_prompt_cache", 1}},
                 {{"reset_metrics", 1}},
             }) {
            CHECK_FALSE(store.apply_json(bad).ok());
        }
    }

    // 6. Long-prompt BPE piece memoization (>= 64 pieces) must match single-piece encoding bit-identically
    {
        auto tok = make_test_bpe_tokenizer();
        const EncodeOptions no_bos{false, false, false};
        const std::string unit = "\nhello world 123";
        auto short_ids = tok.encode(unit, no_bos);
        REQUIRE(short_ids.ok());

        std::string long_text;
        for (int i = 0; i < 40; ++i) {
            long_text += unit;
        }
        auto long_ids = tok.encode(long_text, no_bos);
        REQUIRE(long_ids.ok());
        REQUIRE(long_ids.value().size() == short_ids.value().size() * 40u);
        for (size_t i = 0; i < 40u; ++i) {
            for (size_t j = 0; j < short_ids.value().size(); ++j) {
                CHECK(long_ids.value()[i * short_ids.value().size() + j] == short_ids.value()[j]);
            }
        }
    }

#if defined(__linux__)
    // 7. CAT1-HIGH-2: Linux MemdClient AF_UNIX error-path coverage (empty/oversized path,
    //    connect fail, EOF, malformed reply, ERR reply, OK without SCM_RIGHTS fd, 0-byte fd).
    {
        // Empty & oversized socket paths -> InvalidArgument
        CHECK(MemdClient::open_file("", "/m.gguf").error_code() == core::ErrorCode::InvalidArgument);
        CHECK(MemdClient::open_file(std::string(200, 'a'), "/m.gguf").error_code() == core::ErrorCode::InvalidArgument);
        CHECK(MemdClient::open_file("/tmp/nonexistent_valinor_memd.sock", "").error_code() == core::ErrorCode::InvalidArgument);
        CHECK(MemdClient::query_status("").error_code() == core::ErrorCode::InvalidArgument);
        CHECK(MemdClient::query_status(std::string(200, 'a')).error_code() == core::ErrorCode::InvalidArgument);
        // Connect failure -> IoError
        CHECK(MemdClient::open_file("/tmp/valinor_memd_missing_99999.sock", "/m.gguf").error_code() == core::ErrorCode::IoError);
        CHECK(MemdClient::query_status("/tmp/valinor_memd_missing_99999.sock").error_code() == core::ErrorCode::IoError);

        auto run_mock_memd = [](const std::string& reply, bool send_empty_fd) -> core::Result<MappedMemdFile> {
            const std::filesystem::path sp =
                std::filesystem::temp_directory_path() /
                ("valinor_memd_err_" + std::to_string(::getpid()) + ".sock");
            ::unlink(sp.c_str());
            int lfd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
            REQUIRE(lfd >= 0);
            sockaddr_un addr{};
            addr.sun_family = AF_UNIX;
            std::strncpy(addr.sun_path, sp.c_str(), sizeof(addr.sun_path) - 1u);
            REQUIRE(::bind(lfd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);
            REQUIRE(::listen(lfd, 2) == 0);

            std::thread srv([&]() {
                int cfd = ::accept(lfd, nullptr, nullptr);
                if (cfd >= 0) {
                    char req[256]{};
                    (void)::recv(cfd, req, sizeof(req), 0);
                    if (!reply.empty()) {
                        if (send_empty_fd) {
                            int pfd[2]{-1, -1};
                            if (::pipe(pfd) == 0) {
                                iovec iov{};
                                iov.iov_base = const_cast<char*>(reply.data());
                                iov.iov_len  = reply.size();
                                union {
                                    char    buf[CMSG_SPACE(sizeof(int))];
                                    cmsghdr align;
                                } ctrl{};
                                msghdr msg{};
                                msg.msg_iov        = &iov;
                                msg.msg_iovlen     = 1u;
                                msg.msg_control    = ctrl.buf;
                                msg.msg_controllen = sizeof(ctrl.buf);
                                cmsghdr* cm        = CMSG_FIRSTHDR(&msg);
                                cm->cmsg_level     = SOL_SOCKET;
                                cm->cmsg_type      = SCM_RIGHTS;
                                cm->cmsg_len       = CMSG_LEN(sizeof(int));
                                std::memcpy(CMSG_DATA(cm), &pfd[0], sizeof(int));
                                (void)::sendmsg(cfd, &msg, MSG_NOSIGNAL);
                                ::close(pfd[0]);
                                ::close(pfd[1]);
                            }
                        } else {
                            (void)::send(cfd, reply.data(), reply.size(), MSG_NOSIGNAL);
                        }
                    }
                    ::close(cfd);
                }
            });

            auto res = MemdClient::open_file(sp, "/model.gguf");
            srv.join();
            ::close(lfd);
            ::unlink(sp.c_str());
            return res;
        };

        CHECK(run_mock_memd("", false).error_code() == core::ErrorCode::IoError);              // Immediate EOF
        CHECK(run_mock_memd("GARBAGE\n", false).error_code() == core::ErrorCode::CorruptFormat); // Malformed reply
        CHECK(run_mock_memd("ERR not_loaded\n", false).error_code() == core::ErrorCode::NotFound);
        CHECK(run_mock_memd("OK 1024\n", false).error_code() == core::ErrorCode::IoError);     // Missing SCM_RIGHTS fd
        CHECK(run_mock_memd("OK 1024\n", true).error_code() == core::ErrorCode::IoError);      // 0-size pipe fd
    }
#endif
}

TEST_CASE("Round 1 F2: Full Live /dev/reconfigure Hot-Reload Parity, ChatTemplate, OutputParser & Protocol") {
    using namespace valinor::server;

    // 1. RuntimeConfigStore: all 14+2 hot-reload fields (flat + nested sampling + null resets + VALINOR_* env)
    {
        RuntimeConfigStore store;
        RuntimeConfigSnapshot init{};
        init.dev_reconfigure_enabled = true;
        store.reset(init);

        // Reasoning fields + draft_n_max = 0 live pause + signed reasoning_budget = -1 (unrestricted)
        auto r1 = store.apply_json({
            {"reasoning", "off"},
            {"reasoning_preserve", "off"},
            {"reasoning_effort", "none"},
            {"reasoning_budget", -1},
            {"draft_n_max", 0},
        });
        REQUIRE(r1.ok());
        CHECK(store.snapshot().reasoning == "off");
        CHECK(store.snapshot().reasoning_preserve == "off");
        CHECK(store.snapshot().reasoning_effort == "none");
        CHECK(store.snapshot().reasoning_budget == -1);
        CHECK(store.snapshot().draft_n_max == 0u);

        // reasoning_effort = "minimal", "default" -> "high", "auto" -> "high"
        REQUIRE(store.apply_json({{"reasoning_effort", "minimal"}, {"reasoning", "on"}, {"reasoning_preserve", "on"}}).ok());
        CHECK(store.snapshot().reasoning_effort == "minimal");
        CHECK(store.snapshot().reasoning == "on");
        CHECK(store.snapshot().reasoning_preserve == "on");
        REQUIRE(store.apply_json({{"reasoning_effort", "default"}}).ok());
        CHECK(store.snapshot().reasoning_effort == "high");
        REQUIRE(store.apply_json({{"reasoning_effort", "auto"}}).ok());
        CHECK(store.snapshot().reasoning_effort == "high");

        // All 12 flat sampling defaults + 4 kernel toggles (triggers reset_graphs_requested & kernel_toggles_changed!)
        auto r2 = store.apply_json({
            {"default_temp", 0.65},
            {"default_top_p", 0.88},
            {"default_top_k", 32},
            {"default_min_p", 0.04},
            {"default_repeat_penalty", 1.15},
            {"default_repeat_last_n", 128},
            {"default_presence_penalty", 0.2},
            {"default_frequency_penalty", 0.15},
            {"default_dry_multiplier", 0.75},
            {"default_xtc_probability", 0.12},
            {"default_typical_p", 0.92},
            {"default_seed", 4242},
            {"disable_fusion", true},
            {"dense_f16", "1"},
            {"wres_fuse", 0},
            {"moe_shadow_patch", "on"},
        });
        REQUIRE(r2.ok());
        CHECK(r2.value().reset_graphs);
        CHECK(r2.value().kernel_toggles_changed);
        const auto s2 = store.snapshot();
        CHECK(s2.default_temp == doctest::Approx(0.65f));
        CHECK(s2.default_top_p == doctest::Approx(0.88f));
        CHECK(s2.default_top_k == 32);
        CHECK(s2.default_min_p == doctest::Approx(0.04f));
        CHECK(s2.default_repeat_penalty == doctest::Approx(1.15f));
        CHECK(s2.default_repeat_last_n == 128);
        CHECK(s2.default_presence_penalty == doctest::Approx(0.2f));
        CHECK(s2.default_frequency_penalty == doctest::Approx(0.15f));
        CHECK(s2.default_dry_multiplier == doctest::Approx(0.75f));
        CHECK(s2.default_xtc_probability == doctest::Approx(0.12f));
        CHECK(s2.default_typical_p == doctest::Approx(0.92f));
        CHECK(s2.default_seed == 4242);
        CHECK(s2.disable_fusion == true);
        CHECK(s2.dense_f16 == true);
        CHECK(s2.wres_fuse == false);
        CHECK(s2.moe_shadow_patch == true);

        // Verify GET /dev/reconfigure JSON echoes both flat default_* AND nested sampling object
        const auto j2 = store.to_json();
        CHECK(j2["reasoning"] == "on");
        CHECK(j2["reasoning_preserve"] == "on");
        CHECK(j2["default_typical_p"].get<double>() == doctest::Approx(0.92));
        CHECK(j2["sampling"]["typical_p"].get<double>() == doctest::Approx(0.92));
        CHECK(j2["sampling"]["seed"].get<int64_t>() == 4242);
        CHECK(j2["disable_fusion"] == true);
        CHECK(j2["dense_f16"] == true);
        CHECK(j2["wres_fuse"] == false);
        CHECK(j2["moe_shadow_patch"] == true);

        // Nested "sampling" with null resets each field back to its default!
        auto r3 = store.apply_json({
            {"sampling", {
                {"temp", nullptr},
                {"top_p", nullptr},
                {"top_k", nullptr},
                {"min_p", nullptr},
                {"repeat_penalty", nullptr},
                {"repeat_last_n", nullptr},
                {"presence_penalty", nullptr},
                {"frequency_penalty", nullptr},
                {"dry_multiplier", nullptr},
                {"xtc_probability", nullptr},
                {"typical_p", nullptr},
                {"seed", nullptr},
            }},
        });
        REQUIRE(r3.ok());
        const auto s3 = store.snapshot();
        CHECK(s3.default_temp == doctest::Approx(0.7f));
        CHECK(s3.default_top_p == doctest::Approx(0.9f));
        CHECK(s3.default_top_k == 40);
        CHECK(s3.default_min_p == doctest::Approx(0.05f));
        CHECK(s3.default_repeat_penalty == doctest::Approx(1.0f));
        CHECK(s3.default_repeat_last_n == 64);
        CHECK(s3.default_presence_penalty == doctest::Approx(0.0f));
        CHECK(s3.default_frequency_penalty == doctest::Approx(0.0f));
        CHECK(s3.default_dry_multiplier == doctest::Approx(0.0f));
        CHECK(s3.default_xtc_probability == doctest::Approx(0.0f));
        CHECK(s3.default_typical_p == doctest::Approx(1.0f));
        CHECK(s3.default_seed == -1);

        // Nested "sampling" non-null overrides + VALINOR_* env kernel toggles
        auto r4 = store.apply_json({
            {"sampling", {
                {"temp", 0.3},
                {"top_p", 0.9},
                {"top_k", 20},
                {"min_p", 0.02},
                {"repeat_penalty", 1.1},
                {"repeat_last_n", -1},
                {"presence_penalty", 0.1},
                {"frequency_penalty", 0.05},
                {"dry_multiplier", 0.5},
                {"xtc_probability", 0.2},
                {"typical_p", 0.85},
                {"seed", 7},
            }},
            {"env", {
                {"VALINOR_DISABLE_FUSION", "0"},
                {"VALINOR_DENSE_F16", "false"},
                {"VALINOR_WRES_FUSE", "true"},
                {"VALINOR_MOE_SHADOW_PATCH", "off"},
            }},
        });
        REQUIRE(r4.ok());
        CHECK(r4.value().kernel_toggles_changed);
        CHECK(r4.value().reset_graphs);
        CHECK(store.snapshot().default_repeat_last_n == -1);
        CHECK(store.snapshot().default_seed == 7);
        CHECK(store.snapshot().disable_fusion == false);
        CHECK(store.snapshot().dense_f16 == false);
        CHECK(store.snapshot().wres_fuse == true);
        CHECK(store.snapshot().moe_shadow_patch == false);

        // Invalid values for every new field must fail atomically
        for (const auto& bad : std::vector<nlohmann::json>{
                 {{"reasoning", "maybe"}},
                 {{"reasoning", 1}},
                 {{"reasoning_preserve", "always"}},
                 {{"reasoning_preserve", false}},
                 {{"reasoning_effort", "ultra"}},
                 {{"default_repeat_penalty", 0.0}},
                 {{"default_repeat_penalty", "bad"}},
                 {{"default_repeat_last_n", -2}},
                 {{"default_repeat_last_n", "bad"}},
                 {{"default_presence_penalty", "bad"}},
                 {{"default_frequency_penalty", "bad"}},
                 {{"default_dry_multiplier", -0.1}},
                 {{"default_dry_multiplier", "bad"}},
                 {{"default_xtc_probability", -0.1}},
                 {{"default_xtc_probability", 1.1}},
                 {{"default_xtc_probability", "bad"}},
                 {{"default_typical_p", 0.0}},
                 {{"default_typical_p", 1.2}},
                 {{"default_typical_p", "bad"}},
                 {{"default_seed", -2}},
                 {{"default_seed", "bad"}},
                 {{"sampling", "not-an-object"}},
                 {{"sampling", {{"typical_p", 0.0}}}},
                 {{"disable_fusion", "maybe"}},
                 {{"dense_f16", nlohmann::json::array()}},
                 {{"wres_fuse", 2}},
                 {{"moe_shadow_patch", "bogus"}},
                 {{"env", {{"VALINOR_DISABLE_FUSION", "bogus"}}}},
                 {{"env", {{"VALINOR_DENSE_F16", "bogus"}}}},
                 {{"env", {{"VALINOR_WRES_FUSE", "bogus"}}}},
                 {{"env", {{"VALINOR_MOE_SHADOW_PATCH", "bogus"}}}},
             }) {
            CHECK_FALSE(store.apply_json(bad).ok());
        }
    }

    // 2. ChatTemplateEngine: reasoning_preserve="off" strips <think> blocks, reasoning_effort="none" disables thinking
    {
        auto tmpl_res = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl_res.ok());
        ChatTemplateInput inp{};
        inp.add_generation_prompt = true;
        inp.reasoning_mode        = "auto";
        inp.reasoning_preserve    = "off";
        inp.reasoning_effort      = "none";
        inp.messages              = nlohmann::ordered_json::array({
            {{"role", "user"}, {"content", "Hi"}},
            {{"role", "assistant"}, {"content", "<think>secret chain</think>\nFinal answer."}},
            {{"role", "user"}, {"content", "Next?"}},
        });
        auto rendered = tmpl_res.value().render(inp);
        REQUIRE(rendered.ok());
        CHECK(rendered.value().find("secret chain") == std::string::npos);
        CHECK(rendered.value().find("Final answer.") != std::string::npos);

        // Unclosed <think> block is also stripped when reasoning_preserve="off", and retained when "on"
        inp.messages[1]["content"] = "<think>unclosed reasoning";
        auto r_strip = tmpl_res.value().render(inp);
        REQUIRE(r_strip.ok());
        CHECK(r_strip.value().find("unclosed reasoning") == std::string::npos);

        inp.reasoning_preserve = "on";
        inp.reasoning_effort   = "minimal";
        auto r_keep = tmpl_res.value().render(inp);
        REQUIRE(r_keep.ok());
        CHECK(r_keep.value().find("unclosed reasoning") != std::string::npos);

        // Muse ATEM Jinja template: reasoning_mode="off" & reasoning_effort="none"/"minimal" prefill " to=user<|message|>"
        const std::string muse_j =
            "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>{% endfor %}"
            "{% if add_generation_prompt %}<|start|>assistant{% endif %}{# <|start|>assistant to= #}";
        auto muse_eng = ChatTemplateEngine::create(muse_j, "<|bos|>", "<|eos|>");
        REQUIRE(muse_eng.ok());
        REQUIRE(muse_eng.value().is_muse_atem());
        ChatTemplateInput minp{};
        minp.add_generation_prompt = true;
        minp.reasoning_mode        = "off";
        minp.reasoning_effort      = "none";
        minp.messages              = nlohmann::ordered_json::array({{{"role", "user"}, {"content", "hi"}}});
        auto mr = muse_eng.value().render(minp);
        REQUIRE(mr.ok());
        CHECK(mr.value().find("<|start|>assistant to=user<|message|>") != std::string::npos);

        // Generic <think> Jinja template: reasoning_mode="off" closes <think> with </think>\n
        const std::string think_j =
            "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}"
            "{% if add_generation_prompt %}assistant:<think>{% endif %}";
        auto think_eng = ChatTemplateEngine::create(think_j, "", "");
        REQUIRE(think_eng.ok());
        auto tr = think_eng.value().render(minp);
        REQUIRE(tr.ok());
        CHECK(tr.value().find("<think></think>\n") != std::string::npos);
        const std::string think_nl_j =
            "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}"
            "{% if add_generation_prompt %}assistant:<think>\n{% endif %}";
        auto think_nl_eng = ChatTemplateEngine::create(think_nl_j, "", "");
        REQUIRE(think_nl_eng.ok());
        auto tr_nl = think_nl_eng.value().render(minp);
        REQUIRE(tr_nl.ok());
        CHECK(tr_nl.value().find("<think>\n</think>\n") != std::string::npos);
        minp.reasoning_mode   = "on";
        minp.reasoning_effort = "low";
        auto tr_on = think_eng.value().render(minp);
        REQUIRE(tr_on.ok());
        CHECK(tr_on.value().find("</think>") == std::string::npos);
    }

    // 3. StreamingOutputParser: start_in_user_body emits direct content with empty reasoning
    {
        OutputParserConfig pcfg{};
        pcfg.format             = ParserFormat::MuseAtem;
        pcfg.start_in_user_body = true;
        StreamingOutputParser parser(pcfg);
        const auto d1 = parser.feed("Direct answer without thought");
        const auto d2 = parser.finish();
        std::string content, reasoning;
        for (const auto& d : d1) {
            if (d.kind == DeltaKind::Content) content += d.text;
            if (d.kind == DeltaKind::Reasoning) reasoning += d.text;
        }
        for (const auto& d : d2) {
            if (d.kind == DeltaKind::Content) content += d.text;
            if (d.kind == DeltaKind::Reasoning) reasoning += d.text;
        }
        CHECK(reasoning.empty());
        CHECK(content == "Direct answer without thought");
    }

    // 3b. WP2.2F: StreamingOutputParser start_in_think (direct Cascade-3 reasoning + redundant <think> stripping)
    {
        OutputParserConfig tcfg{};
        tcfg.format         = ParserFormat::GenericThink;
        tcfg.start_in_think = true;

        auto run_think_1b = [&](std::string_view stream_txt) {
            StreamingOutputParser p(tcfg);
            CHECK(p.in_reasoning());
            std::string rc, cc;
            for (char ch : stream_txt) {
                for (const auto& d : p.feed(std::string_view(&ch, 1u))) {
                    if (d.kind == DeltaKind::Reasoning) rc += d.text;
                    if (d.kind == DeltaKind::Content) cc += d.text;
                }
            }
            for (const auto& d : p.finish()) {
                if (d.kind == DeltaKind::Reasoning) rc += d.text;
                if (d.kind == DeltaKind::Content) cc += d.text;
            }
            return std::pair{rc, cc};
        };

        const auto [r1, c1] = run_think_1b("step 1\nstep 2</think>Final answer!");
        CHECK(r1 == "step 1\nstep 2");
        CHECK(c1 == "Final answer!");

        const auto [r2, c2] = run_think_1b("<think>dup open</think>Clean answer");
        CHECK(r2 == "dup open");
        CHECK(c2 == "Clean answer");

        const auto [r3, c3] = run_think_1b("</think>Immediate answer");
        CHECK(r3.empty());
        CHECK(c3 == "Immediate answer");
    }

    // 4. Protocol: per-request repeat_last_n / typical_p / seed + Prometheus pinned/unpinned disk counters
    {
        const nlohmann::json body = {
            {"model", "Muse"},
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
            {"repeat_penalty", 1.1},
            {"repeat_last_n", 96},
            {"presence_penalty", 0.25},
            {"frequency_penalty", 0.15},
            {"dry_multiplier", 0.4},
            {"xtc_probability", 0.1},
            {"typical_p", 0.9},
            {"seed", 12345},
        };
        RuntimeConfigSnapshot defaults{};
        auto parsed = parse_openai_chat_request(body, defaults, "Muse");
        REQUIRE(parsed.ok());
        const auto& req = parsed.value();
        CHECK(req.sampling.base.repeat_penalty == doctest::Approx(1.1f));
        CHECK(req.sampling.base.repeat_last_n == 96);
        CHECK(req.sampling.base.presence_penalty == doctest::Approx(0.25f));
        CHECK(req.sampling.base.frequency_penalty == doctest::Approx(0.15f));
        CHECK(req.sampling.dry_multiplier == doctest::Approx(0.4f));
        CHECK(req.sampling.xtc_probability == doctest::Approx(0.1f));
        CHECK(req.sampling.base.typical_p == doctest::Approx(0.9f));
        CHECK(req.has_explicit_seed);
        CHECK(req.sampling.base.rng_seed == 12345ull);

        ServerMetricsSnapshot ms{};
        ms.cache_disk_pinned_writes_bytes_total   = 4096u;
        ms.cache_disk_unpinned_writes_bytes_total = 512u;
        ms.cache_disk_writes_bytes_total          = 4608u;
        const std::string prom = format_prometheus_metrics(ms);
        CHECK(prom.find("valinor_cache_disk_pinned_writes_bytes_total 4096") != std::string::npos);
        CHECK(prom.find("valinor_cache_disk_unpinned_writes_bytes_total 512") != std::string::npos);
        CHECK(prom.find("valinor_cache_disk_writes_bytes_total 4608") != std::string::npos);
    }
}

TEST_CASE("Round 2 CAT4-R2-01 / CAT4-R2-05 / CAT5-R2-H2: Signed reasoning_budget, Anthropic thinking.disabled & ATEM commentary") {
    using namespace valinor::server;

    // 1. RuntimeConfigStore: -1 (unrestricted) vs 0 (immediate end) vs 64 (cap) vs < -1 (rejected) + null resets
    {
        RuntimeConfigStore store;
        RuntimeConfigSnapshot init{};
        init.dev_reconfigure_enabled = true;
        store.reset(init);
        CHECK(store.snapshot().reasoning_budget == -1);
        CHECK(store.to_json()["reasoning_budget"].get<int32_t>() == -1);

        REQUIRE(store.apply_json({{"reasoning_budget", 0}}).ok());
        CHECK(store.snapshot().reasoning_budget == 0);
        CHECK(store.to_json()["reasoning_budget"].get<int32_t>() == 0);

        REQUIRE(store.apply_json({{"reasoning_budget", 64}}).ok());
        CHECK(store.snapshot().reasoning_budget == 64);
        CHECK(store.to_json()["reasoning_budget"].get<int32_t>() == 64);

        REQUIRE(store.apply_json({{"reasoning_budget", -1}}).ok());
        CHECK(store.snapshot().reasoning_budget == -1);
        CHECK(store.to_json()["reasoning_budget"].get<int32_t>() == -1);

        REQUIRE(store.apply_json({{"reasoning_budget", 32}}).ok());
        REQUIRE(store.apply_json({{"reasoning_budget", nullptr}}).ok());
        CHECK(store.snapshot().reasoning_budget == -1);

        CHECK_FALSE(store.apply_json({{"reasoning_budget", -2}}).ok());

        // CAT4-R2-04: no_graphs null resets cleanly back to default (false)
        REQUIRE(store.apply_json({{"no_graphs", true}}).ok());
        CHECK(store.snapshot().no_graphs);
        auto r_ng_null = store.apply_json({{"no_graphs", nullptr}});
        REQUIRE(r_ng_null.ok());
        CHECK(r_ng_null.value().graphs_toggled);
        CHECK_FALSE(store.snapshot().no_graphs);
    }

    // 2. StreamingOutputParser: -1 unrestricted vs 0 immediate-end vs 64 cap
    {
        // -1 = unrestricted
        StreamingOutputParser p_unlim(OutputParserConfig{ParserFormat::GenericThink, -1, true});
        CHECK_FALSE(p_unlim.reasoning_budget_exceeded());
        auto d_open = p_unlim.feed("<think>step ");
        CHECK(p_unlim.in_reasoning());
        for (int i = 0; i < 100; ++i) {
            CHECK_FALSE(p_unlim.note_token_generated());
        }
        CHECK_FALSE(p_unlim.reasoning_budget_exceeded());
        auto d_more = p_unlim.feed("more</think>final");
        std::string r_txt, c_txt;
        for (const auto& d : d_open) if (d.kind == DeltaKind::Reasoning) r_txt += d.text;
        for (const auto& d : d_more) {
            if (d.kind == DeltaKind::Reasoning) r_txt += d.text;
            if (d.kind == DeltaKind::Content) c_txt += d.text;
        }
        CHECK(r_txt == "step more");
        CHECK(c_txt == "final");

        // 0 = immediate end (zero reasoning tokens emitted!)
        StreamingOutputParser p_zero(OutputParserConfig{ParserFormat::GenericThink, 0, true});
        CHECK(p_zero.reasoning_budget_exceeded());
        auto dz = p_zero.feed("<think>hidden thought");
        CHECK(p_zero.in_reasoning());
        CHECK(p_zero.note_token_generated());
        CHECK(p_zero.reasoning_tokens_used() == 0u);
        auto dz2 = p_zero.feed(" more</think>visible answer");
        auto dzf = p_zero.finish();
        std::string zr, zc;
        for (const auto& vec : {dz, dz2, dzf}) {
            for (const auto& d : vec) {
                if (d.kind == DeltaKind::Reasoning) zr += d.text;
                if (d.kind == DeltaKind::Content) zc += d.text;
            }
        }
        CHECK(zr.empty());
        CHECK(zc == "visible answer");
        p_zero.reset();
        CHECK(p_zero.reasoning_budget_exceeded());

        // 64 = exact token cap
        StreamingOutputParser p_cap(OutputParserConfig{ParserFormat::MuseAtem, 64, true});
        (void)p_cap.feed(" to=self<|message|>");
        CHECK(p_cap.in_reasoning());
        for (int i = 0; i < 63; ++i) {
            CHECK_FALSE(p_cap.note_token_generated());
        }
        CHECK(p_cap.note_token_generated());
        CHECK(p_cap.reasoning_budget_exceeded());
        CHECK(p_cap.feed("suppressed").empty());
    }

    // 3. Protocol: OpenAI reasoning_budget (-1 vs 0 vs 64) & Anthropic thinking.disabled
    {
        RuntimeConfigSnapshot defs{};
        CHECK(defs.reasoning_budget == -1);
        CHECK(defs.default_top_p == doctest::Approx(0.9f));
        CHECK(defs.default_top_k == 40);
        CHECK(defs.default_min_p == doctest::Approx(0.05f));

        auto r_unlim = parse_openai_chat_request({
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
            {"reasoning_budget", -1},
        }, defs, "m");
        REQUIRE(r_unlim.ok());
        CHECK(r_unlim.value().reasoning_budget_tokens == -1);

        auto r_zero = parse_openai_chat_request({
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
            {"reasoning_budget", 0},
        }, defs, "m");
        REQUIRE(r_zero.ok());
        CHECK(r_zero.value().reasoning_budget_tokens == 0);

        auto r_cap = parse_openai_chat_request({
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
            {"reasoning_budget", 64},
        }, defs, "m");
        REQUIRE(r_cap.ok());
        CHECK(r_cap.value().reasoning_budget_tokens == 64);

        auto r_anth_dis = parse_anthropic_messages_request({
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
            {"thinking", {{"type", "disabled"}}},
        }, defs, "m");
        REQUIRE(r_anth_dis.ok());
        CHECK(r_anth_dis.value().chat_input.reasoning_mode == "off");
        CHECK(r_anth_dis.value().reasoning_budget_tokens == 0);
    }

    // 4. CAT5-R2-H2: OutputParser tags to=commentary deltas & ChatTemplate reconstructs to=commentary + to=user losslessly
    {
        StreamingOutputParser p(OutputParserConfig{ParserFormat::MuseAtem, -1, true});
        auto ds = p.feed(
            " to=self<|message|>plan<|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking files.<|eom|>"
            "<|start|>assistant to=user<|message|>Done!<|eot|>");
        auto df = p.finish();
        ds.insert(ds.end(), df.begin(), df.end());
        REQUIRE(ds.size() == 3u);
        CHECK(ds[0].kind == DeltaKind::Reasoning);
        CHECK_FALSE(ds[0].is_commentary);
        CHECK(ds[1].kind == DeltaKind::Content);
        CHECK(ds[1].is_commentary);
        CHECK(ds[1].text == "Checking files.");
        CHECK(ds[2].kind == DeltaKind::Content);
        CHECK_FALSE(ds[2].is_commentary);
        CHECK(ds[2].text == "Done!");

        const std::string atem_tmpl =
            "{%- for m in messages %}"
            "{%- if m.role == 'assistant' %}"
            "{%- if m.reasoning_content is defined and m.reasoning_content %}"
            "<|start|>assistant to=self<|message|>{{ m.reasoning_content }}<|eom|>"
            "{%- endif %}"
            "{%- set rec = m.recipient if m.recipient is defined else 'user' %}"
            "<|start|>assistant to={{ rec }}<|message|>{{ m.content }}"
            "{{ '<|eot|>' if rec == 'user' else '<|eom|>' }}"
            "{%- else %}"
            "<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>"
            "{%- endif %}"
            "{%- endfor %}";
        auto eng = ChatTemplateEngine::create(atem_tmpl, "", "");
        REQUIRE(eng.ok());
        ChatTemplateInput ci{};
        ci.add_generation_prompt = false;
        ci.messages = nlohmann::ordered_json::array({
            {{"role", "user"}, {"content", "check"}},
            {{"role", "assistant"}, {"reasoning_content", "plan"}, {"commentary", "Checking files."}, {"content", "Done!"}},
            {{"role", "assistant"}, {"reasoning", "alt-plan"}, {"commentary", "Alt check."}, {"content", nlohmann::ordered_json::array({{{"type", "text"}, {"text", "Alt done!"}}})}},
            {{"role", "assistant"}, {"commentary", "Only commentary."}, {"content", ""}},
        });
        auto rendered = eng.value().render(ci);
        REQUIRE(rendered.ok());
        CHECK(rendered.value().find(
            "<|start|>assistant to=self<|message|>plan<|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking files.<|eom|>"
            "<|start|>assistant to=user<|message|>Done!<|eot|>") != std::string::npos);
        CHECK(rendered.value().find(
            "<|start|>assistant to=commentary<|message|>Alt check.<|eom|>") != std::string::npos);
        CHECK(rendered.value().find(
            "<|start|>assistant to=commentary<|message|>Only commentary.<|eom|>") != std::string::npos);
    }
}

TEST_CASE("Round 3 CAT5-R3-B1 / F-R3-TOK-01 / CAT4-R3-02: True O200k Pre-Tokenizer & Anthropic thinking.enabled") {
    // 1. PreTokenizerKind::O200k: contractions stay attached to preceding word, CamelCase splits,
    //    punctuation+slash+newline runs stay grouped, 1..3 digit chunks, Unicode scripts & marks!
    {
        const auto p_contr = pretokenize_dfa(
            "Let's check it's don't doesn't can't I'm we're they've you'll didn't I'd WE'RE!",
            PreTokenizerKind::O200k);
        REQUIRE(p_contr.size() == 14u);
        CHECK(p_contr[0] == "Let's");
        CHECK(p_contr[1] == " check");
        CHECK(p_contr[2] == " it's");
        CHECK(p_contr[3] == " don't");
        CHECK(p_contr[4] == " doesn't");
        CHECK(p_contr[5] == " can't");
        CHECK(p_contr[6] == " I'm");
        CHECK(p_contr[7] == " we're");
        CHECK(p_contr[8] == " they've");
        CHECK(p_contr[9] == " you'll");
        CHECK(p_contr[10] == " didn't");
        CHECK(p_contr[11] == " I'd");
        CHECK(p_contr[12] == " WE'RE");
        CHECK(p_contr[13] == "!");

        // CamelCase splits at lowercase -> uppercase boundary (exact o200k_base two-branch word rule)
        const auto p_camel = pretokenize_dfa(
            "PagedKv RadixPrefixTree vLLM OpenAI HTMLParser", PreTokenizerKind::O200k);
        REQUIRE(p_camel.size() == 10u);
        CHECK(p_camel[0] == "Paged");
        CHECK(p_camel[1] == "Kv");
        CHECK(p_camel[2] == " Radix");
        CHECK(p_camel[3] == "Prefix");
        CHECK(p_camel[4] == "Tree");
        CHECK(p_camel[5] == " v");
        CHECK(p_camel[6] == "LLM");
        CHECK(p_camel[7] == " Open");
        CHECK(p_camel[8] == "AI");
        CHECK(p_camel[9] == " HTMLParser");

        // Punctuation + trailing slash/newline runs ( ?[^\s\p{L}\p{N}]+[\r\n/]* )
        const auto p_punct = pretokenize_dfa("foo;\n// bar\n */\n https://a/b", PreTokenizerKind::O200k);
        REQUIRE(p_punct.size() >= 8u);
        CHECK(p_punct[0] == "foo");
        CHECK(p_punct[1] == ";\n//");
        CHECK(p_punct[2] == " bar");
        CHECK(p_punct[3] == "\n");
        CHECK(p_punct[4] == " */\n");
        CHECK(p_punct[5] == " https");
        CHECK(p_punct[6] == "://");

        // Numbers (1..3 digits), whitespace lookahead, Unicode cased scripts & combining marks
        const std::string uni =
            "1234567   \t\t\v\f\r\n"
            "\xC4\x80\xC4\x81 \xC5\x81\xC5\x82 "       // Latin Ext-A AltEvenUp (Āā) & AltOddUp (Łł)
            "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 " // Cyrillic Привет
            "A\xE4\xB8\xAD""B a\xE4\xB8\xAD e\xCC\x81""A \xCC\x81""a \xCC\x81 " // Mixed CJK+Upper/Lower, marks
            "\xC2\xA0\xEF\xBC\x91\xEF\xBC\x92\xEF\xBC\x93\xEF\xBC\x94" // NBSP + fullwidth digits
            "\xF0\xB0\x80\x80"                         // Above table max (U+30000)
            "\xFF\xFE";                                // Invalid UTF-8 bytes
        const auto p_uni = pretokenize_dfa(uni, PreTokenizerKind::O200k);
        std::string joined;
        for (auto sv : p_uni) joined.append(sv);
        CHECK(joined == uni);
        CHECK(p_uni[0] == "123");
        CHECK(p_uni[1] == "456");
        CHECK(p_uni[2] == "7");
        CHECK(p_uni[3] == "   \t\t\v\f\r\n");

        // Exact BPE merge round-trip idempotency for single-token contractions!
        TokenizerSpec sp{};
        sp.model         = TokenizerModel::ByteBpe;
        sp.pre_tokenizer = PreTokenizerKind::O200k;
        for (uint32_t b = 0u; b < 256u; ++b) {
            sp.tokens.push_back(gpt2_bytes_to_unicode(std::string(1u, static_cast<char>(b))));
        }
        auto add_tok = [&](const std::string& raw) -> int32_t {
            const int32_t id = static_cast<int32_t>(sp.tokens.size());
            sp.tokens.push_back(gpt2_bytes_to_unicode(raw));
            return id;
        };
        auto add_merge = [&](const std::string& a, const std::string& b) {
            sp.merges.push_back(gpt2_bytes_to_unicode(a) + " " + gpt2_bytes_to_unicode(b));
        };
        const int32_t id_sp_i    = add_tok(" i");
        const int32_t id_sp_it   = add_tok(" it");
        const int32_t id_apos_s  = add_tok("'s");
        const int32_t id_sp_its  = add_tok(" it's");
        const int32_t id_sp_d    = add_tok(" d");
        const int32_t id_sp_do   = add_tok(" do");
        const int32_t id_sp_don  = add_tok(" don");
        const int32_t id_apos_t  = add_tok("'t");
        const int32_t id_sp_dont = add_tok(" don't");
        const int32_t id_sp_I    = add_tok(" I");
        const int32_t id_apos_m  = add_tok("'m");
        const int32_t id_sp_Im   = add_tok(" I'm");
        (void)id_sp_i; (void)id_sp_it; (void)id_apos_s; (void)id_sp_d; (void)id_sp_do;
        (void)id_sp_don; (void)id_apos_t; (void)id_sp_I; (void)id_apos_m;

        add_merge(" ", "i");
        add_merge(" i", "t");
        add_merge("'", "s");
        add_merge(" it", "'s");
        add_merge(" ", "d");
        add_merge(" d", "o");
        add_merge(" do", "n");
        add_merge("'", "t");
        add_merge(" don", "'t");
        add_merge(" ", "I");
        add_merge("'", "m");
        add_merge(" I", "'m");

        auto tok_res = Tokenizer::from_spec(sp);
        REQUIRE(tok_res.ok());
        const auto& tok_o200k = tok_res.value();

        const std::vector<int32_t> expected_ids = {id_sp_its, id_sp_dont, id_sp_Im};
        const std::string decoded = tok_o200k.decode(expected_ids, true);
        CHECK(decoded == " it's don't I'm");
        auto reenc = tok_o200k.encode(decoded, EncodeOptions{false, false, false});
        REQUIRE(reenc.ok());
        CHECK(reenc.value() == expected_ids); // Exact 1-token contraction round-trip!

        // Compare against Llama3 on the exact same vocab: Llama3 splits contractions before merges!
        sp.pre_tokenizer = PreTokenizerKind::Llama3;
        auto tok_l3 = Tokenizer::from_spec(sp);
        REQUIRE(tok_l3.ok());
        auto l3_enc = tok_l3.value().encode(decoded, EncodeOptions{false, false, false});
        REQUIRE(l3_enc.ok());
        CHECK(l3_enc.value().size() == 6u); // Proof that Llama3 broke contractions into 2 tokens each!
    }

    // 2. CAT4-R3-02: Anthropic thinking.enabled overrides server default reasoning="off" & budget=0!
    {
        RuntimeConfigSnapshot defs{};
        defs.reasoning        = "off";
        defs.reasoning_budget = 0;

        // 2a: thinking.enabled without explicit budget_tokens -> reasoning_mode="on", budget=-1 (unrestricted)
        auto r_en = parse_anthropic_messages_request({
            {"messages", {{{"role", "user"}, {"content", "reason through this"}}}},
            {"thinking", {{"type", "enabled"}}},
        }, defs, "m");
        REQUIRE(r_en.ok());
        CHECK(r_en.value().chat_input.reasoning_mode == "on");
        CHECK(r_en.value().reasoning_budget_tokens == -1);

        // 2b: thinking.enabled WITH explicit budget_tokens -> reasoning_mode="on", budget=512, effort="medium"
        auto r_en_cap = parse_anthropic_messages_request({
            {"messages", {{{"role", "user"}, {"content", "reason briefly"}}}},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 512}}},
        }, defs, "m");
        REQUIRE(r_en_cap.ok());
        CHECK(r_en_cap.value().chat_input.reasoning_mode == "on");
        CHECK(r_en_cap.value().reasoning_budget_tokens == 512);
        CHECK(r_en_cap.value().chat_input.reasoning_effort == "medium");
    }

    // 3. /api/models/load ModelLoadSpec kv_host_sparse parsing (on, off, omitted, non-bool rejection)
    {
        auto s_omitted = parse_model_load_spec({{"model", "muse.gguf"}});
        REQUIRE(s_omitted.ok());
        CHECK_FALSE(s_omitted.value().kv_host_sparse.has_value());

        auto s_on = parse_model_load_spec({{"model", "muse.gguf"}, {"kv_host_sparse", true}});
        REQUIRE(s_on.ok());
        REQUIRE(s_on.value().kv_host_sparse.has_value());
        CHECK(*s_on.value().kv_host_sparse == true);

        auto s_off = parse_model_load_spec({{"model", "muse.gguf"}, {"kv_host_sparse", false}});
        REQUIRE(s_off.ok());
        REQUIRE(s_off.value().kv_host_sparse.has_value());
        CHECK(*s_off.value().kv_host_sparse == false);

        auto s_bad = parse_model_load_spec({{"model", "muse.gguf"}, {"kv_host_sparse", "yes"}});
        CHECK_FALSE(s_bad.ok());
    }
}

TEST_CASE("WP2.2F: GenericThink chat_template lossless reasoning_content folding preserves radix prefix whitespace") {
    // Cascade-3 style template that runs `(message.reasoning_content | trim)` when separate
    // `reasoning_content` is passed, vs preserving exact `<think>...</think>` inside `content`.
    const std::string cascade3_tmpl =
        "{%- for message in messages %}"
        "{%- if message.role == 'assistant' %}"
        "{%- if message.reasoning_content is defined and message.reasoning_content is string and message.reasoning_content | trim | length > 0 %}"
        "{%- set content = '<think>' ~ (message.reasoning_content | trim) ~ '</think>' ~ (message.content | default('', true) | string | trim) %}"
        "{%- else %}"
        "{%- set content = message.content | default('', true) %}"
        "{%- if content is string and '<think>' not in content and '</think>' not in content %}"
        "{%- set content = '<think></think>' ~ content %}"
        "{%- endif %}"
        "{%- endif %}"
        "{{- '<|im_start|>assistant\\n' ~ (content | default('', true) | string | trim) ~ '<|im_end|>\\n' }}"
        "{%- else %}"
        "{{- '<|im_start|>' ~ message.role ~ '\\n' ~ message.content ~ '<|im_end|>\\n' }}"
        "{%- endif %}"
        "{%- endfor %}"
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>' }}{%- endif %}";

    auto eng_r = ChatTemplateEngine::create(cascade3_tmpl, "", "<|im_end|>");
    REQUIRE(eng_r.ok());
    const auto& eng = eng_r.value();

    // 1. Multi-turn with leading/trailing newlines inside reasoning_content & content:
    //    MUST preserve `<think>\nstep1\n</think>\nFinal answer.` losslessly!
    ChatTemplateInput in{};
    in.messages = {
        {{"role", "user"}, {"content", "Q1"}},
        {{"role", "assistant"}, {"reasoning_content", "\nstep1\n"}, {"content", "\nFinal answer."}},
        {{"role", "user"}, {"content", "Q2"}},
    };
    in.add_generation_prompt = true;
    auto r1 = eng.render(in);
    REQUIRE(r1.ok());
    CHECK(r1.value().find("<|im_start|>assistant\n<think>\nstep1\n</think>\nFinal answer.<|im_end|>\n") != std::string::npos);

    // 2. Truncated turn (content empty/null, only reasoning_content): still preserves leading `\n`!
    ChatTemplateInput in_trunc{};
    in_trunc.messages = {
        {{"role", "user"}, {"content", "Q1"}},
        {{"role", "assistant"}, {"reasoning_content", "\npartial thought"}, {"content", ""}},
        {{"role", "user"}, {"content", "Q2"}},
    };
    in_trunc.add_generation_prompt = true;
    auto r2 = eng.render(in_trunc);
    REQUIRE(r2.ok());
    CHECK(r2.value().find("<|im_start|>assistant\n<think>\npartial thought</think><|im_end|>\n") != std::string::npos);

    // 3. reasoning_preserve="off" still strips prior reasoning cleanly!
    ChatTemplateInput in_strip = in;
    in_strip.reasoning_preserve = "off";
    auto r3 = eng.render(in_strip);
    REQUIRE(r3.ok());
    CHECK(r3.value().find("step1") == std::string::npos);
    CHECK(r3.value().find("<think></think>\nFinal answer.") != std::string::npos);
}

TEST_CASE("Cascade-3 XML tool calling: special-token detok, real GGUF Jinja round-trip & StreamingOutputParser") {
    // 1. Special-token detokenization preserves UserDefined (<tool_call>, </tool_call>, <think>, </think>)
    //    verbatim without GPT-2 byte mangling, regardless of skip_special!
    {
        TokenizerSpec spec{};
        spec.model         = TokenizerModel::ByteBpe;
        spec.pre_tokenizer = PreTokenizerKind::Tekken;
        auto push = [&](const std::string& s, TokenType tt) -> int32_t {
            const int32_t id = static_cast<int32_t>(spec.tokens.size());
            spec.tokens.push_back(s);
            spec.token_types.push_back(static_cast<int32_t>(tt));
            return id;
        };
        spec.unk_token_id     = push("<unk>", TokenType::Control);
        spec.bos_token_id     = push("<s>", TokenType::Control);
        (void)push("</s>", TokenType::Control);
        const int32_t id_im_start = push("<|im_start|>", TokenType::Control);
        const int32_t id_im_end   = push("<|im_end|>", TokenType::Control);
        spec.eos_token_id         = id_im_end;
        const int32_t id_think    = push("<think>", TokenType::UserDefined);
        const int32_t id_ethink   = push("</think>", TokenType::UserDefined);
        const int32_t id_tc       = push("<tool_call>", TokenType::UserDefined);
        const int32_t id_etc      = push("</tool_call>", TokenType::UserDefined);
        const int32_t id_tr       = push("<tool_response>", TokenType::UserDefined);
        const int32_t id_etr      = push("</tool_response>", TokenType::UserDefined);
        const int32_t id_ud_space = push("<custom tag>", TokenType::UserDefined);
        for (int b = 0; b < 256; ++b) {
            const char ch = static_cast<char>(b);
            (void)push(gpt2_bytes_to_unicode(std::string_view(&ch, 1u)), TokenType::Normal);
        }

        auto tok_r = Tokenizer::from_spec(std::move(spec));
        REQUIRE(tok_r.ok());
        const auto& tok = tok_r.value();
        CHECK(tok.decode_token_bytes(id_tc, false) == "<tool_call>");
        CHECK(tok.decode_token_bytes(id_tc, true) == "<tool_call>");
        CHECK(tok.decode_token_bytes(id_etc, false) == "</tool_call>");
        CHECK(tok.decode_token_bytes(id_etc, true) == "</tool_call>");
        CHECK(tok.decode_token_bytes(id_think, false) == "<think>");
        CHECK(tok.decode_token_bytes(id_ethink, false) == "</think>");
        CHECK(tok.decode_token_bytes(id_tr, false) == "<tool_response>");
        CHECK(tok.decode_token_bytes(id_etr, false) == "</tool_response>");
        CHECK(tok.decode_token_bytes(id_ud_space, false) == "<custom tag>");
        CHECK(tok.decode_token_bytes(id_im_start, false) == "<|im_start|>");
        CHECK(tok.decode_token_bytes(id_im_start, true).empty());
    }

    // 2. Real Nemotron-Labs-Cascade-3-30B-A3B GGUF Jinja chat_template round-trip:
    //    tools definition, assistant reasoning+tool_calls, tool responses, & multi-turn prefix stability!
    const std::string kRealCascade3Template = R"JINJA({% macro render_extra_keys(json_dict, handled_keys) %}
    {%- if json_dict is mapping %}
        {%- for json_key in json_dict if json_key not in handled_keys %}
            {%- if json_dict[json_key] is mapping or (json_dict[json_key] is sequence and json_dict[json_key] is not string) %}
                {{- '\n<' ~ json_key ~ '>' ~ (json_dict[json_key] | tojson | safe) ~ '</' ~ json_key ~ '>' }}
            {%- else %}
                {{-'\n<' ~ json_key ~ '>' ~ (json_dict[json_key] | string) ~ '</' ~ json_key ~ '>' }}
            {%- endif %}
        {%- endfor %}
    {%- endif %}
{% endmacro %}
{%- set enable_thinking = enable_thinking if enable_thinking is defined else True %}
{%- set truncate_history_thinking = truncate_history_thinking if truncate_history_thinking is defined else False %}
{%- set render_tool_as_user = render_tool_as_user if render_tool_as_user is defined else False %}
{%- if messages[0]["role"] == "system" %}
    {%- set system_message = messages[0]["content"] %}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set system_message = "" %}
    {%- set loop_messages = messages %}
{%- endif %}
{%- if not tools is defined %}
    {%- set tools = [] %}
{%- endif %}
{%- set ns = namespace(last_user_idx = -1) %}
{%- for m in loop_messages %}
  {%- if m["role"] == "user" %}
    {%- set ns.last_user_idx = loop.index0 %}
  {%- endif %}
{%- endfor %}
{%- if system_message is defined %}
    {{- "<|im_start|>system\n" + system_message }}
{%- endif %}
{%- if tools is iterable and tools | length > 0 %}
    {%- if system_message is defined and system_message | length > 0 %}
        {{- "\n\n" }}
    {%- endif %}
    {{- "# Tools\n\nYou have access to the following functions:\n\n" }}
    {{- "<tools>" }}
    {%- for tool in tools %}
        {%- if tool.function is defined %}
            {%- set tool = tool.function %}
        {%- endif %}
        {{- "\n<function>\n<name>" ~ tool.name ~ "</name>" }}
        {%- if tool.description is defined %}
            {{- '\n<description>' ~ (tool.description | trim) ~ '</description>' }}
        {%- endif %}
        {{- '\n<parameters>' }}
        {%- if tool.parameters is defined and tool.parameters is mapping and tool.parameters.properties is defined and tool.parameters.properties is mapping %}
            {%- for param_name, param_fields in tool.parameters.properties|items %}
                {{- '\n<parameter>' }}
                {{- '\n<name>' ~ param_name ~ '</name>' }}
                {%- if param_fields.type is defined %}
                    {{- '\n<type>' ~ (param_fields.type | string) ~ '</type>' }}
                {%- endif %}
                {%- if param_fields.description is defined %}
                    {{- '\n<description>' ~ (param_fields.description | trim) ~ '</description>' }}
                {%- endif %}
                {%- if param_fields.enum is defined %}
                    {{- '\n<enum>' ~ (param_fields.enum | tojson | safe) ~ '</enum>' }}
                {%- endif %}
                {%- set handled_keys = ['name', 'type', 'description', 'enum'] %}
                {{- render_extra_keys(param_fields, handled_keys) }}
                {{- '\n</parameter>' }}
            {%- endfor %}
        {%- endif %}
        {% set handled_keys = ['type', 'properties', 'required'] %}
        {{- render_extra_keys(tool.parameters, handled_keys) }}
        {%- if tool.parameters is defined and tool.parameters.required is defined %}
            {{- '\n<required>' ~ (tool.parameters.required | tojson | safe) ~ '</required>' }}
        {%- endif %}
        {{- '\n</parameters>' }}
        {%- set handled_keys = ['type', 'name', 'description', 'parameters'] %}
        {{- render_extra_keys(tool, handled_keys) }}
        {{- '\n</function>' }}
    {%- endfor %}
    {{- "\n</tools>" }}
    {{- '\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>' }}
{%- endif %}
{{- '<|im_end|>\n' }}
{%- for message in loop_messages %}
    {%- if message.role == "assistant" %}
        {%- if message.reasoning_content is defined and message.reasoning_content is string and message.reasoning_content | trim | length > 0 %}
            {%- set content = "<think>" ~ (message.reasoning_content | trim) ~ "</think>" ~ (message.content | default('', true) | string | trim) %}
        {%- else %}
            {%- set content = message.content | default('', true) %}
            {%- if content is string -%}
                {%- if '<think>' not in content and '</think>' not in content -%}
                    {%- set content = "<think></think>" ~ content -%}
                {%- endif -%}
            {%- endif -%}
        {%- endif %}
        {%- if message.tool_calls is defined and message.tool_calls is iterable and message.tool_calls | length > 0 %}
            {{- '<|im_start|>assistant\n' }}
            {%- set include_content = not (truncate_history_thinking and loop.index0 < ns.last_user_idx) %}
            {%- if content is string and content | trim | length > 0 %}
                {%- if include_content %}
                    {{- (content | trim) ~ '\n' -}}
                {%- endif %}
            {%- else %}
                {{- "<think></think>" -}}
            {%- endif %}
            {%- for tool_call in message.tool_calls %}
                {%- if tool_call.function is defined %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {{- '<tool_call>\n<function=' ~ tool_call.name ~ '>\n' -}}
                {%- if tool_call.arguments is defined %}
                    {%- for args_name, args_value in tool_call.arguments|items %}
                        {{- '<parameter=' ~ args_name ~ '>\n' -}}
                        {%- set args_value = args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string) else args_value | string %}
                        {{- args_value ~ '\n</parameter>\n' -}}
                    {%- endfor %}
                {%- endif %}
                {{- '</function>\n</tool_call>\n' -}}
            {%- endfor %}
            {{- '<|im_end|>\n' }}
        {%- else %}
            {{- '<|im_start|>assistant\n' ~ (content | default('', true) | string | trim) ~ '<|im_end|>\n' }}
        {%- endif %}
    {%- elif message.role == "user" or message.role == "system" %}
        {{- '<|im_start|>' + message.role + '\n' ~ (message.content | string) ~ '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>' ~ ('user' if render_tool_as_user else 'tool') ~ '\n' }}
        {%- endif %}
        {{- '<tool_response>\n' ~ message.content ~ '\n</tool_response>\n' }}
        {%- if not loop.last and loop.nextitem.role != "tool" %}
            {{- '<|im_end|>\n' }}
        {%- elif loop.last %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {%- if enable_thinking %}
        {{- '<|im_start|>assistant\n<think>' }}
    {%- else %}
        {{- '<|im_start|>assistant\n<think></think>' }}
    {%- endif %}
{%- endif %})JINJA";

    {
        auto eng_r = ChatTemplateEngine::create(kRealCascade3Template, "<s>", "<|im_end|>");
        REQUIRE(eng_r.ok());
        const auto& eng = eng_r.value();
        CHECK(eng.recommended_parser_format() == ParserFormat::GenericThink);

        // Also verify a template with ONLY <tool_call> (no <think>) selects GenericThink!
        auto tc_only = ChatTemplateEngine::create("{%- for m in messages %}<tool_call>{{ m.content }}</tool_call>{%- endfor %}", "", "");
        REQUIRE(tc_only.ok());
        CHECK(tc_only.value().recommended_parser_format() == ParserFormat::GenericThink);

        const nlohmann::ordered_json tools = nlohmann::ordered_json::array({
            {
                {"type", "function"},
                {"function", {
                    {"name", "search_files"},
                    {"description", "Search files by pattern"},
                    {"parameters", {
                        {"type", "object"},
                        {"properties", {
                            {"path", {{"type", "string"}, {"description", "Directory"}}},
                            {"pattern", {{"type", "string"}, {"description", "Regex"}, {"enum", nlohmann::ordered_json::array({"startWave", "endWave"})}}},
                            {"max_results", {{"type", "integer"}}},
                            {"flags", {{"type", "array"}}},
                            {"meta", {{"type", "object"}}},
                        }},
                        {"required", nlohmann::ordered_json::array({"path", "pattern"})},
                    }},
                }},
            },
        });

        ChatTemplateInput t1{};
        t1.tools = tools;
        t1.messages = nlohmann::ordered_json::array({
            {{"role", "system"}, {"content", "Be concise."}},
            {{"role", "user"}, {"content", "Find startWave."}},
        });
        auto r_t1 = eng.render(t1);
        REQUIRE(r_t1.ok());
        CHECK(r_t1.value().find("<tools>") != std::string::npos);
        CHECK(r_t1.value().find("<name>search_files</name>") != std::string::npos);
        CHECK(r_t1.value().ends_with("<|im_start|>assistant\n<think>"));

        const std::string generated_turn1 =
            "Let me search the repo.</think>\n"
            "<tool_call>\n<function=search_files>\n"
            "<parameter=path>\nC:\\repo\n</parameter>\n"
            "<parameter=pattern>\nstartWave\n</parameter>\n"
            "<parameter=max_results>\n10\n</parameter>\n"
            "<parameter=flags>\n[\"i\", \"g\"]\n</parameter>\n"
            "<parameter=meta>\n{\"depth\": 2}\n</parameter>\n"
            "</function>\n</tool_call>\n";

        ChatTemplateInput t2 = t1;
        t2.messages.push_back(nlohmann::ordered_json{
            {"role", "assistant"},
            {"reasoning_content", "Let me search the repo."},
            {"content", nullptr},
            {"tool_calls", nlohmann::ordered_json::array({
                {
                    {"id", "call_0"},
                    {"type", "function"},
                    {"function", {
                        {"name", "search_files"},
                        {"arguments", R"({"path":"C:\\repo","pattern":"startWave","max_results":10,"flags":["i","g"],"meta":{"depth":2}})"},
                    }},
                },
            })},
        });
        t2.messages.push_back(nlohmann::ordered_json{
            {"role", "tool"},
            {"tool_call_id", "call_0"},
            {"content", "game.js:42: function startWave() {"},
        });
        t2.messages.push_back(nlohmann::ordered_json{
            {"role", "tool"},
            {"tool_call_id", "call_1"},
            {"content", "game.js:99: startWave();"},
        });
        auto r_t2 = eng.render(t2);
        REQUIRE(r_t2.ok());
        // Exact multi-turn radix prefix continuity: Turn 1 prompt + generated Turn 1 MUST match Turn 2 byte-for-byte!
        const std::string expected_prefix = r_t1.value() + generated_turn1 + "<|im_end|>\n";
        CHECK(r_t2.value().rfind(expected_prefix, 0u) == 0u);
        CHECK(r_t2.value().find("<|im_start|>tool\n<tool_response>\ngame.js:42: function startWave() {\n</tool_response>\n<tool_response>\ngame.js:99: startWave();\n</tool_response>\n<|im_end|>\n") != std::string::npos);

        // Assistant turn with BOTH reasoning_content + visible prose + tool_calls AND reasoning_preserve="off"
        ChatTemplateInput t2_prose = t2;
        t2_prose.messages[2]["content"] = "\nSearching now.";
        auto r_prose = eng.render(t2_prose);
        REQUIRE(r_prose.ok());
        CHECK(r_prose.value().find("<think>Let me search the repo.</think>\nSearching now.\n<tool_call>\n") != std::string::npos);

        t2_prose.reasoning_preserve = "off";
        auto r_strip = eng.render(t2_prose);
        REQUIRE(r_strip.ok());
        CHECK(r_strip.value().find("Let me search the repo.") == std::string::npos);
        CHECK(r_strip.value().find("<think></think>\nSearching now.\n<tool_call>\n") != std::string::npos);
    }

    // 3. StreamingOutputParser: Cascade-3 XML tool calls across 1-byte, 3-byte, 7-byte, and bulk chunks!
    const nlohmann::ordered_json schema_tools = nlohmann::ordered_json::array({
        {
            {"type", "function"},
            {"function", {
                {"name", "search_files"},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"path", {{"type", "string"}}},
                        {"pattern", {{"type", "string"}}},
                        {"max_results", {{"type", "integer"}}},
                        {"threshold", {{"type", "number"}}},
                        {"case_sensitive", {{"type", "boolean"}}},
                        {"tags", {{"type", "array"}}},
                        {"opts", {{"type", "object"}}},
                        {"nullable_int", {{"type", nlohmann::ordered_json::array({"integer", "null"})}}},
                        {"anyof_str", {{"anyOf", nlohmann::ordered_json::array({{{"type", "string"}}, {{"type", "null"}}})}}},
                        {"oneof_bool", {{"oneOf", nlohmann::ordered_json::array({{{"type", "boolean"}}})}}},
                        {"unknown_type", {{"type", "custom_exotic"}}},
                    }},
                }},
            }},
        },
        // Non-object entry & missing/malformed name/parameters/properties entries to cover schema extractor branches
        42,
        {{"name", ""}},
        {{"name", 123}},
        {{"other", "no_name"}},
        {{"name", "bad_params"}, {"parameters", 99}},
        {{"name", "bad_props"}, {"parameters", {{"properties", 99}}}},
        {{"name", "missing_props"}, {"function", 123}, {"parameters", nlohmann::ordered_json::object()}},
        {{"name", "flat_tool"}, {"parameters", {{"properties", {
            {"n", {{"type", "integer"}}},
            {"bad", 99},
            {"bad_t", {{"type", 123}}},
            {"mix_t", {{"type", nlohmann::ordered_json::array({123, "string"})}}},
            {"mix_any", {{"anyOf", 123}, {"oneOf", nlohmann::ordered_json::array({123, {{"x", 1}}, {{"type", 456}}})}}},
        }}}}},
    });
    const auto schemas = extract_tool_param_schemas(schema_tools);
    REQUIRE(schemas != nullptr);
    CHECK(extract_tool_param_schemas(nlohmann::ordered_json::object()) == nullptr);
    CHECK(extract_tool_param_schemas(nlohmann::ordered_json::array()) == nullptr);
    CHECK(extract_tool_param_schemas(nlohmann::ordered_json::array({{{"name", ""}}})) == nullptr);
    {
        const auto zero_arg = extract_tool_param_schemas(nlohmann::ordered_json::array({{{"name", "no_props"}}}));
        REQUIRE(zero_arg != nullptr);
        CHECK(zero_arg->count("no_props") == 1u);
        CHECK(zero_arg->at("no_props").empty());
    }

    auto run_parser_chunks = [](OutputParserConfig cfg, std::string_view text, size_t step) {
        StreamingOutputParser p(cfg);
        struct Out {
            std::string                reasoning;
            std::string                content;
            std::vector<ToolCallDelta> calls;
        } res;
        for (size_t i = 0u; i < text.size(); i += step) {
            const size_t n = std::min(step, text.size() - i);
            for (const auto& d : p.feed(text.substr(i, n))) {
                if (d.kind == DeltaKind::Reasoning) res.reasoning += d.text;
                else if (d.kind == DeltaKind::Content) res.content += d.text;
                else if (d.kind == DeltaKind::ToolCall) res.calls.push_back(d.tool_call);
            }
        }
        for (const auto& d : p.finish()) {
            if (d.kind == DeltaKind::Reasoning) res.reasoning += d.text;
            else if (d.kind == DeltaKind::Content) res.content += d.text;
            else if (d.kind == DeltaKind::ToolCall) res.calls.push_back(d.tool_call);
        }
        return res;
    };

    // 3a. Exact live CT 121 Cascade-3 output + typed schema coercion + zero content leakage across chunk sizes!
    {
        const std::string live_output =
            "The user wants me to search for startWave.</think>\n"
            "<tool_call>\n"
            "<function=search_files>\n"
            "<parameter=path>\n"
            "C:\\Users\\Chris\\Documents\\LLM Output\\zombie-wave-survival\n"
            "</parameter>\n"
            "<parameter=pattern>\n"
            "[0-9]+\n"
            "</parameter>\n"
            "<parameter=max_results>\n"
            "-25\n"
            "</parameter>\n"
            "<parameter=threshold>\n"
            "0.75\n"
            "</parameter>\n"
            "<parameter=case_sensitive>\n"
            "True\n"
            "</parameter>\n"
            "<parameter=tags>\n"
            "[\"js\",\"wave\"]\n"
            "</parameter>\n"
            "<parameter=opts>\n"
            "{\"follow\":false}\n"
            "</parameter>\n"
            "<parameter=nullable_int>\n"
            "null\n"
            "</parameter>\n"
            "<parameter=anyof_str>\n"
            "42\n"
            "</parameter>\n"
            "<parameter=oneof_bool>\n"
            "FALSE\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>\n";

        OutputParserConfig cfg{};
        cfg.format                    = ParserFormat::GenericThink;
        cfg.start_in_think            = true;
        cfg.allow_bare_xml_tool_calls = true;
        cfg.tool_param_schemas        = schemas;

        for (size_t step : {size_t{1}, size_t{3}, size_t{7}, live_output.size()}) {
            const auto out = run_parser_chunks(cfg, live_output, step);
            CHECK(out.reasoning == "The user wants me to search for startWave.");
            CHECK(out.content.empty());
            REQUIRE(out.calls.size() == 1u);
            CHECK(out.calls[0].index == 0u);
            CHECK(out.calls[0].id == "call_0");
            CHECK(out.calls[0].name == "search_files");
            const auto args = nlohmann::ordered_json::parse(out.calls[0].arguments);
            CHECK(args["path"] == "C:\\Users\\Chris\\Documents\\LLM Output\\zombie-wave-survival");
            CHECK(args["pattern"].is_string());
            CHECK(args["pattern"] == "[0-9]+"); // Schema=string MUST NOT parse "[0-9]+" as array!
            CHECK(args["max_results"].is_number_integer());
            CHECK(args["max_results"] == -25);
            CHECK(args["threshold"].is_number());
            CHECK(args["threshold"] == doctest::Approx(0.75));
            CHECK(args["case_sensitive"].is_boolean());
            CHECK(args["case_sensitive"] == true);
            CHECK(args["tags"].is_array());
            CHECK(args["tags"].size() == 2u);
            CHECK(args["opts"].is_object());
            CHECK(args["opts"]["follow"] == false);
            CHECK(args["nullable_int"].is_null());
            CHECK(args["anyof_str"].is_string());
            CHECK(args["anyof_str"] == "42");
            CHECK(args["oneof_bool"] == false);
        }
    }

    // 3b. Multi-line code patch preserving indentation, internal newlines, blank lines, raw XML entities,
    //     and embedded literal </parameter>, </function>, </tool_call> strings!
    {
        const std::string code_call =
            "<tool_call>\n"
            "<function=edit_file>\n"
            "<parameter=old_code>\r\n"
            "    if (a < b && c > d) {\n"
            "        const char* p = \"&amp; </parameter>\";\n"
            "        const char* f = \"</function>\";\n"
            "        const char* t = \"</tool_call>\";\n"
            "    }\n\r\n"
            "</parameter>\n"
            "<parameter=empty_str>\n\n</parameter>\n"
            "<parameter=untyped_num>\n0\n</parameter>\n"
            "</function>\n"
            "</tool_call>\n";
        OutputParserConfig cfg{};
        cfg.format                    = ParserFormat::GenericThink;
        cfg.allow_bare_xml_tool_calls = true;
        for (size_t step : {size_t{1}, size_t{5}, code_call.size()}) {
            const auto out = run_parser_chunks(cfg, code_call, step);
            CHECK(out.content.empty());
            REQUIRE(out.calls.size() == 1u);
            const auto args = nlohmann::ordered_json::parse(out.calls[0].arguments);
            CHECK(args["old_code"] ==
                  "    if (a < b && c > d) {\n"
                  "        const char* p = \"&amp; </parameter>\";\n"
                  "        const char* f = \"</function>\";\n"
                  "        const char* t = \"</tool_call>\";\n"
                  "    }\n");
            REQUIRE(args.contains("empty_str"));
            CHECK(args["empty_str"] == "");
            REQUIRE(args.contains("untyped_num"));
            CHECK(args["untyped_num"] == 0);
        }
    }

    // 3c. Exact Chris bug report bare/unclosed snippet + bare with orphan </tool_call> + consecutive calls + prose
    {
        OutputParserConfig cfg{};
        cfg.format                    = ParserFormat::GenericThink;
        cfg.allow_bare_xml_tool_calls = true;
        cfg.tool_param_schemas        = schemas;

        // Exact Chris snippet (no <tool_call>, no </function>, no </tool_call>)
        const std::string chris_snippet =
            "<function=search_files>\n"
            "<parameter=path>\n"
            "C:\\Users\\Chris\\Documents\\LLM Output\\zombie-wave-survival\n"
            "</parameter>\n"
            "<parameter=pattern>\n"
            "function startWave\n"
            "</parameter>\n";
        for (size_t step : {size_t{1}, chris_snippet.size()}) {
            const auto out = run_parser_chunks(cfg, chris_snippet, step);
            CHECK(out.content.empty());
            REQUIRE(out.calls.size() == 1u);
            CHECK(out.calls[0].name == "search_files");
            const auto args = nlohmann::ordered_json::parse(out.calls[0].arguments);
            CHECK(args["path"] == "C:\\Users\\Chris\\Documents\\LLM Output\\zombie-wave-survival");
            CHECK(args["pattern"] == "function startWave");
        }

        // Bare call with embedded </function> inside parameter + orphan </tool_call> + second call
        const std::string bare_multi =
            "Checking files.\n"
            "<function=search_files>\n"
            "<parameter=path>\n/src\n</parameter>\n"
            "<parameter=pattern>\n</function> marker\n</parameter>\n"
            "</function>\n</tool_call>\n"
            "<tool_call>\n<function=flat_tool>\n<parameter=n>\n7\n</parameter>\n</function>\n</tool_call>\n";
        for (size_t step : {size_t{1}, size_t{4}, bare_multi.size()}) {
            const auto out = run_parser_chunks(cfg, bare_multi, step);
            CHECK(out.content == "Checking files.\n");
            REQUIRE(out.calls.size() == 2u);
            CHECK(out.calls[0].index == 0u);
            CHECK(out.calls[0].name == "search_files");
            CHECK(nlohmann::ordered_json::parse(out.calls[0].arguments)["pattern"] == "</function> marker");
            CHECK(out.calls[1].index == 1u);
            CHECK(out.calls[1].id == "call_1");
            CHECK(out.calls[1].name == "flat_tool");
            CHECK(nlohmann::ordered_json::parse(out.calls[1].arguments)["n"] == 7);
        }

        // Bare call followed by normal text (not orphan </tool_call>)
        const auto bare_then_text = run_parser_chunks(
            cfg, "<function=search_files><parameter=path>a</parameter></function>\nDone.", 1u);
        REQUIRE(bare_then_text.calls.size() == 1u);
        CHECK(bare_then_text.content == "\nDone.");

        // Multiple <function=...> inside one <tool_call> + truncated unclosed parameters + invalid type fallbacks
        const std::string edge_xml =
            "<tool_call>\n"
            "<function=search_files>\n"
            "<parameter=max_results></parameter>\n"
            "<parameter=max_results>\nnot_int\n</parameter>\n"
            "<parameter=max_results>\n-\n</parameter>\n"
            "<parameter=max_results>\n12x\n</parameter>\n"
            "<parameter=max_results>\n0\n</parameter>\n"
            "<parameter=threshold>\nbad_num\n</parameter>\n"
            "<parameter=case_sensitive>\ntrue\n</parameter>\n"
            "<parameter=case_sensitive>\nTRUE\n</parameter>\n"
            "<parameter=case_sensitive>\nfalse\n</parameter>\n"
            "<parameter=case_sensitive>\nFalse\n</parameter>\n"
            "<parameter=case_sensitive>\nmaybe\n</parameter>\n"
            "<parameter=nullable_int>\nNone\n</parameter>\n"
            "<parameter=nullable_int>\n11\n</parameter>\n"
            "<parameter=tags></parameter>\n"
            "<parameter=tags>plain</parameter>\n"
            "<parameter=tags>\n[broken\n</parameter>\n"
            "<parameter=opts></parameter>\n"
            "<parameter=opts>plain</parameter>\n"
            "<parameter=opts>\n{broken\n</parameter>\n"
            "<parameter=></parameter>\n"
            "<parameter=bad<k>\nx\n</parameter>\n"
            "<parameter=bad\rk>\nx\n</parameter>\n"
            "<parameter=bad\nname>\nx\n</parameter>\n"
            "<parameter=extra_unlisted>\n123\n</parameter>\n"
            "<parameter=pattern>\nunclosed_1\n"
            "<parameter=path>\nunclosed_2"
            "</function>\n"
            "<function=><parameter=a>1</parameter></function>\n"
            "<function=bad\nfn><parameter=a>1</parameter></function>\n"
            "<function=unknown_fn>\n<parameter=k>v</parameter></function>\n"
            "<function=flat_tool>\n<parameter=n>9</parameter></function>\n"
            "</tool_call>";
        const auto out_edge = run_parser_chunks(cfg, edge_xml, 3u);
        REQUIRE(out_edge.calls.size() == 3u);
        const auto a0 = nlohmann::ordered_json::parse(out_edge.calls[0].arguments);
        CHECK(a0["max_results"] == 0);
        CHECK(a0["threshold"] == "bad_num");
        CHECK(a0["case_sensitive"] == "maybe");
        CHECK(a0["nullable_int"] == 11);
        CHECK(a0["tags"] == "[broken");
        CHECK(a0["opts"] == "{broken");
        CHECK(a0["extra_unlisted"] == 123);
        CHECK(a0["pattern"] == "unclosed_1");
        CHECK(a0["path"] == "unclosed_2");
        CHECK(out_edge.calls[1].name == "unknown_fn");
        CHECK(out_edge.calls[2].name == "flat_tool");
        CHECK(nlohmann::ordered_json::parse(out_edge.calls[2].arguments)["n"] == 9);

        // Empty <tool_call>, non-object JSON <tool_call>, param-without-> before </tool_call>, param directly before </tool_call>,
        // and Muse ATEM trailing partial tag inside Tool body on finish()
        CHECK(run_parser_chunks(cfg, "<tool_call>   </tool_call>", 2u).calls.empty());
        CHECK(run_parser_chunks(cfg, "<tool_call>[1, 2]</tool_call>", 2u).calls.empty());
        CHECK(run_parser_chunks(cfg, "<tool_call><function=search_files><parameter=no_gt</tool_call>", 1u).calls.size() == 1u);
        CHECK(run_parser_chunks(cfg, "<tool_call><function=search_files><parameter=path>x</parameter></tool_call>", 1u).calls.size() == 1u);
        CHECK(run_parser_chunks(cfg, "<tool_call><function=search_files><parameter=path>x</parameter></function><tool_call><function=flat_tool></function></tool_call>", 3u).calls.size() == 2u);
        {
            StreamingOutputParser p_atem_tail(OutputParserConfig{ParserFormat::MuseAtem});
            (void)p_atem_tail.feed(" to=tool<|message|>{\"a\":1}<|e");
            CHECK(p_atem_tail.finish().empty());
        }

        // Unclosed <function= without `>` and unclosed <parameter= without `>` fall back cleanly
        const auto bad_fn = run_parser_chunks(cfg, "<function=truncated_no_gt", 1u);
        CHECK(bad_fn.calls.empty());
        CHECK(bad_fn.content == "<function=truncated_no_gt");

        const auto bad_param = run_parser_chunks(cfg, "<tool_call><function=search_files><parameter=no_gt</function></tool_call>", 1u);
        REQUIRE(bad_param.calls.size() == 1u);
        CHECK(bad_param.calls[0].arguments == "{}");

        // Fallback to first </parameter> and first </function> when followed by trailing garbage
        const auto garbled = run_parser_chunks(
            cfg, "<tool_call><function=search_files><parameter=path>p</parameter>junk</function>morejunk</tool_call>", 5u);
        REQUIRE(garbled.calls.size() == 1u);
        CHECK(nlohmann::ordered_json::parse(garbled.calls[0].arguments)["path"] == "p");

        // Whitespace preservation: >64 spaces flushed & <64 spaces preserved when 0 tool calls & <think> flushes ws
        const std::string big_ws(70u, ' ');
        CHECK(run_parser_chunks(cfg, big_ws + "hi", 3u).content == big_ws + "hi");
        CHECK(run_parser_chunks(cfg, "   ", 1u).content == "   ");
        const auto ws_before_think = run_parser_chunks(cfg, " \n<think>t</think>\nAns", 1u);
        CHECK(ws_before_think.reasoning == "t");
        CHECK(ws_before_think.content == " \n\nAns");
        // Trailing partial tag after tool call (think_buf_ non-empty at finish) flushes pending ws + trailing text
        const auto trail_lt = run_parser_chunks(cfg, "<tool_call><function=flat_tool></function></tool_call>\n<", 1u);
        REQUIRE(trail_lt.calls.size() == 1u);
        CHECK(trail_lt.content == "\n<");
    }

    // 3d. tool_choice="none" (suppress_tool_calls=true) in GenericThink & MuseAtem + reset()
    {
        OutputParserConfig cfg{};
        cfg.format              = ParserFormat::GenericThink;
        cfg.suppress_tool_calls = true;
        StreamingOutputParser p(cfg);
        auto d1 = p.feed("<think>r</think>\n<tool_call><function=search_files></function></tool_call>");
        auto d2 = p.finish();
        CHECK(p.tool_calls_emitted() == 0u);
        std::string content;
        for (const auto& d : d1) if (d.kind == DeltaKind::Content) content += d.text;
        for (const auto& d : d2) if (d.kind == DeltaKind::Content) content += d.text;
        CHECK(content.find("<tool_call>") != std::string::npos);
        p.reset();
        CHECK(p.tool_calls_emitted() == 0u);

        OutputParserConfig acfg{};
        acfg.format              = ParserFormat::MuseAtem;
        acfg.suppress_tool_calls = true;
        const auto aout = run_parser_chunks(acfg, " to=tool<|message|>plain text<|eot|>", 2u);
        CHECK(aout.calls.empty());
        CHECK(aout.content == "plain text");
    }

    // 4. Protocol tool_choice parsing (OpenAI Chat, Anthropic Messages, OpenAI Responses),
    //    Responses `function_call` input item, and format_openai_chat_json content:null on pure tool calls!
    {
        RuntimeConfigSnapshot defs{};
        // OpenAI Chat: object function tool_choice, required, any, none, auto
        auto c_fn = parse_openai_chat_request({
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
            {"tool_choice", {{"type", "function"}, {"function", {{"name", "search_files"}}}}},
        }, defs, "m");
        REQUIRE(c_fn.ok());
        CHECK(c_fn.value().tool_choice == "function");
        CHECK(c_fn.value().tool_choice_name == "search_files");

        auto c_req = parse_openai_chat_request({
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
            {"tool_choice", "any"},
        }, defs, "m");
        REQUIRE(c_req.ok());
        CHECK(c_req.value().tool_choice == "required");

        // Defensive malformed / edge tool_choice inputs (empty string, integer, object required/unknown/missing-name)
        for (const auto& [tc_edge, exp_tc] : std::vector<std::pair<nlohmann::json, std::string>>{
                 {"", "auto"},
                 {123, "auto"},
                 {{{"type", "required"}}, "required"},
                 {{{"type", "unknown"}}, "auto"},
                 {{{"type", "function"}}, "auto"},
                 {{{"type", "function"}, {"function", 123}}, "auto"},
                 {{{"type", "function"}, {"function", {{"name", 123}}}}, "auto"},
                 {{{"type", "function"}, {"name", 123}}, "auto"},
                 {{{"type", "function"}, {"function", nlohmann::json::object()}}, "auto"},
             }) {
            auto ce = parse_openai_chat_request({
                {"messages", {{{"role", "user"}, {"content", "hi"}}}},
                {"tool_choice", tc_edge},
            }, defs, "m");
            REQUIRE(ce.ok());
            CHECK(ce.value().tool_choice == exp_tc);
        }

        // Anthropic Messages: tool_choice object variants (auto, none, any, tool)
        for (const auto& [tc_json, exp_mode, exp_name] : std::vector<std::tuple<nlohmann::json, std::string, std::string>>{
                 {{{"type", "auto"}}, "auto", ""},
                 {{{"type", "none"}}, "none", ""},
                 {{{"type", "any"}}, "required", ""},
                 {{{"type", "tool"}, {"name", "search_files"}}, "function", "search_files"},
             }) {
            auto ar = parse_anthropic_messages_request({
                {"messages", {{{"role", "user"}, {"content", "hi"}}}},
                {"tool_choice", tc_json},
            }, defs, "m");
            REQUIRE(ar.ok());
            CHECK(ar.value().tool_choice == exp_mode);
            CHECK(ar.value().tool_choice_name == exp_name);
        }

        // OpenAI Responses: tool_choice object + function_call input item
        auto rr = parse_openai_responses_request({
            {"input", nlohmann::json::array({
                {{"type", "message"}, {"role", "user"}, {"content", "find it"}},
                {{"type", "function_call"}, {"call_id", "call_0"}, {"name", "search_files"}, {"arguments", R"({"path":"/a"})"}},
                {{"type", "function_call_output"}, {"call_id", "call_0"}, {"output", "found"}},
            })},
            {"tool_choice", {{"type", "function"}, {"name", "search_files"}}},
        }, defs, "m");
        REQUIRE(rr.ok());
        CHECK(rr.value().tool_choice == "function");
        CHECK(rr.value().tool_choice_name == "search_files");
        REQUIRE(rr.value().chat_input.messages.size() == 3u);
        CHECK(rr.value().chat_input.messages[1]["role"] == "assistant");
        CHECK(rr.value().chat_input.messages[1]["tool_calls"][0]["function"]["name"] == "search_files");

        // format_openai_chat_json emits content:null when tool_calls non-empty and content empty
        InferenceResult pure_tc{};
        pure_tc.request_id    = "req_tc";
        pure_tc.model         = "cascade-3";
        pure_tc.finish_reason = "tool_calls";
        pure_tc.tool_calls.push_back(ToolCallDelta{0u, "call_0", "search_files", R"({"path":"/a"})"});
        const auto j_tc = format_openai_chat_json(pure_tc);
        CHECK(j_tc["choices"][0]["message"]["content"].is_null());
        CHECK(j_tc["choices"][0]["finish_reason"] == "tool_calls");
        REQUIRE(j_tc["choices"][0]["message"]["tool_calls"].size() == 1u);

        // Non-UTF8 byte-fallback tokens in logprobs / SSE MUST serialize cleanly with U+FFFD replacement (zero HTTP 500 throw)
        InferenceResult lp_res{};
        lp_res.request_id    = "req_lp_utf8";
        lp_res.model         = "cascade-3";
        lp_res.content       = "ok";
        lp_res.finish_reason = "stop";
        TokenLogprobEntry tlp{};
        tlp.token   = "ok";
        tlp.logprob = -0.1f;
        tlp.top_alternatives.emplace_back(std::string("\x80\xff", 2u), -1.5f);
        lp_res.logprobs.push_back(std::move(tlp));
        const auto j_lp_chat = format_openai_chat_json(lp_res);
        const std::string sse_data = format_sse_data(j_lp_chat);
        CHECK(sse_data.find("data: ") == 0u);
        const std::string sse_ev = format_sse_event("response.completed", j_lp_chat);
        CHECK(sse_ev.find("event: response.completed\ndata: ") == 0u);
        const auto parsed_back = nlohmann::json::parse(
            j_lp_chat.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
        CHECK(parsed_back["choices"][0]["logprobs"]["content"][0]["top_logprobs"][0]["token"] == "\xEF\xBF\xBD\xEF\xBF\xBD");
    }
}

TEST_CASE("M2 Audit Lane E (H7): surrogate & out-of-range XML entities decode to U+FFFD without throwing") {
    // 1. H7: UTF-16 surrogate & out-of-range numeric XML entities MUST decode to U+FFFD and NEVER throw!
    {
        CHECK(unescape_xml_entities("&#xD800;") == "\xEF\xBF\xBD");
        CHECK(unescape_xml_entities("&#xD83D;") == "\xEF\xBF\xBD");
        CHECK(unescape_xml_entities("&#xDFFF;") == "\xEF\xBF\xBD");
        CHECK(unescape_xml_entities("&#55296;") == "\xEF\xBF\xBD");
        CHECK(unescape_xml_entities("&#57343;") == "\xEF\xBF\xBD");
        CHECK(unescape_xml_entities("&#x110000;") == "\xEF\xBF\xBD");
        CHECK(unescape_xml_entities("&#x100000000;") == "\xEF\xBF\xBD");
        CHECK(unescape_xml_entities("&#9999999999;") == "\xEF\xBF\xBD");

        const std::string atem_surrogate =
            " to=write_file<|message|>"
            "<atem:function_calls>"
            "<atem:invoke name=\"write_file\">"
            "<atem:parameter name=\"text\">hi &#xD800; mid &#xD83D; end &#x110000;</atem:parameter>"
            "</atem:invoke>"
            "</atem:function_calls><|eom|>";
        StreamingOutputParser p(OutputParserConfig{ParserFormat::MuseAtem});
        std::vector<OutputDelta> deltas;
        REQUIRE_NOTHROW(deltas = p.feed(atem_surrogate));
        auto tail = p.finish();
        deltas.insert(deltas.end(), tail.begin(), tail.end());
        REQUIRE(deltas.size() == 1u);
        CHECK(deltas[0].kind == DeltaKind::ToolCall);
        CHECK(deltas[0].tool_call.name == "write_file");
        const auto args = nlohmann::ordered_json::parse(deltas[0].tool_call.arguments);
        CHECK(args["text"] == "hi \xEF\xBF\xBD mid \xEF\xBF\xBD end \xEF\xBF\xBD");

        // Also guard raw invalid UTF-8 bytes fed directly into ATEM & XML tool arguments (zero throw!)
        const std::string atem_raw_bad =
            std::string(" to=echo<|message|><atem:function_calls><atem:invoke name=\"echo\">"
                        "<atem:parameter name=\"raw\">a\x80\xFF""b</atem:parameter>"
                        "</atem:invoke></atem:function_calls><|eom|>");
        StreamingOutputParser p_raw(OutputParserConfig{ParserFormat::MuseAtem});
        std::vector<OutputDelta> raw_deltas;
        REQUIRE_NOTHROW(raw_deltas = p_raw.feed(atem_raw_bad));
        REQUIRE(raw_deltas.size() == 1u);
        CHECK(nlohmann::ordered_json::parse(raw_deltas[0].tool_call.arguments)["raw"] == "a\xEF\xBF\xBD\xEF\xBF\xBD""b");

        const std::string xml_raw_bad =
            std::string("<tool_call><function=echo><parameter=raw>a\x80\xFF""b</parameter></function></tool_call>");
        StreamingOutputParser p_xraw(OutputParserConfig{ParserFormat::GenericThink});
        std::vector<OutputDelta> xraw_deltas;
        REQUIRE_NOTHROW(xraw_deltas = p_xraw.feed(xml_raw_bad));
        REQUIRE(xraw_deltas.size() == 1u);
        CHECK(nlohmann::ordered_json::parse(xraw_deltas[0].tool_call.arguments)["raw"] == "a\xEF\xBF\xBD\xEF\xBF\xBD""b");
    }
}

TEST_CASE("M2 Audit Lane E (M2): XML tool nesting literal </parameter></function> & declared-tool bare <function=> guard") {
    // 2. M2: XML tool call nesting (`</parameter>\n</function>` inside write_file) & bare prose `<function=example>`
    {
        const nlohmann::ordered_json tools = nlohmann::ordered_json::array({
            {
                {"type", "function"},
                {"function", {
                    {"name", "search_files"},
                    {"parameters", {{"type", "object"}, {"properties", {
                        {"path", {{"type", "string"}}},
                        {"pattern", {{"type", "string"}}},
                    }}}},
                }},
            },
            {
                {"type", "function"},
                {"function", {
                    {"name", "write_file"},
                    {"parameters", {{"type", "object"}, {"properties", {
                        {"path", {{"type", "string"}}},
                        {"content", {{"type", "string"}}},
                        {"mode", {{"type", "string"}}},
                    }}}},
                }},
            },
        });
        const auto schemas = extract_tool_param_schemas(tools);
        REQUIRE(schemas != nullptr);

        auto run_chunks = [](OutputParserConfig cfg, std::string_view text, size_t step) {
            StreamingOutputParser p(cfg);
            struct Out {
                std::string                reasoning;
                std::string                content;
                std::vector<ToolCallDelta> calls;
            } res;
            for (size_t i = 0u; i < text.size(); i += step) {
                const size_t n = std::min(step, text.size() - i);
                for (const auto& d : p.feed(text.substr(i, n))) {
                    if (d.kind == DeltaKind::Reasoning) res.reasoning += d.text;
                    else if (d.kind == DeltaKind::Content) res.content += d.text;
                    else if (d.kind == DeltaKind::ToolCall) res.calls.push_back(d.tool_call);
                }
            }
            for (const auto& d : p.finish()) {
                if (d.kind == DeltaKind::Reasoning) res.reasoning += d.text;
                else if (d.kind == DeltaKind::Content) res.content += d.text;
                else if (d.kind == DeltaKind::ToolCall) res.calls.push_back(d.tool_call);
            }
            return res;
        };

        OutputParserConfig cfg{};
        cfg.format                    = ParserFormat::GenericThink;
        cfg.allow_bare_xml_tool_calls = true;
        cfg.tool_param_schemas        = schemas;

        // 2a-i. write_file containing literal `</parameter>\n</function>` + trailing code + second parameter
        const std::string literal_close_call =
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>\n"
            "parser.cpp\n"
            "</parameter>\n"
            "<parameter=content>\n"
            "// parser snippet:\n"
            "</parameter>\n"
            "</function>\n"
            "const int x = 42;\n"
            "</parameter>\n"
            "<parameter=mode>\n"
            "overwrite\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>\n";
        for (size_t step : {size_t{1}, size_t{3}, size_t{7}, literal_close_call.size()}) {
            const auto out = run_chunks(cfg, literal_close_call, step);
            CHECK(out.content.empty());
            REQUIRE(out.calls.size() == 1u);
            CHECK(out.calls[0].name == "write_file");
            const auto args = nlohmann::ordered_json::parse(out.calls[0].arguments);
            CHECK(args["path"] == "parser.cpp");
            CHECK(args["content"] == "// parser snippet:\n</parameter>\n</function>\nconst int x = 42;");
            CHECK(args["mode"] == "overwrite");
        }

        // 2a-ii. write_file whose ENTIRE content is literal `</parameter>\n</function>` at end of function
        const std::string exact_close_call =
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=content>\n"
            "</parameter>\n"
            "</function>\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>\n";
        for (size_t step : {size_t{1}, size_t{5}, exact_close_call.size()}) {
            const auto out = run_chunks(cfg, exact_close_call, step);
            CHECK(out.content.empty());
            REQUIRE(out.calls.size() == 1u);
            const auto args = nlohmann::ordered_json::parse(out.calls[0].arguments);
            CHECK(args["content"] == "</parameter>\n</function>");
        }

        // 2a-iii. write_file containing a FULL nested `<tool_call><function=search_files><parameter=path>...</parameter></function></tool_call>` example
        const std::string nested_example_call =
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>\n"
            "docs/example.md\n"
            "</parameter>\n"
            "<parameter=content>\n"
            "Example:\n"
            "<tool_call>\n"
            "<function=search_files>\n"
            "<parameter=path>\n"
            "/tmp\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "End.\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>\n";
        const std::string expected_nested_content =
            "Example:\n"
            "<tool_call>\n"
            "<function=search_files>\n"
            "<parameter=path>\n"
            "/tmp\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>\n"
            "End.";
        for (size_t step : {size_t{1}, size_t{3}, size_t{7}, nested_example_call.size()}) {
            const auto out = run_chunks(cfg, nested_example_call, step);
            CHECK(out.content.empty());
            REQUIRE(out.calls.size() == 1u);
            CHECK(out.calls[0].name == "write_file");
            const auto args = nlohmann::ordered_json::parse(out.calls[0].arguments);
            CHECK(args["path"] == "docs/example.md");
            CHECK(args["content"] == expected_nested_content);
        }

        // 2a-iv. Bare `<function=write_file>` containing a nested `<function=search_files>...</function>` example
        const std::string bare_nested =
            "<function=write_file>\n"
            "<parameter=content>\n"
            "<function=search_files>\n"
            "<parameter=path>\n/src\n</parameter>\n"
            "</function>\n"
            "</parameter>\n"
            "</function>\nDone.";
        for (size_t step : {size_t{1}, size_t{4}, bare_nested.size()}) {
            const auto out = run_chunks(cfg, bare_nested, step);
            CHECK(out.content == "\nDone.");
            REQUIRE(out.calls.size() == 1u);
            CHECK(out.calls[0].name == "write_file");
            const auto args = nlohmann::ordered_json::parse(out.calls[0].arguments);
            CHECK(args["content"] == "<function=search_files>\n<parameter=path>\n/src\n</parameter>\n</function>");
        }

        // 2a-iv-b. Wrapped `<tool_call><function=write_file>` containing literal `</parameter>\n</function>` followed by non-boundary text
        const std::string wrapped_literal_close =
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=content>\n"
            "abc</parameter>\n</function>def\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>\nTail.";
        for (size_t step : {size_t{1}, size_t{3}, size_t{7}, wrapped_literal_close.size()}) {
            const auto out = run_chunks(cfg, wrapped_literal_close, step);
            CHECK(out.content == "\nTail.");
            REQUIRE(out.calls.size() == 1u);
            CHECK(out.calls[0].name == "write_file");
            const auto args = nlohmann::ordered_json::parse(out.calls[0].arguments);
            CHECK(args["content"] == "abc</parameter>\n</function>def");
        }

        // 2a-v. Missing `</parameter>` inside `<tool_call>` before `</function></tool_call>` must NOT swallow later text!
        const std::string unclosed_param_call =
            "<tool_call>\n<function=search_files>\n<parameter=path>\n/tmp\n</function>\n</tool_call>\nAfter text.";
        for (size_t step : {size_t{1}, size_t{4}, unclosed_param_call.size()}) {
            const auto out = run_chunks(cfg, unclosed_param_call, step);
            CHECK(out.content == "\nAfter text.");
            REQUIRE(out.calls.size() == 1u);
            CHECK(out.calls[0].name == "search_files");
            CHECK(nlohmann::ordered_json::parse(out.calls[0].arguments)["path"] == "/tmp");
        }

        // 2a-vi. Unclosed literal `<function=example>` inside `<parameter=content>` + unclosed first param before closed second param
        {
            const std::string unclosed_fn_in_param =
                "<tool_call>\n<function=write_file>\n<parameter=content>\n"
                "Syntax: </function>\n<function=example> without close\n"
                "</parameter>\n</function>\n</tool_call>\n";
            const auto out = run_chunks(cfg, unclosed_fn_in_param, 3u);
            CHECK(out.content.empty());
            REQUIRE(out.calls.size() == 1u);
            CHECK(nlohmann::ordered_json::parse(out.calls[0].arguments)["content"] ==
                  "Syntax: </function>\n<function=example> without close");

            const std::string unclosed_then_closed_param =
                "<tool_call>\n<function=search_files>\n"
                "<parameter=pattern>\nfirst_unclosed\n"
                "<parameter=path>\n/closed_second\n</parameter>\n"
                "</function>\n</tool_call>\n";
            const auto out2 = run_chunks(cfg, unclosed_then_closed_param, 3u);
            REQUIRE(out2.calls.size() == 1u);
            const auto a2 = nlohmann::ordered_json::parse(out2.calls[0].arguments);
            CHECK(a2["pattern"] == "first_unclosed");
            CHECK(a2["path"] == "/closed_second");

            // Bare call ending with `</parameter></tool_call>` (no `</function>`) + invalid quote/space idents
            const auto out3 = run_chunks(
                cfg,
                "<function=search_files><parameter=bad\"k>x</parameter><parameter=bad'k>x</parameter>"
                "<parameter=bad k>x</parameter><parameter=path>/ok</parameter></tool_call>",
                5u);
            REQUIRE(out3.calls.size() == 1u);
            CHECK(nlohmann::ordered_json::parse(out3.calls[0].arguments)["path"] == "/ok");

            const auto out4 = run_chunks(
                cfg,
                "<function=search_files><parameter=path>/a</parameter></tool_call><tool_call><function=search_files><parameter=path>/b</parameter></function></tool_call>",
                7u);
            CHECK(out4.calls.size() >= 1u);

            const auto out5 = run_chunks(
                cfg,
                "<function=search_files><parameter=path>/a</parameter></tool_call><function=search_files><parameter=path>/b</parameter></function>",
                7u);
            CHECK(out5.calls.size() >= 1u);

            const auto out6 = run_chunks(
                cfg,
                "<function=search_files><parameter=path>literal </parameter></tool_call> still inside</parameter></function>",
                5u);
            REQUIRE(out6.calls.size() == 1u);
            CHECK(nlohmann::ordered_json::parse(out6.calls[0].arguments)["path"] ==
                  "literal </parameter></tool_call> still inside");
        }

        // 2b. Prose mentioning undeclared `<function=example>` MUST stay plain Content, while declared `<function=search_files>` parses as ToolCall!
        const std::string prose_only =
            "To invoke a tool, write <function=example> followed by parameters.";
        for (size_t step : {size_t{1}, size_t{3}, size_t{7}, prose_only.size()}) {
            const auto out = run_chunks(cfg, prose_only, step);
            CHECK(out.calls.empty());
            CHECK(out.content == prose_only);
        }

        const std::string prose_and_real_bare =
            "<think>plan</think>\nUse <function=example> as syntax, or run:\n"
            "<function=search_files>\n<parameter=path>\n/repo\n</parameter>\n</function>\n";
        for (size_t step : {size_t{1}, size_t{3}, prose_and_real_bare.size()}) {
            const auto out = run_chunks(cfg, prose_and_real_bare, step);
            CHECK(out.reasoning == "plan");
            CHECK(out.content == "\nUse <function=example> as syntax, or run:\n");
            REQUIRE(out.calls.size() == 1u);
            CHECK(out.calls[0].name == "search_files");
            CHECK(nlohmann::ordered_json::parse(out.calls[0].arguments)["path"] == "/repo");
        }

        // Undeclared bare `<function=example>` right after `</think>\n` preserves leading newline as Content!
        const auto prose_after_think = run_chunks(cfg, "<think>r</think>\n<function=example> ok", 1u);
        CHECK(prose_after_think.calls.empty());
        CHECK(prose_after_think.reasoning == "r");
        CHECK(prose_after_think.content == "\n<function=example> ok");

        // Unclosed `<function=foo\n<think>r</think>` and >128-byte `<function=...` fall back to plain Content
        const auto unclosed_then_think = run_chunks(cfg, "<function=bad\n<think>hi</think>end", 1u);
        CHECK(unclosed_then_think.calls.empty());
        CHECK(unclosed_then_think.reasoning == "hi");
        CHECK(unclosed_then_think.content == "<function=bad\nend");

        const std::string long_bare = "<function=" + std::string(140u, 'a') + " tail";
        const auto long_out = run_chunks(cfg, long_bare, 5u);
        CHECK(long_out.calls.empty());
        CHECK(long_out.content == long_bare);
    }
}

TEST_CASE("M2 Audit Lane E (L1): protocol JSON wrong types in tool_choice.type & arguments return InvalidArgument") {
    // 3. L1: Wrong JSON types in `tool_choice.type`, `arguments`, etc. MUST return InvalidArgument (HTTP 400) with ZERO exceptions!
    {
        RuntimeConfigSnapshot defs{};
        const std::vector<nlohmann::json> bad_types = {
            5,
            true,
            nlohmann::json::array({"function"}),
            nlohmann::json::object({{"k", "v"}}),
            nullptr,
        };

        for (const auto& bad : bad_types) {
            // OpenAI Chat: tool_choice.type
            std::optional<core::Result<InferenceRequest>> r_chat;
            REQUIRE_NOTHROW(r_chat.emplace(parse_openai_chat_request({
                {"messages", {{{"role", "user"}, {"content", "hi"}}}},
                {"tool_choice", {{"type", bad}}},
            }, defs, "m")));
            CHECK_FALSE(r_chat->ok());
            CHECK(r_chat->error_code() == core::ErrorCode::InvalidArgument);

            // Anthropic Messages: tool_choice.type
            std::optional<core::Result<InferenceRequest>> r_anth;
            REQUIRE_NOTHROW(r_anth.emplace(parse_anthropic_messages_request({
                {"messages", {{{"role", "user"}, {"content", "hi"}}}},
                {"tool_choice", {{"type", bad}}},
            }, defs, "m")));
            CHECK_FALSE(r_anth->ok());
            CHECK(r_anth->error_code() == core::ErrorCode::InvalidArgument);

            // OpenAI Responses: tool_choice.type
            std::optional<core::Result<InferenceRequest>> r_resp;
            REQUIRE_NOTHROW(r_resp.emplace(parse_openai_responses_request({
                {"input", "hi"},
                {"tool_choice", {{"type", bad}}},
            }, defs, "m")));
            CHECK_FALSE(r_resp->ok());
            CHECK(r_resp->error_code() == core::ErrorCode::InvalidArgument);
        }

        // OpenAI Responses: function_call.arguments with integer / array / bool / null -> InvalidArgument (HTTP 400)
        for (const auto& bad_args : std::vector<nlohmann::json>{42, true, nlohmann::json::array({1, 2}), nullptr}) {
            std::optional<core::Result<InferenceRequest>> r;
            REQUIRE_NOTHROW(r.emplace(parse_openai_responses_request({
                {"input", nlohmann::json::array({
                    {{"type", "function_call"}, {"call_id", "c0"}, {"name", "fn"}, {"arguments", bad_args}},
                })},
            }, defs, "m")));
            CHECK_FALSE(r->ok());
            CHECK(r->error_code() == core::ErrorCode::InvalidArgument);
        }

        // OpenAI Responses: object-valued function_call.arguments serializes safely with zero throw!
        {
            std::optional<core::Result<InferenceRequest>> r_obj;
            REQUIRE_NOTHROW(r_obj.emplace(parse_openai_responses_request({
                {"input", nlohmann::json::array({
                    {{"type", "function_call"}, {"call_id", "c0"}, {"name", "fn"}, {"arguments", {{"path", "/a"}}}},
                })},
            }, defs, "m")));
            REQUIRE(r_obj->ok());
            CHECK(r_obj->value().chat_input.messages[0]["tool_calls"][0]["function"]["arguments"] == R"({"path":"/a"})");
        }

        // OpenAI Responses: non-string call_id / name / output & response_format.type -> InvalidArgument (HTTP 400)
        for (const auto& bad_body : std::vector<nlohmann::json>{
                 {{"input", nlohmann::json::array({{{"type", "function_call"}, {"call_id", 123}, {"name", "fn"}}})}},
                 {{"input", nlohmann::json::array({{{"type", "function_call"}, {"call_id", "c0"}, {"name", 123}}})}},
                 {{"input", nlohmann::json::array({{{"type", "function_call_output"}, {"call_id", 123}, {"output", "ok"}}})}},
                 {{"input", nlohmann::json::array({{{"type", "function_call_output"}, {"call_id", "c0"}, {"output", 123}}})}},
                 {{"input", "hi"}, {"text", {{"format", {{"type", 123}}}}}},
             }) {
            std::optional<core::Result<InferenceRequest>> r;
            REQUIRE_NOTHROW(r.emplace(parse_openai_responses_request(bad_body, defs, "m")));
            CHECK_FALSE(r->ok());
            CHECK(r->error_code() == core::ErrorCode::InvalidArgument);
        }

        // Omitted optional string fields (`tool_choice: {}`, `function_call` without call_id/name/arguments) use defaults cleanly
        {
            std::optional<core::Result<InferenceRequest>> r_def;
            REQUIRE_NOTHROW(r_def.emplace(parse_openai_responses_request({
                {"input", nlohmann::json::array({
                    {{"type", "function_call"}},
                    {{"type", "function_call_output"}},
                })},
                {"tool_choice", nlohmann::json::object()},
            }, defs, "m")));
            REQUIRE(r_def->ok());
            CHECK(r_def->value().tool_choice == "auto");
            CHECK(r_def->value().chat_input.messages[0]["tool_calls"][0]["id"] == "call_0");
            CHECK(r_def->value().chat_input.messages[0]["tool_calls"][0]["function"]["arguments"] == "{}");
        }

        // Non-string optional fields (`model`, `reasoning_effort`) fall back cleanly with valid messages
        {
            std::optional<core::Result<InferenceRequest>> r;
            REQUIRE_NOTHROW(r.emplace(parse_openai_chat_request({
                {"model", 123},
                {"reasoning_effort", nullptr},
                {"messages", {{{"role", "user"}, {"content", nlohmann::json::array({{{"type", "text"}, {"text", "hi"}}})}}}},
            }, defs, "fallback-m")));
            REQUIRE(r->ok());
            CHECK(r->value().model == "fallback-m");
        }

        // CAT4-R5-M2 (L1 Residual): Non-string/empty messages[i].role, non-object messages/parts,
        // and non-string content[j].type MUST return InvalidArgument (HTTP 400), NEVER throw or HTTP 500!
        {
            const std::vector<nlohmann::json> bad_chat_bodies = {
                {{"messages", nlohmann::json::array({123})}},
                {{"messages", nlohmann::json::array({{{"role", 123}, {"content", "hi"}}})}},
                {{"messages", nlohmann::json::array({{{"role", nullptr}, {"content", "hi"}}})}},
                {{"messages", nlohmann::json::array({{{"role", ""}, {"content", "hi"}}})}},
                {{"messages", nlohmann::json::array({{{"content", "missing role"}}})}},
                {{"messages", nlohmann::json::array({{{"role", "user"}, {"content", nlohmann::json::array({42})}}})}},
                {{"messages", nlohmann::json::array({{{"role", "user"}, {"content", nlohmann::json::array({{{"type", 99}, {"text", "hi"}}})}}})}},
                {{"messages", nlohmann::json::array({{{"role", "user"}, {"content", nlohmann::json::array({{{"type", nullptr}, {"text", "hi"}}})}}})}},
            };
            for (const auto& body : bad_chat_bodies) {
                std::optional<core::Result<InferenceRequest>> r;
                REQUIRE_NOTHROW(r.emplace(parse_openai_chat_request(body, defs, "m")));
                CHECK_FALSE(r->ok());
                CHECK(r->error_code() == core::ErrorCode::InvalidArgument);
            }

            // Direct ChatTemplateEngine::render() defense-in-depth (BOTH Jinja template AND ChatML fallback!)
            auto jinja_eng = ChatTemplateEngine::create(
                "{%- for m in messages %}{{ m.role }}: {{ m.content }}\n{%- endfor %}", "", "");
            REQUIRE(jinja_eng.ok());
            auto chatml_eng = ChatTemplateEngine::create("", "", "");
            REQUIRE(chatml_eng.ok());

            const std::vector<nlohmann::ordered_json> malformed_msgs = {
                nlohmann::ordered_json::array({{{"role", 123}, {"content", "hi"}}}),
                nlohmann::ordered_json::array({{{"role", nullptr}, {"content", "hi"}}}),
                nlohmann::ordered_json::array({{{"role", "user"}, {"content", nlohmann::ordered_json::array({{{"type", 99}, {"text", "hi"}}})}}}),
            };
            for (const auto& msgs : malformed_msgs) {
                ChatTemplateInput inp{};
                inp.messages = msgs;

                std::optional<core::Result<std::string>> r_jinja;
                REQUIRE_NOTHROW(r_jinja.emplace(jinja_eng.value().render(inp)));
                if (!r_jinja->ok()) {
                    CHECK(r_jinja->error_code() == core::ErrorCode::InvalidArgument);
                }

                std::optional<core::Result<std::string>> r_fallback;
                REQUIRE_NOTHROW(r_fallback.emplace(chatml_eng.value().render(inp)));
                REQUIRE(r_fallback->ok());
                CHECK(r_fallback->value().find("<|im_start|>") != std::string::npos);
            }
        }
    }
}

TEST_CASE("CAT4-R5-M3 (M2 Residual): 0-arg declared tools & wrapped vs bare XML nesting") {
    auto run_chunks = [](OutputParserConfig cfg, std::string_view text, size_t step) {
        StreamingOutputParser p(cfg);
        struct Out {
            std::string                reasoning;
            std::string                content;
            std::vector<ToolCallDelta> calls;
        } res;
        for (size_t i = 0u; i < text.size(); i += step) {
            const size_t n = std::min(step, text.size() - i);
            for (const auto& d : p.feed(text.substr(i, n))) {
                if (d.kind == DeltaKind::Reasoning) res.reasoning += d.text;
                else if (d.kind == DeltaKind::Content) res.content += d.text;
                else if (d.kind == DeltaKind::ToolCall) res.calls.push_back(d.tool_call);
            }
        }
        for (const auto& d : p.finish()) {
            if (d.kind == DeltaKind::Reasoning) res.reasoning += d.text;
            else if (d.kind == DeltaKind::Content) res.content += d.text;
            else if (d.kind == DeltaKind::ToolCall) res.calls.push_back(d.tool_call);
        }
        return res;
    };

    // 1. Mixed 0-arg tools (no `parameters` / no `properties`) + parameterized tool
    {
        const nlohmann::ordered_json tools = nlohmann::ordered_json::array({
            {{"type", "function"}, {"function", {{"name", "get_time"}}}},
            {{"type", "function"}, {"function", {{"name", "ping"}, {"parameters", {{"type", "object"}}}}}},
            {{"type", "function"}, {"function", {
                {"name", "search_files"},
                {"parameters", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}}}},
            }}},
        });
        const auto schemas = extract_tool_param_schemas(tools);
        REQUIRE(schemas != nullptr);
        CHECK(schemas->count("get_time") == 1u);
        CHECK(schemas->at("get_time").empty());
        CHECK(schemas->count("ping") == 1u);
        CHECK(schemas->at("ping").empty());
        CHECK(schemas->count("search_files") == 1u);
        CHECK(schemas->count("example") == 0u);

        OutputParserConfig cfg{};
        cfg.format                    = ParserFormat::GenericThink;
        cfg.allow_bare_xml_tool_calls = true;
        cfg.tool_param_schemas        = schemas;

        const std::string mixed_text =
            "Use <function=example></function> as syntax.\n"
            "<function=get_time></function>\n"
            "<function=ping></function>\n";
        for (size_t step : {size_t{1}, size_t{3}, mixed_text.size()}) {
            const auto out = run_chunks(cfg, mixed_text, step);
            CHECK(out.content == "Use <function=example></function> as syntax.\n");
            REQUIRE(out.calls.size() == 2u);
            CHECK(out.calls[0].name == "get_time");
            CHECK(out.calls[0].arguments == "{}");
            CHECK(out.calls[1].name == "ping");
            CHECK(out.calls[1].arguments == "{}");
        }
    }

    // 2. ALL declared tools are 0-arg -> prose guard MUST remain active (schemas != nullptr)!
    {
        const nlohmann::ordered_json only_zero_arg = nlohmann::ordered_json::array({
            {{"type", "function"}, {"function", {{"name", "get_time"}}}},
        });
        const auto schemas = extract_tool_param_schemas(only_zero_arg);
        REQUIRE(schemas != nullptr);
        CHECK(schemas->size() == 1u);
        CHECK(schemas->count("get_time") == 1u);

        OutputParserConfig cfg{};
        cfg.format                    = ParserFormat::GenericThink;
        cfg.allow_bare_xml_tool_calls = true;
        cfg.tool_param_schemas        = schemas;

        const std::string prose_only = "Do not call <function=fake_tool></function> here.";
        for (size_t step : {size_t{1}, size_t{4}, prose_only.size()}) {
            const auto out = run_chunks(cfg, prose_only, step);
            CHECK(out.calls.empty());
            CHECK(out.content == prose_only);
        }

        const std::string real_zero_arg = "<function=get_time></function>";
        for (size_t step : {size_t{1}, real_zero_arg.size()}) {
            const auto out = run_chunks(cfg, real_zero_arg, step);
            CHECK(out.content.empty());
            REQUIRE(out.calls.size() == 1u);
            CHECK(out.calls[0].name == "get_time");
            CHECK(out.calls[0].arguments == "{}");
        }
    }
}

TEST_CASE("CAT4-R5-H1 & CAT3-R5-M2: Path validation, ModelLoadSpec LoRA parsing & Elastic KV budget guard") {
    // 1. Syntactic & filesystem local GGUF path validation
    {
        CHECK_FALSE(validate_local_gguf_path_syntax("").ok());
        CHECK_FALSE(validate_local_gguf_path_syntax(std::string_view("a\0b.gguf", 8)).ok());
        CHECK_FALSE(validate_local_gguf_path_syntax(R"(\\attacker\share\evil.gguf)").ok());
        CHECK_FALSE(validate_local_gguf_path_syntax("//attacker/share/evil.gguf").ok());
        CHECK_FALSE(validate_local_gguf_path_syntax(R"(\\?\UNC\attacker\share\evil.gguf)").ok());
        CHECK_FALSE(validate_local_gguf_path_syntax(R"(\\.\pipe\evil)").ok());
        CHECK_FALSE(validate_local_gguf_path_syntax("/\\attacker\\evil.gguf").ok());
        CHECK_FALSE(validate_local_gguf_path_syntax("\\/attacker/evil.gguf").ok());
        CHECK(validate_local_gguf_path_syntax("/models/local.gguf").ok());
        CHECK(validate_local_gguf_path_syntax(R"(C:\Models\local.gguf)").ok());

        const auto tmp = std::filesystem::temp_directory_path() / "valinor_unit_path_guard";
        std::error_code ec;
        std::filesystem::remove_all(tmp, ec);
        std::filesystem::create_directories(tmp / "allowed", ec);
        const auto inside_file  = tmp / "allowed" / "ok.gguf";
        const auto outside_file = tmp / "outside.gguf";
        {
            std::ofstream f1(inside_file, std::ios::binary);  f1 << "GGUF";
            std::ofstream f2(outside_file, std::ios::binary); f2 << "GGUF";
        }

        CHECK(validate_local_gguf_path(inside_file.string()).ok());
        CHECK(validate_local_gguf_path(inside_file.string(), tmp / "allowed").ok());
        CHECK(validate_local_gguf_path((tmp / "allowed").string()).code == core::ErrorCode::InvalidArgument);
        CHECK(validate_local_gguf_path((tmp / "allowed" / "missing.gguf").string(), tmp / "allowed").code == core::ErrorCode::NotFound);
        CHECK(validate_local_gguf_path(outside_file.string(), tmp / "allowed").code == core::ErrorCode::PermissionDenied);
        CHECK(validate_local_gguf_path((tmp / "allowed" / ".." / "outside.gguf").string(), tmp / "allowed").code == core::ErrorCode::PermissionDenied);
        CHECK(validate_local_gguf_path(inside_file.string(), tmp / "no_such_root").code == core::ErrorCode::InvalidArgument);

        std::filesystem::remove_all(tmp, ec);
    }

    // 2. parse_model_load_spec: UNC rejection + optional lora/lora_adapters array parsing
    {
        CHECK_FALSE(parse_model_load_spec({{"model", R"(\\evil\share\m.gguf)"}}).ok());
        CHECK_FALSE(parse_model_load_spec({{"model", "/m.gguf"}, {"draft_model", "//evil/d.gguf"}}).ok());
        CHECK_FALSE(parse_model_load_spec({{"model", "/m.gguf"}, {"mmproj", R"(\\?\UNC\evil\mm.gguf)"}}).ok());
        CHECK_FALSE(parse_model_load_spec({{"model", "/m.gguf"}, {"loop_adapter", "//evil/l.gguf"}}).ok());

        // Empty array clears startup LoRAs
        auto r_clear = parse_model_load_spec({{"model", "/m.gguf"}, {"lora", nlohmann::json::array()}});
        REQUIRE(r_clear.ok());
        CHECK(r_clear.value().lora_override);
        CHECK(r_clear.value().lora_adapters.empty());

        // String + object forms in lora_adapters
        auto r_mix = parse_model_load_spec({
            {"model", "/m.gguf"},
            {"lora_adapters", nlohmann::json::array({
                "style=/loras/style.gguf:0.75",
                nlohmann::json{{"id", "code"}, {"path", "/loras/code.gguf"}, {"scale", 1.25}},
                nlohmann::json{{"path", "/loras/auto_stem.gguf"}},
            })},
        });
        REQUIRE(r_mix.ok());
        CHECK(r_mix.value().lora_override);
        REQUIRE(r_mix.value().lora_adapters.size() == 3u);
        CHECK(r_mix.value().lora_adapters[0].id == "style");
        CHECK(r_mix.value().lora_adapters[0].scale == doctest::Approx(0.75f));
        CHECK(r_mix.value().lora_adapters[1].id == "code");
        CHECK(r_mix.value().lora_adapters[1].scale == doctest::Approx(1.25f));
        CHECK(r_mix.value().lora_adapters[2].id == "auto_stem");
        CHECK(r_mix.value().lora_adapters[2].scale == doctest::Approx(1.0f));

        // Reject malformed lora payloads
        CHECK_FALSE(parse_model_load_spec({{"model", "/m.gguf"}, {"lora", nlohmann::json::array()}, {"lora_adapters", nlohmann::json::array()}}).ok());
        CHECK_FALSE(parse_model_load_spec({{"model", "/m.gguf"}, {"lora", "not-array"}}).ok());
        CHECK_FALSE(parse_model_load_spec({{"model", "/m.gguf"}, {"lora", nlohmann::json::array({123})}}).ok());
        CHECK_FALSE(parse_model_load_spec({{"model", "/m.gguf"}, {"lora", nlohmann::json::array({R"(\\evil\l.gguf)"})}}).ok());
        CHECK_FALSE(parse_model_load_spec({{"model", "/m.gguf"}, {"lora", nlohmann::json::array({{{"path", R"(\\evil\l.gguf)"}}})}}).ok());
        CHECK_FALSE(parse_model_load_spec({{"model", "/m.gguf"}, {"lora", nlohmann::json::array({{{"id", "a"}}})}}).ok());
        CHECK_FALSE(parse_model_load_spec({{"model", "/m.gguf"}, {"lora", nlohmann::json::array({{{"path", "/a.gguf"}, {"id", ""}}})}}).ok());
        CHECK_FALSE(parse_model_load_spec({{"model", "/m.gguf"}, {"lora", nlohmann::json::array({{{"path", "/a.gguf"}, {"scale", "bad"}}})}}).ok());
        CHECK_FALSE(parse_model_load_spec({{"model", "/m.gguf"}, {"lora", nlohmann::json::array({{{"path", "/a.gguf"}, {"scale", -1.0}}})}}).ok());
        CHECK_FALSE(parse_model_load_spec({{"model", "/m.gguf"}, {"lora", nlohmann::json::array({"dup=/a.gguf", "dup=/b.gguf"})}}).ok());
    }

    // 3. CAT3-R5-M2: Elastic KV + Autopilot KV budget guard
    {
        using engine::kernels::KvDtype;

        // 3a. Cascade-3 Q8/Q4 at 32K ctx: Q8/Q8 near -> Q6/Q4 far actually FITS under Q8/Q4 baseline budget!
        ElasticKvBudgetInput c3{};
        c3.kv_k_dtype            = KvDtype::Q8;
        c3.kv_v_dtype            = KvDtype::Q4;
        c3.requested_near_tokens = 1024u;
        c3.max_ctx               = 32768u;
        c3.max_parallel_slots    = 1u;
        c3.n_full_layers         = 6u;
        c3.n_swa_layers          = 0u;
        c3.rank0_kv_heads        = 2u;
        c3.head_dim              = 128u;
        c3.spare_vram_bytes      = 0u;
        c3.enforce_budget        = true;
        auto r_c3 = plan_server_elastic_kv_under_budget(c3);
        REQUIRE(r_c3.ok());
        CHECK(r_c3.value().enable_elastic_kv);
        CHECK_FALSE(r_c3.value().bypassed_for_budget);
        CHECK(r_c3.value().resolved_kv_v == KvDtype::Q8);
        CHECK(r_c3.value().elastic_kv_bytes <= r_c3.value().budget_kv_bytes);

        // 3b. Tight GPU Muse Q8/Q4 (30 SWA layers + 10 full layers, 0 spare VRAM):
        //     Promoting V Q4->Q8 would overshoot Autopilot's KV budget -> bypassed safely (0 overshoot)!
        ElasticKvBudgetInput tight_muse{};
        tight_muse.kv_k_dtype            = KvDtype::Q8;
        tight_muse.kv_v_dtype            = KvDtype::Q4;
        tight_muse.requested_near_tokens = 1024u;
        tight_muse.max_ctx               = 8192u;
        tight_muse.max_prefill_chunk     = 2048u;
        tight_muse.max_parallel_slots    = 1u;
        tight_muse.n_full_layers         = 10u;
        tight_muse.n_swa_layers          = 30u;
        tight_muse.swa_window            = 4096u;
        tight_muse.rank0_kv_heads        = 4u;
        tight_muse.head_dim              = 128u;
        tight_muse.spare_vram_bytes      = 0u;
        tight_muse.enforce_budget        = true;
        auto r_muse = plan_server_elastic_kv_under_budget(tight_muse);
        REQUIRE(r_muse.ok());
        CHECK(r_muse.value().elastic_kv_bytes <= r_muse.value().budget_kv_bytes);

        // 3c. Tight GPU Q4/Q4 at short ctx with 0 spare VRAM -> bypasses safely instead of jumping +50%!
        ElasticKvBudgetInput tight_q4{};
        tight_q4.kv_k_dtype            = KvDtype::Q4;
        tight_q4.kv_v_dtype            = KvDtype::Q4;
        tight_q4.requested_near_tokens = 1024u;
        tight_q4.max_ctx               = 2048u;
        tight_q4.max_parallel_slots    = 1u;
        tight_q4.n_full_layers         = 6u;
        tight_q4.rank0_kv_heads        = 2u;
        tight_q4.head_dim              = 128u;
        tight_q4.spare_vram_bytes      = 0u;
        tight_q4.enforce_budget        = true;
        auto r_q4 = plan_server_elastic_kv_under_budget(tight_q4);
        REQUIRE(r_q4.ok());
        CHECK(r_q4.value().bypassed_for_budget);
        CHECK_FALSE(r_q4.value().enable_elastic_kv);
        CHECK(r_q4.value().resolved_kv_k == KvDtype::Q4);
        CHECK(r_q4.value().resolved_kv_v == KvDtype::Q4);

        // 3d. Q8/Q8 with oversized near window at short ctx shrinks near window to stay within budget
        ElasticKvBudgetInput shrink_q8{};
        shrink_q8.kv_k_dtype            = KvDtype::Q8;
        shrink_q8.kv_v_dtype            = KvDtype::Q8;
        shrink_q8.requested_near_tokens = 1024u;
        shrink_q8.max_ctx               = 2048u;
        shrink_q8.max_parallel_slots    = 1u;
        shrink_q8.n_full_layers         = 6u;
        shrink_q8.rank0_kv_heads        = 2u;
        shrink_q8.head_dim              = 128u;
        shrink_q8.spare_vram_bytes      = 0u;
        shrink_q8.enforce_budget        = true;
        auto r_shrink = plan_server_elastic_kv_under_budget(shrink_q8);
        REQUIRE(r_shrink.ok());
        CHECK(r_shrink.value().enable_elastic_kv);
        CHECK(r_shrink.value().shrunk_near_window);
        CHECK(r_shrink.value().elastic_cfg.near_window_tokens < 1024u);
        CHECK(r_shrink.value().elastic_kv_bytes <= r_shrink.value().budget_kv_bytes);

        // 3e. Explicit -ctk q4 with --elastic-kv returns InvalidArgument; enforce_budget=false promotes Q4->Q8
        ElasticKvBudgetInput explicit_q4 = tight_q4;
        explicit_q4.has_explicit_kv_k = true;
        CHECK_FALSE(plan_server_elastic_kv_under_budget(explicit_q4).ok());

        ElasticKvBudgetInput no_budget = tight_q4;
        no_budget.enforce_budget = false;
        auto r_nb = plan_server_elastic_kv_under_budget(no_budget);
        REQUIRE(r_nb.ok());
        CHECK(r_nb.value().enable_elastic_kv);
        CHECK(r_nb.value().resolved_kv_k == KvDtype::Q8);
        CHECK(r_nb.value().resolved_kv_v == KvDtype::Q8);
    }
}
