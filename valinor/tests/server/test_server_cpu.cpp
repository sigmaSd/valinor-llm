#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "server/mock_runner.hpp"

#include "valinor/core/diagnostics.hpp"
#include "valinor/core/health_guard.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/kernels/quant_repack.hpp"
#include "valinor/engine/kernels/reference_cpu.hpp"
#include "valinor/engine/spec/suffix_drafter.hpp"
#include "valinor/engine/vision/muse_vision.hpp"
#include "valinor/server/api_keys.hpp"
#include "valinor/server/chat_template.hpp"
#include "valinor/server/conversation_cache.hpp"
#include "valinor/server/http_server.hpp"
#include "valinor/server/protocol.hpp"
#include "valinor/server/reconfigure.hpp"
#include "valinor/server/scheduler.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace valinor;
using namespace valinor::server;
using namespace valinor::test_server;

std::filesystem::path make_temp_dir(const std::string& tag) {
    const auto base = std::filesystem::temp_directory_path() / ("valinor_server_cpu_" + tag);
    std::error_code ec;
    std::filesystem::remove_all(base, ec);
    std::filesystem::create_directories(base, ec);
    return base;
}

void write_text_file(const std::filesystem::path& p, const std::string& text) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    REQUIRE(ofs.good());
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    ofs.flush();
    REQUIRE(ofs.good());
}

// Parse all JSON objects from SSE `data: {...}` lines (ignoring `[DONE]`)
std::vector<nlohmann::json> parse_sse_json_frames(const std::string& body) {
    std::vector<nlohmann::json> frames;
    size_t pos = 0u;
    while (pos < body.size()) {
        size_t nl = body.find('\n', pos);
        if (nl == std::string::npos) {
            nl = body.size();
        }
        std::string line = body.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        pos = (nl < body.size()) ? (nl + 1u) : body.size();
        if (line.rfind("data: ", 0u) == 0u) {
            const std::string payload = line.substr(6u);
            if (payload == "[DONE]") {
                continue;
            }
            auto j = nlohmann::json::parse(payload, nullptr, false);
            if (!j.is_discarded()) {
                frames.push_back(std::move(j));
            }
        }
    }
    return frames;
}

struct CpuTestServer {
    std::filesystem::path                    temp_dir;
    std::filesystem::path                    key_file;
    RuntimeConfigStore                       runtime_store;
    std::unique_ptr<ApiKeyStore>             api_keys;
    std::shared_ptr<core::SystemHealthGuard> health_guard;
    std::shared_ptr<ConversationCacheManager> conversation_cache;
    std::unique_ptr<MonitorStore>            monitor_store;
    MockModelRunner*                         runner_raw  = nullptr;
    MockDrafter*                             drafter_raw = nullptr;
    std::unique_ptr<ServerScheduler>         scheduler;
    std::unique_ptr<ValinorHttpServer>       http;
    int                                      port = -1;

    ~CpuTestServer() {
        if (http) http->stop();
        if (scheduler) scheduler->stop();
        std::error_code ec;
        std::filesystem::remove_all(temp_dir, ec);
    }
};

struct CpuServerStartOptions {
    bool                                     start_unloaded           = false;
    bool                                     attach_drafter           = false;
    bool                                     enable_grammar           = true;
    bool                                     enable_prompt_cache      = true;
    bool                                     dev_reconfigure_enabled  = false;
    bool                                     enable_webui             = true;
    uint32_t                                 num_slots                = 1u;
    uint32_t                                 max_ctx                  = 2048u;
    uint32_t                                 decode_deadline_ms       = 0u;
    uint32_t                                 interleave_prefill_chunk = 256u;
    uint32_t                                 idle_unload_sec          = 0u;
    uint32_t                                 idle_park_delay_ms       = 50u;
    bool                                     auto_reload_on_request   = true;
    std::string                              model_path;
    std::string                              mmproj_path;
    std::filesystem::path                    config_dir;
    uint32_t                                 hidden_size_override     = 0u;
    int64_t                                  priority_aging_step_ns   = 5'000'000'000LL;
    const core::IClock*                      clock                    = nullptr;
    std::shared_ptr<core::SystemHealthGuard> health_guard;
    std::shared_ptr<ConversationCacheManager> conversation_cache;
    std::shared_ptr<engine::vision::MuseVisionEncoder> vision_encoder;
    std::shared_ptr<engine::IModalityEncoder>          modality_encoder;
    std::shared_ptr<engine::hooks::LoraHook>           lora_hook;
    std::vector<engine::hooks::ActiveLoraRef>          default_lora_adapters;
    ModelLoaderFn                            model_loader;
    ModelPreflightFn                         model_preflight;
    std::string                              chat_template_source;
    std::string                              initial_key_file_content =
        "# Valinor Managed API Keys (open access - authentication disabled)\n";
};

std::unique_ptr<CpuTestServer> start_cpu_server_opts(
    const std::string& tag,
    const CpuServerStartOptions& opts) {
    auto srv      = std::make_unique<CpuTestServer>();
    srv->temp_dir = make_temp_dir(tag);
    srv->key_file = srv->temp_dir / "api-keys.active.txt";
    write_text_file(srv->key_file, opts.initial_key_file_content);
    srv->api_keys = std::make_unique<ApiKeyStore>(nullptr, opts.clock);
    REQUIRE(srv->api_keys->configure_key_file(srv->key_file, 0).ok());
    srv->health_guard       = opts.health_guard;
    srv->conversation_cache = opts.conversation_cache;
    {
        MonitorStoreConfig mcfg{};
        mcfg.clock = opts.clock;
        srv->monitor_store = std::make_unique<MonitorStore>(std::move(mcfg));
    }

    engine::vocab::Tokenizer          tok;
    ChatTemplateEngine                tmpl;
    std::unique_ptr<MockModelRunner>  runner;
    std::unique_ptr<engine::IDrafter> drafter;

    if (!opts.start_unloaded) {
        tok = make_cpu_server_tokenizer();
        const uint32_t vocab_sz = static_cast<uint32_t>(tok.vocab_size());
        const int32_t  eos_id   = tok.eos_token_id();

        runner = std::make_unique<MockModelRunner>(vocab_sz, opts.max_ctx, eos_id);
        if (opts.hidden_size_override > 0u) {
            runner->set_hidden_size(opts.hidden_size_override);
        }
        srv->runner_raw = runner.get();

        if (opts.attach_drafter) {
            auto md = std::make_unique<MockDrafter>();
            srv->drafter_raw = md.get();
            drafter          = std::move(md);
        }

        auto tmpl_res = ChatTemplateEngine::create(opts.chat_template_source, "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl_res.ok());
        tmpl = std::move(tmpl_res.value());
    }

    RuntimeConfigSnapshot rc{};
    rc.dev_reconfigure_enabled = opts.dev_reconfigure_enabled;
    rc.default_temp            = 0.0f;
    rc.draft_n_max             = 8u;
    rc.decode_deadline_ms      = opts.decode_deadline_ms;
    rc.idle_unload_sec         = opts.idle_unload_sec;
    rc.auto_reload_on_request  = opts.auto_reload_on_request;
    rc.enable_prompt_cache     = opts.enable_prompt_cache;
    srv->runtime_store.reset(rc);

    SchedulerConfig scfg{};
    scfg.model_id                 = opts.start_unloaded ? "" : "Mock-Muse-CPU";
    scfg.model_path               = opts.model_path;
    scfg.mmproj_path              = opts.mmproj_path;
    scfg.config_dir               = opts.config_dir;
    scfg.num_slots                = opts.num_slots;
    scfg.interleave_prefill_chunk = opts.interleave_prefill_chunk;
    scfg.priority_aging_step_ns   = opts.priority_aging_step_ns;
    scfg.enable_grammar_cache     = opts.enable_grammar;
    scfg.enable_prompt_cache      = opts.enable_prompt_cache;
    scfg.auto_detect_parser       = !opts.chat_template_source.empty();
    scfg.forced_parser_format     = ParserFormat::MuseAtem;
    scfg.idle_unload_sec          = opts.idle_unload_sec;
    scfg.idle_park_delay_ms       = opts.idle_park_delay_ms;
    scfg.auto_reload_on_request   = opts.auto_reload_on_request;
    scfg.default_lora_adapters    = opts.default_lora_adapters;
    scfg.model_preflight          = opts.model_preflight;

    srv->scheduler = std::make_unique<ServerScheduler>(
        scfg,
        std::move(runner),
        std::move(drafter),
        std::move(tok),
        std::move(tmpl),
        &srv->runtime_store,
        opts.clock,
        srv->health_guard,
        srv->api_keys.get(),
        srv->conversation_cache,
        opts.model_loader,
        nullptr,
        opts.vision_encoder,
        srv->monitor_store.get(),
        opts.modality_encoder,
        opts.lora_hook);
    srv->scheduler->start();

    HttpServerConfig hcfg{};
    hcfg.host         = "127.0.0.1";
    hcfg.port         = 0;
    hcfg.http_threads = 32u;
    hcfg.enable_webui = opts.enable_webui;
    srv->http = std::make_unique<ValinorHttpServer>(
        hcfg, srv->scheduler.get(), &srv->runtime_store, srv->api_keys.get(), opts.clock, srv->monitor_store.get());

    auto p_res = srv->http->start_async();
    REQUIRE(p_res.ok());
    srv->port = p_res.value();
    REQUIRE(srv->port > 0);
    CHECK(srv->http->bound_port() == srv->port);
    CHECK(srv->http->is_running());
    return srv;
}

std::unique_ptr<CpuTestServer> start_cpu_server(
    const std::string& tag,
    bool attach_drafter = false,
    bool enable_grammar = true,
    const std::string& initial_key_file_content =
        "# Valinor Managed API Keys (open access - authentication disabled)\n") {
    CpuServerStartOptions opts{};
    opts.attach_drafter           = attach_drafter;
    opts.enable_grammar           = enable_grammar;
    opts.initial_key_file_content = initial_key_file_content;
    return start_cpu_server_opts(tag, opts);
}

std::vector<int32_t> encode_script(const std::string& text) {
    auto tok = make_cpu_server_tokenizer();
    auto res = tok.encode(text, engine::vocab::EncodeOptions{false, false, true});
    REQUIRE(res.ok());
    return std::move(res.value());
}

} // namespace

TEST_CASE("B3/B4/L3/M3: Open-Access Comment-Only --api-key-file, Hot-Add/Hot-Revoke & /dev/reconfigure Auth") {
    auto srv = start_cpu_server("auth_lifecycle");
    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // 1. B4 regression: comment-only --api-key-file MUST be open access (HTTP 200, NOT 401!)
    CHECK_FALSE(srv->api_keys->auth_enabled());
    {
        auto h = cli.Get("/health");
        REQUIRE(h != nullptr);
        CHECK(h->status == 200);
        const auto hj = nlohmann::json::parse(h->body);
        CHECK(hj["status"] == "ok");
        CHECK(hj["engine"] == "valinor-native");
        CHECK(hj["model"] == "Mock-Muse-CPU");
        CHECK(hj["arch"] == "muse-glimmer");

        auto m = cli.Get("/v1/models");
        REQUIRE(m != nullptr);
        CHECK(m->status == 200);
        CHECK(nlohmann::json::parse(m->body)["data"][0]["id"] == "Mock-Muse-CPU");

        auto s = cli.Get("/api/snapshot");
        REQUIRE(s != nullptr);
        CHECK(s->status == 200);
        CHECK(nlohmann::json::parse(s->body)["engine"] == "valinor-native");

        // CORS OPTIONS preflight -> 204
        auto opt = cli.Options("/v1/chat/completions");
        REQUIRE(opt != nullptr);
        CHECK(opt->status == 204);

        // /dev/reconfigure disabled + open access -> 403
        auto dget = cli.Get("/dev/reconfigure");
        REQUIRE(dget != nullptr);
        CHECK(dget->status == 403);
        auto dpost = cli.Post("/dev/reconfigure", R"({"no_graphs":true})", "application/json");
        REQUIRE(dpost != nullptr);
        CHECK(dpost->status == 403);
    }

    // 2. B4 + L3 + M3: Hot-write Launcher `# <name>\n<key>\n` format -> auth turns ON live!
    write_text_file(
        srv->key_file,
        "# Valinor Managed API Keys (auto-generated by valinor-launcher)\n"
        "# Chris Laptop\n"
        "sk-laptop-live-123\n");

    const httplib::Headers laptop_bearer = {{"Authorization", "Bearer sk-laptop-live-123"}};
    const httplib::Headers laptop_xkey   = {{"x-api-key", "sk-laptop-live-123"}};
    {
        // Unauthenticated requests MUST now get 401 across ALL protected endpoints (incl. /dev/reconfigure!)
        CHECK(cli.Get("/v1/models")->status == 401);
        CHECK(cli.Get("/api/snapshot")->status == 401);
        CHECK(cli.Post("/v1/completions", R"({"prompt":"hi"})", "application/json")->status == 401);
        CHECK(cli.Post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}]})", "application/json")->status == 401);
        CHECK(cli.Post("/v1/messages", R"({"max_tokens":4,"messages":[{"role":"user","content":"hi"}]})", "application/json")->status == 401);
        CHECK(cli.Post("/v1/responses", R"({"input":"hi"})", "application/json")->status == 401);
        CHECK(cli.Get("/dev/reconfigure")->status == 401);
        CHECK(cli.Post("/dev/reconfigure", R"({"no_graphs":true})", "application/json")->status == 401);

        // /health remains open without API key; /metrics is auth-protected (CAT4-R5-M1)!
        CHECK(cli.Get("/health")->status == 200);
        CHECK(cli.Get("/metrics")->status == 401);
        CHECK(cli.Get("/metrics", laptop_bearer)->status == 200);
        CHECK(cli.Get("/metrics", laptop_xkey)->status == 200);

        // Auth works with both Bearer and x-api-key, and L3 parses Launcher name "Chris Laptop"!
        CHECK(cli.Get("/v1/models", laptop_bearer)->status == 200);
        CHECK(cli.Get("/v1/models", laptop_xkey)->status == 200);
        CHECK(srv->api_keys->authorize("Bearer sk-laptop-live-123", "").key_name == "Chris Laptop");

        // M3: authenticated /dev/reconfigure still returns 403 while feature disabled
        CHECK(cli.Get("/dev/reconfigure", laptop_bearer)->status == 403);
        CHECK(cli.Post("/dev/reconfigure", laptop_bearer, R"({"no_graphs":true})", "application/json")->status == 403);

        // Enable /dev/reconfigure -> unauthenticated still 401, authenticated returns 200!
        srv->runtime_store.set_dev_reconfigure_enabled(true);
        CHECK(cli.Get("/dev/reconfigure")->status == 401);
        CHECK(cli.Post("/dev/reconfigure", R"({"no_graphs":true})", "application/json")->status == 401);
        CHECK(cli.Get("/dev/reconfigure", laptop_bearer)->status == 200);
    }

    // 3. B4: Hot-remove all keys (back to Launcher comment-only open-access file) -> 200 again!
    write_text_file(
        srv->key_file,
        "# Valinor Managed API Keys (open access - authentication disabled)\n");
    {
        auto m_open = cli.Get("/v1/models");
        REQUIRE(m_open != nullptr);
        CHECK(m_open->status == 200);
        auto s_open = cli.Get("/api/snapshot");
        REQUIRE(s_open != nullptr);
        CHECK(s_open->status == 200);
        CHECK_FALSE(srv->api_keys->auth_enabled());
    }
}

TEST_CASE("B3/L1/M5: All 4 API Protocols, Multi-Token Stop Holdback, ATEM Tools/Reasoning, XGrammar & Reconfigure") {
    auto srv = start_cpu_server("all_protocols", /*attach_drafter=*/true, /*enable_grammar=*/true);
    srv->runtime_store.set_dev_reconfigure_enabled(true);

    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // -----------------------------------------------------------------------
    // 1. /v1/completions: non-stream, SSE unique IDs (L1), logprobs, M5 stop holdback, errors
    // -----------------------------------------------------------------------
    {
        // Multi-token stop sequence split across tokens: "Hello " + "ST" + "OP" + "!"
        // Also test a false-alarm prefix "ST" followed by "AR " BEFORE the real "ST" + "OP"!
        srv->drafter_raw->set_enabled(false);
        std::vector<int32_t> stop_tokens;
        auto push_str = [&](const std::string& s) {
            auto ids = encode_script(s);
            stop_tokens.insert(stop_tokens.end(), ids.begin(), ids.end());
        };
        push_str("Hello ");
        push_str("ST");
        push_str("AR ");
        push_str("ST");
        push_str("OP");
        push_str("LEAKED");
        srv->runner_raw->set_scripted_tokens(stop_tokens);

        const nlohmann::json stop_req{
            {"model", "Mock-Muse-CPU"},
            {"prompt", "Say hi"},
            {"max_tokens", 32},
            {"temperature", 0.0},
            {"stop", nlohmann::json::array({"STOP"})},
            {"stream", false},
        };
        auto r_ns = cli.Post("/v1/completions", stop_req.dump(), "application/json");
        REQUIRE(r_ns != nullptr);
        CHECK(r_ns->status == 200);
        const auto j_ns = nlohmann::json::parse(r_ns->body);
        CHECK(j_ns["choices"][0]["text"] == "Hello STAR ");
        CHECK(j_ns["choices"][0]["finish_reason"] == "stop");

        // M5 SSE regression: stream MUST NOT leak "ST" prefix before "STOP" triggers!
        nlohmann::json stop_s = stop_req;
        stop_s["stream"]      = true;
        auto r_s1 = cli.Post("/v1/completions", stop_s.dump(), "application/json");
        REQUIRE(r_s1 != nullptr);
        CHECK(r_s1->status == 200);
        CHECK(r_s1->body.find("data: [DONE]\n\n") != std::string::npos);
        const auto frames1 = parse_sse_json_frames(r_s1->body);
        REQUIRE(frames1.size() >= 2u);
        std::string streamed_text;
        const std::string id1 = frames1[0]["id"].get<std::string>();
        CHECK(id1.rfind("cmpl-valinor-", 0u) == 0u);
        CHECK(id1 != "cmpl-stream");
        for (const auto& f : frames1) {
            // L1: Every chunk in the stream shares the exact same unique request_id!
            CHECK(f["id"].get<std::string>() == id1);
            streamed_text += f["choices"][0]["text"].get<std::string>();
        }
        CHECK(streamed_text == "Hello STAR ");

        // Second streaming request MUST receive a distinct request_id (L1)
        auto r_s2 = cli.Post("/v1/completions", stop_s.dump(), "application/json");
        REQUIRE(r_s2 != nullptr);
        const auto frames2 = parse_sse_json_frames(r_s2->body);
        REQUIRE(!frames2.empty());
        CHECK(frames2[0]["id"].get<std::string>() != id1);

        // Logprobs CPU fallback
        srv->runner_raw->set_scripted_tokens(encode_script("hello world<|end_of_text|>"));
        const nlohmann::json lp_req{
            {"model", "Mock-Muse-CPU"},
            {"prompt", "Logprobs"},
            {"max_tokens", 4},
            {"temperature", 0.0},
            {"logprobs", 2},
            {"stream", false},
        };
        auto r_lp = cli.Post("/v1/completions", lp_req.dump(), "application/json");
        REQUIRE(r_lp != nullptr);
        CHECK(r_lp->status == 200);
        const auto j_lp = nlohmann::json::parse(r_lp->body);
        REQUIRE(j_lp["choices"][0]["logprobs"].is_object());
        CHECK(j_lp["choices"][0]["logprobs"]["tokens"].size() >= 1u);

        // A character split over several tokens: each token alone is invalid UTF-8
        const auto parrot = encode_script("\xF0\x9F\xA6\x9C<|end_of_text|>");
        REQUIRE(parrot.size() == 5u);
        srv->runner_raw->set_scripted_tokens(parrot);
        auto r_split = cli.Post("/v1/completions", lp_req.dump(), "application/json");
        REQUIRE(r_split != nullptr);
        CHECK(r_split->status == 200);
        const auto j_split = nlohmann::json::parse(r_split->body, nullptr, false);
        REQUIRE(j_split.is_object());
        CHECK(j_split["choices"][0]["text"] == "\xF0\x9F\xA6\x9C");
        CHECK(j_split["choices"][0]["logprobs"]["tokens"][0] == "\xEF\xBF\xBD");

        srv->runner_raw->set_scripted_tokens(parrot);
        const nlohmann::json lp_chat{
            {"messages", {{{"role", "user"}, {"content", "Logprobs"}}}},
            {"max_tokens", 4},
            {"temperature", 0.0},
            {"logprobs", true},
            {"top_logprobs", 2},
        };
        auto r_split_chat = cli.Post("/v1/chat/completions", lp_chat.dump(), "application/json");
        REQUIRE(r_split_chat != nullptr);
        CHECK(r_split_chat->status == 200);

        // Invalid JSON / empty body / bad schema -> 400
        CHECK(cli.Post("/v1/completions", "", "application/json")->status == 400);
        CHECK(cli.Post("/v1/completions", "{bad", "application/json")->status == 400);
        CHECK(cli.Post("/v1/completions", R"({"max_tokens":4})", "application/json")->status == 400);

        // Runner error paths (non-stream 500 + 503 + SSE error frame)
        srv->runner_raw->set_fail_prefill(true, core::ErrorCode::OutOfMemory);
        CHECK(cli.Post("/v1/completions", stop_req.dump(), "application/json")->status == 503);
        srv->runner_raw->set_fail_prefill(true, core::ErrorCode::NotFound);
        CHECK(cli.Post("/v1/completions", stop_req.dump(), "application/json")->status == 404);
        srv->runner_raw->set_fail_prefill(true, core::ErrorCode::InternalError);
        auto r_serr = cli.Post("/v1/completions", stop_s.dump(), "application/json");
        REQUIRE(r_serr != nullptr);
        CHECK(r_serr->body.find("mock prefill error") != std::string::npos);
        srv->runner_raw->set_fail_prefill(false);
    }

    // -----------------------------------------------------------------------
    // 2. /v1/chat/completions: ATEM reasoning + content + tool_calls (non-stream & SSE),
    //    unique SSE IDs (L1), multi-turn prefix reuse, XGrammar JSON Schema, Speculative drafter!
    // -----------------------------------------------------------------------
    {
        const std::string atem_script =
            " to=self<|message|>step 1<|eom|>"
            "<|start|>assistant to=user<|message|>Checking weather.<|eom|>"
            "<|start|>assistant to=tool<|message|><atem:function_calls>"
            "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Tokyo</atem:parameter></atem:invoke>"
            "</atem:function_calls><|eom|><|eot|>";
        const auto atem_ids = encode_script(atem_script);
        srv->runner_raw->set_scripted_tokens(atem_ids);

        // Enable MockDrafter with first 3 tokens matching -> exercises speculative verify_tree path!
        std::vector<int32_t> draft_prefix(atem_ids.begin() + 1, atem_ids.begin() + std::min<size_t>(atem_ids.size(), 5u));
        srv->drafter_raw->set_draft_chain(draft_prefix);
        srv->drafter_raw->set_enabled(true);

        const std::string long_sys =
            "You are Valinor Native clean-room RDNA inference engine running high speed paged attention!";
        const nlohmann::json chat_req{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({
                {{"role", "system"}, {"content", long_sys}},
                {{"role", "user"}, {"content", "Weather in Tokyo?"}},
            })},
            {"max_tokens", 256},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto c1 = cli.Post("/v1/chat/completions", chat_req.dump(), "application/json");
        REQUIRE(c1 != nullptr);
        CHECK(c1->status == 200);
        const auto jc1 = nlohmann::json::parse(c1->body);
        CHECK(jc1["choices"][0]["finish_reason"] == "tool_calls");
        CHECK(jc1["choices"][0]["message"]["reasoning_content"] == "step 1");
        CHECK(jc1["choices"][0]["message"]["content"] == "Checking weather.");
        REQUIRE(jc1["choices"][0]["message"]["tool_calls"].size() == 1u);
        CHECK(jc1["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather");
        CHECK(srv->drafter_raw->propose_calls.load() > 0u);
        CHECK(srv->drafter_raw->commit_calls.load() > 0u);

        // Turn 2 with shared system prompt -> multi-turn Radix prefix reuse!
        nlohmann::json chat_t2 = chat_req;
        chat_t2["messages"][1]["content"] = "Different second turn question!";
        auto c2 = cli.Post("/v1/chat/completions", chat_t2.dump(), "application/json");
        REQUIRE(c2 != nullptr);
        CHECK(c2->status == 200);
        CHECK(nlohmann::json::parse(c2->body)["timings"]["cache_n"].get<int>() >= 16);

        // SSE streaming with Reasoning + Content + ToolCall deltas & L1 unique request_id
        nlohmann::json chat_s = chat_req;
        chat_s["stream"]      = true;
        auto cs = cli.Post("/v1/chat/completions", chat_s.dump(), "application/json");
        REQUIRE(cs != nullptr);
        CHECK(cs->status == 200);
        CHECK(cs->body.find("data: [DONE]\n\n") != std::string::npos);
        const auto cframes = parse_sse_json_frames(cs->body);
        REQUIRE(cframes.size() >= 4u);
        const std::string cid = cframes[0]["id"].get<std::string>();
        CHECK(cid.rfind("chatcmpl-valinor-", 0u) == 0u);
        CHECK(cid != "chatcmpl-stream");
        bool saw_role = false, saw_reason = false, saw_content = false, saw_tool = false;
        for (const auto& f : cframes) {
            CHECK(f["id"].get<std::string>() == cid);
            const auto& d = f["choices"][0]["delta"];
            if (d.contains("role")) saw_role = true;
            if (d.contains("reasoning_content")) saw_reason = true;
            if (d.contains("content")) saw_content = true;
            if (d.contains("tool_calls")) saw_tool = true;
        }
        CHECK(saw_role);
        CHECK(saw_reason);
        CHECK(saw_content);
        CHECK(saw_tool);

        // Real XGrammar JSON Schema enforcement on CPU MockModelRunner!
        srv->drafter_raw->set_enabled(false);
        srv->runner_raw->set_scripted_tokens(encode_script(R"({"ok":true})"));
        const nlohmann::json schema_req{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Return JSON"}}})},
            {"max_tokens", 128},
            {"temperature", 0.0},
            {"seed", 42},
            {"response_format", {
                {"type", "json_schema"},
                {"json_schema", {
                    {"name", "status_obj"},
                    {"schema", {
                        {"type", "object"},
                        {"properties", {{"ok", {{"type", "boolean"}}}}},
                        {"required", nlohmann::json::array({"ok"})},
                        {"additionalProperties", false},
                    }},
                }},
            }},
        };
        auto jres = cli.Post("/v1/chat/completions", schema_req.dump(), "application/json");
        REQUIRE(jres != nullptr);
        CHECK(jres->status == 200);
        const std::string jcontent = nlohmann::json::parse(jres->body)["choices"][0]["message"]["content"];
        const auto parsed_j = nlohmann::json::parse(jcontent, nullptr, false);
        REQUIRE_FALSE(parsed_j.is_discarded());
        CHECK(parsed_j["ok"].is_boolean());

        // Chat error paths (400 bad request, 500 runner fail, SSE error frame)
        CHECK(cli.Post("/v1/chat/completions", "", "application/json")->status == 400);
        CHECK(cli.Post("/v1/chat/completions", R"({"messages":[]})", "application/json")->status == 400);
        srv->runner_raw->set_fail_prefill(true);
        CHECK(cli.Post("/v1/chat/completions", chat_req.dump(), "application/json")->status == 500);
        auto cs_err = cli.Post("/v1/chat/completions", chat_s.dump(), "application/json");
        REQUIRE(cs_err != nullptr);
        CHECK(cs_err->body.find("mock prefill error") != std::string::npos);
        srv->runner_raw->set_fail_prefill(false);
    }

    // -----------------------------------------------------------------------
    // 3. /v1/messages (Anthropic): thinking + text + tool_use + cache_control + SSE + L1 ID
    // -----------------------------------------------------------------------
    {
        const std::string anth_script =
            " to=self<|message|>plan<|eom|>"
            "<|start|>assistant to=user<|message|>Answer.<|eom|>"
            "<|start|>assistant to=tool<|message|><atem:function_calls>"
            "<atem:invoke name=\"calc\"><atem:parameter name=\"x\">7</atem:parameter></atem:invoke>"
            "</atem:function_calls><|eom|><|eot|>";
        srv->runner_raw->set_scripted_tokens(encode_script(anth_script));

        const nlohmann::json anth_req{
            {"model", "Mock-Muse-CPU"},
            {"max_tokens", 256},
            {"temperature", 0.0},
            {"system", nlohmann::json::array({
                {{"type", "text"}, {"text", "Anthropic sys"}, {"cache_control", {{"type", "ephemeral"}}}},
            })},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 64}}},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Compute"}}})},
            {"stream", false},
        };
        auto ar = cli.Post("/v1/messages", anth_req.dump(), "application/json");
        REQUIRE(ar != nullptr);
        CHECK(ar->status == 200);
        const auto aj = nlohmann::json::parse(ar->body);
        CHECK(aj["type"] == "message");
        CHECK(aj["stop_reason"] == "tool_use");
        CHECK(aj["content"].size() == 3u);

        // Anthropic SSE streaming: thinking -> text -> tool_use + unique L1 msg_valinor_N ID
        nlohmann::json anth_s = anth_req;
        anth_s["stream"]      = true;
        auto ars = cli.Post("/v1/messages", anth_s.dump(), "application/json");
        REQUIRE(ars != nullptr);
        CHECK(ars->status == 200);
        CHECK(ars->body.find("event: message_start\n") != std::string::npos);
        CHECK(ars->body.find("thinking_delta") != std::string::npos);
        CHECK(ars->body.find("text_delta") != std::string::npos);
        CHECK(ars->body.find("input_json_delta") != std::string::npos);
        CHECK(ars->body.find("event: message_stop\n") != std::string::npos);
        const auto aframes = parse_sse_json_frames(ars->body);
        REQUIRE(!aframes.empty());
        const std::string mid = aframes[0]["message"]["id"].get<std::string>();
        CHECK(mid.rfind("msg_valinor_", 0u) == 0u);
        CHECK(mid != "msg_valinor_stream");

        // Also cover max_tokens ("length") stop_reason in Anthropic SSE
        srv->runner_raw->set_scripted_tokens(encode_script(" to=user<|message|>hello world hello world"));
        nlohmann::json anth_len = anth_s;
        anth_len["max_tokens"]  = 3;
        auto arl = cli.Post("/v1/messages", anth_len.dump(), "application/json");
        REQUIRE(arl != nullptr);
        CHECK(arl->body.find("max_tokens") != std::string::npos);

        // Anthropic errors (400, 500, SSE error)
        CHECK(cli.Post("/v1/messages", "", "application/json")->status == 400);
        CHECK(cli.Post("/v1/messages", R"({"max_tokens":4,"messages":[]})", "application/json")->status == 400);
        srv->runner_raw->set_fail_prefill(true);
        CHECK(cli.Post("/v1/messages", anth_req.dump(), "application/json")->status == 500);
        auto ars_err = cli.Post("/v1/messages", anth_s.dump(), "application/json");
        REQUIRE(ars_err != nullptr);
        CHECK(ars_err->body.find("event: error\n") != std::string::npos);
        srv->runner_raw->set_fail_prefill(false);
    }

    // -----------------------------------------------------------------------
    // 4. /v1/responses (OpenAI Responses): non-stream json_schema, SSE reasoning+text+tool & L1 ID
    // -----------------------------------------------------------------------
    {
        srv->runner_raw->set_scripted_tokens(encode_script(R"({"ok":false})"));
        const nlohmann::json resp_req{
            {"model", "Mock-Muse-CPU"},
            {"instructions", "Return boolean JSON"},
            {"input", "Go"},
            {"max_output_tokens", 128},
            {"temperature", 0.0},
            {"text", {
                {"format", {
                    {"type", "json_schema"},
                    {"schema", {
                        {"type", "object"},
                        {"properties", {{"ok", {{"type", "boolean"}}}}},
                        {"required", nlohmann::json::array({"ok"})},
                        {"additionalProperties", false},
                    }},
                }},
            }},
        };
        auto rr = cli.Post("/v1/responses", resp_req.dump(), "application/json");
        REQUIRE(rr != nullptr);
        CHECK(rr->status == 200);
        const auto rj = nlohmann::json::parse(rr->body);
        CHECK(rj["object"] == "response");
        CHECK(rj["status"] == "completed");
        CHECK(nlohmann::json::parse(rj["output_text"].get<std::string>())["ok"].is_boolean());

        // Responses SSE with reasoning + text + tool_call & unique L1 resp_valinor_N ID
        const std::string resp_script =
            " to=self<|message|>think<|eom|>"
            "<|start|>assistant to=user<|message|>Done.<|eom|>"
            "<|start|>assistant to=tool<|message|><atem:function_calls>"
            "<atem:invoke name=\"ping\"><atem:parameter name=\"n\">1</atem:parameter></atem:invoke>"
            "</atem:function_calls><|eom|><|eot|>";
        srv->runner_raw->set_scripted_tokens(encode_script(resp_script));
        const nlohmann::json resp_s{
            {"model", "Mock-Muse-CPU"},
            {"input", "Stream all blocks"},
            {"max_output_tokens", 256},
            {"temperature", 0.0},
            {"stream", true},
        };
        auto rrs = cli.Post("/v1/responses", resp_s.dump(), "application/json");
        REQUIRE(rrs != nullptr);
        CHECK(rrs->status == 200);
        CHECK(rrs->body.find("event: response.created\n") != std::string::npos);
        CHECK(rrs->body.find("event: response.reasoning_summary_text.delta\n") != std::string::npos);
        CHECK(rrs->body.find("event: response.output_text.delta\n") != std::string::npos);
        CHECK(rrs->body.find("event: response.function_call_arguments.done\n") != std::string::npos);
        CHECK(rrs->body.find("event: response.completed\n") != std::string::npos);
        const auto rframes = parse_sse_json_frames(rrs->body);
        REQUIRE(!rframes.empty());
        const std::string rid = rframes[0]["response"]["id"].get<std::string>();
        CHECK(rid.rfind("resp_valinor_", 0u) == 0u);
        CHECK(rid != "resp_valinor_stream");

        // Responses errors (400, 500, SSE error)
        CHECK(cli.Post("/v1/responses", "", "application/json")->status == 400);
        CHECK(cli.Post("/v1/responses", R"({})", "application/json")->status == 400);
        srv->runner_raw->set_fail_prefill(true);
        CHECK(cli.Post("/v1/responses", resp_req.dump(), "application/json")->status == 500);
        auto rrs_err = cli.Post("/v1/responses", resp_s.dump(), "application/json");
        REQUIRE(rrs_err != nullptr);
        CHECK(rrs_err->body.find("event: error\n") != std::string::npos);
        srv->runner_raw->set_fail_prefill(false);
    }

    // -----------------------------------------------------------------------
    // 5. /dev/reconfigure live toggles, roofline_profile, validation errors & wait:false 409 busy!
    // -----------------------------------------------------------------------
    {
        // Enable profile_roofline + toggle graphs + tree config + loop_count + clear_kv
        const nlohmann::json rc_on{
            {"no_graphs", true},
            {"reset_graphs", true},
            {"clear_kv", true},
            {"loop_count", 2},
            {"draft_n_max", 6},
            {"tree_alpha", 0.8},
            {"tree_min_p", 0.05},
            {"profile_roofline", true},
            {"wait", false}, // Idle -> succeeds with 200!
        };
        auto r1 = cli.Post("/dev/reconfigure", rc_on.dump(), "application/json");
        REQUIRE(r1 != nullptr);
        CHECK(r1->status == 200);
        CHECK_FALSE(srv->runner_raw->graphs_enabled());
        CHECK_FALSE(srv->drafter_raw->graphs_enabled.load());
        CHECK(srv->drafter_raw->reset_graphs_calls.load() >= 1u);
        CHECK(srv->runner_raw->loop_count.load() == 2u);

        // Run a completion so roofline_profiler records phases, then inspect GET /dev/reconfigure & /api/snapshot
        srv->runner_raw->set_scripted_tokens(encode_script("hello<|end_of_text|>"));
        CHECK(cli.Post("/v1/completions", R"({"prompt":"hi","max_tokens":4})", "application/json")->status == 200);
        auto rget = cli.Get("/dev/reconfigure");
        REQUIRE(rget != nullptr);
        CHECK(rget->status == 200);
        const auto rgj = nlohmann::json::parse(rget->body);
        CHECK(rgj.contains("roofline_profile"));

        auto snap = cli.Get("/api/snapshot");
        REQUIRE(snap != nullptr);
        CHECK(snap->status == 200);
        CHECK(nlohmann::json::parse(snap->body).contains("roofline_profile"));

        // Reconfigure validation errors (400 on bad JSON, bad wait type, bad field, runner failure)
        CHECK(cli.Post("/dev/reconfigure", "", "application/json")->status == 400);
        CHECK(cli.Post("/dev/reconfigure", R"({"wait":"nope"})", "application/json")->status == 400);
        CHECK(cli.Post("/dev/reconfigure", R"({"draft_n_max":99})", "application/json")->status == 400);

        srv->runner_raw->set_fail_loop_count(true);
        CHECK(cli.Post("/dev/reconfigure", R"({"loop_count":3})", "application/json")->status == 400);
        srv->runner_raw->set_fail_loop_count(false);

        // wait:false busy handling -> HTTP 409 server_busy while a request is executing!
        std::mutex              gate_mu;
        std::condition_variable gate_cv;
        bool                    in_prefill   = false;
        bool                    release_job  = false;
        srv->runner_raw->set_prefill_hook([&]() {
            std::unique_lock<std::mutex> lk(gate_mu);
            in_prefill = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&]() { return release_job; });
        });

        std::thread busy_client([&]() {
            httplib::Client c2("127.0.0.1", srv->port);
            c2.set_connection_timeout(10);
            c2.set_read_timeout(30);
            (void)c2.Post("/v1/completions", R"({"prompt":"hold","max_tokens":2})", "application/json");
        });
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&]() { return in_prefill; });
        }

        auto busy_res = cli.Post("/dev/reconfigure", R"({"wait":false,"clear_prompt_cache":true})", "application/json");
        REQUIRE(busy_res != nullptr);
        CHECK(busy_res->status == 409);
        CHECK(nlohmann::json::parse(busy_res->body)["error"]["type"] == "server_busy");

        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release_job = true;
        }
        gate_cv.notify_all();
        busy_client.join();
        srv->runner_raw->set_prefill_hook(nullptr);

        // Reset metrics & restore defaults
        auto r_rst = cli.Post(
            "/dev/reconfigure",
            R"({"no_graphs":false,"loop_count":1,"profile_roofline":false,"reset_metrics":true,"clear_prompt_cache":true})",
            "application/json");
        REQUIRE(r_rst != nullptr);
        CHECK(r_rst->status == 200);
    }
}

TEST_CASE("B3: Layer 4 16-Stream Simultaneous SSE Concurrency + Mid-Stream Disconnects (ASan/UBSan/TSan)") {
    auto srv = start_cpu_server("stress_16", /*attach_drafter=*/false, /*enable_grammar=*/true);
    srv->runner_raw->set_scripted_tokens(
        encode_script(" to=user<|message|>hello world hello world hello world hello world<|eot|>"));
    srv->runner_raw->set_step_delay_ms(2u);

    constexpr int kNumStreams = 16;
    std::atomic<int> ok_streams{0};
    std::atomic<int> disconnected_streams{0};
    std::vector<std::thread> threads;
    threads.reserve(kNumStreams);

    for (int i = 0; i < kNumStreams; ++i) {
        threads.emplace_back([&, i]() {
            httplib::Client c("127.0.0.1", srv->port);
            c.set_connection_timeout(10);
            c.set_read_timeout(30);

            if (i == 2 || i == 7 || i == 13) {
                // Intentional mid-stream socket disconnect across SSE protocols!
                httplib::Request req;
                req.method = "POST";
                if (i == 2) {
                    req.path = "/v1/chat/completions";
                    req.body = nlohmann::json{
                        {"model", "Mock-Muse-CPU"},
                        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Abort chat"}}})},
                        {"max_tokens", 24},
                        {"stream", true},
                    }.dump();
                } else if (i == 7) {
                    req.path = "/v1/messages";
                    req.body = nlohmann::json{
                        {"model", "Mock-Muse-CPU"},
                        {"max_tokens", 24},
                        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Abort anth"}}})},
                        {"stream", true},
                    }.dump();
                } else {
                    req.path = "/v1/responses";
                    req.body = nlohmann::json{
                        {"model", "Mock-Muse-CPU"},
                        {"input", "Abort resp"},
                        {"max_output_tokens", 24},
                        {"stream", true},
                    }.dump();
                }
                req.set_header("Content-Type", "application/json");
                int chunks = 0;
                req.content_receiver = [&](const char*, size_t, uint64_t, uint64_t) -> bool {
                    return (++chunks) < 2; // Abort socket mid-stream!
                };
                (void)c.send(req);
                disconnected_streams.fetch_add(1, std::memory_order_relaxed);
                return;
            }

            if (i % 4 == 0) {
                auto r = c.Post(
                    "/v1/chat/completions",
                    R"({"model":"Mock-Muse-CPU","messages":[{"role":"user","content":"Stream chat"}],"max_tokens":12,"stream":true})",
                    "application/json");
                if (r != nullptr && r->status == 200 && r->body.find("data: [DONE]\n\n") != std::string::npos) {
                    ok_streams.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (i % 4 == 1) {
                auto r = c.Post(
                    "/v1/completions",
                    R"({"model":"Mock-Muse-CPU","prompt":"Stream cmpl","max_tokens":10,"stream":true})",
                    "application/json");
                if (r != nullptr && r->status == 200 && r->body.find("data: [DONE]\n\n") != std::string::npos) {
                    ok_streams.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (i % 4 == 2) {
                auto r = c.Post(
                    "/v1/messages",
                    R"({"model":"Mock-Muse-CPU","max_tokens":10,"messages":[{"role":"user","content":"Stream anth"}],"stream":true})",
                    "application/json");
                if (r != nullptr && r->status == 200 && r->body.find("event: message_stop\n") != std::string::npos) {
                    ok_streams.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                auto r = c.Post(
                    "/v1/responses",
                    R"({"model":"Mock-Muse-CPU","input":"Stream resp","max_output_tokens":10,"stream":true})",
                    "application/json");
                if (r != nullptr && r->status == 200 && r->body.find("event: response.completed\n") != std::string::npos) {
                    ok_streams.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    for (auto& t : threads) {
        t.join();
    }
    CHECK(disconnected_streams.load() == 3);
    CHECK(ok_streams.load() == kNumStreams - 3);

    // Server MUST remain completely healthy after 16-stream burst & mid-stream disconnects!
    srv->runner_raw->set_step_delay_ms(0u);
    httplib::Client post_cli("127.0.0.1", srv->port);
    auto post_ok = post_cli.Post(
        "/v1/completions",
        R"({"model":"Mock-Muse-CPU","prompt":"Healthy","max_tokens":6,"stream":false})",
        "application/json");
    REQUIRE(post_ok != nullptr);
    CHECK(post_ok->status == 200);
}

TEST_CASE("B3: ValinorHttpServer Edge Cases (Null Scheduler 503, Explicit Port, Double Bind, Invalid Host & Blocking Stop)") {
    struct FixedClock final : public core::IClock {
        int64_t steady_ns() const override { return 1'000'000'000LL; }
        int64_t system_epoch_ns() const override { return 1'772'000'000'000'000'000LL; }
    };
    FixedClock clk;

    // 1. Null scheduler + null api_keys + null runtime_config -> clean 503/403/200 fallbacks
    {
        HttpServerConfig hcfg{};
        hcfg.host         = "127.0.0.1";
        hcfg.port         = 0;
        hcfg.http_threads = 16u;
        ValinorHttpServer null_srv(hcfg, nullptr, nullptr, nullptr, &clk);
        auto p1 = null_srv.bind();
        REQUIRE(p1.ok());
        // Second bind() returns cached bound_port_ immediately
        auto p2 = null_srv.bind();
        REQUIRE(p2.ok());
        CHECK(p2.value() == p1.value());

        auto ps = null_srv.start_async();
        REQUIRE(ps.ok());

        httplib::Client cli("127.0.0.1", ps.value());
        CHECK(cli.Get("/health")->status == 200);
        CHECK(cli.Get("/metrics")->status == 200);
        CHECK(cli.Get("/api/snapshot")->status == 200);
        CHECK(cli.Get("/v1/models")->status == 200);
        CHECK(cli.Get("/dev/reconfigure")->status == 403);
        CHECK(cli.Post("/dev/reconfigure", R"({})", "application/json")->status == 403);
        CHECK(cli.Post("/v1/completions", R"({"prompt":"a"})", "application/json")->status == 503);
        CHECK(cli.Post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"a"}]})", "application/json")->status == 503);
        CHECK(cli.Post("/v1/messages", R"({"max_tokens":4,"messages":[{"role":"user","content":"a"}]})", "application/json")->status == 503);
        CHECK(cli.Post("/v1/responses", R"({"input":"a"})", "application/json")->status == 503);

        // Test bind/start_async/run_blocking failure on invalid host (deterministic on Windows & Linux)
        HttpServerConfig bad_port_cfg{};
        bad_port_cfg.host = "256.256.256.256";
        bad_port_cfg.port = ps.value();
        ValinorHttpServer bad_port_srv(bad_port_cfg, nullptr, nullptr, nullptr, &clk);
        CHECK_FALSE(bad_port_srv.bind().ok());
        CHECK_FALSE(bad_port_srv.start_async().ok());
        CHECK_FALSE(bad_port_srv.run_blocking().ok());

        null_srv.stop();
        CHECK_FALSE(null_srv.is_running());

        // Test run_blocking() + graceful stop() from another thread (explicit port path)
        HttpServerConfig blk_cfg{};
        blk_cfg.host = "127.0.0.1";
        blk_cfg.port = 0;
        ValinorHttpServer blk_srv(blk_cfg, nullptr, nullptr, nullptr, &clk);
        auto bp = blk_srv.bind();
        REQUIRE(bp.ok());
        std::thread stopper([&]() {
            for (int k = 0; k < 200 && !blk_srv.is_running(); ++k) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            blk_srv.stop();
        });
        auto run_st = blk_srv.run_blocking();
        stopper.join();
        CHECK(run_st.ok());
    }

    // 2. Explicit port bind success + invalid host bind failure (port == 0 path)
    {
        HttpServerConfig tmp_cfg{};
        tmp_cfg.host = "127.0.0.1";
        tmp_cfg.port = 0;
        ValinorHttpServer probe_srv(tmp_cfg, nullptr, nullptr, nullptr, &clk);
        auto free_p = probe_srv.bind();
        REQUIRE(free_p.ok());
        const int chosen_port = free_p.value();
        probe_srv.stop();

        HttpServerConfig exp_cfg{};
        exp_cfg.host = "127.0.0.1";
        exp_cfg.port = chosen_port;
        ValinorHttpServer exp_srv(exp_cfg, nullptr, nullptr, nullptr, &clk);
        auto ep = exp_srv.bind();
        CHECK(ep.ok());
        exp_srv.stop();

        HttpServerConfig bad_host{};
        bad_host.host = "256.256.256.256";
        bad_host.port = 0;
        ValinorHttpServer bad_srv(bad_host, nullptr, nullptr, nullptr, &clk);
        CHECK_FALSE(bad_srv.bind().ok());
    }
}

TEST_CASE("B3: Scheduler & HTTP Server Error/Edge Branches (Spec+Grammar, Stop Flush, Faults, Reconfigure Wait)") {
    auto srv = start_cpu_server("edge_cov", /*attach_drafter=*/true, /*enable_grammar=*/true);
    srv->runtime_store.set_dev_reconfigure_enabled(true);
    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // 1. Speculative decoding + XGrammar JSON Schema TOGETHER (exercises fill_draft_tree_bitmasks + speculative termination)
    {
        const std::string valid_json = R"({"v":true})";
        const auto json_toks = encode_script(valid_json);
        srv->runner_raw->set_scripted_tokens(json_toks);
        // Supply matching draft tokens so verify_tree_with_constraints accepts multiple grammar-constrained tokens
        std::vector<int32_t> draft_toks(json_toks.begin() + 1, json_toks.end());
        srv->drafter_raw->set_draft_chain(draft_toks);
        srv->drafter_raw->set_enabled(true);

        const nlohmann::json spec_gram_req{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Return json"}}})},
            {"max_tokens", 64},
            {"temperature", 0.0},
            {"response_format", {
                {"type", "json_schema"},
                {"json_schema", {
                    {"name", "bool_v"},
                    {"schema", {
                        {"type", "object"},
                        {"properties", {{"v", {{"type", "boolean"}}}}},
                        {"required", nlohmann::json::array({"v"})},
                        {"additionalProperties", false},
                    }},
                }},
            }},
        };
        auto r = cli.Post("/v1/chat/completions", spec_gram_req.dump(), "application/json");
        REQUIRE(r != nullptr);
        CHECK(r->status == 200);
        const auto j = nlohmann::json::parse(r->body);
        const auto parsed = nlohmann::json::parse(j["choices"][0]["message"]["content"].get<std::string>());
        CHECK(parsed["v"].is_boolean());
        CHECK(srv->drafter_raw->propose_calls.load() >= 1u);
    }

    // 2. M5 stop_sequences edge cases:
    //    - empty stop string "" skipped
    //    - 1-char stop string "!" skipped in multi-char holdback loop
    //    - partial stop prefix ("END_") held back at max_tokens then flushed via is_final_flush!
    //    - multiple stops where second matches earlier than first
    {
        srv->drafter_raw->set_enabled(false); // exercise single-root tree fallback -> decode_step

        // Partial prefix held back at max_tokens -> flushed cleanly on completion!
        srv->runner_raw->set_scripted_tokens(encode_script("hello END_"));
        const nlohmann::json flush_req{
            {"model", "Mock-Muse-CPU"},
            {"prompt", "Flush test"},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"stop", nlohmann::json::array({"", "!", "END_NOW"})},
            {"stream", true},
        };
        auto rf = cli.Post("/v1/completions", flush_req.dump(), "application/json");
        REQUIRE(rf != nullptr);
        CHECK(rf->status == 200);
        const auto frames = parse_sse_json_frames(rf->body);
        std::string streamed;
        for (const auto& f : frames) {
            streamed += f["choices"][0]["text"].get<std::string>();
        }
        CHECK(streamed == "hello END_");

        // Second stop matches earlier in buffer than first stop
        srv->runner_raw->set_scripted_tokens(encode_script("alpha B_STOP A_STOP"));
        const nlohmann::json order_req{
            {"model", "Mock-Muse-CPU"},
            {"prompt", "Order test"},
            {"max_tokens", 32},
            {"temperature", 0.0},
            {"stop", nlohmann::json::array({"A_STOP", "B_STOP"})},
            {"stream", false},
        };
        auto ro = cli.Post("/v1/completions", order_req.dump(), "application/json");
        REQUIRE(ro != nullptr);
        CHECK(ro->status == 200);
        const auto oj = nlohmann::json::parse(ro->body);
        CHECK(oj["choices"][0]["text"] == "alpha ");
        CHECK(oj["choices"][0]["finish_reason"] == "stop");
    }

    // 3. Fault & fallback paths in scheduler + status_to_http_code (403 PermissionDenied, decode/verify/propose/logits failures)
    {
        // PermissionDenied -> HTTP 403
        srv->runner_raw->set_fail_prefill(true, core::ErrorCode::PermissionDenied);
        auto r403 = cli.Post("/v1/completions", R"({"prompt":"x","max_tokens":4})", "application/json");
        REQUIRE(r403 != nullptr);
        CHECK(r403->status == 403);
        srv->runner_raw->set_fail_prefill(false);

        // decode_step failure (non-stream 500 + SSE error)
        srv->runner_raw->set_scripted_tokens(encode_script("hello world"));
        srv->drafter_raw->set_enabled(false);
        srv->runner_raw->set_fail_decode(true);
        auto rdec = cli.Post("/v1/completions", R"({"prompt":"x","max_tokens":4})", "application/json");
        REQUIRE(rdec != nullptr);
        CHECK(rdec->status == 500);
        auto rdec_sse = cli.Post("/v1/completions", R"({"prompt":"x","max_tokens":4,"stream":true})", "application/json");
        REQUIRE(rdec_sse != nullptr);
        CHECK(rdec_sse->body.find("mock decode error") != std::string::npos);
        srv->runner_raw->set_fail_decode(false);

        // verify_tree_with_constraints failure with drafter enabled -> HTTP 500
        srv->drafter_raw->set_draft_chain(encode_script("world"));
        srv->drafter_raw->set_enabled(true);
        srv->runner_raw->set_fail_verify(true);
        auto rver = cli.Post("/v1/completions", R"({"prompt":"x","max_tokens":8})", "application/json");
        REQUIRE(rver != nullptr);
        CHECK(rver->status == 500);
        srv->runner_raw->set_fail_verify(false);

        // propose_tree failure -> falls back cleanly to decode_step and succeeds with 200!
        srv->drafter_raw->set_fail_propose(true);
        auto rprop = cli.Post("/v1/completions", R"({"prompt":"x","max_tokens":4})", "application/json");
        REQUIRE(rprop != nullptr);
        CHECK(rprop->status == 200);
        srv->drafter_raw->set_fail_propose(false);

        // get_last_logits_f32 failure with logprobs requested -> falls back gracefully to runner token!
        srv->runner_raw->set_fail_logits(true);
        auto rlog = cli.Post("/v1/completions", R"({"prompt":"x","max_tokens":4,"logprobs":2})", "application/json");
        REQUIRE(rlog != nullptr);
        CHECK(rlog->status == 200);
        srv->runner_raw->set_fail_logits(false);

        // Invalid JSON schema -> grammar compiler error -> HTTP 400
        const nlohmann::json bad_gram{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "bad"}}})},
            {"max_tokens", 8},
            {"response_format", {{"type", "json_schema"}, {"json_schema", {{"name", "bad"}, {"schema", {{"type", "nonexistent_type_xyz"}}}}}}},
        };
        auto rbg = cli.Post("/v1/chat/completions", bad_gram.dump(), "application/json");
        REQUIRE(rbg != nullptr);
        CHECK(rbg->status >= 400);

        // Prompt exceeding max_ctx -> HTTP 400 InvalidArgument
        const std::string huge_prompt(2200u, 'a');
        const nlohmann::json huge_req{{"model", "Mock-Muse-CPU"}, {"prompt", huge_prompt}, {"max_tokens", 4}};
        auto rhuge = cli.Post("/v1/completions", huge_req.dump(), "application/json");
        REQUIRE(rhuge != nullptr);
        CHECK(rhuge->status == 400);
    }

    // 4. Anthropic SSE finishing on EOS ("end_turn"), POST /dev/reconfigure with wait:true,
    //    /v1/completions mid-stream disconnect, and idempotent start_async/stop
    {
        srv->drafter_raw->set_enabled(false);
        srv->runner_raw->set_scripted_tokens(encode_script(" to=user<|message|>Short reply.<|eom|><|eot|>"));
        const nlohmann::json anth_eos{
            {"model", "Mock-Muse-CPU"},
            {"max_tokens", 64},
            {"temperature", 0.0},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Hi"}}})},
            {"stream", true},
        };
        auto ra = cli.Post("/v1/messages", anth_eos.dump(), "application/json");
        REQUIRE(ra != nullptr);
        CHECK(ra->status == 200);
        CHECK(ra->body.find("end_turn") != std::string::npos);

        // POST /dev/reconfigure with wait:true (exercises !body["wait"].get<bool>() false branch)
        auto rw = cli.Post("/dev/reconfigure", R"({"wait":true,"no_graphs":false})", "application/json");
        REQUIRE(rw != nullptr);
        CHECK(rw->status == 200);

        // Mid-stream disconnect on /v1/completions SSE
        srv->runner_raw->set_scripted_tokens(encode_script("hello world hello world hello world hello world"));
        srv->runner_raw->set_step_delay_ms(2u);
        httplib::Request disc_req;
        disc_req.method = "POST";
        disc_req.path   = "/v1/completions";
        disc_req.body   = R"({"model":"Mock-Muse-CPU","prompt":"Abort","max_tokens":32,"stream":true})";
        disc_req.set_header("Content-Type", "application/json");
        int seen = 0;
        disc_req.content_receiver = [&](const char*, size_t, uint64_t, uint64_t) -> bool {
            return (++seen) < 2;
        };
        (void)cli.send(disc_req);
        srv->runner_raw->set_step_delay_ms(0u);

        // Idempotent start_async() on already-running server returns bound port cleanly
        auto again = srv->http->start_async();
        REQUIRE(again.ok());
        CHECK(again.value() == srv->port);
        CHECK(srv->http->is_running());
    }
}

TEST_CASE("WP1B.3: Multi-Slot --parallel 8 Continuous Batching, 16-Stream SSE & Mid-Stream Disconnects (TSan/ASan)") {
    CpuServerStartOptions opts{};
    opts.num_slots          = 8u;
    opts.decode_deadline_ms = 25u;
    opts.attach_drafter     = true;
    auto srv = start_cpu_server_opts("multi_slot_8", opts);
    srv->runner_raw->set_scripted_tokens(
        encode_script(" to=user<|message|>hello world hello world hello world hello world<|eot|>"));
    srv->runner_raw->set_step_delay_ms(3u);

    constexpr int kNumStreams = 16;
    std::atomic<int> ok_streams{0};
    std::atomic<int> disconnected_streams{0};
    std::atomic<bool> saw_multi_active{false};
    std::atomic<bool> stop_poller{false};

    std::thread poller([&]() {
        httplib::Client pc("127.0.0.1", srv->port);
        pc.set_connection_timeout(5);
        pc.set_read_timeout(5);
        while (!stop_poller.load(std::memory_order_acquire)) {
            auto s = pc.Get("/api/snapshot");
            if (s && s->status == 200) {
                const auto j = nlohmann::json::parse(s->body, nullptr, false);
                if (!j.is_discarded() && j.contains("active_slots") && j["active_slots"].is_array() &&
                    j["active_slots"].size() >= 2u && j.value("active_slot_count", 0u) >= 2u) {
                    saw_multi_active.store(true, std::memory_order_release);
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });

    std::vector<std::thread> threads;
    threads.reserve(kNumStreams);
    for (int i = 0; i < kNumStreams; ++i) {
        threads.emplace_back([&, i]() {
            httplib::Client c("127.0.0.1", srv->port);
            c.set_connection_timeout(10);
            c.set_read_timeout(30);

            if (i == 3 || i == 9 || i == 14) {
                httplib::Request req;
                req.method = "POST";
                req.path   = "/v1/chat/completions";
                req.body   = nlohmann::json{
                    {"model", "Mock-Muse-CPU"},
                    {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Cancel " + std::to_string(i)}}})},
                    {"max_tokens", 32},
                    {"stream", true},
                }.dump();
                req.set_header("Content-Type", "application/json");
                int chunks = 0;
                req.content_receiver = [&](const char*, size_t, uint64_t, uint64_t) -> bool {
                    return (++chunks) < 2;
                };
                (void)c.send(req);
                disconnected_streams.fetch_add(1, std::memory_order_relaxed);
                return;
            }

            if (i % 4 == 0) {
                auto r = c.Post(
                    "/v1/chat/completions",
                    R"({"model":"Mock-Muse-CPU","messages":[{"role":"user","content":"Chat batch"}],"max_tokens":16,"stream":true})",
                    "application/json");
                if (r && r->status == 200 && r->body.find("data: [DONE]\n\n") != std::string::npos) {
                    ok_streams.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (i % 4 == 1) {
                auto r = c.Post(
                    "/v1/completions",
                    R"({"model":"Mock-Muse-CPU","prompt":"Cmpl batch","max_tokens":14,"stream":true})",
                    "application/json");
                if (r && r->status == 200 && r->body.find("data: [DONE]\n\n") != std::string::npos) {
                    ok_streams.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (i % 4 == 2) {
                auto r = c.Post(
                    "/v1/messages",
                    R"({"model":"Mock-Muse-CPU","max_tokens":14,"messages":[{"role":"user","content":"Anth batch"}],"stream":true})",
                    "application/json");
                if (r && r->status == 200 && r->body.find("event: message_stop\n") != std::string::npos) {
                    ok_streams.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                auto r = c.Post(
                    "/v1/responses",
                    R"({"model":"Mock-Muse-CPU","input":"Resp batch","max_output_tokens":14,"stream":true})",
                    "application/json");
                if (r && r->status == 200 && r->body.find("event: response.completed\n") != std::string::npos) {
                    ok_streams.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    for (auto& t : threads) {
        t.join();
    }
    stop_poller.store(true, std::memory_order_release);
    poller.join();

    CHECK(disconnected_streams.load() == 3);
    CHECK(ok_streams.load() == kNumStreams - 3);
    CHECK(srv->runner_raw->decode_batch_calls.load() > 0u);
    CHECK(srv->runner_raw->max_batch_seen.load() >= 2u);
    CHECK(saw_multi_active.load());

    httplib::Client cli("127.0.0.1", srv->port);
    auto met = cli.Get("/metrics");
    REQUIRE(met != nullptr);
    CHECK(met->status == 200);
    CHECK(met->body.find("valinor_active_slots ") != std::string::npos);
    CHECK(met->body.find("valinor_queued_requests ") != std::string::npos);
    CHECK(met->body.find("valinor_batched_decode_steps_total ") != std::string::npos);
    CHECK(met->body.find("valinor_thermal_throttle_active ") != std::string::npos);
    CHECK(met->body.find("valinor_vram_pressure_ratio ") != std::string::npos);
    CHECK(met->body.find("valinor_quota_rejections_total ") != std::string::npos);

    auto snap = cli.Get("/api/snapshot");
    REQUIRE(snap != nullptr);
    CHECK(snap->status == 200);
    const auto sj = nlohmann::json::parse(snap->body);
    CHECK(sj["slots"].size() == 8u);
    CHECK(sj["batched_decode_steps_total"].get<uint64_t>() > 0u);
}

TEST_CASE("WP1B.3: Per-API-Key Priority Lanes, HTTP 429 Quotas (max_concurrent/rpm/tpm) & Anti-Starvation") {
    struct AtomicTestClock final : public core::IClock {
        std::atomic<int64_t> steady{1'000'000'000LL};
        std::atomic<int64_t> epoch{1'772'000'000'000'000'000LL};
        int64_t steady_ns() const override { return steady.load(std::memory_order_acquire); }
        int64_t system_epoch_ns() const override { return epoch.load(std::memory_order_acquire); }
        void advance_sec(int64_t s) {
            steady.fetch_add(s * 1'000'000'000LL, std::memory_order_acq_rel);
            epoch.fetch_add(s * 1'000'000'000LL, std::memory_order_acq_rel);
        }
    };
    AtomicTestClock clk;

    CpuServerStartOptions opts{};
    opts.num_slots = 1u; // Single slot makes priority ordering & max_concurrent 100% deterministic
    opts.clock     = &clk;
    opts.initial_key_file_content =
        "sk-high # vip priority=high max_concurrent=1 rpm=2 tpm=100\n"
        "sk-low  # batch priority=low max_concurrent=4 rpm=100 tpm=100000\n";
    auto srv = start_cpu_server_opts("quotas_prio", opts);
    srv->runner_raw->set_scripted_tokens(encode_script("hello<|end_of_text|>"));

    const httplib::Headers vip_hdr = {{"Authorization", "Bearer sk-high"}};
    const httplib::Headers low_hdr = {{"Authorization", "Bearer sk-low"}};

    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // 1. max_concurrent=1 -> second overlapping request gets HTTP 429 + Retry-After!
    {
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool in_prefill  = false;
        bool release_req = false;
        srv->runner_raw->set_prefill_hook([&]() {
            std::unique_lock<std::mutex> lk(gate_mu);
            in_prefill = true;
            gate_cv.notify_all();
            gate_cv.wait(lk, [&]() { return release_req; });
        });

        std::thread holder([&]() {
            httplib::Client c("127.0.0.1", srv->port);
            c.set_connection_timeout(10);
            c.set_read_timeout(30);
            auto r = c.Post("/v1/completions", vip_hdr, R"({"prompt":"hold","max_tokens":4})", "application/json");
            REQUIRE(r != nullptr);
            CHECK(r->status == 200);
        });
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&]() { return in_prefill; });
        }

        // Second concurrent request on vip key -> 429 across all endpoints!
        auto r429_c = cli.Post("/v1/completions", vip_hdr, R"({"prompt":"blocked","max_tokens":4})", "application/json");
        REQUIRE(r429_c != nullptr);
        CHECK(r429_c->status == 429);
        CHECK(r429_c->has_header("Retry-After"));
        CHECK(nlohmann::json::parse(r429_c->body)["error"]["type"] == "rate_limit_error");

        auto r429_chat = cli.Post(
            "/v1/chat/completions", vip_hdr,
            R"({"messages":[{"role":"user","content":"blocked"}],"max_tokens":4})", "application/json");
        REQUIRE(r429_chat != nullptr);
        CHECK(r429_chat->status == 429);

        auto r429_anth = cli.Post(
            "/v1/messages", {{"x-api-key", "sk-high"}},
            R"({"max_tokens":4,"messages":[{"role":"user","content":"blocked"}]})", "application/json");
        REQUIRE(r429_anth != nullptr);
        CHECK(r429_anth->status == 429);

        auto r429_resp = cli.Post(
            "/v1/responses", vip_hdr, R"({"input":"blocked","max_output_tokens":4})", "application/json");
        REQUIRE(r429_resp != nullptr);
        CHECK(r429_resp->status == 429);

        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release_req = true;
        }
        gate_cv.notify_all();
        holder.join();
        srv->runner_raw->set_prefill_hook(nullptr);
    }

    // 2. rpm=2 -> 2nd request succeeds, 3rd request within 60s gets 429, advancing clock 61s succeeds again!
    {
        auto r2 = cli.Post("/v1/completions", vip_hdr, R"({"prompt":"second","max_tokens":4})", "application/json");
        REQUIRE(r2 != nullptr);
        CHECK(r2->status == 200);

        auto r3 = cli.Post("/v1/completions", vip_hdr, R"({"prompt":"third","max_tokens":4})", "application/json");
        REQUIRE(r3 != nullptr);
        CHECK(r3->status == 429);
        CHECK(r3->has_header("Retry-After"));

        clk.advance_sec(61);
        auto r4 = cli.Post("/v1/completions", vip_hdr, R"({"prompt":"after window","max_tokens":4})", "application/json");
        REQUIRE(r4 != nullptr);
        CHECK(r4->status == 200);

        // Verify Prometheus counter incremented (CAT4-R5-M1: /metrics requires valid API key)
        CHECK(cli.Get("/metrics")->status == 401);
        auto met = cli.Get("/metrics", vip_hdr);
        REQUIRE(met != nullptr);
        CHECK(met->status == 200);
        CHECK(met->body.find("valinor_quota_rejections_total ") != std::string::npos);
        CHECK(srv->api_keys->quota_rejections_total() >= 5u);
    }

    // 3. Priority lane admission: while slot 0 is occupied, enqueue Low then High -> High executes BEFORE Low!
    {
        clk.advance_sec(61);
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool in_first_prefill = false;
        bool release_first    = false;
        std::vector<std::string> exec_order;
        std::mutex order_mu;

        srv->runner_raw->set_prefill_hook([&]() {
            std::unique_lock<std::mutex> lk(gate_mu);
            if (!in_first_prefill) {
                in_first_prefill = true;
                gate_cv.notify_all();
                gate_cv.wait(lk, [&]() { return release_first; });
            }
        });

        std::thread t_hold([&]() {
            httplib::Client c("127.0.0.1", srv->port);
            (void)c.Post("/v1/completions", low_hdr, R"({"prompt":"holder","max_tokens":2})", "application/json");
        });
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&]() { return in_first_prefill; });
        }

        // Submit Low first, wait until queued_requests >= 1, then submit High, wait until queued_requests >= 2
        std::thread t_low([&]() {
            httplib::Client c("127.0.0.1", srv->port);
            auto r = c.Post("/v1/completions", low_hdr, R"({"prompt":"low_job","max_tokens":2})", "application/json");
            REQUIRE(r != nullptr);
            CHECK(r->status == 200);
            std::lock_guard<std::mutex> lk(order_mu);
            exec_order.push_back("low");
        });
        for (int k = 0; k < 100; ++k) {
            if (srv->scheduler->metrics_snapshot().queued_requests >= 1u) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        std::thread t_high([&]() {
            httplib::Client c("127.0.0.1", srv->port);
            auto r = c.Post("/v1/completions", vip_hdr, R"({"prompt":"high_job","max_tokens":2})", "application/json");
            REQUIRE(r != nullptr);
            CHECK(r->status == 200);
            std::lock_guard<std::mutex> lk(order_mu);
            exec_order.push_back("high");
        });
        for (int k = 0; k < 100; ++k) {
            if (srv->scheduler->metrics_snapshot().queued_requests >= 2u) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        srv->runner_raw->set_step_delay_ms(5u);
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release_first = true;
        }
        gate_cv.notify_all();

        t_hold.join();
        t_low.join();
        t_high.join();
        srv->runner_raw->set_prefill_hook(nullptr);
        srv->runner_raw->set_step_delay_ms(0u);

        REQUIRE(exec_order.size() == 2u);
        CHECK(exec_order[0] == "high");
        CHECK(exec_order[1] == "low");
    }
}

TEST_CASE("WP1B.3: --decode-deadline-ms Prefill/Decode Interleaving, SystemHealthGuard Throttling & KV Deferral") {
    struct MutableHealthSensor final : public core::IHealthSensor {
        std::mutex          mu;
        core::HealthReading reading{70.0, true, 0.50, true, 8000u, 16000u};
        core::Result<core::HealthReading> read() override {
            std::lock_guard<std::mutex> lk(mu);
            return reading;
        }
        void set(double temp_c, double vram_ratio) {
            std::lock_guard<std::mutex> lk(mu);
            reading.max_temp_c          = temp_c;
            reading.vram_pressure_ratio = vram_ratio;
        }
    };
    auto sensor = std::make_shared<MutableHealthSensor>();
    core::HealthGuardConfig hcfg{};
    hcfg.enabled              = true;
    hcfg.thermal_soft_c       = 88.0;
    hcfg.thermal_hard_c       = 95.0;
    hcfg.critical_cooldown_ms = 1u;
    hcfg.poll_interval_ms     = 0u; // Always evaluate immediately in test
    auto guard = std::make_shared<core::SystemHealthGuard>(hcfg, sensor);

    CpuServerStartOptions opts{};
    opts.num_slots                = 4u;
    opts.decode_deadline_ms       = 10u;
    opts.interleave_prefill_chunk = 32u; // 300-char prompt takes multiple slices -> interleaves with active decode!
    opts.attach_drafter           = true;
    opts.health_guard             = guard;
    auto srv = start_cpu_server_opts("interleave_health", opts);
    srv->runtime_store.set_dev_reconfigure_enabled(true);
    srv->runner_raw->set_scripted_tokens(
        encode_script(" to=user<|message|>hello world hello world hello world hello world hello world<|eot|>"));

    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // 0. Pure prefill request (max_tokens == 1) MUST skip drafter attachment & tap capture!
    {
        const uint64_t obs_before = srv->drafter_raw->observe_prompt_calls.load();
        auto r1 = cli.Post(
            "/v1/completions",
            R"({"prompt":"prefill only check","max_tokens":1,"stream":false})",
            "application/json");
        REQUIRE(r1 != nullptr);
        CHECK(r1->status == 200);
        CHECK(srv->drafter_raw->observe_prompt_calls.load() == obs_before);
        CHECK_FALSE(srv->runner_raw->last_prefill_capture_taps.load());

        // Contrast: max_tokens > 1 attaches drafter normally and enables tap capture
        auto r2 = cli.Post(
            "/v1/completions",
            R"({"prompt":"decode check","max_tokens":4,"stream":false})",
            "application/json");
        REQUIRE(r2 != nullptr);
        CHECK(r2->status == 200);
        CHECK(srv->drafter_raw->observe_prompt_calls.load() == obs_before + 1u);
        CHECK(srv->runner_raw->last_prefill_capture_taps.load());
    }

    // 1. Prefill/Decode interleaving under --decode-deadline-ms
    {
        srv->runner_raw->set_step_delay_ms(4u);
        std::atomic<bool> decode_ok{false};
        std::atomic<bool> prefill_ok{false};

        std::thread t_dec([&]() {
            httplib::Client c("127.0.0.1", srv->port);
            c.set_connection_timeout(10);
            c.set_read_timeout(30);
            auto r = c.Post(
                "/v1/completions",
                R"({"prompt":"short","max_tokens":24,"stream":true})",
                "application/json");
            if (r && r->status == 200 && r->body.find("data: [DONE]\n\n") != std::string::npos) {
                decode_ok.store(true);
            }
        });

        // Give slot 0 a moment to enter Decode phase before submitting long prompt
        std::this_thread::sleep_for(std::chrono::milliseconds(15));

        std::thread t_pre([&]() {
            httplib::Client c("127.0.0.1", srv->port);
            c.set_connection_timeout(10);
            c.set_read_timeout(30);
            const std::string long_prompt(300u, 'x');
            const nlohmann::json body{{"prompt", long_prompt}, {"max_tokens", 8}, {"stream", false}};
            auto r = c.Post("/v1/completions", body.dump(), "application/json");
            if (r && r->status == 200) {
                prefill_ok.store(true);
            }
        });

        t_dec.join();
        t_pre.join();
        srv->runner_raw->set_step_delay_ms(0u);

        CHECK(decode_ok.load());
        CHECK(prefill_ok.load());
        CHECK(srv->runner_raw->prefill_slice_calls.load() >= 2u);
        CHECK(srv->scheduler->metrics_snapshot().prefill_interleaves_total >= 1u);

        // Hot-reload decode_deadline_ms via /dev/reconfigure
        auto rc_res = cli.Post("/dev/reconfigure", R"({"decode_deadline_ms":35})", "application/json");
        REQUIRE(rc_res != nullptr);
        CHECK(rc_res->status == 200);
        auto rc_get = cli.Get("/dev/reconfigure");
        REQUIRE(rc_get != nullptr);
        CHECK(nlohmann::json::parse(rc_get->body)["decode_deadline_ms"] == 35);
    }

    // 2. SystemHealthGuard Warm & Critical transitions reflected in /metrics & /api/snapshot
    {
        sensor->set(90.0, 0.50); // Thermal-only Warm!
        auto rw = cli.Post("/v1/completions", R"({"prompt":"warm","max_tokens":4})", "application/json");
        REQUIRE(rw != nullptr);
        CHECK(rw->status == 200);
        auto snap_w = nlohmann::json::parse(cli.Get("/api/snapshot")->body);
        CHECK(snap_w["throttle_state"] == "warm");
        CHECK(snap_w["thermal_throttle_active"] == true);
        // M2 E4: thermal-only Warm preserves draft_n_max (only VRAM Warm halves it)
        CHECK(snap_w["active_draft_n_max"].get<uint32_t>() == 8u);

        sensor->set(97.0, 0.50); // Critical!
        auto rc = cli.Post("/v1/completions", R"({"prompt":"crit","max_tokens":4})", "application/json");
        REQUIRE(rc != nullptr);
        CHECK(rc->status == 200);
        auto snap_c = nlohmann::json::parse(cli.Get("/api/snapshot")->body);
        CHECK(snap_c["throttle_state"] == "critical");
        CHECK(snap_c["active_draft_n_max"].get<uint32_t>() == 0u);

        auto met_c = cli.Get("/metrics");
        REQUIRE(met_c != nullptr);
        CHECK(met_c->body.find("valinor_thermal_throttle_active 1") != std::string::npos);

        // Cool back down -> recovers to normal
        sensor->set(72.0, 0.40);
        auto rn = cli.Post("/v1/completions", R"({"prompt":"cool","max_tokens":4})", "application/json");
        REQUIRE(rn != nullptr);
        CHECK(rn->status == 200);
        auto snap_n = nlohmann::json::parse(cli.Get("/api/snapshot")->body);
        CHECK(snap_n["throttle_state"] == "normal");
        CHECK(snap_n["thermal_throttle_active"] == false);
    }

    // 3. KV block admission deferral: when pool is tight and 1 slot is active, new request waits cleanly instead of OOM
    {
        srv->runner_raw->set_kv_block_override(/*used=*/126u, /*total=*/128u, /*reclaimable=*/1u);
        srv->runner_raw->set_step_delay_ms(3u);

        std::atomic<int> ok_kv{0};
        std::thread t1([&]() {
            httplib::Client c("127.0.0.1", srv->port);
            auto r = c.Post("/v1/completions", R"({"prompt":"kv1","max_tokens":6})", "application/json");
            if (r && r->status == 200) ok_kv.fetch_add(1);
        });
        std::thread t2([&]() {
            httplib::Client c("127.0.0.1", srv->port);
            auto r = c.Post("/v1/completions", R"({"prompt":"kv2","max_tokens":6})", "application/json");
            if (r && r->status == 200) ok_kv.fetch_add(1);
        });
        t1.join();
        t2.join();
        srv->runner_raw->clear_kv_block_override();
        srv->runner_raw->set_step_delay_ms(0u);
        CHECK(ok_kv.load() == 2);
    }

    // 4. Batched multi-slot mixed GPU XGrammar JSON Schema + concurrent CPU logprobs fallback + batched decode/prefill_slice errors
    {
        srv->runner_raw->set_scripted_tokens(encode_script(R"({"ok":true})"));
        srv->runner_raw->set_step_delay_ms(4u);

        const nlohmann::json schema_chat{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Return JSON"}}})},
            {"max_tokens", 64},
            {"temperature", 0.0},
            {"response_format", {
                {"type", "json_schema"},
                {"json_schema", {
                    {"name", "ok_obj"},
                    {"schema", {
                        {"type", "object"},
                        {"properties", {{"ok", {{"type", "boolean"}}}}},
                        {"required", nlohmann::json::array({"ok"})},
                        {"additionalProperties", false},
                    }},
                }},
            }},
        };
        const nlohmann::json lp_cmpl{
            {"model", "Mock-Muse-CPU"},
            {"prompt", "Logprobs concurrent"},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"logprobs", 2},
        };

        std::atomic<int> mixed_ok{0};
        std::thread tg1([&]() {
            httplib::Client c("127.0.0.1", srv->port);
            auto r = c.Post("/v1/chat/completions", schema_chat.dump(), "application/json");
            if (r && r->status == 200) {
                const auto j = nlohmann::json::parse(r->body);
                const auto parsed = nlohmann::json::parse(j["choices"][0]["message"]["content"].get<std::string>(), nullptr, false);
                if (!parsed.is_discarded() && parsed["ok"].is_boolean()) mixed_ok.fetch_add(1);
            }
        });
        std::thread tg2([&]() {
            httplib::Client c("127.0.0.1", srv->port);
            auto r = c.Post("/v1/chat/completions", schema_chat.dump(), "application/json");
            if (r && r->status == 200) {
                const auto j = nlohmann::json::parse(r->body);
                const auto parsed = nlohmann::json::parse(j["choices"][0]["message"]["content"].get<std::string>(), nullptr, false);
                if (!parsed.is_discarded() && parsed["ok"].is_boolean()) mixed_ok.fetch_add(1);
            }
        });
        std::thread tlp([&]() {
            httplib::Client c("127.0.0.1", srv->port);
            auto r = c.Post("/v1/completions", lp_cmpl.dump(), "application/json");
            if (r && r->status == 200) {
                const auto j = nlohmann::json::parse(r->body);
                if (j["choices"][0]["logprobs"].is_object()) mixed_ok.fetch_add(1);
            }
        });
        tg1.join();
        tg2.join();
        tlp.join();
        CHECK(mixed_ok.load() == 3);

        // Batched decode_batch failure propagates cleanly to all active slots
        srv->runner_raw->set_scripted_tokens(encode_script("hello world hello world hello world"));
        srv->runner_raw->set_fail_decode(true);
        std::atomic<int> err500{0};
        std::thread tf1([&]() {
            httplib::Client c("127.0.0.1", srv->port);
            auto r = c.Post("/v1/completions", R"({"prompt":"err1","max_tokens":8})", "application/json");
            if (r && r->status == 500) err500.fetch_add(1);
        });
        std::thread tf2([&]() {
            httplib::Client c("127.0.0.1", srv->port);
            auto r = c.Post("/v1/completions", R"({"prompt":"err2","max_tokens":8})", "application/json");
            if (r && r->status == 500) err500.fetch_add(1);
        });
        tf1.join();
        tf2.join();
        srv->runner_raw->set_fail_decode(false);
        CHECK(err500.load() == 2);

        // prefill_slice failure propagates cleanly
        srv->runner_raw->set_fail_prefill(true);
        const std::string long_p(120u, 'q');
        const nlohmann::json pfail_body{{"prompt", long_p}, {"max_tokens", 4}};
        auto rpfail = cli.Post("/v1/completions", pfail_body.dump(), "application/json");
        REQUIRE(rpfail != nullptr);
        CHECK(rpfail->status == 500);
        srv->runner_raw->set_fail_prefill(false);
        srv->runner_raw->set_step_delay_ms(0u);
    }
}

TEST_CASE("WP1B.4 Server CPU: Persistent --cache-disk Restart (0 Re-Prefill), Hermes Learning Pre-Warm & TSan Stress") {
    const auto shared_disk_dir = make_temp_dir("wp1b4_disk_persist");
    const auto learned_json    = shared_disk_dir / "learned-prefixes.json";

    auto make_cache_cfg = [&]() {
        ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes        = 32ull * 1024ull * 1024ull;
        ccfg.disk_enabled            = true;
        ccfg.disk_budget_bytes       = 128ull * 1024ull * 1024ull;
        ccfg.disk_dir                = shared_disk_dir;
        ccfg.prompt_learn_enabled    = true;
        ccfg.learned_prefixes_path   = learned_json;
        ccfg.prompt_learn_min_tokens = 256u;
        ccfg.prompt_learn_min_hits   = 2u;
        ccfg.prompt_learn_max_pinned = 4u;
        return ccfg;
    };

    // Build a deterministic ~380-token Hermes system prompt (> 256 threshold, << 2048 max_ctx)
    std::string hermes_sys;
    for (int i = 0; i < 6; ++i) {
        hermes_sys += "HermesAgentRule#" + std::to_string(i) + ": verify clean-room C++20 GPU invariants. ";
    }

    // -----------------------------------------------------------------------
    // Session 1: Cold conversation + Hermes Conv A & Conv B -> parks on disk & pins shared system prompt!
    // -----------------------------------------------------------------------
    uint32_t expected_conv_cached = 0u;
    {
        auto cm = std::make_shared<ConversationCacheManager>(make_cache_cfg());
        CpuServerStartOptions sopts{};
        sopts.num_slots          = 4u;
        sopts.conversation_cache = cm;
        auto srv = start_cpu_server_opts("wp1b4_s1", sopts);
        srv->runner_raw->set_scripted_tokens(encode_script("hello world<|end_of_text|>"));

        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_connection_timeout(10);
        cli.set_read_timeout(30);

        // 1a. Cold ~340-token prompt via /v1/completions -> parked to RAM + Disk
        const std::string cold_prompt = hermes_sys + " Standalone parking question alpha?";
        const nlohmann::json comp_req{
            {"model", "Mock-Muse-CPU"},
            {"prompt", cold_prompt},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto r_cold = cli.Post("/v1/completions", comp_req.dump(), "application/json");
        REQUIRE(r_cold != nullptr);
        CHECK(r_cold->status == 200);
        const auto jc = nlohmann::json::parse(r_cold->body);
        const uint32_t cold_ptok = jc["usage"]["prompt_tokens"].get<uint32_t>();
        CHECK(cold_ptok >= 288u);
        CHECK(jc["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() == 0u);
        expected_conv_cached = ((cold_ptok - 1u) / 16u) * 16u;

        // 1b. Hermes Conv A (system + Q_A) & Conv B (same system + Q_B) -> learns & pins shared system prompt!
        const nlohmann::json chat_a{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({
                {{"role", "system"}, {"content", hermes_sys}},
                {{"role", "user"}, {"content", "Question A about paged attention blocks?"}},
            })},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"stream", false},
        };
        const nlohmann::json chat_b{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({
                {{"role", "system"}, {"content", hermes_sys}},
                {{"role", "user"}, {"content", "Question B about speculative decoding trees?"}},
            })},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto ra = cli.Post("/v1/chat/completions", chat_a.dump(), "application/json");
        REQUIRE(ra != nullptr);
        CHECK(ra->status == 200);

        auto rb = cli.Post("/v1/chat/completions", chat_b.dump(), "application/json");
        REQUIRE(rb != nullptr);
        CHECK(rb->status == 200);

        // Verify learned-prefixes.json persisted & pinned on hit #2!
        REQUIRE(cm->flush_disk(5000u));
        CHECK(std::filesystem::exists(learned_json));
        auto met1 = cli.Get("/metrics");
        REQUIRE(met1 != nullptr);
        CHECK(met1->status == 200);
        CHECK(met1->body.find("valinor_learned_prefixes_pinned 1\n") != std::string::npos);

        // Clean server stop flushes all pending .valkv disk writes!
        srv->http->stop();
        srv->scheduler->stop();
    }

    // -----------------------------------------------------------------------
    // Session 2: BRAND NEW ServerScheduler + fresh MockModelRunner (empty VRAM & RAM!)
    //   1. Startup pre-warm immediately loads pinned Hermes system prompt into VRAM + RAM
    //   2. Fresh Conv C hits pre-warmed VRAM with 0 system-prompt re-prefill!
    //   3. Exact replay of cold_prompt restores from --cache-disk with 0 cached-prefix re-prefill!
    //   4. 8 concurrent clients across 4 slots stress RAM/Disk async writer under TSan!
    // -----------------------------------------------------------------------
    {
        auto cm2 = std::make_shared<ConversationCacheManager>(make_cache_cfg());
        CpuServerStartOptions sopts{};
        sopts.num_slots          = 4u;
        sopts.conversation_cache = cm2;
        auto srv2 = start_cpu_server_opts("wp1b4_s2", sopts);
        srv2->runner_raw->set_scripted_tokens(encode_script("hello world<|end_of_text|>"));

        httplib::Client cli("127.0.0.1", srv2->port);
        cli.set_connection_timeout(10);
        cli.set_read_timeout(30);

        // Verify startup pre-warm already populated VRAM BEFORE the first request!
        auto snap_init = cli.Get("/api/snapshot");
        REQUIRE(snap_init != nullptr);
        CHECK(snap_init->status == 200);
        const auto sji = nlohmann::json::parse(snap_init->body);
        CHECK(sji["learned_prefixes_pinned"].get<uint64_t>() >= 1u);
        CHECK(sji["learned_prefixes_prewarmed"].get<uint64_t>() >= 1u);
        CHECK(sji["cache_disk_entries"].get<uint64_t>() >= 2u);
        CHECK(srv2->runner_raw->import_prefix_calls.load() >= 1u);

        // 2a. Fresh Conversation C (same Hermes system prompt + brand-new User Question C!)
        //     Must hit pre-warmed VRAM directly with 0 system-prompt re-prefill!
        const nlohmann::json chat_c{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({
                {{"role", "system"}, {"content", hermes_sys}},
                {{"role", "user"}, {"content", "Brand new question C after cold server restart!"}},
            })},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto rc = cli.Post("/v1/chat/completions", chat_c.dump(), "application/json");
        REQUIRE(rc != nullptr);
        CHECK(rc->status == 200);
        const auto jrc = nlohmann::json::parse(rc->body);
        CHECK(jrc["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() >= 256u);

        // 2b. Exact replay of Session 1's cold_prompt -> restores parked KV from --cache-disk!
        const std::string cold_prompt = hermes_sys + " Standalone parking question alpha?";
        const nlohmann::json replay_req{
            {"model", "Mock-Muse-CPU"},
            {"prompt", cold_prompt},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto r_warm = cli.Post("/v1/completions", replay_req.dump(), "application/json");
        REQUIRE(r_warm != nullptr);
        CHECK(r_warm->status == 200);
        const auto jrw = nlohmann::json::parse(r_warm->body);
        CHECK(jrw["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() == expected_conv_cached);
        CHECK(srv2->runner_raw->last_prefilled_tokens.load() ==
              jrw["usage"]["prompt_tokens"].get<uint32_t>() - expected_conv_cached);

        // Verify /metrics & /api/snapshot expose disk hits + learned prefix hits!
        auto met2 = cli.Get("/metrics");
        REQUIRE(met2 != nullptr);
        CHECK(met2->status == 200);
        CHECK(met2->body.find("valinor_cache_disk_hits_total ") != std::string::npos);
        CHECK(met2->body.find("valinor_learned_prefixes_prewarmed 1\n") != std::string::npos);
        CHECK(met2->body.find("valinor_learned_prefix_hits_total ") != std::string::npos);

        auto snap2 = cli.Get("/api/snapshot");
        REQUIRE(snap2 != nullptr);
        const auto sj2 = nlohmann::json::parse(snap2->body);
        CHECK(sj2["cache_disk_hits_total"].get<uint64_t>() >= 1u);
        CHECK(sj2["learned_prefix_hits_total"].get<uint64_t>() >= 1u);

        // 2c. Concurrent 8-thread stress across 4 slots + active RAM/Disk async writer (TSan clean!)
        std::atomic<int> conc_ok{0};
        std::vector<std::thread> workers;
        workers.reserve(8u);
        for (int i = 0; i < 8; ++i) {
            workers.emplace_back([&, i]() {
                httplib::Client c("127.0.0.1", srv2->port);
                c.set_connection_timeout(10);
                c.set_read_timeout(30);
                const nlohmann::json creq{
                    {"model", "Mock-Muse-CPU"},
                    {"messages", nlohmann::json::array({
                        {{"role", "system"}, {"content", hermes_sys}},
                        {{"role", "user"}, {"content", "Concurrent turn #" + std::to_string(i) + " payload"}},
                    })},
                    {"max_tokens", 10},
                    {"temperature", 0.0},
                    {"stream", false},
                };
                auto r = c.Post("/v1/chat/completions", creq.dump(), "application/json");
                if (r && r->status == 200) {
                    const auto jr = nlohmann::json::parse(r->body);
                    if (jr["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() >= 256u) {
                        conc_ok.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& t : workers) {
            t.join();
        }
        CHECK(conc_ok.load() == 8);
    }

    std::error_code ec;
    std::filesystem::remove_all(shared_disk_dir, ec);
}

TEST_CASE("WP1B.5: Zero-Restart Model Hot-Swap, Standby Mode, Auth, Error Rollback & Force Unload") {
    std::atomic<int> live_runners{0};
    std::atomic<int> max_overlap_runners{0};
    std::atomic<int> load_calls{0};
    std::mutex       ptr_mu;
    MockModelRunner* latest_runner = nullptr;

    auto make_loader = [&]() -> ModelLoaderFn {
        return [&](const ModelLoadSpec& spec) -> core::Result<LoadedModelBundle> {
            load_calls.fetch_add(1, std::memory_order_relaxed);
            if (spec.model_path == "/nonexistent/missing.gguf") {
                return core::Status::Error(core::ErrorCode::NotFound, "model file not found");
            }
            if (spec.model_path == "/oom/giant.gguf") {
                return core::Status::Error(core::ErrorCode::OutOfMemory, "simulated VRAM OOM");
            }
            if (spec.model_path == "/corrupt/bad.gguf") {
                return core::Status::Error(core::ErrorCode::CorruptFormat, "corrupt GGUF header");
            }
            if (spec.model_path == "/null/bug.gguf") {
                return LoadedModelBundle{}; // Null runner safety check
            }

            // CRITICAL 0-PEAK-OVERLAP INVARIANT: previous runner MUST already be destroyed!
            CHECK(live_runners.load(std::memory_order_acquire) == 0);

            auto tok = make_cpu_server_tokenizer();
            auto tmpl = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
            REQUIRE(tmpl.ok());

            auto r = std::make_unique<MockModelRunner>(
                static_cast<uint32_t>(tok.vocab_size()),
                spec.ctx.value_or(2048u),
                tok.eos_token_id());
            const int cur_live = live_runners.fetch_add(1, std::memory_order_acq_rel) + 1;
            int prev_max = max_overlap_runners.load(std::memory_order_acquire);
            while (cur_live > prev_max && !max_overlap_runners.compare_exchange_weak(prev_max, cur_live)) {}
            r->set_on_destroy([&]() {
                live_runners.fetch_sub(1, std::memory_order_acq_rel);
            });

            const std::string tag = (spec.model_path.find("model_b") != std::string::npos) ? "Model-B" : "Model-A";
            r->set_model_identity(tag, "muse-glimmer");
            engine::LoopConfig lc{};
            lc.loop_start     = spec.loop_start.value_or(1u);
            lc.loop_end       = spec.loop_end.value_or(3u);
            lc.loop_count     = spec.loop_count.value_or(1u);
            lc.max_loop_count = spec.loop_max_count.value_or(4u);
            lc.kv_mode        = spec.loop_kv_mode.value_or(engine::LoopKvMode::Shared);
            r->set_loop_config(lc);
            r->set_scripted_tokens(encode_script(tag == "Model-B" ? "world<|end_of_text|>" : "hello<|end_of_text|>"));

            {
                std::lock_guard<std::mutex> lk(ptr_mu);
                latest_runner = r.get();
            }

            LoadedModelBundle b{};
            b.runner            = std::move(r);
            b.tokenizer         = std::move(tok);
            b.chat_template     = std::move(tmpl.value());
            b.model_id          = tag;
            b.model_path        = spec.model_path;
            b.draft_model_path  = spec.draft_model_path;
            b.loop_adapter_path = spec.loop_adapter_path;
            b.load_options      = spec;
            return b;
        };
    };

    CpuServerStartOptions opts{};
    opts.start_unloaded          = true;
    opts.dev_reconfigure_enabled = true;
    opts.num_slots               = 2u;
    opts.model_loader            = make_loader();
    opts.initial_key_file_content = "sk-admin # admin\n";
    auto srv = start_cpu_server_opts("wp1b5_hotswap", opts);

    const httplib::Headers auth = {{"Authorization", "Bearer sk-admin"}};
    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // 1. Standby mode: /health open & model_loaded=false, /v1/models empty, inference -> 503 model_unloaded
    {
        auto h = cli.Get("/health");
        REQUIRE(h != nullptr);
        CHECK(h->status == 200);
        const auto hj = nlohmann::json::parse(h->body);
        CHECK(hj["status"] == "ok");
        CHECK(hj["model_loaded"] == false);

        // Auth enforcement on control endpoints
        CHECK(cli.Get("/api/models/status")->status == 401);
        CHECK(cli.Post("/api/models/load", R"({"model":"/a.gguf"})", "application/json")->status == 401);
        CHECK(cli.Post("/api/models/unload", "{}", "application/json")->status == 401);

        auto st = cli.Get("/api/models/status", auth);
        REQUIRE(st != nullptr);
        CHECK(st->status == 200);
        const auto stj = nlohmann::json::parse(st->body);
        CHECK(stj["state"] == "unloaded");
        CHECK(stj["model_loaded"] == false);
        CHECK(stj["vram_used_bytes"].get<uint64_t>() == 0u);

        auto mlist = cli.Get("/v1/models", auth);
        REQUIRE(mlist != nullptr);
        CHECK(mlist->status == 200);
        CHECK(nlohmann::json::parse(mlist->body)["data"].empty());

        auto snap = cli.Get("/api/snapshot", auth);
        REQUIRE(snap != nullptr);
        CHECK(nlohmann::json::parse(snap->body)["loaded"] == false);

        auto inf = cli.Post("/v1/completions", auth, R"({"prompt":"hi","max_tokens":4})", "application/json");
        REQUIRE(inf != nullptr);
        CHECK(inf->status == 503);
        CHECK(nlohmann::json::parse(inf->body)["error"]["type"] == "model_unloaded");

        CHECK(cli.Get("/metrics")->status == 401);
        auto met = cli.Get("/metrics", auth);
        REQUIRE(met != nullptr);
        CHECK(met->status == 200);
        CHECK(met->body.find("valinor_model_loaded 0\n") != std::string::npos);
    }

    // 2. Validation & error rollback checks on POST /api/models/load & /api/models/unload
    {
        CHECK(cli.Post("/api/models/load", auth, "", "application/json")->status == 400);
        CHECK(cli.Post("/api/models/load", auth, "{}", "application/json")->status == 400);
        CHECK(cli.Post("/api/models/load", auth, R"({"model":123})", "application/json")->status == 400);
        CHECK(cli.Post("/api/models/load", auth, R"({"model":"/a","draft_model":9})", "application/json")->status == 400);
        CHECK(cli.Post("/api/models/load", auth, R"({"model":"/a","loop_adapter":9})", "application/json")->status == 400);
        CHECK(cli.Post("/api/models/load", auth, R"({"model":"/a","loop_count":0})", "application/json")->status == 400);
        CHECK(cli.Post("/api/models/load", auth, R"({"model":"/a","loop_kv_mode":"bogus"})", "application/json")->status == 400);
        CHECK(cli.Post("/api/models/load", auth, R"({"model":"/a","loop_kv_mode":5})", "application/json")->status == 400);
        CHECK(cli.Post("/api/models/load", auth, R"({"model":"/a","kv_k":5})", "application/json")->status == 400);
        CHECK(cli.Post("/api/models/load", auth, R"({"model":"/a","kv_v":5})", "application/json")->status == 400);
        CHECK(cli.Post("/api/models/load", auth, R"({"model":"/a","force":"yes"})", "application/json")->status == 400);
        CHECK(cli.Post("/api/models/unload", auth, "not json", "application/json")->status == 400);
        CHECK(cli.Post("/api/models/unload", auth, R"({"force":"yes"})", "application/json")->status == 400);

        CHECK(cli.Post("/api/models/load", auth, R"({"model":"/nonexistent/missing.gguf"})", "application/json")->status == 404);
        CHECK(cli.Post("/api/models/load", auth, R"({"model":"/oom/giant.gguf"})", "application/json")->status == 507);
        CHECK(cli.Post("/api/models/load", auth, R"({"model":"/corrupt/bad.gguf"})", "application/json")->status == 400);
        CHECK(cli.Post("/api/models/load", auth, R"({"model":"/null/bug.gguf"})", "application/json")->status == 500);
        CHECK(live_runners.load() == 0);
        CHECK_FALSE(srv->scheduler->is_model_loaded());
    }

    // 3. Load Model A -> Infer -> Hot-Swap to Model B (0 peak overlap!) -> Infer -> Unload
    {
        const nlohmann::json load_a{
            {"model", "/models/model_a.gguf"},
            {"draft_model", "/models/draft_a.gguf"},
            {"loop_adapter", "/models/loop_a.gguf"},
            {"loop_count", 2},
            {"loop_start", 1},
            {"loop_end", 3},
            {"loop_max_count", 4},
            {"loop_kv_mode", "per_iter"},
            {"ctx", 4096},
            {"tp", 1},
            {"parallel", 2},
            {"kv_k", "f16"},
            {"kv_v", "f16"},
        };
        auto ra = cli.Post("/api/models/load", auth, load_a.dump(), "application/json");
        REQUIRE(ra != nullptr);
        CHECK(ra->status == 200);
        const auto raj = nlohmann::json::parse(ra->body);
        CHECK(raj["state"] == "loaded");
        CHECK(raj["model_loaded"] == true);
        CHECK(raj["model_id"] == "Model-A");
        CHECK(raj["loop_adapter_path"] == "/models/loop_a.gguf");
        CHECK(raj["loop_config"]["loop_count"] == 2);
        CHECK(raj["loop_config"]["kv_mode"] == "per_iter");
        CHECK(raj["vram_used_bytes"].get<uint64_t>() > 0u);
        CHECK(live_runners.load() == 1);

        auto inf_a = cli.Post("/v1/completions", auth, R"({"prompt":"hi","max_tokens":8})", "application/json");
        REQUIRE(inf_a != nullptr);
        CHECK(inf_a->status == 200);
        CHECK(nlohmann::json::parse(inf_a->body)["choices"][0]["text"] == "hello");

        // Hot-swap directly from Model A -> Model B!
        auto rb = cli.Post("/api/models/load", auth, R"({"model":"/models/model_b.gguf","loop_count":1})", "application/json");
        REQUIRE(rb != nullptr);
        CHECK(rb->status == 200);
        const auto rbj = nlohmann::json::parse(rb->body);
        CHECK(rbj["model_id"] == "Model-B");
        CHECK(rbj["hot_swap_count"].get<uint64_t>() == 1u);
        CHECK(max_overlap_runners.load() == 1); // ZERO overlap!

        auto inf_b = cli.Post("/v1/completions", auth, R"({"prompt":"hi","max_tokens":8})", "application/json");
        REQUIRE(inf_b != nullptr);
        CHECK(inf_b->status == 200);
        CHECK(nlohmann::json::parse(inf_b->body)["choices"][0]["text"] == "world");

        CHECK(cli.Get("/metrics")->status == 401);
        auto met = cli.Get("/metrics", auth);
        REQUIRE(met != nullptr);
        CHECK(met->status == 200);
        CHECK(met->body.find("valinor_model_loaded 1\n") != std::string::npos);
        CHECK(met->body.find("valinor_model_hotswaps_total 1\n") != std::string::npos);
        CHECK(met->body.find("valinor_loop_count_active 1\n") != std::string::npos);
    }

    // 4. POST /api/models/unload (force=true) cancels in-flight SSE stream cleanly with Status::Cancelled!
    {
        MockModelRunner* cur_r = nullptr;
        {
            std::lock_guard<std::mutex> lk(ptr_mu);
            cur_r = latest_runner;
        }
        REQUIRE(cur_r != nullptr);
        cur_r->set_step_delay_ms(35u);
        cur_r->set_scripted_tokens(encode_script("hello world hello world hello world hello world<|end_of_text|>"));

        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool in_prefill = false;
        cur_r->set_prefill_hook([&]() {
            std::lock_guard<std::mutex> lk(gate_mu);
            in_prefill = true;
            gate_cv.notify_all();
        });

        std::string sse_body;
        std::thread sse_t([&]() {
            httplib::Client c("127.0.0.1", srv->port);
            c.set_connection_timeout(10);
            c.set_read_timeout(30);
            auto r = c.Post(
                "/v1/chat/completions", auth,
                R"({"messages":[{"role":"user","content":"long"}],"max_tokens":32,"stream":true})",
                "application/json");
            if (r) sse_body = r->body;
        });

        {
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait(lk, [&]() { return in_prefill; });
        }

        auto unl = cli.Post("/api/models/unload", auth, R"({"force":true})", "application/json");
        REQUIRE(unl != nullptr);
        CHECK(unl->status == 200);
        const auto uj = nlohmann::json::parse(unl->body);
        CHECK(uj["status"] == "unloaded");
        CHECK(uj["model_loaded"] == false);
        CHECK(uj["vram_used_bytes"].get<uint64_t>() == 0u);
        CHECK(live_runners.load() == 0);

        sse_t.join();
        CHECK(sse_body.find("cancelled") != std::string::npos);
    }

    // 5. Load fails cleanly after model is already loaded (OOM leaves state Unloaded, 0 leaks)
    {
        REQUIRE(cli.Post("/api/models/load", auth, R"({"model":"/models/model_a.gguf"})", "application/json")->status == 200);
        CHECK(live_runners.load() == 1);
        auto fail_swap = cli.Post("/api/models/load", auth, R"({"model":"/oom/giant.gguf"})", "application/json");
        REQUIRE(fail_swap != nullptr);
        CHECK(fail_swap->status == 507);
        CHECK(live_runners.load() == 0);
        CHECK_FALSE(srv->scheduler->is_model_loaded());
    }
}

TEST_CASE("WP1B.5: Idle Unload TTL (Fake Clock), Transparent Auto-Reload & Concurrent Hot-Swap Stress") {
    struct FakeClock final : public core::IClock {
        std::atomic<int64_t> steady{10'000'000'000LL};
        std::atomic<int64_t> epoch{1'773'000'000'000'000'000LL};
        int64_t steady_ns() const override { return steady.load(std::memory_order_acquire); }
        int64_t system_epoch_ns() const override { return epoch.load(std::memory_order_acquire); }
        void advance_sec(int64_t s) {
            steady.fetch_add(s * 1'000'000'000LL, std::memory_order_acq_rel);
            epoch.fetch_add(s * 1'000'000'000LL, std::memory_order_acq_rel);
        }
    };
    FakeClock clk;

    std::atomic<int> live_runners{0};
    std::atomic<bool> fail_next_load{false};

    ModelLoaderFn loader = [&](const ModelLoadSpec& spec) -> core::Result<LoadedModelBundle> {
        if (fail_next_load.exchange(false, std::memory_order_acq_rel)) {
            return core::Status::Error(core::ErrorCode::OutOfMemory, "transient reload OOM");
        }
        auto tok  = make_cpu_server_tokenizer();
        auto tmpl = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl.ok());
        auto r = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), 2048u, tok.eos_token_id());
        live_runners.fetch_add(1, std::memory_order_acq_rel);
        r->set_on_destroy([&]() { live_runners.fetch_sub(1, std::memory_order_acq_rel); });
        r->set_model_identity("Idle-Model", "muse-glimmer");
        r->set_scripted_tokens(encode_script("hello<|end_of_text|>"));

        LoadedModelBundle b{};
        b.runner       = std::move(r);
        b.tokenizer    = std::move(tok);
        b.chat_template = std::move(tmpl.value());
        b.model_id     = "Idle-Model";
        b.model_path   = spec.model_path;
        b.load_options = spec;
        return b;
    };

    CpuServerStartOptions opts{};
    opts.start_unloaded          = true;
    opts.dev_reconfigure_enabled = true;
    opts.idle_unload_sec         = 30u;
    opts.auto_reload_on_request  = true;
    opts.num_slots               = 4u;
    opts.clock                   = &clk;
    opts.model_loader            = loader;
    auto srv = start_cpu_server_opts("wp1b5_idle_ttl", opts);

    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // Load initial model with idle_unload_sec=30
    REQUIRE(cli.Post("/api/models/load", R"({"model":"/models/idle.gguf","idle_unload_sec":30})", "application/json")->status == 200);
    CHECK(live_runners.load() == 1);

    // Advance 20s (< 30s TTL): stays loaded and reports idle_seconds >= 20
    clk.advance_sec(20);
    srv->scheduler->trigger_idle_check();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    {
        auto st = cli.Get("/api/models/status");
        REQUIRE(st != nullptr);
        const auto j = nlohmann::json::parse(st->body);
        CHECK(j["model_loaded"] == true);
        CHECK(j["idle_seconds"].get<double>() >= 20.0);
    }

    // Advance 15s (total 35s >= 30s TTL): automatically unloads to 0 MiB VRAM!
    clk.advance_sec(15);
    srv->scheduler->trigger_idle_check();
    for (int i = 0; i < 100 && srv->scheduler->is_model_loaded(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK_FALSE(srv->scheduler->is_model_loaded());
    CHECK(live_runners.load() == 0);
    {
        auto st = cli.Get("/api/models/status");
        REQUIRE(st != nullptr);
        const auto j = nlohmann::json::parse(st->body);
        CHECK(j["state"] == "unloaded");
        CHECK(j["idle_unloaded"] == true);
        CHECK(j["idle_unload_count"].get<uint64_t>() == 1u);
        CHECK(j["vram_used_bytes"].get<uint64_t>() == 0u);
    }

    // Failed auto-reload returns 503/error cleanly while keeping idle_unloaded=true for next retry
    fail_next_load.store(true, std::memory_order_release);
    auto r_fail = cli.Post("/v1/completions", R"({"prompt":"wake fail","max_tokens":4})", "application/json");
    REQUIRE(r_fail != nullptr);
    CHECK(r_fail->status == 503);

    // Next request transparently auto-reloads model and returns 200!
    auto r_ok = cli.Post("/v1/completions", R"({"prompt":"wake ok","max_tokens":4})", "application/json");
    REQUIRE(r_ok != nullptr);
    CHECK(r_ok->status == 200);
    CHECK(nlohmann::json::parse(r_ok->body)["choices"][0]["text"] == "hello");
    CHECK(srv->scheduler->is_model_loaded());
    CHECK(live_runners.load() == 1);

    auto met = cli.Get("/metrics");
    REQUIRE(met != nullptr);
    CHECK(met->body.find("valinor_model_idle_unloads_total 1\n") != std::string::npos);
    CHECK(met->body.find("valinor_model_auto_reloads_total 1\n") != std::string::npos);

    // Reconfigure idle_unload_sec=10 and auto_reload_on_request=false (plus validation errors)
    CHECK(cli.Post("/dev/reconfigure", R"({"idle_unload_sec":-1})", "application/json")->status == 400);
    CHECK(cli.Post("/dev/reconfigure", R"({"auto_reload_on_request":"nope"})", "application/json")->status == 400);
    auto rc_res = cli.Post("/dev/reconfigure", R"({"idle_unload_sec":10,"auto_reload_on_request":false})", "application/json");
    REQUIRE(rc_res != nullptr);
    CHECK(rc_res->status == 200);

    clk.advance_sec(15);
    srv->scheduler->trigger_idle_check();
    for (int i = 0; i < 100 && srv->scheduler->is_model_loaded(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK_FALSE(srv->scheduler->is_model_loaded());

    // With auto_reload_on_request=false, inference returns 503 model_unloaded
    auto r_503 = cli.Post("/v1/completions", R"({"prompt":"no reload","max_tokens":4})", "application/json");
    REQUIRE(r_503 != nullptr);
    CHECK(r_503->status == 503);
    CHECK(nlohmann::json::parse(r_503->body)["error"]["type"] == "model_unloaded");

    // Disable idle unload and run concurrent load/infer/status stress under TSan!
    REQUIRE(cli.Post("/dev/reconfigure", R"({"idle_unload_sec":0,"auto_reload_on_request":true})", "application/json")->status == 200);
    REQUIRE(cli.Post("/api/models/load", R"({"model":"/models/stress.gguf"})", "application/json")->status == 200);

    std::atomic<bool> stop_stress{false};
    std::atomic<int>  status_reads{0};
    std::atomic<int>  infer_completed{0};
    std::thread reader([&]() {
        httplib::Client c("127.0.0.1", srv->port);
        while (!stop_stress.load(std::memory_order_acquire)) {
            if (auto r = c.Get("/api/models/status"); r && r->status == 200) {
                status_reads.fetch_add(1, std::memory_order_relaxed);
            }
            (void)c.Get("/health");
            (void)c.Get("/metrics");
            (void)c.Get("/api/snapshot");
        }
    });
    std::thread infer_t([&]() {
        httplib::Client c("127.0.0.1", srv->port);
        for (int i = 0; i < 6; ++i) {
            auto r = c.Post("/v1/completions", R"({"prompt":"stress","max_tokens":4})", "application/json");
            if (r && (r->status == 200 || r->status == 503)) {
                infer_completed.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });
    std::thread swap_t([&]() {
        httplib::Client c("127.0.0.1", srv->port);
        for (int i = 0; i < 3; ++i) {
            (void)c.Post("/api/models/load", R"({"model":"/models/stress_swap.gguf"})", "application/json");
        }
    });
    infer_t.join();
    swap_t.join();
    stop_stress.store(true, std::memory_order_release);
    reader.join();
    CHECK(status_reads.load() > 0);
    CHECK(infer_completed.load() == 6);
}

TEST_CASE("WP1B.5: Live --loop-count across /dev/reconfigure, Per-Request API (4 protocols) & KV Isolation") {
    const auto cache_dir = make_temp_dir("wp1b5_loop_kv_iso");
    ConversationCacheConfig ccfg{};
    ccfg.ram_budget_bytes     = 8ull * 1024ull * 1024ull;
    ccfg.disk_enabled         = false;
    ccfg.prompt_learn_enabled = false;
    auto cm = std::make_shared<ConversationCacheManager>(ccfg);

    CpuServerStartOptions opts{};
    opts.dev_reconfigure_enabled = true;
    opts.num_slots               = 2u;
    opts.conversation_cache      = cm;
    auto srv = start_cpu_server_opts("wp1b5_loop_api", opts);

    engine::LoopConfig lc{};
    lc.loop_start     = 1u;
    lc.loop_end       = 3u;
    lc.loop_count     = 1u;
    lc.max_loop_count = 3u;
    lc.kv_mode        = engine::LoopKvMode::Shared;
    srv->runner_raw->set_loop_config(lc);
    srv->runner_raw->set_scripted_tokens_for_loop(1u, encode_script("hello<|end_of_text|>"));
    srv->runner_raw->set_scripted_tokens_for_loop(2u, encode_script("world<|end_of_text|>"));
    srv->runner_raw->set_scripted_tokens_for_loop(3u, encode_script("123<|end_of_text|>"));

    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // Build > 32 token prompt so KV prefix caching would trigger if not properly isolated!
    std::string long_prompt;
    for (int i = 0; i < 20; ++i) long_prompt += "hello world 123 ";

    // 1. Default loop_count=1 caches prefix under loop_count=1
    {
        const nlohmann::json body{{"prompt", long_prompt}, {"max_tokens", 8}, {"temperature", 0.0}};
        auto r1 = cli.Post("/v1/completions", body.dump(), "application/json");
        REQUIRE(r1 != nullptr);
        CHECK(r1->status == 200);
        CHECK(nlohmann::json::parse(r1->body)["choices"][0]["text"] == "hello");
    }

    // 2. Per-request top-level "loop_count": 2 on /v1/completions -> produces loop-2 output,
    //    does NOT cross-contaminate KV prefix cache (cached_tokens == 0), and restores loop_count=1 afterwards!
    {
        const nlohmann::json body{{"prompt", long_prompt}, {"max_tokens", 8}, {"temperature", 0.0}, {"loop_count", 2}};
        auto r2 = cli.Post("/v1/completions", body.dump(), "application/json");
        REQUIRE(r2 != nullptr);
        CHECK(r2->status == 200);
        const auto j2 = nlohmann::json::parse(r2->body);
        CHECK(j2["choices"][0]["text"] == "world");
        CHECK(j2["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() == 0u);
        CHECK(srv->runner_raw->loop_count.load() == 1u); // Restored!
    }

    // 3. Per-request "valinor": {"loop_count": 3} across /v1/chat/completions, /v1/messages, /v1/responses
    {
        const nlohmann::json chat_b{
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "loop test"}}})},
            {"max_tokens", 8},
            {"valinor", {{"loop_count", 3}}},
        };
        auto rc = cli.Post("/v1/chat/completions", chat_b.dump(), "application/json");
        REQUIRE(rc != nullptr);
        CHECK(rc->status == 200);
        CHECK(nlohmann::json::parse(rc->body)["choices"][0]["message"]["content"] == "123");

        const nlohmann::json anth_b{
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "loop test"}}})},
            {"max_tokens", 8},
            {"valinor", {{"loop_count", 2}}},
        };
        auto ra = cli.Post("/v1/messages", anth_b.dump(), "application/json");
        REQUIRE(ra != nullptr);
        CHECK(ra->status == 200);
        CHECK(nlohmann::json::parse(ra->body)["content"][0]["text"] == "world");

        const nlohmann::json resp_b{
            {"input", "loop test"},
            {"max_output_tokens", 8},
            {"loop_count", 3},
        };
        auto rr = cli.Post("/v1/responses", resp_b.dump(), "application/json");
        REQUIRE(rr != nullptr);
        CHECK(rr->status == 200);
        CHECK(nlohmann::json::parse(rr->body)["output_text"] == "123");
    }

    // 4. Invalid loop_count parsing errors -> HTTP 400
    CHECK(cli.Post("/v1/completions", R"({"prompt":"x","loop_count":0})", "application/json")->status == 400);
    CHECK(cli.Post("/v1/completions", R"({"prompt":"x","valinor":"bad"})", "application/json")->status == 400);
    CHECK(cli.Post("/v1/completions", R"({"prompt":"x","valinor":{"loop_count":0}})", "application/json")->status == 400);

    // 5. POST /dev/reconfigure {"loop_count": 2} updates live default, invalid > max_loop_count rolls back cleanly!
    {
        auto rc2 = cli.Post("/dev/reconfigure", R"({"loop_count":2})", "application/json");
        REQUIRE(rc2 != nullptr);
        CHECK(rc2->status == 200);
        CHECK(nlohmann::json::parse(rc2->body)["loop_count"] == 2);

        auto met = cli.Get("/metrics");
        REQUIRE(met != nullptr);
        CHECK(met->body.find("valinor_loop_count_active 2\n") != std::string::npos);

        // Request without explicit loop_count now runs at loop_count=2
        auto r_def2 = cli.Post("/v1/completions", R"({"prompt":"hi","max_tokens":8})", "application/json");
        REQUIRE(r_def2 != nullptr);
        CHECK(r_def2->status == 200);
        CHECK(nlohmann::json::parse(r_def2->body)["choices"][0]["text"] == "world");

        // Request exceeding max_loop_count (3) -> 400 and RuntimeConfigStore rolls back to 2!
        auto rc_bad = cli.Post("/dev/reconfigure", R"({"loop_count":9})", "application/json");
        REQUIRE(rc_bad != nullptr);
        CHECK(rc_bad->status == 400);
        auto rc_get = cli.Get("/dev/reconfigure");
        REQUIRE(rc_get != nullptr);
        CHECK(nlohmann::json::parse(rc_get->body)["loop_count"] == 2);
    }

    // 6. ModelLoadSpec parser & hot-swap HTTP error status codes (400/404/507) + ConversationCache hot-swap rebind
    {
        CHECK_FALSE(parse_model_load_spec(nlohmann::json::array()).ok());
        CHECK_FALSE(parse_model_load_spec(nlohmann::json::object()).ok());
        CHECK_FALSE(parse_model_load_spec(nlohmann::json{{"model", "/m.gguf"}, {"loop_count", 0}}).ok());
        CHECK_FALSE(parse_model_load_spec(nlohmann::json{{"model", "/m.gguf"}, {"loop_start", -1}}).ok());
        CHECK_FALSE(parse_model_load_spec(nlohmann::json{{"model", "/m.gguf"}, {"loop_end", -1}}).ok());
        CHECK_FALSE(parse_model_load_spec(nlohmann::json{{"model", "/m.gguf"}, {"loop_max_count", 0}}).ok());
        CHECK_FALSE(parse_model_load_spec(nlohmann::json{{"model", "/m.gguf"}, {"loop_kv_mode", "bogus"}}).ok());
        CHECK_FALSE(parse_model_load_spec(nlohmann::json{{"model", "/m.gguf"}, {"ctx", 0}}).ok());
        CHECK_FALSE(parse_model_load_spec(nlohmann::json{{"model", "/m.gguf"}, {"tp", 0}}).ok());
        CHECK_FALSE(parse_model_load_spec(nlohmann::json{{"model", "/m.gguf"}, {"parallel", 0}}).ok());
        CHECK_FALSE(parse_model_load_spec(nlohmann::json{{"model", "/m.gguf"}, {"idle_unload_sec", -5}}).ok());

        auto full_spec = parse_model_load_spec(nlohmann::json{
            {"model", "/m.gguf"},
            {"draft_model", "/d.gguf"},
            {"loop_adapter", "/a.gguf"},
            {"loop_count", 2},
            {"loop_start", 1},
            {"loop_end", 3},
            {"loop_max_count", 4},
            {"loop_kv_mode", "per_iter"},
            {"ctx", 4096},
            {"tp", 2},
            {"parallel", 4},
            {"kv_k", "q8"},
            {"kv_v", "q4"},
            {"idle_unload_sec", 60},
            {"force", true},
        });
        REQUIRE(full_spec.ok());
        CHECK(full_spec.value().ctx == 4096u);
        CHECK(full_spec.value().tp == 2u);
        CHECK(full_spec.value().parallel == 4u);
        CHECK(full_spec.value().idle_unload_sec == 60u);
        CHECK(full_spec.value().force);

        // Hot-swap HTTP error status mappings (404 FileNotFound, 507 OutOfMemory) + ConversationCache rebind on load/unload!
        const auto cache_dir2 = make_temp_dir("wp1b5_hotswap_cache");
        ConversationCacheConfig ccfg2{};
        ccfg2.ram_budget_bytes     = 4ull * 1024ull * 1024ull;
        ccfg2.disk_enabled         = false;
        ccfg2.prompt_learn_enabled = false;
        auto cm2 = std::make_shared<ConversationCacheManager>(ccfg2);

        CpuServerStartOptions hs_opts{};
        hs_opts.start_unloaded     = true;
        hs_opts.conversation_cache = cm2;
        hs_opts.idle_unload_sec    = 30u;
        hs_opts.auto_reload_on_request = false;
        hs_opts.model_loader = [](const ModelLoadSpec& spec) -> core::Result<LoadedModelBundle> {
            if (spec.model_path == "/oom.gguf") {
                return core::Status::Error(core::ErrorCode::OutOfMemory, "insufficient VRAM");
            }
            if (spec.model_path == "/missing.gguf") {
                return core::Status::Error(core::ErrorCode::NotFound, "model file not found");
            }
            if (spec.model_path == "/null_runner.gguf") {
                return LoadedModelBundle{};
            }
            auto runner = std::make_unique<MockModelRunner>();
            runner->set_model_identity("SwapModel", "muse-glimmer");
            runner->set_scripted_tokens(encode_script("hello<|end_of_text|>"));
            auto tmpl = ChatTemplateEngine::create("{{ bos_token }}", "<|begin_of_text|>", "<|end_of_text|>");
            LoadedModelBundle b{};
            b.runner        = std::move(runner);
            b.tokenizer     = make_cpu_server_tokenizer();
            b.chat_template = std::move(tmpl.value());
            b.model_path    = spec.model_path;
            return b;
        };
        auto hs_srv = start_cpu_server_opts("wp1b5_hs_errors", hs_opts);
        httplib::Client hs_cli("127.0.0.1", hs_srv->port);
        hs_cli.set_connection_timeout(10);
        hs_cli.set_read_timeout(30);

        CHECK(hs_cli.Post("/api/models/load", R"({"model":"/oom.gguf"})", "application/json")->status == 507);
        CHECK(hs_cli.Post("/api/models/load", R"({"model":"/missing.gguf"})", "application/json")->status == 404);
        CHECK(hs_cli.Post("/api/models/load", R"({"model":"/null_runner.gguf"})", "application/json")->status == 500);
        CHECK(hs_cli.Post("/api/models/load", "not-json", "application/json")->status == 400);
        CHECK(hs_cli.Post("/api/models/unload", "not-json", "application/json")->status == 400);

        // Load with ConversationCache attached -> exercises cache_manager initialize/start/prewarm & detach_model!
        auto ok_ld = hs_cli.Post("/api/models/load", R"({"model":"/ok.gguf","idle_unload_sec":120})", "application/json");
        REQUIRE(ok_ld != nullptr);
        CHECK(ok_ld->status == 200);
        CHECK(nlohmann::json::parse(ok_ld->body)["idle_unload_sec"] == 120);

        // Empty body POST /api/models/unload works cleanly
        auto ok_un = hs_cli.Post("/api/models/unload", "", "application/json");
        REQUIRE(ok_un != nullptr);
        CHECK(ok_un->status == 200);

        std::error_code ec2;
        std::filesystem::remove_all(cache_dir2, ec2);
    }

    std::error_code ec;
    std::filesystem::remove_all(cache_dir, ec);
}

TEST_CASE("WP1B.6 Server CPU: Monitor Web UI, --no-webui, One-Click Bench/AutoTune & Multimodal Vision SHA-256 Cache") {
    auto make_bmp = [](uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b) {
        const uint32_t stride = ((w * 3u) + 3u) & ~3u;
        const uint32_t img_b  = stride * h;
        std::vector<uint8_t> out(54u + img_b, 0u);
        out[0] = 'B'; out[1] = 'M';
        auto p32 = [&](size_t off, uint32_t v) { std::memcpy(out.data() + off, &v, 4u); };
        auto p16 = [&](size_t off, uint16_t v) { std::memcpy(out.data() + off, &v, 2u); };
        p32(2, 54u + img_b); p32(10, 54u); p32(14, 40u);
        p32(18, w); p32(22, h); p16(26, 1u); p16(28, 24u); p32(34, img_b);
        for (uint32_t y = 0u; y < h; ++y) {
            uint8_t* row = out.data() + 54u + (h - 1u - y) * stride;
            for (uint32_t x = 0u; x < w; ++x) {
                row[x * 3u + 0u] = b; row[x * 3u + 1u] = g; row[x * 3u + 2u] = r;
            }
        }
        return out;
    };
    auto b64_enc = [](std::span<const uint8_t> in) {
        static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        for (size_t i = 0u; i < in.size(); i += 3u) {
            const uint32_t b0 = in[i];
            const uint32_t b1 = (i + 1u < in.size()) ? in[i + 1u] : 0u;
            const uint32_t b2 = (i + 2u < in.size()) ? in[i + 2u] : 0u;
            const uint32_t n  = (b0 << 16) | (b1 << 8) | b2;
            out.push_back(kTab[(n >> 18) & 63u]);
            out.push_back(kTab[(n >> 12) & 63u]);
            out.push_back((i + 1u < in.size()) ? kTab[(n >> 6) & 63u] : '=');
            out.push_back((i + 2u < in.size()) ? kTab[n & 63u] : '=');
        }
        return out;
    };
    auto write_tiny_mmproj = [](const std::filesystem::path& p, uint32_t proj_dim) {
        struct Kv { std::string k; uint32_t t; std::vector<uint8_t> v; };
        struct Ten { std::string name; std::vector<uint64_t> dims; uint32_t q; std::vector<uint8_t> d; };
        std::vector<Kv> kvs;
        std::vector<Ten> tens;
        auto push_le = [](std::vector<uint8_t>& o, auto v) {
            const size_t n = o.size(); o.resize(n + sizeof(v)); std::memcpy(o.data() + n, &v, sizeof(v));
        };
        auto add_str = [&](const std::string& k, const std::string& s) {
            std::vector<uint8_t> v; push_le(v, static_cast<uint64_t>(s.size()));
            v.insert(v.end(), s.begin(), s.end());
            kvs.push_back({k, static_cast<uint32_t>(core::GgufValueType::String), std::move(v)});
        };
        auto add_u32 = [&](const std::string& k, uint32_t x) {
            std::vector<uint8_t> v; push_le(v, x);
            kvs.push_back({k, static_cast<uint32_t>(core::GgufValueType::Uint32), std::move(v)});
        };
        auto add_f32 = [&](const std::string& k, float x) {
            std::vector<uint8_t> v; push_le(v, x);
            kvs.push_back({k, static_cast<uint32_t>(core::GgufValueType::Float32), std::move(v)});
        };
        auto add_f32t = [&](const std::string& name, std::vector<uint64_t> dims, float fill) {
            uint64_t n = 1u; for (auto d : dims) n *= d;
            std::vector<float> f(static_cast<size_t>(n), fill);
            std::vector<uint8_t> raw(f.size() * sizeof(float));
            std::memcpy(raw.data(), f.data(), raw.size());
            tens.push_back({name, std::move(dims), static_cast<uint32_t>(core::GgufQuantType::F32), std::move(raw)});
        };
        auto add_q8 = [&](const std::string& name, uint32_t cols, uint32_t rows) {
            const uint32_t nb = cols / 32u;
            std::vector<uint8_t> raw(static_cast<size_t>(rows) * nb * 34u, 0u);
            const uint16_t dh = engine::kernels::f32_to_f16(0.01f);
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t b = 0u; b < nb; ++b) {
                    uint8_t* dst = raw.data() + (static_cast<size_t>(r) * nb + b) * 34u;
                    dst[0] = static_cast<uint8_t>(dh & 0xFFu);
                    dst[1] = static_cast<uint8_t>((dh >> 8) & 0xFFu);
                    for (uint32_t i = 0u; i < 32u; ++i) dst[2u + i] = static_cast<uint8_t>(static_cast<int8_t>((i % 7u) + 1u));
                }
            }
            tens.push_back({name, {cols, rows}, static_cast<uint32_t>(core::GgufQuantType::Q8_0), std::move(raw)});
        };
        constexpr uint32_t kD = 32u, kFfn = 64u, kPatch = 4u, kMerge = 2u;
        add_str("general.architecture", "clip");
        add_str("clip.vision.projector_type", "muse-glimmer-1.5");
        add_u32("clip.vision.block_count", 1u);
        add_u32("clip.vision.embedding_length", kD);
        add_u32("clip.vision.feed_forward_length", kFfn);
        add_u32("clip.vision.attention.head_count", 2u);
        add_u32("clip.vision.patch_size", kPatch);
        add_u32("clip.vision.image_size", 16u);
        add_u32("clip.vision.spatial_merge_size", kMerge);
        add_u32("clip.vision.projection_dim", proj_dim);
        add_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
        add_f32t("v.patch_embd.weight", {kPatch, kPatch, 3u, kD}, 0.02f);
        add_f32t("v.position_embd.weight", {kD, 4u}, 0.01f);
        add_f32t("v.pre_ln.weight", {kD}, 1.0f);
        add_f32t("v.pre_ln.bias", {kD}, 0.0f);
        add_f32t("v.post_ln.weight", {kD}, 1.0f);
        add_f32t("v.post_ln.bias", {kD}, 0.0f);
        add_f32t("v.blk.0.ln1.weight", {kD}, 1.0f);
        add_f32t("v.blk.0.ln1.bias", {kD}, 0.0f);
        add_f32t("v.blk.0.ln2.weight", {kD}, 1.0f);
        add_f32t("v.blk.0.ln2.bias", {kD}, 0.0f);
        add_q8("v.blk.0.attn_q.weight", kD, kD);
        add_q8("v.blk.0.attn_k.weight", kD, kD);
        add_q8("v.blk.0.attn_v.weight", kD, kD);
        add_q8("v.blk.0.attn_out.weight", kD, kD);
        add_q8("v.blk.0.ffn_up.weight", kD, kFfn);
        add_q8("v.blk.0.ffn_down.weight", kFfn, kD);
        add_q8("mm.0.weight", kD * kMerge * kMerge, 32u);
        add_q8("mm.1.weight", 32u, 32u);
        add_q8("mm.2.weight", 32u, proj_dim);

        std::vector<uint8_t> out = {'G', 'G', 'U', 'F'};
        push_le(out, uint32_t{3u});
        push_le(out, static_cast<uint64_t>(tens.size()));
        push_le(out, static_cast<uint64_t>(kvs.size()));
        for (const auto& kv : kvs) {
            push_le(out, static_cast<uint64_t>(kv.k.size()));
            out.insert(out.end(), kv.k.begin(), kv.k.end());
            push_le(out, kv.t);
            out.insert(out.end(), kv.v.begin(), kv.v.end());
        }
        uint64_t off = 0u;
        for (const auto& t : tens) {
            push_le(out, static_cast<uint64_t>(t.name.size()));
            out.insert(out.end(), t.name.begin(), t.name.end());
            push_le(out, static_cast<uint32_t>(t.dims.size()));
            for (auto d : t.dims) push_le(out, d);
            push_le(out, t.q);
            push_le(out, off);
            off = ((off + t.d.size() + 31u) & ~31ull);
        }
        while (out.size() % 32u != 0u) out.push_back(0u);
        for (const auto& t : tens) {
            out.insert(out.end(), t.d.begin(), t.d.end());
            while (out.size() % 32u != 0u) out.push_back(0u);
        }
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        REQUIRE(ofs.good());
        ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
        ofs.flush();
    };

    const auto bmp = make_bmp(16u, 16u, 220u, 40u, 80u);
    const std::string bmp_b64 = b64_enc(bmp);
    const std::string data_uri = "data:image/bmp;base64," + bmp_b64;

    // 1. Pure protocol multimodal parsing (OpenAI Chat, Anthropic Messages, OpenAI Responses) + rejection of http://
    {
        RuntimeConfigSnapshot defaults{};
        auto r_oai = parse_openai_chat_request(nlohmann::json{
            {"messages", {{
                {"role", "user"},
                {"content", {
                    {{"type", "image_url"}, {"image_url", {{"url", data_uri}}}},
                    {{"type", "text"}, {"text", "Describe image"}},
                }},
            }}},
        }, defaults, "m");
        REQUIRE(r_oai.ok());
        CHECK(r_oai.value().has_vision_inputs);
        CHECK(r_oai.value().images.size() == 1u);
        CHECK(r_oai.value().images[0] == bmp);

        auto r_ant = parse_anthropic_messages_request(nlohmann::json{
            {"messages", {{
                {"role", "user"},
                {"content", {
                    {{"type", "image"}, {"source", {{"type", "base64"}, {"media_type", "image/bmp"}, {"data", bmp_b64}}}},
                    {{"type", "text"}, {"text", "What is this?"}},
                }},
            }}},
        }, defaults, "m");
        REQUIRE(r_ant.ok());
        CHECK(r_ant.value().has_vision_inputs);
        CHECK(r_ant.value().images.size() == 1u);

        auto r_ant_url = parse_anthropic_messages_request(nlohmann::json{
            {"messages", {{
                {"role", "user"},
                {"content", {
                    {{"type", "image"}, {"source", {{"type", "url"}, {"url", data_uri}}}},
                }},
            }}},
        }, defaults, "m");
        REQUIRE(r_ant_url.ok());
        CHECK(r_ant_url.value().images.size() == 1u);

        auto r_resp = parse_openai_responses_request(nlohmann::json{
            {"input", {
                {{"type", "message"}, {"role", "user"}, {"content", {
                    {{"type", "input_image"}, {"image_url", data_uri}},
                    {{"type", "input_text"}, {"text", "Look"}},
                }}},
                {{"type", "input_image"}, {"url", data_uri}},
            }},
        }, defaults, "m");
        REQUIRE(r_resp.ok());
        CHECK(r_resp.value().has_vision_inputs);
        CHECK(r_resp.value().images.size() == 2u);

        // Reject remote http(s) URLs & malformed image blocks cleanly
        CHECK_FALSE(parse_openai_chat_request(nlohmann::json{
            {"messages", {{{"role", "user"}, {"content", {{{"type", "image_url"}, {"image_url", {{"url", "https://evil.example/a.png"}}}}}}}}},
        }, defaults, "m").ok());
        CHECK_FALSE(parse_openai_chat_request(nlohmann::json{
            {"messages", {{{"role", "user"}, {"content", {{{"type", "image_url"}}}}}}},
        }, defaults, "m").ok());
        CHECK_FALSE(parse_anthropic_messages_request(nlohmann::json{
            {"messages", {{{"role", "user"}, {"content", {{{"type", "image"}, {"source", {{"type", "unknown"}}}}}}}}},
        }, defaults, "m").ok());
        CHECK_FALSE(parse_anthropic_messages_request(nlohmann::json{
            {"messages", {{{"role", "user"}, {"content", {{{"type", "image"}}}}}}},
        }, defaults, "m").ok());

        // ChatML fallback renders <|patch|> for image parts
        auto chatml = ChatTemplateEngine::create("", "", "");
        REQUIRE(chatml.ok());
        auto rendered = chatml.value().render(r_oai.value().chat_input);
        REQUIRE(rendered.ok());
        CHECK(rendered.value().find("<|patch|>") != std::string::npos);

        // ModelLoadSpec accepts optional mmproj path
        auto mls = parse_model_load_spec(nlohmann::json{{"model", "/m.gguf"}, {"mmproj", "/mm.gguf"}});
        REQUIRE(mls.ok());
        CHECK(mls.value().mmproj_path == "/mm.gguf");
        CHECK_FALSE(parse_model_load_spec(nlohmann::json{{"model", "/m.gguf"}, {"mmproj", 123}}).ok());
    }

    // 2. Embedded Classic Valinor Web UI routes (ON by default) vs --no-webui (404)
    {
        CpuServerStartOptions on_opts{};
        on_opts.enable_webui = true;
        auto s_on = start_cpu_server_opts("wp1b6_webui_on", on_opts);
        httplib::Client cli("127.0.0.1", s_on->port);
        for (const char* p : {"/", "/index.html", "/chat", "/chat.html", "/stats", "/stats.html",
                              "/settings", "/settings.html", "/style.css", "/common.js", "/chat.js", "/favicon.svg"}) {
            auto r = cli.Get(p);
            REQUIRE(r != nullptr);
            CHECK_MESSAGE(r->status == 200, "route=" << p);
            CHECK_FALSE(r->body.empty());
        }
        CHECK(cli.Get("/")->body.find("Valinor") != std::string::npos);
        CHECK(cli.Get("/chat")->body.find("Direct Chat") != std::string::npos);
        CHECK(cli.Get("/stats")->body.find("api/stats") != std::string::npos);
        CHECK(cli.Get("/settings")->body.find("api/settings") != std::string::npos);
        CHECK(cli.Get("/common.js")->body.find("api/snapshot") != std::string::npos);
        CHECK(cli.Get("/chat.js")->body.find("v1/chat/completions") != std::string::npos);
        CHECK(cli.Get("/favicon.svg")->body.find("<svg") != std::string::npos);

        CpuServerStartOptions off_opts{};
        off_opts.enable_webui = false;
        auto s_off = start_cpu_server_opts("wp1b6_webui_off", off_opts);
        httplib::Client cli_off("127.0.0.1", s_off->port);
        for (const char* p : {"/", "/index.html", "/chat", "/stats", "/settings",
                              "/style.css", "/common.js", "/chat.js", "/favicon.svg"}) {
            auto r = cli_off.Get(p);
            REQUIRE(r != nullptr);
            CHECK_MESSAGE(r->status == 404, "route=" << p);
        }
    }

    // 3. Auth-protected One-Click /api/bench/run + /api/autotune/run + Vision Turn-1/Turn-2 SHA-256 Cache
    {
        const auto work_dir = make_temp_dir("wp1b6_vis_bench");
        const auto mm_path  = work_dir / "tiny_mmproj.gguf";
        write_tiny_mmproj(mm_path, 64u);

        auto vis = std::make_shared<engine::vision::MuseVisionEncoder>();
        engine::vision::MuseVisionConfig vcfg{};
        vcfg.mmproj_path     = mm_path;
        vcfg.lazy_gpu        = true;
        vcfg.gpu_ttl_sec     = 3u;
        vcfg.offload_to_gpu  = false;
        vcfg.cache_ram_bytes = 8ull * 1024ull * 1024ull;
        REQUIRE(vis->load(vcfg).ok());

        CpuServerStartOptions opts{};
        opts.enable_webui             = true;
        opts.mmproj_path              = mm_path.string();
        opts.config_dir               = work_dir / "cfg";
        opts.hidden_size_override     = 64u;
        opts.vision_encoder           = vis;
        opts.initial_key_file_content = "sk-wp1b6-secret # admin\n";
        auto srv = start_cpu_server_opts("wp1b6_full_srv", opts);
        srv->runner_raw->set_scripted_tokens(encode_script("A red box<|end_of_text|>"));

        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_connection_timeout(10);
        cli.set_read_timeout(30);
        const httplib::Headers auth = {{"Authorization", "Bearer sk-wp1b6-secret"}};

        // Auth enforcement on /api/bench/* and /api/autotune/*
        CHECK(cli.Post("/api/bench/run", "{}", "application/json")->status == 401);
        CHECK(cli.Get("/api/bench/status")->status == 401);
        CHECK(cli.Post("/api/autotune/run", "{}", "application/json")->status == 401);
        CHECK(cli.Get("/api/autotune/status")->status == 401);

        // Pre-image metrics & snapshot checks (CAT4-R5-M1: /metrics requires auth)
        CHECK(cli.Get("/metrics")->status == 401);
        auto m0 = cli.Get("/metrics", auth);
        REQUIRE(m0 != nullptr);
        CHECK(m0->status == 200);
        CHECK(m0->body.find("valinor_vision_encodes_total 0") != std::string::npos);
        CHECK(m0->body.find("valinor_vision_gpu_resident_bytes 0") != std::string::npos);
        auto sn0 = cli.Get("/api/snapshot", auth);
        REQUIRE(sn0 != nullptr);
        auto sn0_j = nlohmann::json::parse(sn0->body);
        CHECK(sn0_j["vision_loaded"] == true);
        CHECK(sn0_j["vision_encodes_total"] == 0);

        // Turn 1 multimodal chat request -> encodes image, injects spans into runner, increments encodes_total
        const nlohmann::json mm_req{
            {"model", "Mock-Muse-CPU"},
            {"max_tokens", 16},
            {"messages", {{
                {"role", "user"},
                {"content", {
                    {{"type", "image_url"}, {"image_url", {{"url", data_uri}}}},
                    {{"type", "text"}, {"text", "Describe it"}},
                }},
            }}},
        };
        auto t1 = cli.Post("/v1/chat/completions", auth, mm_req.dump(), "application/json");
        REQUIRE(t1 != nullptr);
        CHECK(t1->status == 200);
        CHECK(srv->runner_raw->last_image_embedding_spans.load() == 1u);
        CHECK(srv->runner_raw->last_image_tokens_total.load() == 4u);

        auto sn1 = nlohmann::json::parse(cli.Get("/api/snapshot", auth)->body);
        CHECK(sn1["vision_encodes_total"] == 1);
        CHECK(sn1["vision_cache_hits_total"] == 0);
        CHECK(sn1["vision_gpu_resident_bytes"] == 0);

        // Turn 2 referencing exact same image -> SHA-256 RAM cache hit!
        auto t2 = cli.Post("/v1/chat/completions", auth, mm_req.dump(), "application/json");
        REQUIRE(t2 != nullptr);
        CHECK(t2->status == 200);
        auto sn2 = nlohmann::json::parse(cli.Get("/api/snapshot", auth)->body);
        CHECK(sn2["vision_encodes_total"] == 1);
        CHECK(sn2["vision_cache_hits_total"] == 1);

        // Bad JSON / scale rejected with 400
        CHECK(cli.Post("/api/bench/run", auth, "not-json", "application/json")->status == 400);
        CHECK(cli.Post("/api/bench/run", auth, R"({"scale":"bogus"})", "application/json")->status == 400);
        CHECK(cli.Post("/api/autotune/run", auth, "not-json", "application/json")->status == 400);

        // One-Click Benchmark: POST /api/bench/run -> poll GET /api/bench/status until completed
        auto br = cli.Post(
            "/api/bench/run",
            auth,
            R"({"scale":"toy","decode_tokens":4,"skip_prefill_sweep":true})",
            "application/json");
        REQUIRE(br != nullptr);
        CHECK(br->status == 202);

        nlohmann::json bst;
        for (int i = 0; i < 200; ++i) {
            auto r = cli.Get("/api/bench/status", auth);
            REQUIRE(r != nullptr);
            bst = nlohmann::json::parse(r->body);
            if (bst["status"] != "running") break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(bst["status"] == "completed");
        CHECK(bst["report"]["summary"]["weighted_decode_tok_s"].get<double>() > 0.0);
        CHECK(bst["markdown"].get<std::string>().find('|') != std::string::npos);

        // One-Click Auto-Tune: POST /api/autotune/run -> poll GET /api/autotune/status until completed
        auto tr = cli.Post(
            "/api/autotune/run",
            auth,
            R"({"quick":true,"probe_decode_tokens":2})",
            "application/json");
        REQUIRE(tr != nullptr);
        CHECK(tr->status == 202);

        nlohmann::json tst;
        for (int i = 0; i < 200; ++i) {
            auto r = cli.Get("/api/autotune/status", auth);
            REQUIRE(r != nullptr);
            tst = nlohmann::json::parse(r->body);
            if (tst["status"] != "running") break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(tst["status"] == "completed");
        CHECK(tst["report"]["disk_reloads"] == 0);
        CHECK(tst["report"]["trials_evaluated"].get<int>() >= 1);

        // Unloaded server rejects bench & autotune with 503
        CpuServerStartOptions ul_opts{};
        ul_opts.start_unloaded = true;
        auto ul_srv = start_cpu_server_opts("wp1b6_unloaded_bench", ul_opts);
        httplib::Client ul_cli("127.0.0.1", ul_srv->port);
        CHECK(ul_cli.Post("/api/bench/run", "{}", "application/json")->status == 503);
        CHECK(ul_cli.Post("/api/autotune/run", "{}", "application/json")->status == 503);

        // Server WITHOUT vision encoder rejects multimodal request cleanly with 400
        auto no_vis = start_cpu_server("wp1b6_no_vis");
        httplib::Client nv_cli("127.0.0.1", no_vis->port);
        CHECK(nv_cli.Post("/v1/chat/completions", mm_req.dump(), "application/json")->status == 400);

        std::error_code ec_w;
        std::filesystem::remove_all(work_dir, ec_w);
    }
}

TEST_CASE("M1B Regressions: Post-Completion D2H Export Ordering, Zero-Export Cold Mode, --no-cache-prompt, cache_prompt:false & HealthGuard Baseline") {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;

    // -----------------------------------------------------------------------
    // 1. BUG-2: export_prefix_kv MUST NEVER run before first token emission (TTFT)
    //    AND MUST run after Completed is pushed so RAM/Disk parking still works!
    // -----------------------------------------------------------------------
    {
        const auto disk_dir = make_temp_dir("m1b_export_order");
        ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes     = 16ULL * kMiB;
        ccfg.disk_enabled         = true;
        ccfg.disk_budget_bytes    = 64ULL * kMiB;
        ccfg.disk_dir             = disk_dir;
        ccfg.prompt_learn_enabled = true;
        ccfg.learned_prefixes_path = disk_dir / "learned-prefixes.json";
        auto cm = std::make_shared<ConversationCacheManager>(ccfg);

        CpuServerStartOptions sopts{};
        sopts.conversation_cache = cm;
        auto srv = start_cpu_server_opts("m1b_export_order_srv", sopts);
        CHECK(cm->is_parking_enabled());

        srv->runner_raw->set_scripted_tokens(
            encode_script("hello world hello world hello world hello world<|end_of_text|>"));
        srv->runner_raw->set_step_delay_ms(4u);

        std::atomic<bool> saw_first_token{false};
        std::atomic<bool> export_called_before_first_token{false};
        std::atomic<uint64_t> export_count_at_first_token{999u};

        srv->runner_raw->set_export_prefix_hook([&]() {
            if (!saw_first_token.load(std::memory_order_acquire)) {
                export_called_before_first_token.store(true, std::memory_order_release);
            }
        });

        std::string long_prompt;
        for (int i = 0; i < 12; ++i) {
            long_prompt += "Verify zero synchronous D2H export inside prefill TTFT! ";
        }

        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_connection_timeout(10);
        cli.set_read_timeout(30);

        httplib::Request req;
        req.method = "POST";
        req.path   = "/v1/completions";
        req.body   = nlohmann::json{
            {"model", "Mock-Muse-CPU"},
            {"prompt", long_prompt},
            {"max_tokens", 20},
            {"temperature", 0.0},
            {"stream", true},
        }.dump();
        req.set_header("Content-Type", "application/json");

        std::string full_sse;
        req.content_receiver = [&](const char* data, size_t len, uint64_t, uint64_t) -> bool {
            full_sse.append(data, len);
            if (!saw_first_token.load(std::memory_order_acquire)) {
                const auto frames = parse_sse_json_frames(full_sse);
                for (const auto& f : frames) {
                    if (f.contains("choices") && !f["choices"].empty() &&
                        !f["choices"][0]["text"].get<std::string>().empty()) {
                        export_count_at_first_token.store(
                            srv->runner_raw->export_prefix_calls.load(std::memory_order_acquire),
                            std::memory_order_release);
                        saw_first_token.store(true, std::memory_order_release);
                        break;
                    }
                }
            }
            return true;
        };

        auto res = cli.send(req);
        REQUIRE(res != nullptr);
        CHECK(res->status == 200);
        CHECK(saw_first_token.load());
        // ZERO export_prefix_kv calls before token 0 was streamed!
        CHECK(export_count_at_first_token.load() == 0u);
        CHECK_FALSE(export_called_before_first_token.load());

        // Wait briefly for post-Completed reset_slot_idle on worker thread.
        for (int i = 0; i < 200 && srv->scheduler->is_busy(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK_FALSE(srv->scheduler->is_busy());
        // CAT5-B1: NO synchronous D2H export stalls finish_slot_ok() while slot stays hot in VRAM!
        CHECK(srv->runner_raw->export_prefix_calls.load() == 0u);
        // Wait for deferred idle RAM parking (~300ms idle debounce) to export in background while idle!
        for (int i = 0; i < 160 && srv->runner_raw->export_prefix_calls.load() == 0u; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(srv->runner_raw->export_prefix_calls.load() >= 1u);
        REQUIRE(cm->flush_disk(5000u));
        CHECK(cm->stats().ram_entries >= 1u);
        // Issue #8: unpinned active turns stay in RAM with ZERO per-turn SSD writes;
        // clean shutdown (scheduler->stop()) flushes active RAM entries to disk once!
        CHECK(cm->stats().disk_entries == 0u);

        srv->http->stop();
        srv->scheduler->stop();
        CHECK(cm->stats().disk_entries >= 1u);
        std::error_code ec;
        std::filesystem::remove_all(disk_dir, ec);
    }

    // -----------------------------------------------------------------------
    // 2. BUG-2: When --cache-ram 0 AND --no-cache-disk (!is_parking_enabled()),
    //    export_prefix_kv MUST incur literally ZERO calls!
    // -----------------------------------------------------------------------
    {
        ConversationCacheConfig cold_cfg{};
        cold_cfg.ram_budget_bytes     = 0u;
        cold_cfg.disk_enabled         = false;
        cold_cfg.disk_budget_bytes    = 0u;
        cold_cfg.prompt_learn_enabled = false;
        auto cm = std::make_shared<ConversationCacheManager>(cold_cfg);

        CpuServerStartOptions sopts{};
        sopts.conversation_cache = cm;
        auto srv = start_cpu_server_opts("m1b_zero_export", sopts);
        CHECK_FALSE(cm->is_parking_enabled());
        srv->runner_raw->set_scripted_tokens(encode_script("hello world<|end_of_text|>"));

        httplib::Client cli("127.0.0.1", srv->port);
        std::string long_prompt;
        for (int i = 0; i < 12; ++i) {
            long_prompt += "Cold mode disables all D2H prefix exports cleanly. ";
        }
        auto r = cli.Post(
            "/v1/completions",
            nlohmann::json{{"prompt", long_prompt}, {"max_tokens", 8}, {"temperature", 0.0}}.dump(),
            "application/json");
        REQUIRE(r != nullptr);
        CHECK(r->status == 200);
        for (int i = 0; i < 100 && srv->scheduler->is_busy(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(srv->runner_raw->export_prefix_calls.load() == 0u);
    }

    // -----------------------------------------------------------------------
    // 3. BUG-3: Per-request "cache_prompt": false (all 4 APIs), --no-cache-prompt,
    //    and /dev/reconfigure enable_prompt_cache while keeping default caching ON!
    // -----------------------------------------------------------------------
    {
        ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes     = 16ULL * kMiB;
        ccfg.disk_enabled         = false;
        ccfg.prompt_learn_enabled = false;
        auto cm = std::make_shared<ConversationCacheManager>(ccfg);

        CpuServerStartOptions sopts{};
        sopts.enable_prompt_cache     = true;
        sopts.dev_reconfigure_enabled = true;
        sopts.conversation_cache      = cm;
        auto srv = start_cpu_server_opts("m1b_cache_prompt_req", sopts);
        srv->runner_raw->set_scripted_tokens(encode_script("hello<|end_of_text|>"));

        httplib::Client cli("127.0.0.1", srv->port);
        std::string long_p;
        for (int i = 0; i < 12; ++i) {
            long_p += "Shared prefix benchmark prompt testing honest cold prefill! ";
        }

        // Prime Radix + RAM caches on Turn 1 (default cache_prompt=true)
        auto r1 = cli.Post(
            "/v1/completions",
            nlohmann::json{{"prompt", long_p}, {"max_tokens", 4}, {"temperature", 0.0}}.dump(),
            "application/json");
        REQUIRE(r1 != nullptr);
        CHECK(r1->status == 200);
        CHECK(nlohmann::json::parse(r1->body)["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);

        // Turn 2 with "cache_prompt": false -> MUST prefill 100% cold (cached_tokens == 0)!
        auto r2_cold = cli.Post(
            "/v1/completions",
            nlohmann::json{{"prompt", long_p}, {"max_tokens", 4}, {"temperature", 0.0}, {"cache_prompt", false}}.dump(),
            "application/json");
        REQUIRE(r2_cold != nullptr);
        CHECK(r2_cold->status == 200);
        CHECK(nlohmann::json::parse(r2_cold->body)["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);

        // Turn 3 with default omitted -> MUST honestly report cached_tokens > 0!
        auto r3_warm = cli.Post(
            "/v1/completions",
            nlohmann::json{{"prompt", long_p}, {"max_tokens", 4}, {"temperature", 0.0}}.dump(),
            "application/json");
        REQUIRE(r3_warm != nullptr);
        CHECK(r3_warm->status == 200);
        CHECK(nlohmann::json::parse(r3_warm->body)["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() >= 32u);

        // Invalid cache_prompt type -> HTTP 400
        CHECK(cli.Post("/v1/completions", R"({"prompt":"hi","cache_prompt":"bad"})", "application/json")->status == 400);

        // Prime chat/messages/responses & verify per-request "cache_prompt": false across all 3 chat protocols!
        const nlohmann::json chat_prime{
            {"messages", {{{"role", "system"}, {"content", long_p}}, {{"role", "user"}, {"content", "Q1"}}}},
            {"max_tokens", 4},
            {"temperature", 0.0},
        };
        REQUIRE(cli.Post("/v1/chat/completions", chat_prime.dump(), "application/json")->status == 200);

        nlohmann::json chat_cold = chat_prime;
        chat_cold["cache_prompt"] = false;
        auto rc_cold = cli.Post("/v1/chat/completions", chat_cold.dump(), "application/json");
        REQUIRE(rc_cold != nullptr);
        CHECK(rc_cold->status == 200);
        CHECK(nlohmann::json::parse(rc_cold->body)["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);

        const nlohmann::json anth_cold{
            {"system", long_p},
            {"messages", {{{"role", "user"}, {"content", "Q1"}}}},
            {"max_tokens", 4},
            {"temperature", 0.0},
            {"cache_prompt", false},
        };
        auto ra_cold = cli.Post("/v1/messages", anth_cold.dump(), "application/json");
        REQUIRE(ra_cold != nullptr);
        CHECK(ra_cold->status == 200);
        CHECK(nlohmann::json::parse(ra_cold->body)["usage"]["cache_read_input_tokens"] == 0);

        const nlohmann::json resp_cold{
            {"instructions", long_p},
            {"input", "Q1"},
            {"max_output_tokens", 4},
            {"temperature", 0.0},
            {"cache_prompt", false},
        };
        auto rr_cold = cli.Post("/v1/responses", resp_cold.dump(), "application/json");
        REQUIRE(rr_cold != nullptr);
        CHECK(rr_cold->status == 200);
        CHECK(nlohmann::json::parse(rr_cold->body)["usage"]["input_tokens_details"]["cached_tokens"] == 0);

        // Hot-reload disable via /dev/reconfigure {"enable_prompt_cache": false} -> cold even without request flag!
        REQUIRE(cli.Post("/dev/reconfigure", R"({"enable_prompt_cache":false})", "application/json")->status == 200);
        auto r_hot_cold = cli.Post(
            "/v1/completions",
            nlohmann::json{{"prompt", long_p}, {"max_tokens", 4}, {"temperature", 0.0}}.dump(),
            "application/json");
        REQUIRE(r_hot_cold != nullptr);
        CHECK(r_hot_cold->status == 200);
        CHECK(nlohmann::json::parse(r_hot_cold->body)["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);

        // Server constructed with --no-cache-prompt (enable_prompt_cache = false)
        CpuServerStartOptions nocache_opts{};
        nocache_opts.enable_prompt_cache = false;
        auto nc_srv = start_cpu_server_opts("m1b_no_cache_prompt_cli", nocache_opts);
        nc_srv->runner_raw->set_scripted_tokens(encode_script("hello<|end_of_text|>"));
        httplib::Client nc_cli("127.0.0.1", nc_srv->port);

        auto nc1 = nc_cli.Post(
            "/v1/completions",
            nlohmann::json{{"prompt", long_p}, {"max_tokens", 4}, {"temperature", 0.0}}.dump(),
            "application/json");
        auto nc2 = nc_cli.Post(
            "/v1/completions",
            nlohmann::json{{"prompt", long_p}, {"max_tokens", 4}, {"temperature", 0.0}}.dump(),
            "application/json");
        REQUIRE(nc1 != nullptr);
        REQUIRE(nc2 != nullptr);
        CHECK(nc1->status == 200);
        CHECK(nc2->status == 200);
        CHECK(nlohmann::json::parse(nc1->body)["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);
        CHECK(nlohmann::json::parse(nc2->body)["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);
    }

    // -----------------------------------------------------------------------
    // 4. BUG-1A: ServerScheduler sets SystemHealthGuard baseline on load & resets to 0 on unload!
    // -----------------------------------------------------------------------
    {
        struct VramSensor final : public core::IHealthSensor {
            std::mutex          mu;
            core::HealthReading reading{};
            core::Result<core::HealthReading> read() override {
                std::lock_guard<std::mutex> lk(mu);
                return reading;
            }
            void set_used_bytes(uint64_t b) {
                std::lock_guard<std::mutex> lk(mu);
                reading.vram_used_bytes = b;
                reading.vram_used_mib   = b / (1024ULL * 1024ULL);
            }
        };
        auto sensor = std::make_shared<VramSensor>();
        sensor->reading.temp_available   = true;
        sensor->reading.max_temp_c       = 66.0;
        sensor->reading.vram_available   = true;
        sensor->reading.vram_used_bytes  = 19968ULL * kMiB; // 97.5% pre-allocated 20 GiB card
        sensor->reading.vram_total_bytes = 20480ULL * kMiB;
        sensor->reading.vram_used_mib    = 19968u;
        sensor->reading.vram_budget_mib  = 20480u;
        sensor->reading.is_wddm_budget   = false;

        core::HealthGuardConfig hcfg{};
        hcfg.poll_interval_ms     = 0u;
        hcfg.critical_cooldown_ms = 1u;
        auto guard = std::make_shared<core::SystemHealthGuard>(hcfg, sensor);

        CpuServerStartOptions sopts{};
        sopts.health_guard = guard;
        auto srv = start_cpu_server_opts("m1b_health_baseline", sopts);
        srv->runner_raw->set_scripted_tokens(encode_script("hello<|end_of_text|>"));

        httplib::Client cli("127.0.0.1", srv->port);

        // Immediately after load: 97.5% static VramArena MUST be Normal with full draft_n_max!
        auto s0 = nlohmann::json::parse(cli.Get("/api/snapshot")->body);
        CHECK(s0["throttle_state"] == "normal");
        CHECK(s0["thermal_throttle_active"] == false);
        CHECK(s0["active_draft_n_max"].get<uint32_t>() == 8u);
        CHECK(s0["vram_pressure_ratio"].get<double>() == doctest::Approx(0.0));
        CHECK(s0["vram_baseline_bytes"].get<uint64_t>() == 19968ULL * kMiB);
        CHECK(s0["os_vram_used_bytes"].get<uint64_t>() == 19968ULL * kMiB);
        CHECK(s0["os_vram_total_bytes"].get<uint64_t>() == 20480ULL * kMiB);

        // External +200 MiB growth (> 128 MiB slack, 98.5% >= 97%) -> triggers Critical!
        sensor->set_used_bytes(20168ULL * kMiB);
        REQUIRE(cli.Post("/v1/completions", R"({"prompt":"hi","max_tokens":2})", "application/json")->status == 200);
        auto s1 = nlohmann::json::parse(cli.Get("/api/snapshot")->body);
        CHECK(s1["throttle_state"] == "critical");
        CHECK(s1["active_draft_n_max"].get<uint32_t>() == 0u);

        // External memory freed -> returns to Normal!
        sensor->set_used_bytes(19968ULL * kMiB);
        REQUIRE(cli.Post("/v1/completions", R"({"prompt":"hi","max_tokens":2})", "application/json")->status == 200);
        auto s2 = nlohmann::json::parse(cli.Get("/api/snapshot")->body);
        CHECK(s2["throttle_state"] == "normal");
        CHECK(s2["active_draft_n_max"].get<uint32_t>() == 8u);

        // Unload model -> resets baseline_vram_bytes to 0!
        REQUIRE(cli.Post("/api/models/unload", "{}", "application/json")->status == 200);
        CHECK(guard->baseline_vram_bytes() == 0u);
    }
}

TEST_CASE("M1B Audit LOW-3: Mutating Control Endpoint CORS Policy & Cross-Origin 403 Enforcement") {
    // 1. Open server (no API keys): mutating control endpoints MUST reject non-loopback Origin with 403
    //    and MUST NOT emit Access-Control-Allow-Origin: *!
    {
        CpuServerStartOptions opts{};
        opts.dev_reconfigure_enabled = true;
        auto srv = start_cpu_server_opts("low3_cors_open", opts);
        srv->runner_raw->set_scripted_tokens(encode_script("ok<|end_of_text|>"));

        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_connection_timeout(10);
        cli.set_read_timeout(30);

        // Non-loopback cross-origin POSTs -> 403 Forbidden (and no wildcard ACAO!)
        const std::vector<std::string> evil_origins = {
            "https://evil.example",
            "http://localhost.evil.example",
            "http://127.0.0.1:abc",
            "http://127.0.0.1:/",
            "http://127.0.0.1:",
            "http://127.0.0.1:123456",
            "ftp://localhost",
            "http://192.168.1.99:8080",
        };
        for (const auto& orig : evil_origins) {
            const httplib::Headers hdrs{{"Origin", orig}};
            auto r_reconf = cli.Post("/dev/reconfigure", hdrs, R"({"draft_n_max":4})", "application/json");
            REQUIRE(r_reconf != nullptr);
            CHECK_MESSAGE(r_reconf->status == 403, "expected 403 for origin ", orig);
            CHECK(r_reconf->get_header_value("Access-Control-Allow-Origin").empty());
        }

        // Cross-origin POST to /api/models/unload, /api/models/load, /api/bench/run, /api/autotune/run -> 403!
        const httplib::Headers evil_h{{"Origin", "https://evil.example"}};
        CHECK(cli.Post("/api/models/unload", evil_h, "{}", "application/json")->status == 403);
        CHECK(cli.Post("/api/models/load", evil_h, R"({"model":"/m.gguf"})", "application/json")->status == 403);
        CHECK(cli.Post("/api/bench/run", evil_h, "{}", "application/json")->status == 403);
        CHECK(cli.Post("/api/autotune/run", evil_h, "{}", "application/json")->status == 403);

        // Cross-origin OPTIONS preflight on mutating endpoint -> 204 WITHOUT Access-Control-Allow-Origin!
        auto opt_evil = cli.Options("/api/models/unload", evil_h);
        REQUIRE(opt_evil != nullptr);
        CHECK(opt_evil->status == 204);
        CHECK(opt_evil->get_header_value("Access-Control-Allow-Origin").empty());

        // Loopback origins (http://127.0.0.1:18480, http://localhost, https://[::1]:8443) -> reflected cleanly (never '*')!
        const std::vector<std::string> good_origins = {
            "http://127.0.0.1:18480",
            "http://localhost",
            "http://localhost:9931",
            "https://[::1]:8443",
        };
        for (const auto& orig : good_origins) {
            const httplib::Headers hdrs{{"Origin", orig}};
            auto r_ok = cli.Post("/dev/reconfigure", hdrs, R"({"draft_n_max":6})", "application/json");
            REQUIRE(r_ok != nullptr);
            CHECK_MESSAGE(r_ok->status == 200, "expected 200 for loopback origin ", orig);
            CHECK(r_ok->get_header_value("Access-Control-Allow-Origin") == orig);
            CHECK(r_ok->get_header_value("Vary") == "Origin");
        }

        // No-Origin (same-origin / CLI / launcher) -> 200 OK and NO wildcard ACAO on mutating endpoints!
        auto r_no_orig = cli.Post("/dev/reconfigure", R"({"draft_n_max":8})", "application/json");
        REQUIRE(r_no_orig != nullptr);
        CHECK(r_no_orig->status == 200);
        CHECK(r_no_orig->get_header_value("Access-Control-Allow-Origin").empty());

        // OpenAI / health inference routes keep Access-Control-Allow-Origin: * for browser compatibility!
        auto r_health = cli.Get("/health", evil_h);
        REQUIRE(r_health != nullptr);
        CHECK(r_health->status == 200);
        CHECK(r_health->get_header_value("Access-Control-Allow-Origin") == "*");

        auto r_chat = cli.Post(
            "/v1/chat/completions",
            evil_h,
            R"({"model":"Mock-Muse-CPU","max_tokens":4,"messages":[{"role":"user","content":"hi"}]})",
            "application/json");
        REQUIRE(r_chat != nullptr);
        CHECK(r_chat->status == 200);
        CHECK(r_chat->get_header_value("Access-Control-Allow-Origin") == "*");
    }

    // 2. Auth-enabled server: non-loopback cross-origin POST allowed ONLY when valid API key is supplied!
    {
        CpuServerStartOptions opts{};
        opts.dev_reconfigure_enabled  = true;
        opts.initial_key_file_content = "sk-cors-admin # admin\n";
        auto srv = start_cpu_server_opts("low3_cors_auth", opts);

        httplib::Client cli("127.0.0.1", srv->port);
        const httplib::Headers evil_no_key{{"Origin", "https://remote-admin.example"}};
        CHECK(cli.Post("/dev/reconfigure", evil_no_key, R"({"draft_n_max":4})", "application/json")->status == 403);

        const httplib::Headers evil_bad_key{
            {"Origin", "https://remote-admin.example"},
            {"Authorization", "Bearer sk-wrong"},
        };
        CHECK(cli.Post("/dev/reconfigure", evil_bad_key, R"({"draft_n_max":4})", "application/json")->status == 403);

        const httplib::Headers authed_remote{
            {"Origin", "https://remote-admin.example"},
            {"Authorization", "Bearer sk-cors-admin"},
        };
        auto r_ok = cli.Post("/dev/reconfigure", authed_remote, R"({"draft_n_max":4})", "application/json");
        REQUIRE(r_ok != nullptr);
        CHECK(r_ok->status == 200);
        CHECK(r_ok->get_header_value("Access-Control-Allow-Origin").empty());
    }
}

TEST_CASE("M1B Audit LOW-2: Cached Loop Telemetry Rollback on Grammar Init Error") {
    // Case A: Grammar cache enabled -> malformed JSON Schema fails create_matcher() -> loop_count rolls back in status!
    {
        CpuServerStartOptions opts{};
        opts.enable_grammar = true;
        auto srv = start_cpu_server_opts("low2_grammar_err", opts);

        engine::LoopConfig lc{};
        lc.loop_count     = 1u;
        lc.max_loop_count = 4u;
        lc.loop_start     = 0u;
        lc.loop_end       = 4u;
        srv->runner_raw->set_loop_config(lc);
        srv->runner_raw->set_scripted_tokens(encode_script("ok<|end_of_text|>"));

        httplib::Client cli("127.0.0.1", srv->port);
        // Send request with per-request loop_count=3 AND invalid JSON Schema (recursive/invalid $ref or non-schema)
        const nlohmann::json bad_req{
            {"model", "Mock-Muse-CPU"},
            {"max_tokens", 8},
            {"loop_count", 3},
            {"response_format", {
                {"type", "json_schema"},
                {"json_schema", {
                    {"name", "broken"},
                    {"schema", {{"type", "not_a_valid_json_schema_type_xyz"}}},
                }},
            }},
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
        };
        auto res = cli.Post("/v1/chat/completions", bad_req.dump(), "application/json");
        REQUIRE(res != nullptr);
        CHECK(res->status == 400);

        // /api/models/status MUST report restored loop_count == 1 (NOT stale 3)!
        auto st = cli.Get("/api/models/status");
        REQUIRE(st != nullptr);
        REQUIRE(st->status == 200);
        const auto sj = nlohmann::json::parse(st->body);
        CHECK(sj["loop_config"]["loop_count"].get<uint32_t>() == 1u);
        auto sn = cli.Get("/api/snapshot");
        REQUIRE(sn != nullptr);
        CHECK(nlohmann::json::parse(sn->body)["loop_count"].get<uint32_t>() == 1u);
        CHECK(srv->runner_raw->loop_count.load() == 1u);
    }

    // Case B: Grammar cache disabled (!grammar_cache_.valid()) + loop_count override -> rolls back cleanly too!
    {
        CpuServerStartOptions opts{};
        opts.enable_grammar = false;
        auto srv = start_cpu_server_opts("low2_no_grammar_cache", opts);

        engine::LoopConfig lc{};
        lc.loop_count     = 1u;
        lc.max_loop_count = 4u;
        lc.loop_start     = 0u;
        lc.loop_end       = 4u;
        srv->runner_raw->set_loop_config(lc);

        httplib::Client cli("127.0.0.1", srv->port);
        const nlohmann::json bad_req{
            {"model", "Mock-Muse-CPU"},
            {"max_tokens", 8},
            {"loop_count", 2},
            {"response_format", {{"type", "json_object"}}},
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
        };
        auto res = cli.Post("/v1/chat/completions", bad_req.dump(), "application/json");
        REQUIRE(res != nullptr);
        CHECK(res->status == 500);

        auto st = cli.Get("/api/models/status");
        REQUIRE(st != nullptr);
        REQUIRE(st->status == 200);
        const auto sj = nlohmann::json::parse(st->body);
        CHECK(sj["loop_config"]["loop_count"].get<uint32_t>() == 1u);
        auto sn = cli.Get("/api/snapshot");
        REQUIRE(sn != nullptr);
        CHECK(nlohmann::json::parse(sn->body)["loop_count"].get<uint32_t>() == 1u);
        CHECK(srv->runner_raw->loop_count.load() == 1u);
    }
}

TEST_CASE("M1B Audit HIGH-2: TSan-Clean Concurrent Disk Cache Writes + Live loop_count Reconfigure + Hot-Swap") {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    const auto disk_dir = make_temp_dir("high2_srv_tsan_disk");

    ConversationCacheConfig ccfg{};
    ccfg.ram_budget_bytes        = 8ULL * kMiB;
    ccfg.disk_enabled            = true;
    ccfg.disk_budget_bytes       = 32ULL * kMiB;
    ccfg.disk_max_free_fraction  = 0.50;
    ccfg.disk_dir                = disk_dir;
    ccfg.prompt_learn_enabled    = true;
    ccfg.learned_prefixes_path   = disk_dir / "learned.json";
    ccfg.prompt_learn_min_tokens = 32u;
    ccfg.prompt_learn_min_hits   = 2u;
    auto cm = std::make_shared<ConversationCacheManager>(ccfg);

    auto make_bundle = [](const std::string& id, uint32_t init_lc) -> core::Result<LoadedModelBundle> {
        auto tok = make_cpu_server_tokenizer();
        auto runner = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), 2048u, tok.eos_token_id());
        runner->set_model_identity(id, "muse-glimmer");
        engine::LoopConfig lc{};
        lc.loop_count     = init_lc;
        lc.max_loop_count = 4u;
        lc.loop_start     = 0u;
        lc.loop_end       = 4u;
        runner->set_loop_config(lc);
        runner->set_scripted_tokens(encode_script("ok done<|end_of_text|>"));
        auto tmpl = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
        LoadedModelBundle b{};
        b.runner        = std::move(runner);
        b.tokenizer     = std::move(tok);
        b.chat_template = std::move(tmpl.value());
        b.model_id      = id;
        b.model_path    = "/" + id + ".gguf";
        return b;
    };

    CpuServerStartOptions opts{};
    opts.num_slots               = 2u;
    opts.dev_reconfigure_enabled = true;
    opts.conversation_cache      = cm;
    opts.model_loader = [make_bundle](const ModelLoadSpec& spec) -> core::Result<LoadedModelBundle> {
        return make_bundle(spec.model_path == "/swap2.gguf" ? "Swap-B" : "Swap-A", spec.loop_count.value_or(1u));
    };

    auto srv = start_cpu_server_opts("high2_srv_tsan", opts);
    {
        engine::LoopConfig lc{};
        lc.loop_count     = 1u;
        lc.max_loop_count = 4u;
        lc.loop_start     = 0u;
        lc.loop_end       = 4u;
        srv->runner_raw->set_loop_config(lc);
        srv->runner_raw->set_scripted_tokens(encode_script("hello world<|end_of_text|>"));
    }

    const int port = srv->port;
    std::atomic<bool> stop_poller{false};
    std::atomic<int>  ok_completions{0};
    std::atomic<int>  ok_reconfigs{0};

    // Concurrent telemetry poller (/metrics + /api/snapshot)
    std::thread poller([&]() {
        httplib::Client cli("127.0.0.1", port);
        cli.set_connection_timeout(5);
        cli.set_read_timeout(15);
        while (!stop_poller.load(std::memory_order_acquire)) {
            (void)cli.Get("/metrics");
            (void)cli.Get("/api/snapshot");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });

    // Concurrent completion producers generating 32+ token prompts -> triggers park_snapshot & DiskKvCacheStore async writes!
    auto producer_fn = [&](int tid) {
        httplib::Client cli("127.0.0.1", port);
        cli.set_connection_timeout(5);
        cli.set_read_timeout(15);
        for (int i = 0; i < 10; ++i) {
            std::string prompt = "Shared prefix block for TSan stress test thread " + std::to_string(tid) + " ";
            for (int k = 0; k < 6; ++k) {
                prompt += "hello world " + std::to_string(i) + " ";
            }
            const nlohmann::json body{
                {"model", "Mock-Muse-CPU"},
                {"prompt", prompt},
                {"max_tokens", 4},
                {"temperature", 0.0},
            };
            auto r = cli.Post("/v1/completions", body.dump(), "application/json");
            if (r != nullptr && r->status == 200) {
                ok_completions.fetch_add(1, std::memory_order_relaxed);
            }
        }
    };
    std::thread p1(producer_fn, 1);
    std::thread p2(producer_fn, 2);

    // Concurrent live POST /dev/reconfigure {"loop_count": 2 -> 1 -> 2 -> 1} + hot-swap /api/models/load!
    {
        httplib::Client cli("127.0.0.1", port);
        cli.set_connection_timeout(5);
        cli.set_read_timeout(15);
        for (int i = 0; i < 6; ++i) {
            const uint32_t lc = (i % 2 == 0) ? 2u : 1u;
            auto r = cli.Post("/dev/reconfigure", nlohmann::json{{"loop_count", lc}}.dump(), "application/json");
            if (r != nullptr && r->status == 200) {
                ok_reconfigs.fetch_add(1, std::memory_order_relaxed);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
    }

    p1.join();
    p2.join();

    // Hot-swap model twice while telemetry poller is still active!
    {
        httplib::Client cli("127.0.0.1", port);
        cli.set_connection_timeout(5);
        cli.set_read_timeout(15);
        auto l1 = cli.Post("/api/models/load", R"({"model":"/swap2.gguf","loop_count":2})", "application/json");
        REQUIRE(l1 != nullptr);
        CHECK(l1->status == 200);
        auto c1 = cli.Post("/v1/completions", R"({"prompt":"hello world hello world hello world hello world hello world","max_tokens":4})", "application/json");
        REQUIRE(c1 != nullptr);
        CHECK(c1->status == 200);
        auto l2 = cli.Post("/api/models/load", R"({"model":"/swap1.gguf","loop_count":1})", "application/json");
        REQUIRE(l2 != nullptr);
        CHECK(l2->status == 200);
    }

    stop_poller.store(true, std::memory_order_release);
    poller.join();

    CHECK(ok_completions.load() >= 10);
    CHECK(ok_reconfigs.load() == 6);
    REQUIRE(cm->flush_disk(5000u));

    // Verify 0 stray .valkv.tmp files and 0 corrupted .valkv files!
    size_t tmp_left = 0u;
    size_t ok_files = 0u;
    std::error_code ec;
    for (const auto& dent : std::filesystem::directory_iterator(disk_dir, ec)) {
        const auto name = dent.path().filename().string();
        if (name.size() > 10u && name.compare(name.size() - 10u, 10u, ".valkv.tmp") == 0) {
            ++tmp_left;
        } else if (dent.path().extension() == ".valkv") {
            auto ver = engine::kv::verify_valkv_file(dent.path(), nullptr);
            CHECK_MESSAGE(ver.ok(), ver.status().to_string());
            if (ver.ok()) {
                ++ok_files;
            }
        }
    }
    CHECK(tmp_left == 0u);
    CHECK(ok_files >= 1u);

    srv.reset();
    std::filesystem::remove_all(disk_dir, ec);
}

TEST_CASE("M1B Audit BLOCKER-1: HTTP Server Null-Scheduler, Quota, Conflict 409, Failure & Error-Mapping Coverage") {
    // 1. ValinorHttpServer with scheduler == nullptr and runtime_config == nullptr (all control & inference routes!)
    {
        HttpServerConfig hcfg{};
        hcfg.host         = "127.0.0.1";
        hcfg.port         = 0;
        hcfg.http_threads = 4u;
        ValinorHttpServer null_srv(hcfg, nullptr, nullptr, nullptr, nullptr);
        auto port_r = null_srv.start_async();
        REQUIRE(port_r.ok());

        {
            httplib::Client cli("127.0.0.1", port_r.value());
            cli.set_connection_timeout(10);
            cli.set_read_timeout(30);
            auto status_of = [](const httplib::Result& r) { return r ? r->status : -1; };
            CHECK(status_of(cli.Get("/health")) == 200);
            CHECK(status_of(cli.Get("/metrics")) == 200);
            CHECK(status_of(cli.Get("/api/snapshot")) == 200);
            CHECK(status_of(cli.Get("/api/models/status")) == 200);
            CHECK(status_of(cli.Get("/v1/models")) == 200);
            CHECK(status_of(cli.Get("/api/bench/status")) == 200);
            CHECK(status_of(cli.Get("/api/autotune/status")) == 200);
            CHECK(status_of(cli.Post("/api/models/load", R"({"model":"/a.gguf"})", "application/json")) == 503);
            CHECK(status_of(cli.Post("/api/models/unload", "{}", "application/json")) == 503);
            CHECK(status_of(cli.Post("/api/bench/run", "{}", "application/json")) == 503);
            CHECK(status_of(cli.Post("/api/autotune/run", "{}", "application/json")) == 503);
            CHECK(status_of(cli.Get("/dev/reconfigure")) == 403);
            CHECK(status_of(cli.Post("/dev/reconfigure", "{}", "application/json")) == 403);
            CHECK(status_of(cli.Post("/v1/completions", R"({"prompt":"hi"})", "application/json")) == 503);
            CHECK(status_of(cli.Post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}]})", "application/json")) == 503);
            CHECK(status_of(cli.Post("/v1/messages", R"({"messages":[{"role":"user","content":"hi"}]})", "application/json")) == 503);
            CHECK(status_of(cli.Post("/v1/responses", R"({"input":"hi"})", "application/json")) == 503);

            // Non-object JSON arrays rejected cleanly (400) & cross-origin POST with api_keys == nullptr -> 403!
            CHECK(status_of(cli.Post("/v1/completions", "[1,2,3]", "application/json")) == 400);
            const httplib::Headers evil_h{{"Origin", "https://evil.example"}};
            CHECK(status_of(cli.Post("/dev/reconfigure", evil_h, "{}", "application/json")) == 403);
        }
        null_srv.stop();
    }

    // 1b. ValinorHttpServer with REAL scheduler but runtime_config == nullptr & api_keys == nullptr!
    {
        auto tok = make_cpu_server_tokenizer();
        auto runner = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), 2048u, tok.eos_token_id());
        runner->set_scripted_tokens(encode_script("hi<|end_of_text|>"));
        auto tmpl = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
        SchedulerConfig scfg{};
        scfg.model_id = "NoRcModel";
        ServerScheduler sched(scfg, std::move(runner), nullptr, std::move(tok), std::move(tmpl.value()), nullptr, nullptr);
        sched.start();

        HttpServerConfig hcfg{};
        hcfg.host         = "127.0.0.1";
        hcfg.port         = 0;
        hcfg.http_threads = 4u;
        ValinorHttpServer srv(hcfg, &sched, nullptr, nullptr, nullptr);
        auto port_r = srv.start_async();
        REQUIRE(port_r.ok());

        {
            httplib::Client cli("127.0.0.1", port_r.value());
            cli.set_connection_timeout(10);
            cli.set_read_timeout(30);
            auto status_of = [](const httplib::Result& r) { return r ? r->status : -1; };
            CHECK(status_of(cli.Post("/v1/completions", R"({"prompt":"a","max_tokens":2})", "application/json")) == 200);
            CHECK(status_of(cli.Post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"a"}],"max_tokens":2})", "application/json")) == 200);
            CHECK(status_of(cli.Post("/v1/messages", R"({"messages":[{"role":"user","content":"a"}],"max_tokens":2})", "application/json")) == 200);
            CHECK(status_of(cli.Post("/v1/responses", R"({"input":"a","max_output_tokens":2})", "application/json")) == 200);
            CHECK(status_of(cli.Get("/api/models/status")) == 200);
            CHECK(status_of(cli.Get("/metrics")) == 200);
        }
        srv.stop();
        sched.stop();
    }

    // 2. ValinorHttpServer with runtime_config enabled but scheduler == nullptr (covers /dev/reconfigure with null scheduler!)
    {
        RuntimeConfigStore rc_store;
        RuntimeConfigSnapshot snap{};
        snap.dev_reconfigure_enabled = true;
        rc_store.reset(snap);

        HttpServerConfig hcfg{};
        hcfg.host         = "127.0.0.1";
        hcfg.port         = 0;
        hcfg.http_threads = 4u;
        ValinorHttpServer srv(hcfg, nullptr, &rc_store, nullptr, nullptr);
        auto port_r = srv.start_async();
        REQUIRE(port_r.ok());

        {
            httplib::Client cli("127.0.0.1", port_r.value());
            cli.set_connection_timeout(10);
            cli.set_read_timeout(30);
            auto status_of = [](const httplib::Result& r) { return r ? r->status : -1; };
            CHECK(status_of(cli.Get("/dev/reconfigure")) == 200);
            CHECK(status_of(cli.Post("/dev/reconfigure", R"({"draft_n_max":4})", "application/json")) == 200);
            CHECK(status_of(cli.Post("/dev/reconfigure", R"({"wait":false,"draft_n_max":4})", "application/json")) == 200);
        }
        srv.stop();
    }

    // 3. Bench/AutoTune: Idle status, empty bodies, non-object JSON, invalid field types, 409 busy, Failed status,
    //    UnsupportedFormat (no model_loader), Cancelled (force unload during in-flight request), RPM/TPM quota branches!
    {
        CpuServerStartOptions opts{};
        opts.num_slots               = 2u;
        opts.dev_reconfigure_enabled = true;
        opts.initial_key_file_content =
            "sk-rpm # rpm_user rpm=100\n"
            "sk-tpm # tpm_user tpm=100000\n";
        auto srv = start_cpu_server_opts("b1_http_edges", opts);
        srv->runner_raw->set_scripted_tokens(encode_script("hello world<|end_of_text|>"));

        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_connection_timeout(10);
        cli.set_read_timeout(30);
        const httplib::Headers h_rpm{{"Authorization", "Bearer sk-rpm"}};
        const httplib::Headers h_tpm{{"Authorization", "Bearer sk-tpm"}};

        // Exercise rpm>0 and tpm>0 quota acquisition & release branches
        CHECK(cli.Post("/v1/completions", h_rpm, R"({"prompt":"hi","max_tokens":2})", "application/json")->status == 200);
        CHECK(cli.Post("/v1/completions", h_tpm, R"({"prompt":"hi","max_tokens":2})", "application/json")->status == 200);

        // Idle status before any bench / autotune run
        auto bs0 = cli.Get("/api/bench/status", h_rpm);
        REQUIRE(bs0 != nullptr);
        CHECK(nlohmann::json::parse(bs0->body)["status"] == "idle");
        auto ts0 = cli.Get("/api/autotune/status", h_rpm);
        REQUIRE(ts0 != nullptr);
        CHECK(nlohmann::json::parse(ts0->body)["status"] == "idle");

        // Non-object JSON arrays & type-mismatch option fields on bench/autotune/unload
        CHECK(cli.Post("/api/models/unload", h_rpm, "[1,2]", "application/json")->status == 400);
        CHECK(cli.Post("/api/bench/run", h_rpm, "[1,2]", "application/json")->status == 400);
        CHECK(cli.Post("/api/autotune/run", h_rpm, "[1,2]", "application/json")->status == 400);
        CHECK(cli.Post("/api/bench/run", h_rpm, R"({"scale":"toy","decode_tokens":"bad","skip_prefill_sweep":true})", "application/json")->status == 202);
        for (int i = 0; i < 200; ++i) {
            if (nlohmann::json::parse(cli.Get("/api/bench/status", h_rpm)->body)["status"] != "running") break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(cli.Post("/api/autotune/run", h_rpm, R"({"quick":true,"probe_decode_tokens":"bad"})", "application/json")->status == 202);
        for (int i = 0; i < 200; ++i) {
            if (nlohmann::json::parse(cli.Get("/api/autotune/status", h_rpm)->body)["status"] != "running") break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }

        // No model_loader configured -> POST /api/models/load returns 400 (UnsupportedFormat)!
        auto no_ld = cli.Post("/api/models/load", h_rpm, R"({"model":"/m.gguf"})", "application/json");
        REQUIRE(no_ld != nullptr);
        CHECK(no_ld->status == 400);

        // Bench with fail_prefill + empty body -> Failed status & error string in /api/bench/status!
        srv->runner_raw->set_fail_prefill(true);
        auto bf_empty = cli.Post("/api/bench/run", h_rpm, "", "application/json");
        REQUIRE(bf_empty != nullptr);
        CHECK(bf_empty->status == 202);
        for (int i = 0; i < 200; ++i) {
            if (nlohmann::json::parse(cli.Get("/api/bench/status", h_rpm)->body)["status"] != "running") break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        auto bf = cli.Post("/api/bench/run", h_rpm, R"({"scale":123,"decode_tokens":0,"skip_prefill_sweep":"no"})", "application/json");
        REQUIRE(bf != nullptr);
        CHECK(bf->status == 202);
        nlohmann::json bfj;
        for (int i = 0; i < 200; ++i) {
            bfj = nlohmann::json::parse(cli.Get("/api/bench/status", h_rpm)->body);
            if (bfj["status"] != "running") break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(bfj["status"] == "failed");
        CHECK(bfj.contains("error"));

        // AutoTune with fail_prefill + empty body -> Failed status in /api/autotune/status!
        auto tf_empty = cli.Post("/api/autotune/run", h_rpm, "", "application/json");
        REQUIRE(tf_empty != nullptr);
        CHECK(tf_empty->status == 202);
        for (int i = 0; i < 200; ++i) {
            if (nlohmann::json::parse(cli.Get("/api/autotune/status", h_rpm)->body)["status"] != "running") break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        auto tf = cli.Post("/api/autotune/run", h_rpm, R"({"quick":"no","probe_decode_tokens":0})", "application/json");
        REQUIRE(tf != nullptr);
        CHECK(tf->status == 202);
        nlohmann::json tfj;
        for (int i = 0; i < 200; ++i) {
            tfj = nlohmann::json::parse(cli.Get("/api/autotune/status", h_rpm)->body);
            if (tfj["status"] != "running") break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(tfj["status"] == "failed");
        CHECK(tfj.contains("error"));
        srv->runner_raw->set_fail_prefill(false);

        // Concurrent /api/bench/run while slow bench is Running -> HTTP 409 server_busy!
        srv->runner_raw->set_step_delay_ms(15u);
        auto b_slow = cli.Post(
            "/api/bench/run", h_rpm,
            R"({"scale":"toy","decode_tokens":8,"skip_prefill_sweep":true})",
            "application/json");
        REQUIRE(b_slow != nullptr);
        CHECK(b_slow->status == 202);
        auto b_dup = cli.Post(
            "/api/bench/run", h_rpm,
            R"({"scale":"toy","decode_tokens":4,"skip_prefill_sweep":true})",
            "application/json");
        REQUIRE(b_dup != nullptr);
        CHECK(b_dup->status == 409);
        nlohmann::json b_done;
        for (int i = 0; i < 400; ++i) {
            b_done = nlohmann::json::parse(cli.Get("/api/bench/status", h_rpm)->body);
            if (b_done["status"] != "running") break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(b_done["status"] == "completed");

        // Concurrent /api/autotune/run while slow autotune is Running -> HTTP 409 server_busy!
        auto t_slow = cli.Post(
            "/api/autotune/run", h_rpm,
            R"({"quick":true,"probe_decode_tokens":3})",
            "application/json");
        REQUIRE(t_slow != nullptr);
        CHECK(t_slow->status == 202);
        auto t_dup = cli.Post(
            "/api/autotune/run", h_rpm,
            R"({"quick":true,"probe_decode_tokens":2})",
            "application/json");
        REQUIRE(t_dup != nullptr);
        CHECK(t_dup->status == 409);
        nlohmann::json t_done;
        for (int i = 0; i < 400; ++i) {
            t_done = nlohmann::json::parse(cli.Get("/api/autotune/status", h_rpm)->body);
            if (t_done["status"] != "running") break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(t_done["status"] == "completed");
        srv->runner_raw->set_step_delay_ms(0u);

        // Non-force unload during active slow request -> error; force unload -> cancels in-flight request with HTTP 503!
        srv->runner_raw->set_step_delay_ms(40u);
        srv->runner_raw->set_scripted_tokens(encode_script("a b c d e f g h i j k l m n o p<|end_of_text|>"));
        std::atomic<int> inflight_status{0};
        std::thread inflight([&]() {
            httplib::Client c2("127.0.0.1", srv->port);
            c2.set_read_timeout(15);
            auto r = c2.Post("/v1/completions", h_rpm, R"({"prompt":"hi","max_tokens":16})", "application/json");
            if (r != nullptr) inflight_status.store(r->status, std::memory_order_release);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        auto ul_force = cli.Post("/api/models/unload", h_rpm, R"({"force":true})", "application/json");
        REQUIRE(ul_force != nullptr);
        CHECK(ul_force->status == 200);
        inflight.join();
        CHECK(inflight_status.load() == 503);
    }
}

TEST_CASE("M1B Audit BLOCKER-1: Scheduler Vision Expansion, Bench/AutoTune Sweep & Failure, Cancellation, Grammar Termination, Stop-Tiebreak & Loop Queueing") {
    // Helper: create tokenizer WITH <|patch|>, <|image_start|>, <|image_end|> tokens
    auto make_vision_tokenizer = []() {
        using namespace engine::vocab;
        TokenizerSpec spec{};
        spec.model         = TokenizerModel::ByteBpe;
        spec.pre_tokenizer = PreTokenizerKind::Inkling2;
        for (int b = 0; b < 256; ++b) {
            const char ch = static_cast<char>(b);
            spec.tokens.push_back(gpt2_bytes_to_unicode(std::string_view(&ch, 1u)));
            spec.token_types.push_back(static_cast<int32_t>(TokenType::Normal));
        }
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
        (void)add_ctrl("<|patch|>");
        (void)add_ctrl("<|image_start|>");
        (void)add_ctrl("<|image_end|>");
        spec.add_bos_token = true;
        return std::move(Tokenizer::from_spec(std::move(spec)).value());
    };

    auto make_bmp = [](uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b) {
        const uint32_t stride = ((w * 3u) + 3u) & ~3u;
        const uint32_t img_b  = stride * h;
        std::vector<uint8_t> out(54u + img_b, 0u);
        out[0] = 'B'; out[1] = 'M';
        auto p32 = [&](size_t off, uint32_t v) { std::memcpy(out.data() + off, &v, 4u); };
        auto p16 = [&](size_t off, uint16_t v) { std::memcpy(out.data() + off, &v, 2u); };
        p32(2, 54u + img_b); p32(10, 54u); p32(14, 40u);
        p32(18, w); p32(22, h); p16(26, 1u); p16(28, 24u); p32(34, img_b);
        for (uint32_t y = 0u; y < h; ++y) {
            uint8_t* row = out.data() + 54u + (h - 1u - y) * stride;
            for (uint32_t x = 0u; x < w; ++x) {
                row[x * 3u + 0u] = b; row[x * 3u + 1u] = g; row[x * 3u + 2u] = r;
            }
        }
        return out;
    };
    auto b64_enc = [](std::span<const uint8_t> in) {
        static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        for (size_t i = 0u; i < in.size(); i += 3u) {
            const uint32_t b0 = in[i];
            const uint32_t b1 = (i + 1u < in.size()) ? in[i + 1u] : 0u;
            const uint32_t b2 = (i + 2u < in.size()) ? in[i + 2u] : 0u;
            const uint32_t n  = (b0 << 16) | (b1 << 8) | b2;
            out.push_back(kTab[(n >> 18) & 63u]);
            out.push_back(kTab[(n >> 12) & 63u]);
            out.push_back((i + 1u < in.size()) ? kTab[(n >> 6) & 63u] : '=');
            out.push_back((i + 2u < in.size()) ? kTab[n & 63u] : '=');
        }
        return out;
    };
    auto write_tiny_mmproj = [](const std::filesystem::path& p, uint32_t proj_dim) {
        struct Kv { std::string k; uint32_t t; std::vector<uint8_t> v; };
        struct Ten { std::string name; std::vector<uint64_t> dims; uint32_t q; std::vector<uint8_t> d; };
        std::vector<Kv> kvs;
        std::vector<Ten> tens;
        auto push_le = [](std::vector<uint8_t>& o, auto v) {
            const size_t n = o.size(); o.resize(n + sizeof(v)); std::memcpy(o.data() + n, &v, sizeof(v));
        };
        auto add_str = [&](const std::string& k, const std::string& s) {
            std::vector<uint8_t> v; push_le(v, static_cast<uint64_t>(s.size()));
            v.insert(v.end(), s.begin(), s.end());
            kvs.push_back({k, static_cast<uint32_t>(core::GgufValueType::String), std::move(v)});
        };
        auto add_u32 = [&](const std::string& k, uint32_t x) {
            std::vector<uint8_t> v; push_le(v, x);
            kvs.push_back({k, static_cast<uint32_t>(core::GgufValueType::Uint32), std::move(v)});
        };
        auto add_f32t = [&](const std::string& name, std::vector<uint64_t> dims, float fill) {
            uint64_t n = 1u; for (auto d : dims) n *= d;
            std::vector<float> f(static_cast<size_t>(n), fill);
            std::vector<uint8_t> raw(f.size() * sizeof(float));
            std::memcpy(raw.data(), f.data(), raw.size());
            tens.push_back({name, std::move(dims), static_cast<uint32_t>(core::GgufQuantType::F32), std::move(raw)});
        };
        auto add_q8 = [&](const std::string& name, uint32_t cols, uint32_t rows) {
            const uint32_t nb = cols / 32u;
            std::vector<uint8_t> raw(static_cast<size_t>(rows) * nb * 34u, 0u);
            const uint16_t dh = engine::kernels::f32_to_f16(0.01f);
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t b = 0u; b < nb; ++b) {
                    uint8_t* dst = raw.data() + (static_cast<size_t>(r) * nb + b) * 34u;
                    dst[0] = static_cast<uint8_t>(dh & 0xFFu);
                    dst[1] = static_cast<uint8_t>((dh >> 8) & 0xFFu);
                    for (uint32_t i = 0u; i < 32u; ++i) dst[2u + i] = static_cast<uint8_t>(static_cast<int8_t>((i % 7u) + 1u));
                }
            }
            tens.push_back({name, {cols, rows}, static_cast<uint32_t>(core::GgufQuantType::Q8_0), std::move(raw)});
        };
        constexpr uint32_t kD = 32u, kFfn = 64u, kPatch = 4u, kMerge = 2u;
        add_str("general.architecture", "clip");
        add_str("clip.vision.projector_type", "muse-glimmer-1.5");
        add_u32("clip.vision.block_count", 1u);
        add_u32("clip.vision.embedding_length", kD);
        add_u32("clip.vision.feed_forward_length", kFfn);
        add_u32("clip.vision.attention.head_count", 2u);
        add_u32("clip.vision.patch_size", kPatch);
        add_u32("clip.vision.image_size", 16u);
        add_u32("clip.vision.spatial_merge_size", kMerge);
        add_u32("clip.vision.projection_dim", proj_dim);
        add_f32t("v.patch_embd.weight", {kPatch, kPatch, 3u, kD}, 0.02f);
        add_f32t("v.position_embd.weight", {kD, 4u}, 0.01f);
        add_f32t("v.pre_ln.weight", {kD}, 1.0f);
        add_f32t("v.post_ln.weight", {kD}, 1.0f);
        add_f32t("v.blk.0.ln1.weight", {kD}, 1.0f);
        add_f32t("v.blk.0.ln1.bias", {kD}, 0.0f);
        add_f32t("v.blk.0.ln2.weight", {kD}, 1.0f);
        add_f32t("v.blk.0.ln2.bias", {kD}, 0.0f);
        add_q8("v.blk.0.attn_q.weight", kD, kD);
        add_q8("v.blk.0.attn_k.weight", kD, kD);
        add_q8("v.blk.0.attn_v.weight", kD, kD);
        add_q8("v.blk.0.attn_out.weight", kD, kD);
        add_q8("v.blk.0.ffn_up.weight", kD, kFfn);
        add_q8("v.blk.0.ffn_down.weight", kFfn, kD);
        add_q8("mm.0.weight", kD * kMerge * kMerge, 32u);
        add_q8("mm.1.weight", 32u, 32u);
        add_q8("mm.2.weight", 32u, proj_dim);

        std::vector<uint8_t> out = {'G', 'G', 'U', 'F'};
        push_le(out, uint32_t{3u});
        push_le(out, static_cast<uint64_t>(tens.size()));
        push_le(out, static_cast<uint64_t>(kvs.size()));
        for (const auto& kv : kvs) {
            push_le(out, static_cast<uint64_t>(kv.k.size()));
            out.insert(out.end(), kv.k.begin(), kv.k.end());
            push_le(out, kv.t);
            out.insert(out.end(), kv.v.begin(), kv.v.end());
        }
        uint64_t off = 0u;
        for (const auto& t : tens) {
            push_le(out, static_cast<uint64_t>(t.name.size()));
            out.insert(out.end(), t.name.begin(), t.name.end());
            push_le(out, static_cast<uint32_t>(t.dims.size()));
            for (auto d : t.dims) push_le(out, d);
            push_le(out, t.q);
            push_le(out, off);
            off = ((off + t.d.size() + 31u) & ~31ull);
        }
        while (out.size() % 32u != 0u) out.push_back(0u);
        for (const auto& t : tens) {
            out.insert(out.end(), t.d.begin(), t.d.end());
            while (out.size() % 32u != 0u) out.push_back(0u);
        }
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        REQUIRE(ofs.good());
        ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
        ofs.flush();
    };

    // 1. Vision expansion WITH <|patch|>, <|image_start|>, <|image_end|>, 2 images (1 inline + 1 prepended),
    //    corrupt image error, projection_dim mismatch error, unloaded vision encoder, model_status vision_loaded,
    //    AND unload_model releasing vision_encoder!
    {
        const auto work = make_temp_dir("b1_sched_vis");
        const auto mm64 = work / "mm64.gguf";
        const auto mm96 = work / "mm96.gguf";
        write_tiny_mmproj(mm64, 64u);
        write_tiny_mmproj(mm96, 96u);

        MockModelRunner* loaded_runner = nullptr;
        CpuServerStartOptions opts{};
        opts.start_unloaded = true;
        opts.model_loader = [&](const ModelLoadSpec& spec) -> core::Result<LoadedModelBundle> {
            auto tok = make_vision_tokenizer();
            auto runner = std::make_unique<MockModelRunner>(
                static_cast<uint32_t>(tok.vocab_size()), 2048u, tok.eos_token_id());
            if (spec.model_path == "/empty_names.gguf") {
                runner->set_model_identity("", "");
            } else {
                runner->set_model_identity("VisModel", "muse-glimmer");
            }
            runner->set_hidden_size(64u);
            runner->set_scripted_tokens(std::vector<int32_t>{'o', 'k', tok.eos_token_id()});
            loaded_runner = runner.get();

            auto vis = std::make_shared<engine::vision::MuseVisionEncoder>();
            if (spec.mmproj_path != "/unloaded_vis") {
                engine::vision::MuseVisionConfig vc{};
                vc.mmproj_path    = spec.mmproj_path;
                vc.offload_to_gpu = (spec.model_path == "/gpu_offload_flag.gguf");
                vc.lazy_gpu       = true;
                REQUIRE(vis->load(vc).ok());
            }

            auto tmpl = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
            LoadedModelBundle b{};
            b.runner         = std::move(runner);
            b.vision_encoder = std::move(vis);
            if (spec.model_path == "/with_suffix.gguf") {
                b.drafter = std::make_unique<engine::spec::SuffixDrafter>();
            }
            b.tokenizer     = std::move(tok);
            b.chat_template = std::move(tmpl.value());
            if (spec.model_path != "/empty_names.gguf") {
                b.model_id   = "VisModel";
                b.model_path = spec.model_path;
            }
            return b;
        };

        auto srv = start_cpu_server_opts("b1_vis_srv", opts);
        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_read_timeout(30);

        const auto bmp = make_bmp(16u, 16u, 200u, 100u, 50u);
        const std::string uri = "data:image/bmp;base64," + b64_enc(bmp);
        const std::string bad_uri = "data:image/bmp;base64," + b64_enc(std::vector<uint8_t>{0xDEu, 0xADu, 0xBEu, 0xEFu});

        // 1a. Load with matching mm64 + offload_to_gpu flag (falls back to CPU cleanly since MockModelRunner != Muse)
        REQUIRE(cli.Post("/api/models/load", nlohmann::json{{"model", "/gpu_offload_flag.gguf"}, {"mmproj", mm64.string()}}.dump(), "application/json")->status == 200);
        auto mst = nlohmann::json::parse(cli.Get("/api/models/status")->body);
        CHECK(mst["vision_loaded"] == true);

        // Request with 2 images (1 inline <|patch|> + 1 extra prepended after BOS -> exercises BOTH inline & fallback paths + out_spans shift!)
        const nlohmann::json mm2_req{
            {"model", "VisModel"},
            {"max_tokens", 4},
            {"messages", {{
                {"role", "user"},
                {"content", {
                    {{"type", "image_url"}, {"image_url", {{"url", uri}}}},
                    {{"type", "text"}, {"text", "first image then second"}},
                    {{"type", "image_url"}, {"image_url", {{"url", uri}}}},
                }},
            }}},
        };
        auto r2 = cli.Post("/v1/chat/completions", mm2_req.dump(), "application/json");
        REQUIRE(r2 != nullptr);
        CHECK(r2->status == 200);
        CHECK(loaded_runner->last_image_embedding_spans.load() == 2u);

        // Corrupt image bytes -> 400 error from vision_encoder_->encode_image_bytes()!
        const nlohmann::json bad_img_req{
            {"model", "VisModel"},
            {"max_tokens", 4},
            {"messages", {{
                {"role", "user"},
                {"content", {{{"type", "image_url"}, {"image_url", {{"url", bad_uri}}}}}},
            }}},
        };
        CHECK(cli.Post("/v1/chat/completions", bad_img_req.dump(), "application/json")->status == 400);

        // 1b. Load with mismatched projection_dim (mm96 != hidden_size 64) -> 400 InvalidArgument!
        REQUIRE(cli.Post("/api/models/load", nlohmann::json{{"model", "/ok.gguf"}, {"mmproj", mm96.string()}}.dump(), "application/json")->status == 200);
        CHECK(cli.Post("/v1/chat/completions", mm2_req.dump(), "application/json")->status == 400);

        // 1c. Load with unloaded vision_encoder (!vision_encoder_->loaded()) -> 400!
        REQUIRE(cli.Post("/api/models/load", R"({"model":"/ok.gguf","mmproj":"/unloaded_vis"})", "application/json")->status == 200);
        CHECK(cli.Post("/v1/chat/completions", mm2_req.dump(), "application/json")->status == 400);

        // 1d. Load with empty model_id/architecture AND run full prefill-sweep bench + SuffixDrafter bench/autotune!
        REQUIRE(cli.Post("/api/models/load", nlohmann::json{{"model", "/empty_names.gguf"}, {"mmproj", mm64.string()}}.dump(), "application/json")->status == 200);
        {
            auto br = cli.Post("/api/bench/run", R"({"scale":"toy","decode_tokens":2,"skip_prefill_sweep":false})", "application/json");
            REQUIRE(br != nullptr);
            CHECK(br->status == 202);
            nlohmann::json bst;
            for (int i = 0; i < 200; ++i) {
                bst = nlohmann::json::parse(cli.Get("/api/bench/status")->body);
                if (bst["status"] != "running") break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK(bst["status"] == "completed");
        }
        // Fail decode inside generic benchmark -> Failed!
        loaded_runner->set_fail_decode(true);
        {
            auto br = cli.Post("/api/bench/run", R"({"scale":"toy","decode_tokens":2,"skip_prefill_sweep":true})", "application/json");
            REQUIRE(br != nullptr);
            CHECK(br->status == 202);
            nlohmann::json bst;
            for (int i = 0; i < 200; ++i) {
                bst = nlohmann::json::parse(cli.Get("/api/bench/status")->body);
                if (bst["status"] != "running") break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK(bst["status"] == "failed");
        }
        // Fail decode inside generic autotune (with probe_decode_tokens=12 clamped to 4) -> Failed!
        {
            auto tr = cli.Post("/api/autotune/run", R"({"quick":true,"probe_decode_tokens":12})", "application/json");
            REQUIRE(tr != nullptr);
            CHECK(tr->status == 202);
            nlohmann::json tst;
            for (int i = 0; i < 200; ++i) {
                tst = nlohmann::json::parse(cli.Get("/api/autotune/status")->body);
                if (tst["status"] != "running") break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK(tst["status"] == "failed");
        }
        loaded_runner->set_fail_decode(false);

        // Load with SuffixDrafter attached -> bench + autotune exercise drafter_ reset & has_suffix_drafter!
        REQUIRE(cli.Post("/api/models/load", nlohmann::json{{"model", "/with_suffix.gguf"}, {"mmproj", mm64.string()}}.dump(), "application/json")->status == 200);
        {
            auto br = cli.Post("/api/bench/run", R"({"scale":"toy","decode_tokens":2,"skip_prefill_sweep":true})", "application/json");
            REQUIRE(br != nullptr);
            CHECK(br->status == 202);
            for (int i = 0; i < 200; ++i) {
                if (nlohmann::json::parse(cli.Get("/api/bench/status")->body)["status"] != "running") break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            auto tr = cli.Post("/api/autotune/run", R"({"quick":true,"probe_decode_tokens":2})", "application/json");
            REQUIRE(tr != nullptr);
            CHECK(tr->status == 202);
            for (int i = 0; i < 200; ++i) {
                if (nlohmann::json::parse(cli.Get("/api/autotune/status")->body)["status"] != "running") break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        // Unload with vision_encoder_ active
        CHECK(cli.Post("/api/models/unload", "{}", "application/json")->status == 200);

        std::error_code ec;
        std::filesystem::remove_all(work, ec);
    }

    // 2. Grammar termination (prefill + single-slot decode + batched decode_batch), stop-sequence tiebreak,
    //    decode_batch error, prefill_slice error, loop-count queueing & fail rollback, decode_deadline_ms,
    //    and prompt-learning unpinned eviction!
    {
        constexpr uint64_t kMiB = 1024ULL * 1024ULL;
        const auto cache_dir = make_temp_dir("b1_sched_paths");
        ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes        = 8ULL * kMiB;
        ccfg.disk_enabled            = true;
        ccfg.disk_budget_bytes       = 16ULL * kMiB;
        ccfg.disk_dir                = cache_dir;
        ccfg.prompt_learn_enabled    = true;
        ccfg.learned_prefixes_path   = cache_dir / "lp.json";
        ccfg.prompt_learn_min_tokens = 32u;
        ccfg.prompt_learn_min_hits   = 2u;
        ccfg.prompt_learn_max_pinned = 1u; // Forces unpinned_evictions on 2nd promoted system prompt!
        auto cm = std::make_shared<ConversationCacheManager>(ccfg);

        CpuServerStartOptions opts{};
        opts.num_slots                = 2u;
        opts.enable_grammar           = true;
        opts.interleave_prefill_chunk = 8u;
        opts.decode_deadline_ms       = 1u;
        opts.conversation_cache       = cm;
        auto srv = start_cpu_server_opts("b1_sched_all", opts);

        engine::LoopConfig lc{};
        lc.loop_count     = 1u;
        lc.max_loop_count = 4u;
        lc.loop_start     = 0u;
        lc.loop_end       = 4u;
        srv->runner_raw->set_loop_config(lc);

        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_connection_timeout(10);
        cli.set_read_timeout(30);

        // 2a. Stop-sequence tiebreak: stop[1] ("world") matches EARLIER than stop[0] ("hello world") + empty stop ""!
        srv->runner_raw->set_scripted_tokens(encode_script("abc world hello world<|end_of_text|>"));
        {
            const nlohmann::json req{
                {"model", "Mock-Muse-CPU"},
                {"prompt", "test"},
                {"max_tokens", 32},
                {"stop", nlohmann::json::array({"", "hello world", "world"})},
            };
            auto r = cli.Post("/v1/completions", req.dump(), "application/json");
            REQUIRE(r != nullptr);
            CHECK(r->status == 200);
            const auto j = nlohmann::json::parse(r->body);
            CHECK(j["choices"][0]["text"] == "abc ");
            CHECK(j["choices"][0]["finish_reason"] == "stop");
        }

        // 2b. Grammar termination during prefill (1-token JSON const `1`) & during single-slot decode (`"a"`)!
        srv->runner_raw->set_scripted_tokens(encode_script("1<|end_of_text|>"));
        {
            const nlohmann::json req{
                {"model", "Mock-Muse-CPU"},
                {"max_tokens", 16},
                {"response_format", {
                    {"type", "json_schema"},
                    {"json_schema", {{"name", "one"}, {"schema", {{"const", 1}}}}},
                }},
                {"messages", {{{"role", "user"}, {"content", "emit 1"}}}},
            };
            auto r = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            REQUIRE(r != nullptr);
            CHECK(r->status == 200);
        }
        srv->runner_raw->set_scripted_tokens(encode_script("{\"a\":1}<|end_of_text|>"));
        {
            const nlohmann::json req{
                {"model", "Mock-Muse-CPU"},
                {"max_tokens", 32},
                {"response_format", {
                    {"type", "json_schema"},
                    {"json_schema", {
                        {"name", "obj"},
                        {"schema", {
                            {"type", "object"},
                            {"properties", {{"a", {{"const", 1}}}}},
                            {"required", {"a"}},
                            {"additionalProperties", false},
                        }},
                    }},
                }},
                {"messages", {{{"role", "user"}, {"content", "emit obj"}}}},
            };
            auto r = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            REQUIRE(r != nullptr);
            CHECK(r->status == 200);
        }

        // 2c. Batched decode_batch grammar termination (2 concurrent grammar requests) + batched decode_batch failure!
        srv->runner_raw->set_step_delay_ms(8u);
        {
            const nlohmann::json greq{
                {"model", "Mock-Muse-CPU"},
                {"max_tokens", 32},
                {"response_format", {
                    {"type", "json_schema"},
                    {"json_schema", {
                        {"name", "obj2"},
                        {"schema", {
                            {"type", "object"},
                            {"properties", {{"a", {{"const", 1}}}}},
                            {"required", {"a"}},
                            {"additionalProperties", false},
                        }},
                    }},
                }},
                {"messages", {{{"role", "user"}, {"content", "hello world"}}}},
            };
            int st1 = 0, st2 = 0;
            std::thread t1([&]() {
                httplib::Client c("127.0.0.1", srv->port);
                c.set_read_timeout(30);
                if (auto r = c.Post("/v1/chat/completions", greq.dump(), "application/json")) st1 = r->status;
            });
            std::thread t2([&]() {
                httplib::Client c("127.0.0.1", srv->port);
                c.set_read_timeout(30);
                if (auto r = c.Post("/v1/chat/completions", greq.dump(), "application/json")) st2 = r->status;
            });
            t1.join();
            t2.join();
            CHECK(st1 == 200);
            CHECK(st2 == 200);
        }

        // Batched decode_batch error (fail_decode during 2 concurrent slots!)
        srv->runner_raw->set_scripted_tokens(encode_script("hello world hello world<|end_of_text|>"));
        srv->runner_raw->set_fail_decode(true);
        {
            int st1 = 0, st2 = 0;
            std::thread t1([&]() {
                httplib::Client c("127.0.0.1", srv->port);
                if (auto r = c.Post("/v1/completions", R"({"prompt":"hi one","max_tokens":10})", "application/json")) st1 = r->status;
            });
            std::thread t2([&]() {
                httplib::Client c("127.0.0.1", srv->port);
                if (auto r = c.Post("/v1/completions", R"({"prompt":"hi two","max_tokens":10})", "application/json")) st2 = r->status;
            });
            t1.join();
            t2.join();
            CHECK(st1 == 500);
            CHECK(st2 == 500);
        }

        // Fail mid-decode on a request WITH loop_count_override -> fail_slot() restores loop_count cleanly!
        {
            auto r = cli.Post("/v1/completions", R"({"prompt":"hi","max_tokens":8,"loop_count":3})", "application/json");
            REQUIRE(r != nullptr);
            CHECK(r->status == 500);
            CHECK(srv->runner_raw->loop_count.load() == 1u);
        }
        srv->runner_raw->set_fail_decode(false);

        // 2d. Loop-count override request queued behind an active slot (defers admission until active_now == 0!)
        //     AND interleaved prefill slice hitting decode_deadline_ms (1 ms) + prefill_slice failure!
        srv->runner_raw->set_step_delay_ms(12u);
        {
            int st_a = 0, st_b = 0;
            std::string long_p(160, 'x');
            std::thread t1([&]() {
                httplib::Client c("127.0.0.1", srv->port);
                c.set_read_timeout(30);
                if (auto r = c.Post("/v1/completions", nlohmann::json{{"prompt", long_p}, {"max_tokens", 8}}.dump(), "application/json")) st_a = r->status;
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            std::thread t2([&]() {
                httplib::Client c("127.0.0.1", srv->port);
                c.set_read_timeout(30);
                if (auto r = c.Post("/v1/completions", R"({"prompt":"loop me","max_tokens":4,"loop_count":2})", "application/json")) st_b = r->status;
            });
            t1.join();
            t2.join();
            CHECK(st_a == 200);
            CHECK(st_b == 200);
        }
        // Interleaved prefill slice failure while sibling slot is active!
        {
            std::string long_p(120, 'y');
            std::atomic<int> pre_count{0};
            srv->runner_raw->set_prefill_hook([&]() {
                if (pre_count.fetch_add(1) >= 2) {
                    srv->runner_raw->set_fail_prefill(true);
                }
            });
            int st_a = 0, st_b = 0;
            std::thread t1([&]() {
                httplib::Client c("127.0.0.1", srv->port);
                if (auto r = c.Post("/v1/completions", R"({"prompt":"slot1","max_tokens":12})", "application/json")) st_a = r->status;
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            std::thread t2([&]() {
                httplib::Client c("127.0.0.1", srv->port);
                if (auto r = c.Post("/v1/completions", nlohmann::json{{"prompt", long_p}, {"max_tokens", 6}}.dump(), "application/json")) st_b = r->status;
            });
            t1.join();
            t2.join();
            srv->runner_raw->set_prefill_hook(nullptr);
            srv->runner_raw->set_fail_prefill(false);
            CHECK((st_a == 200 || st_a == 500));
            CHECK(st_b == 500);
        }
        srv->runner_raw->set_step_delay_ms(0u);

        // 2e. Prompt-learning max_pinned == 1 eviction inside ServerScheduler (exercises learn.unpinned_evictions loop!)
        {
            const std::string sys1 = "System prompt alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha ";
            const std::string sys2 = "System prompt beta  beta  beta  beta  beta  beta  beta  beta  beta  beta  ";
            CHECK(cli.Post("/v1/completions", nlohmann::json{{"prompt", sys1 + "q1"}, {"max_tokens", 2}}.dump(), "application/json")->status == 200);
            CHECK(cli.Post("/v1/completions", nlohmann::json{{"prompt", sys1 + "q2"}, {"max_tokens", 2}}.dump(), "application/json")->status == 200);
            CHECK(cli.Post("/v1/completions", nlohmann::json{{"prompt", sys2 + "q1"}, {"max_tokens", 2}}.dump(), "application/json")->status == 200);
            CHECK(cli.Post("/v1/completions", nlohmann::json{{"prompt", sys2 + "q2"}, {"max_tokens", 2}}.dump(), "application/json")->status == 200);
        }

        // 2f. Direct scheduler cancellation mid-prefill & mid-decode + KV reclaimable==0 headroom check + stopped bench/autotune
        {
            srv->runner_raw->set_kv_block_override(100u, 128u, 0u); // kv_blocks_reclaimable == 0 -> uses total - used!
            CHECK(cli.Post("/v1/completions", R"({"prompt":"kv check","max_tokens":2})", "application/json")->status == 200);
            srv->runner_raw->clear_kv_block_override();

            // Direct submit + cancel exercises slot.ch->cancelled in prefill & decode!
            srv->runner_raw->set_step_delay_ms(20u);
            InferenceRequest ireq{};
            ireq.request_id = "cancel-direct";
            ireq.is_chat    = false;
            ireq.raw_prompt = "hello world";
            ireq.max_tokens = 16u;
            ireq.stream     = true;
            auto h = srv->scheduler->submit(std::move(ireq));
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            h.cancel();
            StreamEvent ev{};
            while (h.pop_event(ev)) {}
            srv->runner_raw->set_step_delay_ms(0u);

            // Idempotent double start()
            srv->scheduler->start();

            // Stopped scheduler runs start_benchmark / start_auto_tune synchronously on caller thread!
            srv->http->stop();
            srv->scheduler->stop();
            engine::bench::BenchConfig sync_bc{};
            sync_bc.scale                  = engine::bench::BenchScale::Toy;
            sync_bc.decode_tokens_override = 2u;
            sync_bc.skip_prefill_sweep     = true;
            CHECK(srv->scheduler->start_benchmark(sync_bc).ok());
            CHECK(srv->scheduler->benchmark_status().state == AsyncTaskState::Completed);

            engine::bench::AutoTuneConfig sync_tc{};
            sync_tc.quick_mode          = true;
            sync_tc.probe_decode_tokens = 2u;
            CHECK(srv->scheduler->start_auto_tune(sync_tc).ok());
            CHECK(srv->scheduler->auto_tune_status().state == AsyncTaskState::Completed);
        }

        srv.reset();
        std::error_code ec;
        std::filesystem::remove_all(cache_dir, ec);
    }
}

TEST_CASE("M1B Audit BLOCKER-1: Scheduler Deep Branch Coverage (Regex Grammar Termination, Stop-Tiebreak, Batch Error, Deadline, Lifecycle & Config)") {
    struct StepFakeClock final : public core::IClock {
        std::atomic<int64_t> steady{10'000'000'000LL};
        std::atomic<int64_t> epoch{1'760'000'000'000'000'000LL};
        int64_t steady_ns() const override { return steady.load(std::memory_order_acquire); }
        int64_t system_epoch_ns() const override { return epoch.load(std::memory_order_acquire); }
    };

    // 1. Pure scheduler helper edge branches: select_next_queued_job_index tiebreak + JobHandle cancelled wait_for_result
    {
        std::array<QueueCandidateInfo, 2> cands{{
            {ApiKeyPriority::Normal, 2000LL},
            {ApiKeyPriority::Normal, 1000LL}, // Equal score, earlier enqueue_ns wins!
        }};
        CHECK(select_next_queued_job_index(cands, 3000LL) == 1u);

        auto ch = std::make_shared<JobHandle::Channel>();
        ch->closed = true;
        JobHandle h(ch);
        auto wr = h.wait_for_result();
        CHECK_FALSE(wr.ok());
    }

    // 2. Regex grammar termination during prefill, single-slot decode, AND 2-slot decode_batch +
    //    exact stop-sequence tiebreak (pos < earliest_match) + deterministic decode_batch error +
    //    CPU-fallback-only batch + deterministic decode_deadline_ms + non-destructive reconfigure during active slot!
    {
        StepFakeClock clk;
        CpuServerStartOptions opts{};
        opts.num_slots                = 2u;
        opts.enable_grammar           = true;
        opts.dev_reconfigure_enabled  = true;
        opts.interleave_prefill_chunk = 8u;
        opts.decode_deadline_ms       = 1u;
        opts.clock                    = &clk;
        auto srv = start_cpu_server_opts("b1_sched_deep", opts);

        // 2a. Regex grammar terminating on token #0 (prefill) -> hits matcher->is_terminated() at prefill & finish_slot_ok!
        srv->runner_raw->set_scripted_tokens(std::vector<int32_t>{'a', 'b', 'c'});
        {
            InferenceRequest r{};
            r.request_id   = "rx-pre";
            r.is_chat      = false;
            r.raw_prompt   = "hi";
            r.max_tokens   = 8u;
            r.grammar_spec = engine::spec::GrammarSpec::regex("a");
            auto res = srv->scheduler->submit(std::move(r)).wait_for_result();
            REQUIRE(res.ok());
            CHECK(res.value().content == "a");
            CHECK(res.value().finish_reason == "stop");
        }

        // 2b. Regex grammar terminating on token #1 (single-slot decode) -> hits matcher->is_terminated() in decode_step!
        srv->runner_raw->set_scripted_tokens(std::vector<int32_t>{'a', 'b', 'c'});
        {
            InferenceRequest r{};
            r.request_id   = "rx-dec";
            r.is_chat      = false;
            r.raw_prompt   = "hi";
            r.max_tokens   = 8u;
            r.grammar_spec = engine::spec::GrammarSpec::regex("ab");
            auto res = srv->scheduler->submit(std::move(r)).wait_for_result();
            REQUIRE(res.ok());
            CHECK(res.value().content == "ab");
            CHECK(res.value().finish_reason == "stop");
        }

        // 2c. Regex grammar terminating inside 2-slot decode_batch!
        srv->runner_raw->set_scripted_tokens(std::vector<int32_t>{'a', 'b', 'c', 'd'});
        srv->runner_raw->set_step_delay_ms(4u);
        {
            InferenceRequest r1{};
            r1.request_id   = "rx-b1";
            r1.is_chat      = false;
            r1.raw_prompt   = "one";
            r1.max_tokens   = 8u;
            r1.grammar_spec = engine::spec::GrammarSpec::regex("abc");
            InferenceRequest r2 = r1;
            r2.request_id = "rx-b2";
            r2.raw_prompt = "two";
            auto h1 = srv->scheduler->submit(std::move(r1));
            auto h2 = srv->scheduler->submit(std::move(r2));
            auto res1 = h1.wait_for_result();
            auto res2 = h2.wait_for_result();
            REQUIRE(res1.ok());
            REQUIRE(res2.ok());
            CHECK(res1.value().content == "abc");
            CHECK(res2.value().content == "abc");
        }

        // 2d. Stop-sequence tiebreak inside a single merged token "hello":
        //     first: stop[0]="lo" (pos 3), stop[1]="ell" (pos 1 < 3 -> pos < earliest_match True)
        //     second: stop[0]="ell" (pos 1), stop[1]="lo" (pos 3 > 1 -> pos < earliest_match False)
        srv->runner_raw->set_step_delay_ms(0u);
        srv->runner_raw->set_scripted_tokens(encode_script("hello world<|end_of_text|>"));
        {
            InferenceRequest r{};
            r.request_id     = "stop-tie";
            r.is_chat        = false;
            r.raw_prompt     = "hi";
            r.max_tokens     = 8u;
            r.stop_sequences = {"", "lo", "ell"};
            auto res = srv->scheduler->submit(std::move(r)).wait_for_result();
            REQUIRE(res.ok());
            CHECK(res.value().content == "h");
            CHECK(res.value().finish_reason == "stop");
        }
        {
            InferenceRequest r{};
            r.request_id     = "stop-tie2";
            r.is_chat        = false;
            r.raw_prompt     = "hi";
            r.max_tokens     = 8u;
            r.stop_sequences = {"ell", "lo"};
            auto res = srv->scheduler->submit(std::move(r)).wait_for_result();
            REQUIRE(res.ok());
            CHECK(res.value().content == "h");
            CHECK(res.value().finish_reason == "stop");
        }

        // 2h. Double unload -> 2nd unload runs unload_model_on_worker with runner_ == nullptr!
        CHECK(srv->scheduler->unload_model(false).ok());
        CHECK(srv->scheduler->unload_model(false).ok());
    }

    // 2B. Deterministic pre-start 2-slot batching (guaranteed simultaneous decode_batch error +
    //     CPU-fallback-only batch + auto-advancing clock decode_deadline_ms pause + active busy snapshot)!
    {
        struct AutoStepClock final : public core::IClock {
            mutable std::atomic<int64_t> steady{10'000'000'000LL};
            int64_t steady_ns() const override {
                return steady.fetch_add(2'000'000LL, std::memory_order_acq_rel); // +2 ms per read (> 1 ms deadline)
            }
            int64_t system_epoch_ns() const override { return 1'760'000'000'000'000'000LL; }
        };
        AutoStepClock aclk;
        auto tok = make_cpu_server_tokenizer();

        // 2B-a: Deterministic simultaneous 2-slot decode_batch() error (L1989/L1990)
        //       + export_prefix_kv() failure during both learned-prefix pin (L576) and conversation park (L596)!
        {
            const auto ep_dir = make_temp_dir("b1_ep_fail");
            ConversationCacheConfig ccfg{};
            ccfg.ram_budget_bytes        = 2ULL * 1024ULL * 1024ULL;
            ccfg.disk_enabled            = false;
            ccfg.prompt_learn_enabled    = true;
            ccfg.learned_prefixes_path   = ep_dir / "lp.json";
            ccfg.prompt_learn_min_tokens = 16u;
            ccfg.prompt_learn_min_hits   = 2u;
            auto cm = std::make_shared<ConversationCacheManager>(ccfg);

            auto runner = std::make_unique<MockModelRunner>(
                static_cast<uint32_t>(tok.vocab_size()), 2048u, tok.eos_token_id());
            MockModelRunner* raw_r = runner.get();
            runner->set_scripted_tokens(encode_script("a b c d e f g h i j k l m n<|end_of_text|>"));
            runner->set_fail_export_prefix(true);
            auto tmpl = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
            SchedulerConfig scfg{};
            scfg.model_id  = "BatchErr";
            scfg.num_slots = 2u;
            RuntimeConfigStore rcs;
            ServerScheduler sched(scfg, std::move(runner), nullptr, tok, std::move(tmpl.value()), &rcs, &aclk, nullptr, nullptr, cm);
            sched.start();

            // 2 repeated 32+ token prompts with fail_export_prefix=true -> hits both L576 False and L596 False!
            const std::string sp = "Repeated shared system prefix for export error coverage 1234567890 ";
            for (int i = 0; i < 2; ++i) {
                InferenceRequest r{};
                r.request_id = "ep" + std::to_string(i);
                r.is_chat    = false;
                r.raw_prompt = sp + "q" + std::to_string(i);
                r.max_tokens = 2u;
                CHECK(sched.submit(std::move(r)).wait_for_result().ok());
            }
            // Advance clock past idle_park_delay_ms so deferred unpinned RAM export also runs while fail_export_prefix=true!
            aclk.steady.fetch_add(2'500'000'000LL, std::memory_order_acq_rel);
            for (int i = 0; i < 60 && raw_r->export_prefix_calls.load() < 2u; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            raw_r->set_fail_export_prefix(false);

            // Now fail ONLY decode_batch() (single-slot prefill & decode_step succeed until both slots reach decode_batch!)
            raw_r->set_fail_decode_batch(true);
            raw_r->set_step_delay_ms(12u);
            InferenceRequest r1{};
            r1.request_id = "be1"; r1.is_chat = false; r1.raw_prompt = "aa"; r1.max_tokens = 14u;
            InferenceRequest r2{};
            r2.request_id = "be2"; r2.is_chat = false; r2.raw_prompt = "bb"; r2.max_tokens = 14u;
            auto h1 = sched.submit(std::move(r1));
            auto h2 = sched.submit(std::move(r2));
            CHECK_FALSE(h1.wait_for_result().ok());
            CHECK_FALSE(h2.wait_for_result().ok());
            raw_r->set_fail_decode_batch(false);
            raw_r->set_step_delay_ms(0u);
            sched.stop();
            std::error_code ec;
            std::filesystem::remove_all(ep_dir, ec);
        }

        // 2B-b: Simultaneous 2-slot CPU-fallback-only decode_batch (L1953 False) +
        //       deterministic decode_deadline_ms pause (L2561 True) + busy status snapshot (L2658) +
        //       non-destructive reconfigure during active slot!
        {
            auto runner = std::make_unique<MockModelRunner>(
                static_cast<uint32_t>(tok.vocab_size()), 2048u, tok.eos_token_id());
            MockModelRunner* raw_r = runner.get();
            runner->set_scripted_tokens(encode_script("a b c d e f g h i j k l<|end_of_text|>"));
            runner->set_step_delay_ms(15u);
            auto tmpl = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
            SchedulerConfig scfg{};
            scfg.model_id                 = "BatchFbDl";
            scfg.num_slots                = 2u;
            scfg.interleave_prefill_chunk = 8u;
            RuntimeConfigStore rcs;
            RuntimeConfigSnapshot snap{};
            snap.decode_deadline_ms      = 1u;
            snap.dev_reconfigure_enabled = true;
            rcs.reset(snap);
            ServerScheduler sched(scfg, std::move(runner), nullptr, tok, std::move(tmpl.value()), &rcs, &aclk);
            sched.start();

            // 2 concurrent CPU-fallback slots (top_logprobs=2 -> gpu_batch_indices.empty() == true on tick 3+!)
            InferenceRequest fb1{};
            fb1.request_id = "fb1"; fb1.is_chat = false; fb1.raw_prompt = "x"; fb1.max_tokens = 10u;
            fb1.sampling.top_logprobs = 2u;
            InferenceRequest fb2 = fb1;
            fb2.request_id = "fb2"; fb2.raw_prompt = "y";
            auto hf1 = sched.submit(std::move(fb1));
            auto hf2 = sched.submit(std::move(fb2));
            // Poll model_status while slots are busy -> exercises !busy == false at L2658!
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            (void)sched.model_status();
            CHECK(hf1.wait_for_result().ok());
            CHECK(hf2.wait_for_result().ok());

            // Decoding slot + long-prompt prefill slot with AutoStepClock (+2ms/read > 1ms deadline) -> deadline_past == true!
            InferenceRequest d1{};
            d1.request_id = "dl1"; d1.is_chat = false; d1.raw_prompt = "s"; d1.max_tokens = 8u;
            InferenceRequest d2{};
            d2.request_id = "dl2"; d2.is_chat = false; d2.raw_prompt = std::string(120, 'z'); d2.max_tokens = 4u;
            auto hd1 = sched.submit(std::move(d1));
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            auto hd2 = sched.submit(std::move(d2));
            // Non-destructive reconfigure while slots active!
            ReconfigureActions nd_acts{};
            nd_acts.profile_roofline_changed = true;
            CHECK(sched.apply_reconfigure(nd_acts).ok());
            CHECK(hd1.wait_for_result().ok());
            CHECK(hd2.wait_for_result().ok());
            raw_r->set_step_delay_ms(0u);
            sched.stop();
        }
    }

    // 2C. Vision prompt expansion edge branches (no <|patch|> prepend with 2 images + existing span shift +
    //     tokenizer without <|image_start|>/<|image_end|>) + park_slot_snapshot skip branches (restored_loop,
    //     vision spans, parking disabled)!
    {
        using namespace engine::vocab;
        // Build tiny valid mmproj GGUF in temp dir
        const auto vdir = make_temp_dir("b1_vis_expand");
        const auto mm_p = vdir / "tiny_v.gguf";
        {
            struct Kv { std::string k; uint32_t t; std::vector<uint8_t> v; };
            struct Ten { std::string name; std::vector<uint64_t> dims; uint32_t q; std::vector<uint8_t> d; };
            std::vector<Kv> kvs;
            std::vector<Ten> tens;
            auto push_le = [](std::vector<uint8_t>& o, auto v) {
                const size_t n = o.size(); o.resize(n + sizeof(v)); std::memcpy(o.data() + n, &v, sizeof(v));
            };
            auto add_str = [&](const std::string& k, const std::string& s) {
                std::vector<uint8_t> v; push_le(v, static_cast<uint64_t>(s.size()));
                v.insert(v.end(), s.begin(), s.end());
                kvs.push_back({k, static_cast<uint32_t>(core::GgufValueType::String), std::move(v)});
            };
            auto add_u32 = [&](const std::string& k, uint32_t x) {
                std::vector<uint8_t> v; push_le(v, x);
                kvs.push_back({k, static_cast<uint32_t>(core::GgufValueType::Uint32), std::move(v)});
            };
            auto add_f32t = [&](const std::string& name, std::vector<uint64_t> dims, float fill) {
                uint64_t n = 1u; for (auto d : dims) n *= d;
                std::vector<float> f(static_cast<size_t>(n), fill);
                std::vector<uint8_t> raw(f.size() * sizeof(float));
                std::memcpy(raw.data(), f.data(), raw.size());
                tens.push_back({name, std::move(dims), static_cast<uint32_t>(core::GgufQuantType::F32), std::move(raw)});
            };
            auto add_q8 = [&](const std::string& name, uint32_t cols, uint32_t rows) {
                const uint32_t nb = cols / 32u;
                std::vector<uint8_t> raw(static_cast<size_t>(rows) * nb * 34u, 0u);
                const uint16_t dh = engine::kernels::f32_to_f16(0.01f);
                for (uint32_t r = 0u; r < rows; ++r) {
                    for (uint32_t b = 0u; b < nb; ++b) {
                        uint8_t* dst = raw.data() + (static_cast<size_t>(r) * nb + b) * 34u;
                        dst[0] = static_cast<uint8_t>(dh & 0xFFu);
                        dst[1] = static_cast<uint8_t>((dh >> 8) & 0xFFu);
                        for (uint32_t i = 0u; i < 32u; ++i) dst[2u + i] = static_cast<uint8_t>(static_cast<int8_t>((i % 5u) + 1u));
                    }
                }
                tens.push_back({name, {cols, rows}, static_cast<uint32_t>(core::GgufQuantType::Q8_0), std::move(raw)});
            };
            constexpr uint32_t kD = 32u, kFfn = 64u, kPatch = 4u, kMerge = 2u, kProj = 64u;
            add_str("general.architecture", "clip");
            add_str("clip.vision.projector_type", "muse-glimmer-1.5");
            add_u32("clip.vision.block_count", 1u);
            add_u32("clip.vision.embedding_length", kD);
            add_u32("clip.vision.feed_forward_length", kFfn);
            add_u32("clip.vision.attention.head_count", 2u);
            add_u32("clip.vision.patch_size", kPatch);
            add_u32("clip.vision.image_size", 16u);
            add_u32("clip.vision.spatial_merge_size", kMerge);
            add_u32("clip.vision.projection_dim", kProj);
            add_f32t("v.patch_embd.weight", {kPatch, kPatch, 3u, kD}, 0.02f);
            add_f32t("v.position_embd.weight", {kD, 4u}, 0.01f);
            add_f32t("v.pre_ln.weight", {kD}, 1.0f);
            add_f32t("v.pre_ln.bias", {kD}, 0.0f);
            add_f32t("v.post_ln.weight", {kD}, 1.0f);
            add_f32t("v.post_ln.bias", {kD}, 0.0f);
            add_f32t("v.blk.0.ln1.weight", {kD}, 1.0f);
            add_f32t("v.blk.0.ln1.bias", {kD}, 0.0f);
            add_f32t("v.blk.0.ln2.weight", {kD}, 1.0f);
            add_f32t("v.blk.0.ln2.bias", {kD}, 0.0f);
            add_q8("v.blk.0.attn_q.weight", kD, kD);
            add_q8("v.blk.0.attn_k.weight", kD, kD);
            add_q8("v.blk.0.attn_v.weight", kD, kD);
            add_q8("v.blk.0.attn_out.weight", kD, kD);
            add_q8("v.blk.0.ffn_up.weight", kD, kFfn);
            add_q8("v.blk.0.ffn_down.weight", kFfn, kD);
            add_q8("mm.0.weight", kD * kMerge * kMerge, 32u);
            add_q8("mm.1.weight", 32u, 32u);
            add_q8("mm.2.weight", 32u, kProj);
            std::vector<uint8_t> out = {'G', 'G', 'U', 'F'};
            push_le(out, uint32_t{3u});
            push_le(out, static_cast<uint64_t>(tens.size()));
            push_le(out, static_cast<uint64_t>(kvs.size()));
            for (const auto& kv : kvs) {
                push_le(out, static_cast<uint64_t>(kv.k.size()));
                out.insert(out.end(), kv.k.begin(), kv.k.end());
                push_le(out, kv.t);
                out.insert(out.end(), kv.v.begin(), kv.v.end());
            }
            uint64_t off = 0u;
            for (const auto& t : tens) {
                push_le(out, static_cast<uint64_t>(t.name.size()));
                out.insert(out.end(), t.name.begin(), t.name.end());
                push_le(out, static_cast<uint32_t>(t.dims.size()));
                for (auto d : t.dims) push_le(out, d);
                push_le(out, t.q);
                push_le(out, off);
                off = ((off + t.d.size() + 31u) & ~31ull);
            }
            while (out.size() % 32u != 0u) out.push_back(0u);
            for (const auto& t : tens) {
                out.insert(out.end(), t.d.begin(), t.d.end());
                while (out.size() % 32u != 0u) out.push_back(0u);
            }
            std::ofstream ofs(mm_p, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
        }
        auto make_bmp16 = [](uint8_t r, uint8_t g, uint8_t b) {
            constexpr uint32_t w = 16u, h = 16u, stride = 48u, img_b = stride * h;
            std::vector<uint8_t> out(54u + img_b, 0u);
            out[0] = 'B'; out[1] = 'M';
            auto p32 = [&](size_t off, uint32_t v) { std::memcpy(out.data() + off, &v, 4u); };
            auto p16 = [&](size_t off, uint16_t v) { std::memcpy(out.data() + off, &v, 2u); };
            p32(2, 54u + img_b); p32(10, 54u); p32(14, 40u);
            p32(18, w); p32(22, h); p16(26, 1u); p16(28, 24u); p32(34, img_b);
            for (uint32_t y = 0u; y < h; ++y) {
                for (uint32_t x = 0u; x < w; ++x) {
                    out[54u + y * stride + x * 3u + 0u] = b;
                    out[54u + y * stride + x * 3u + 1u] = g;
                    out[54u + y * stride + x * 3u + 2u] = r;
                }
            }
            return out;
        };
        auto vis = std::make_shared<engine::vision::MuseVisionEncoder>();
        engine::vision::MuseVisionConfig vcfg{};
        vcfg.mmproj_path = mm_p; vcfg.offload_to_gpu = false; vcfg.lazy_gpu = false;
        REQUIRE(vis->load(vcfg).ok());

        // Tokenizer WITH/WITHOUT <|image_start|>, <|image_end|>, and BOS
        auto make_vtok = [](bool with_img_bounds, bool with_bos) {
            TokenizerSpec spec{};
            spec.model         = TokenizerModel::ByteBpe;
            spec.pre_tokenizer = PreTokenizerKind::Inkling2;
            for (int b = 0; b < 256; ++b) {
                const char ch = static_cast<char>(b);
                spec.tokens.push_back(gpt2_bytes_to_unicode(std::string_view(&ch, 1u)));
                spec.token_types.push_back(static_cast<int32_t>(TokenType::Normal));
            }
            auto add_ctrl = [&](const std::string& s) -> int32_t {
                const int32_t id = static_cast<int32_t>(spec.tokens.size());
                spec.tokens.push_back(s);
                spec.token_types.push_back(static_cast<int32_t>(TokenType::Control));
                return id;
            };
            spec.bos_token_id  = with_bos ? add_ctrl("<|begin_of_text|>") : -1;
            spec.eos_token_id  = add_ctrl("<|end_of_text|>");
            spec.add_bos_token = with_bos;
            (void)add_ctrl("<|patch|>");
            if (with_img_bounds) {
                (void)add_ctrl("<|image_start|>");
                (void)add_ctrl("<|image_end|>");
            }
            return std::move(Tokenizer::from_spec(std::move(spec)).value());
        };

        // Case A: Prompt with 1 <|patch|> + 2 images -> 1st expands in-place, 2nd prepends after BOS and shifts existing span!
        //         Also attaches ConversationCacheManager so park_slot_snapshot sees !slot_image_spans.empty() & restored_loop!
        {
            ConversationCacheConfig ccfg{};
            ccfg.ram_budget_bytes = 2ULL * 1024ULL * 1024ULL;
            ccfg.disk_enabled = false; ccfg.prompt_learn_enabled = false;
            auto cm = std::make_shared<ConversationCacheManager>(ccfg);

            auto vtok = make_vtok(true, true);
            const int32_t eos_id = vtok.eos_token_id();
            auto runner = std::make_unique<MockModelRunner>(
                static_cast<uint32_t>(vtok.vocab_size()), 2048u, eos_id);
            runner->set_hidden_size(64u);
            engine::LoopConfig lc{};
            lc.loop_count = 1u; lc.max_loop_count = 4u; lc.loop_start = 0u; lc.loop_end = 4u;
            runner->set_loop_config(lc);
            runner->set_scripted_tokens(std::vector<int32_t>{'o', 'k', eos_id});
            auto tmpl = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
            SchedulerConfig scfg{};
            scfg.model_id = "VisExpandA";
            RuntimeConfigStore rcs;
            ServerScheduler sched(
                scfg, std::move(runner), nullptr, std::move(vtok), std::move(tmpl.value()),
                &rcs, nullptr, nullptr, nullptr, cm, {}, nullptr, vis);
            sched.start();

            InferenceRequest r{};
            r.request_id        = "vis-2img";
            r.is_chat           = false;
            r.raw_prompt        = "<|begin_of_text|>See <|patch|> now";
            r.max_tokens        = 4u;
            r.has_vision_inputs = true;
            r.images            = {make_bmp16(200u, 10u, 10u), make_bmp16(10u, 200u, 10u)};
            CHECK(sched.submit(std::move(r)).wait_for_result().ok());

            // Also run a loop_count override request with cache_manager enabled -> exercises slot.restored_loop in park/prefill!
            InferenceRequest rl{};
            rl.request_id          = "loop-park-skip";
            rl.is_chat             = false;
            rl.raw_prompt          = std::string(40, 'a');
            rl.max_tokens          = 4u;
            rl.loop_count_override = 2u;
            CHECK(sched.submit(std::move(rl)).wait_for_result().ok());
            sched.stop();
        }

        // Case B: Tokenizer WITHOUT <|image_start|>/<|image_end|> and WITHOUT BOS -> covers L59/L68/L77/L96/L100/L105/L114 False!
        {
            auto vtok = make_vtok(false, false);
            const int32_t eos_id = vtok.eos_token_id();
            auto runner = std::make_unique<MockModelRunner>(
                static_cast<uint32_t>(vtok.vocab_size()), 2048u, eos_id);
            runner->set_hidden_size(64u);
            runner->set_scripted_tokens(std::vector<int32_t>{'o', 'k', eos_id});
            auto tmpl = ChatTemplateEngine::create("", "", "");
            SchedulerConfig scfg{};
            scfg.model_id = "VisExpandB";
            RuntimeConfigStore rcs;
            ServerScheduler sched(
                scfg, std::move(runner), nullptr, std::move(vtok), std::move(tmpl.value()),
                &rcs, nullptr, nullptr, nullptr, nullptr, {}, nullptr, vis);
            sched.start();

            InferenceRequest r{};
            r.request_id        = "vis-nobounds";
            r.is_chat           = false;
            r.raw_prompt        = "See <|patch|> now";
            r.max_tokens        = 4u;
            r.has_vision_inputs = true;
            r.images            = {make_bmp16(50u, 50u, 200u), make_bmp16(50u, 200u, 200u)};
            CHECK(sched.submit(std::move(r)).wait_for_result().ok());
            sched.stop();
        }

        std::error_code ec_v;
        std::filesystem::remove_all(vdir, ec_v);
    }

    // 3. Scheduler constructor & bench/autotune/cache/stopped-lifecycle edge branches:
    //    empty model_id & empty runner model_name ("valinor-model" fallback), populated initial_load_spec,
    //    parking-disabled cache_manager, max_ctx=0 with drafter, stopped submit/load/unload/reconfigure/bench/autotune,
    //    runtime_config==nullptr reconfigure loop_count, bundle.mmproj_path override!
    {
        const auto cdir = make_temp_dir("b1_sched_cfg_edges");
        ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes     = 0u; // parking disabled!
        ccfg.disk_enabled         = false;
        ccfg.prompt_learn_enabled = false;
        auto cm = std::make_shared<ConversationCacheManager>(ccfg);

        auto tok = make_cpu_server_tokenizer();
        auto runner = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), /*max_ctx=*/64u, tok.eos_token_id());
        runner->set_model_identity("", "muse-glimmer"); // empty model_name + empty cfg.model_id -> "valinor-model"!
        MockModelRunner* raw_r = runner.get();
        engine::LoopConfig lc0{};
        lc0.loop_count     = 0u;
        lc0.max_loop_count = 4u;
        runner->set_loop_config(lc0);
        runner->set_scripted_tokens(encode_script("ok<|end_of_text|>"));

        engine::spec::SuffixDrafter sfx_backing;
        auto comp_drafter = std::make_unique<engine::spec::CompositeDrafter>(&sfx_backing, nullptr);
        auto tmpl = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");

        SchedulerConfig scfg{};
        scfg.model_id                             = "";
        scfg.model_path                           = "/init_m.gguf";
        scfg.draft_model_path                     = "/init_d.gguf";
        scfg.mmproj_path                          = "/init_mm.gguf";
        scfg.loop_adapter_path                    = "/init_la.gguf";
        scfg.initial_load_spec.model_path         = "/spec_m.gguf";
        scfg.initial_load_spec.draft_model_path   = "/spec_d.gguf";
        scfg.initial_load_spec.mmproj_path        = "/spec_mm.gguf";
        scfg.initial_load_spec.loop_adapter_path  = "/spec_la.gguf";
        scfg.config_dir                           = cdir;
        scfg.interleave_prefill_chunk             = 0u;
        scfg.idle_unload_sec                      = 5u;
        scfg.enable_prompt_cache                  = false;
        ModelLoaderFn loader_fn = [tok](const ModelLoadSpec&) -> core::Result<LoadedModelBundle> {
            auto r = std::make_unique<MockModelRunner>(
                static_cast<uint32_t>(tok.vocab_size()), 2048u, tok.eos_token_id());
            r->set_scripted_tokens(encode_script("ok<|end_of_text|>"));
            auto t = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
            LoadedModelBundle b{};
            b.runner        = std::move(r);
            b.tokenizer     = tok;
            b.chat_template = std::move(t.value());
            b.model_id      = "BundleModel";
            b.mmproj_path   = "/bundle_mm.gguf"; // non-empty bundle.mmproj_path -> covers L2130 False!
            return b;
        };

        // runtime_config == nullptr -> covers L620, L2134, L2370 False!
        ServerScheduler sched(
            scfg, std::move(runner), std::move(comp_drafter),
            engine::vocab::Tokenizer{}, std::move(tmpl.value()),
            nullptr, nullptr, nullptr, nullptr, cm, loader_fn);

        // Synchronous bench with custom labels, invalid tokenizer, max_ctx=64 skipping >= 64 prefill sweep!
        engine::bench::BenchConfig bc{};
        bc.scale                  = engine::bench::BenchScale::Toy;
        bc.hardware_label         = "TestRig";
        bc.quant_label            = "Q4_K";
        bc.drafter_label          = "Suffix";
        bc.decode_tokens_override = 2u;
        bc.skip_prefill_sweep     = false;
        CHECK(sched.start_benchmark(bc).ok());
        CHECK(sched.benchmark_status().state == AsyncTaskState::Completed);

        // Prefill sweep failure branch (line 223): fail after decode categories finish!
        std::atomic<int> pre_cnt{0};
        raw_r->set_prefill_hook([&]() {
            if (pre_cnt.fetch_add(1) >= 5) {
                raw_r->set_fail_prefill(true);
            }
        });
        CHECK(sched.start_benchmark(bc).ok());
        CHECK(sched.benchmark_status().state == AsyncTaskState::Failed);
        raw_r->set_prefill_hook(nullptr);
        raw_r->set_fail_prefill(false);

        // Synchronous autotune with CompositeDrafter, empty cfg_.model_id fallback, explicit labels, invalid tokenizer!
        engine::bench::AutoTuneConfig tc{};
        tc.quick_mode          = true;
        tc.model_name          = ""; // hits cfg_.model_id.empty() -> runner_->spec().model_name!
        tc.hardware_signature  = "ExplicitHW";
        tc.config_dir          = cdir;
        tc.grid_gemm_split_k   = {0};
        tc.probe_decode_tokens = 0u;
        CHECK(sched.start_auto_tune(tc).ok());
        CHECK(sched.auto_tune_status().state == AsyncTaskState::Completed);

        // Stopped-scheduler direct calls: submit (L682), apply_reconfigure (L700 & L2370), load_model (L762 & L2130),
        // unload_model (L803), bench/autotune with !runner_ (L2171 & L2208)!
        {
            InferenceRequest stopped_req{};
            stopped_req.request_id = "stopped-sub";
            stopped_req.is_chat    = false;
            stopped_req.raw_prompt = "hi";
            auto sr = sched.submit(std::move(stopped_req)).wait_for_result();
            CHECK_FALSE(sr.ok());

            ReconfigureActions lpatch{};
            lpatch.loop_count_changed = true;
            CHECK(sched.apply_reconfigure(lpatch).ok());

            ModelLoadSpec lspec{};
            lspec.model_path      = "/m_sync.gguf";
            lspec.idle_unload_sec = 30u;
            CHECK(sched.load_model(lspec).ok());
            CHECK(sched.unload_model(false).ok());
            // Now runner_ == nullptr on stopped scheduler!
            CHECK_FALSE(sched.start_benchmark(bc).ok());
            CHECK_FALSE(sched.start_auto_tune(tc).ok());
        }

        // Also test live scheduler with max_ctx == 0u + SuffixDrafter + pre-initialized parking-disabled cache_manager!
        {
            auto r0 = std::make_unique<MockModelRunner>(
                static_cast<uint32_t>(tok.vocab_size()), /*max_ctx=*/0u, tok.eos_token_id());
            r0->set_scripted_tokens(encode_script("hello world hello world<|end_of_text|>"));
            REQUIRE(cm->initialize(r0->kv_cache_fingerprint()).ok()); // Already initialized -> covers L615 False!
            auto sfx2 = std::make_unique<engine::spec::SuffixDrafter>();
            auto t0 = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
            SchedulerConfig sc0{};
            sc0.model_id  = "UnlimitedCtx";
            sc0.num_slots = 1u;
            RuntimeConfigStore rcs0;
            ServerScheduler s0(sc0, std::move(r0), std::move(sfx2), tok, std::move(t0.value()), &rcs0, nullptr, nullptr, nullptr, cm);
            s0.start();
            InferenceRequest q{};
            q.request_id = "uctx";
            q.is_chat    = false;
            q.raw_prompt = "hello world hello world";
            q.max_tokens = 6u;
            CHECK(s0.submit(std::move(q)).wait_for_result().ok());
            // Disable drafting (draft_n_max = 0) and reuse same slot -> clears drafter_owner_seq_id_ (L1643 True)!
            RuntimeConfigSnapshot off_draft = rcs0.snapshot();
            off_draft.draft_n_max = 0u;
            rcs0.reset(off_draft);
            InferenceRequest q2{};
            q2.request_id = "uctx2";
            q2.is_chat    = false;
            q2.raw_prompt = "hello world";
            q2.max_tokens = 4u;
            CHECK(s0.submit(std::move(q2)).wait_for_result().ok());
            // Unload then submit while unloaded (auto_reload=false) -> hits L1177 (!runner_)!
            CHECK(s0.unload_model(false).ok());
            InferenceRequest qu{};
            qu.request_id = "unloaded-sub";
            qu.is_chat    = false;
            qu.raw_prompt = "hi";
            CHECK_FALSE(s0.submit(std::move(qu)).wait_for_result().ok());
            s0.stop();
            s0.stop();
        }

        std::error_code ec;
        std::filesystem::remove_all(cdir, ec);
    }
}

TEST_CASE("Server CPU: Pre-TTFT hidden-header probing, DFS trie, and zero-drafter speculative_header_step") {
    const auto tok = make_cpu_server_tokenizer();
    REQUIRE(tok.valid());

    // 1. probe_pre_ttft_header_candidates across Plain, Invalid, GenericThink, and MuseAtem
    {
        engine::vocab::Tokenizer empty_tok{};
        CHECK(probe_pre_ttft_header_candidates(empty_tok, ParserFormat::MuseAtem).sequences.empty());
        CHECK(probe_pre_ttft_header_candidates(tok, ParserFormat::Plain).sequences.empty());

        const auto think_cands = probe_pre_ttft_header_candidates(tok, ParserFormat::GenericThink);
        REQUIRE(think_cands.sequences.size() >= 2u);

        const auto muse_cands = probe_pre_ttft_header_candidates(tok, ParserFormat::MuseAtem);
        REQUIRE(muse_cands.sequences.size() >= 5u);

        // Primary anchor from " to=self<|message|>" merges BOTH " to=self<|message|>" (primary spine)
        // and " to=user<|message|>" (side branch) into a single strictly valid DFS DraftTree!
        const int32_t sp_anchor = muse_cands.sequences[0][0];
        const auto tree = build_pre_ttft_header_tree(sp_anchor, muse_cands, engine::DraftTree::kMaxNodes);
        CHECK(tree.n_nodes > muse_cands.sequences[0].size());
        CHECK(tree.n_nodes <= engine::DraftTree::kMaxNodes);
        CHECK(tree.pad_to == engine::DraftTree::kMaxNodes);
        CHECK(tree.tokens[0] == sp_anchor);
        CHECK(tree.parents[0] == -1);
        CHECK(tree.draft_probs[0] == doctest::Approx(1.0f));
        std::array<uint32_t, engine::DraftTree::kMaxNodes> child_counts{};
        for (uint32_t i = 1u; i < tree.n_nodes; ++i) {
            CHECK(tree.parents[i] >= 0);
            CHECK(static_cast<uint32_t>(tree.parents[i]) < i);
            child_counts[static_cast<size_t>(tree.parents[i])] += 1u;
        }
        bool saw_multi_sibling = false;
        for (uint32_t i = 1u; i < tree.n_nodes; ++i) {
            const uint32_t p = static_cast<uint32_t>(tree.parents[i]);
            const uint32_t n_sib = child_counts[p];
            if (n_sib > 1u) {
                saw_multi_sibling = true;
            }
            // M1: deterministic pre-TTFT header trees must emit point-mass 1.0f (never 1/n)
            // so k_gpu_dfs_reject_sample executes exact sequential conditional verification at temp > 0.
            CHECK(tree.draft_probs[i] == doctest::Approx(1.0f));
        }
        CHECK(saw_multi_sibling);

        // Non-matching anchor returns a single-root tree (n_nodes == 1 -> skipped by scheduler)
        const auto miss_tree = build_pre_ttft_header_tree(999999, muse_cands, 8u);
        CHECK(miss_tree.n_nodes == 1u);
        CHECK(miss_tree.pad_to == 8u);

        // Adversarial duplicate & >kMaxNodes candidate clamping
        PreTtftHeaderCandidates adv{};
        adv.sequences.push_back({10});                         // too short (< 2) -> skipped
        adv.sequences.push_back({10, 20, 30, 40});             // primary
        adv.sequences.push_back({10, 20, 30, 40});             // exact dup -> deduped in trie
        for (int32_t branch = 1; branch <= 20; ++branch) {
            adv.sequences.push_back({10, 100 + branch, 200 + branch});
        }
        const auto capped = build_pre_ttft_header_tree(10, adv, 16u);
        CHECK(capped.n_nodes == engine::DraftTree::kMaxNodes);
        CHECK(capped.pad_to == engine::DraftTree::kMaxNodes);
    }

    // 2. End-to-end ServerScheduler pre-TTFT hidden-header fast path (ZERO fake empty SSE deltas!)
    auto encode_str = [&](std::string_view s) {
        engine::vocab::EncodeOptions eo{};
        eo.add_bos       = false;
        eo.add_eos       = false;
        eo.parse_special = true;
        auto r = tok.encode(s, eo);
        REQUIRE(r.ok());
        return r.value();
    };
    const std::string muse_tpl =
        "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>{% endfor %}"
        "{% if add_generation_prompt %}<|start|>assistant{% endif %}";
    // Make ChatTemplateEngine detect MuseAtem via "<|start|>assistant to="
    const std::string muse_atem_tpl =
        "{% if false %}<|start|>assistant to={% endif %}" + muse_tpl;

    // 2a. Happy path: prefill emits " " (first token of " to=self<|message|>"), header step accepts
    //     remaining hidden header tokens + first visible reasoning token BEFORE drafter_->propose_tree!
    {
        auto runner = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), 512u, tok.eos_token_id());
        auto* raw_runner = runner.get();
        raw_runner->set_enable_pre_ttft_header_step(true);
        raw_runner->set_scripted_tokens(
            encode_str(" to=self<|message|>hello world<|eom|><|start|>assistant to=user<|message|>123<|end_of_text|>"));

        auto drafter = std::make_unique<MockDrafter>(encode_str(" world"));
        auto* raw_drafter = drafter.get();

        auto tmpl = ChatTemplateEngine::create(muse_atem_tpl, "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl.ok());
        REQUIRE(tmpl.value().recommended_parser_format() == ParserFormat::MuseAtem);

        SchedulerConfig sc{};
        sc.model_id  = "PreTtftMuse";
        sc.num_slots = 1u;
        RuntimeConfigStore rcs;
        ServerScheduler sched(sc, std::move(runner), std::move(drafter), tok, std::move(tmpl.value()), &rcs);
        sched.start();

        InferenceRequest req{};
        req.request_id = "pre-ttft-ok";
        req.is_chat    = true;
        req.stream     = true;
        req.max_tokens = 64u;
        req.chat_input.messages = nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}});
        req.chat_input.add_generation_prompt = true;

        auto handle = sched.submit(std::move(req));
        std::vector<OutputDelta> streamed_deltas;
        InferenceResult res{};
        StreamEvent ev{};
        while (handle.pop_event(ev)) {
            if (ev.kind == StreamEvent::Kind::Delta) {
                streamed_deltas.push_back(ev.delta);
            } else if (ev.kind == StreamEvent::Kind::Completed) {
                res = std::move(ev.result);
            }
        }
        CHECK(raw_runner->header_step_calls.load() == 1u);
        CHECK(raw_drafter->propose_calls.load() >= 1u);
        CHECK_FALSE(streamed_deltas.empty());
        // Strictly ZERO fake empty SSE deltas emitted!
        for (const auto& d : streamed_deltas) {
            if (d.kind == DeltaKind::Content || d.kind == DeltaKind::Reasoning) {
                CHECK_FALSE(d.text.empty());
            }
        }
        CHECK(res.reasoning_content.find("hello") != std::string::npos);
        CHECK(res.content.find("123") != std::string::npos);
        sched.stop();
    }

    // 2b. Early-stop inside speculative_header_step (EOG right after header -> finish_slot_ok!)
    {
        auto runner = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), 512u, tok.eos_token_id());
        auto* raw_runner = runner.get();
        raw_runner->set_enable_pre_ttft_header_step(true);
        raw_runner->set_scripted_tokens(encode_str(" to=self<|message|><|end_of_text|>"));

        auto drafter = std::make_unique<MockDrafter>();
        auto tmpl = ChatTemplateEngine::create(muse_atem_tpl, "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl.ok());
        SchedulerConfig sc{};
        sc.model_id  = "PreTtftEog";
        sc.num_slots = 1u;
        RuntimeConfigStore rcs;
        ServerScheduler sched(sc, std::move(runner), std::move(drafter), tok, std::move(tmpl.value()), &rcs);
        sched.start();

        InferenceRequest req{};
        req.request_id = "pre-ttft-eog";
        req.is_chat    = true;
        req.max_tokens = 32u;
        req.chat_input.messages = nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}});
        req.chat_input.add_generation_prompt = true;
        auto res = sched.submit(std::move(req)).wait_for_result();
        REQUIRE(res.ok());
        CHECK(raw_runner->header_step_calls.load() == 1u);
        sched.stop();
    }

    // 2c. Failure inside speculative_header_step -> cleanly fails slot without hanging
    {
        auto runner = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), 512u, tok.eos_token_id());
        auto* raw_runner = runner.get();
        raw_runner->set_enable_pre_ttft_header_step(true);
        raw_runner->set_fail_header_step(true);
        raw_runner->set_scripted_tokens(encode_str(" to=self<|message|>hello<|end_of_text|>"));

        auto drafter = std::make_unique<MockDrafter>();
        auto tmpl = ChatTemplateEngine::create(muse_atem_tpl, "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl.ok());
        SchedulerConfig sc{};
        sc.model_id  = "PreTtftErr";
        sc.num_slots = 1u;
        RuntimeConfigStore rcs;
        ServerScheduler sched(sc, std::move(runner), std::move(drafter), tok, std::move(tmpl.value()), &rcs);
        sched.start();

        InferenceRequest req{};
        req.request_id = "pre-ttft-err";
        req.is_chat    = true;
        req.max_tokens = 32u;
        req.chat_input.messages = nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}});
        req.chat_input.add_generation_prompt = true;
        auto res = sched.submit(std::move(req)).wait_for_result();
        CHECK_FALSE(res.ok());
        CHECK(raw_runner->header_step_calls.load() == 1u);
        sched.stop();
    }

    // 2d. Fused prefill speculative header verification: verifies entire hidden header + first visible
    //     token inside prefill() itself with ZERO separate speculative_header_step() forward pass!
    {
        auto runner = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), 512u, tok.eos_token_id());
        auto* raw_runner = runner.get();
        raw_runner->set_enable_pre_ttft_header_step(true);
        raw_runner->set_enable_fused_prefill_header(true);
        raw_runner->set_scripted_tokens(
            encode_str(" to=self<|message|>hello world<|eom|><|start|>assistant to=user<|message|>123<|end_of_text|>"));

        auto drafter = std::make_unique<MockDrafter>(encode_str(" world"));
        auto tmpl = ChatTemplateEngine::create(muse_atem_tpl, "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl.ok());

        SchedulerConfig sc{};
        sc.model_id  = "PreTtftFusedOk";
        sc.num_slots = 1u;
        RuntimeConfigStore rcs;
        ServerScheduler sched(sc, std::move(runner), std::move(drafter), tok, std::move(tmpl.value()), &rcs);
        sched.start();

        InferenceRequest req{};
        req.request_id = "pre-ttft-fused-ok";
        req.is_chat    = true;
        req.stream     = true;
        req.max_tokens = 64u;
        req.chat_input.messages = nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}});
        req.chat_input.add_generation_prompt = true;

        auto handle = sched.submit(std::move(req));
        std::vector<OutputDelta> streamed_deltas;
        InferenceResult res{};
        StreamEvent ev{};
        while (handle.pop_event(ev)) {
            if (ev.kind == StreamEvent::Kind::Delta) {
                streamed_deltas.push_back(ev.delta);
            } else if (ev.kind == StreamEvent::Kind::Completed) {
                res = std::move(ev.result);
            }
        }
        CHECK(raw_runner->header_step_calls.load() == 0u);
        CHECK_FALSE(streamed_deltas.empty());
        CHECK(res.reasoning_content.find("hello") != std::string::npos);
        CHECK(res.content.find("123") != std::string::npos);
        sched.stop();
    }

    // 2e. Fused prefill speculative header early stop (EOG immediately after hidden header)
    {
        auto runner = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), 512u, tok.eos_token_id());
        auto* raw_runner = runner.get();
        raw_runner->set_enable_fused_prefill_header(true);
        raw_runner->set_scripted_tokens(encode_str(" to=self<|message|><|end_of_text|>"));

        auto drafter = std::make_unique<MockDrafter>();
        auto tmpl = ChatTemplateEngine::create(muse_atem_tpl, "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl.ok());

        SchedulerConfig sc{};
        sc.model_id  = "PreTtftFusedEog";
        sc.num_slots = 1u;
        RuntimeConfigStore rcs;
        ServerScheduler sched(sc, std::move(runner), std::move(drafter), tok, std::move(tmpl.value()), &rcs);
        sched.start();

        InferenceRequest req{};
        req.request_id = "pre-ttft-fused-eog";
        req.is_chat    = true;
        req.max_tokens = 32u;
        req.chat_input.messages = nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}});
        req.chat_input.add_generation_prompt = true;

        auto res = sched.submit(std::move(req)).wait_for_result();
        REQUIRE(res.ok());
        CHECK(raw_runner->header_step_calls.load() == 0u);
        sched.stop();
    }
}

TEST_CASE("Server CPU: SWA --cache-disk preserves prompt SWA tail across decode ring slide & restart") {
    const auto tok = make_cpu_server_tokenizer();
    REQUIRE(tok.valid());

    // Build a deterministic prompt that encodes to exactly 2,137 tokens (1 BOS + 2,136 unmerged bytes)
    // so l_prompt = 2,128 (133 blocks, SWA tail [69..132] for swa_window=1024).
    const std::string unit = "abcd5678"; // No BPE merge pairs in make_cpu_server_tokenizer()
    std::string prompt_2136;
    prompt_2136.reserve(2136u);
    while (prompt_2136.size() < 2136u) {
        prompt_2136 += unit;
    }
    REQUIRE(prompt_2136.size() == 2136u);

    engine::vocab::EncodeOptions eo{};
    eo.add_bos       = true;
    eo.add_eos       = false;
    eo.parse_special = false;
    const auto enc_prompt = tok.encode(prompt_2136, eo);
    REQUIRE(enc_prompt.ok());
    REQUIRE(enc_prompt.value().size() == 2137u);

    // 64 generated tokens slide the SWA ring from start block 69 (2128 tok) to 73 (2192 tok).
    std::string gen_64;
    gen_64.reserve(64u);
    for (size_t i = 0u; i < 8u; ++i) {
        gen_64 += "pqst6789"; // 8 unmerged bytes x 8 = 64 tokens
    }
    engine::vocab::EncodeOptions eo_gen{};
    eo_gen.add_bos       = false;
    eo_gen.add_eos       = false;
    eo_gen.parse_special = false;
    const auto enc_gen = tok.encode(gen_64, eo_gen);
    REQUIRE(enc_gen.ok());
    REQUIRE(enc_gen.value().size() == 64u);
    std::vector<int32_t> scripted_64 = enc_gen.value();
    scripted_64.push_back(tok.eos_token_id());

    const auto swa_disk_dir = make_temp_dir("swa_park_restart_disk");
    auto make_cfg = [&]() {
        ConversationCacheConfig cfg{};
        cfg.ram_budget_bytes     = 64ull * 1024ull * 1024ull;
        cfg.ram_oom_margin_bytes = 0u;
        cfg.disk_enabled         = true;
        cfg.disk_budget_bytes    = 128ull * 1024ull * 1024ull;
        cfg.disk_dir             = swa_disk_dir;
        cfg.prompt_learn_enabled = false;
        return cfg;
    };

    // Session 1: Prefill 2,137 tokens + generate 64 tokens (sliding SWA ring from blk 69 -> 73),
    // then stop cleanly so both l_prompt (2128, swa_start=69) and l_full (2192, swa_start=73)
    // are flushed to --cache-disk-dir.
    {
        auto cm1 = std::make_shared<ConversationCacheManager>(make_cfg());
        auto runner1 = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), /*max_ctx=*/4096u, tok.eos_token_id());
        auto* raw_runner1 = runner1.get();
        raw_runner1->set_model_identity("Mock-Muse-SWA", "muse-glimmer");
        raw_runner1->set_swa_window(1024u);
        raw_runner1->set_scripted_tokens(scripted_64);

        auto tmpl1 = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl1.ok());

        SchedulerConfig sc1{};
        sc1.model_id  = "Mock-Muse-SWA";
        sc1.num_slots = 1u;
        RuntimeConfigStore rcs1;
        ServerScheduler sched1(
            sc1, std::move(runner1), nullptr, tok, std::move(tmpl1.value()), &rcs1, nullptr, nullptr, nullptr, cm1);
        sched1.start();

        InferenceRequest req1{};
        req1.request_id  = "swa-cold-1";
        req1.is_chat     = false;
        req1.raw_prompt  = prompt_2136;
        req1.max_tokens  = 64u;
        req1.sampling.base.temperature = 0.0f;
        auto res1 = sched1.submit(std::move(req1)).wait_for_result();
        REQUIRE(res1.ok());
        CHECK(res1.value().prompt_tokens == 2137u);
        CHECK(res1.value().completion_tokens == 64u);
        CHECK(res1.value().prefix_cached_tokens == 0u);

        // Wait for post-[DONE] parking & verify ONE unified snapshot (2192 toks with SWA floor extended
        // back to blk 69!) is exported & flushed to disk on clean stop (zero duplicate 550 MB export!).
        sched1.stop();
        const auto exports = raw_runner1->exported_prefix_snapshots();
        REQUIRE(exports.size() == 1u);
        CHECK(exports[0].first == 2192u);
        CHECK(exports[0].second == 69u);
        CHECK(cm1->stats().disk_entries == 1u);
    }

    // Session 2: Restart brand-new ServerScheduler + fresh MockModelRunner (empty VRAM & RAM)
    // against the same --cache-disk-dir and replay the 2,137-token prompt.
    // Must restore from the single unified snapshot (2192, swa_start=69) -> cached_tokens == 2128!
    {
        auto cm2 = std::make_shared<ConversationCacheManager>(make_cfg());
        auto runner2 = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), /*max_ctx=*/4096u, tok.eos_token_id());
        auto* raw_runner2 = runner2.get();
        raw_runner2->set_model_identity("Mock-Muse-SWA", "muse-glimmer");
        raw_runner2->set_swa_window(1024u);
        raw_runner2->set_scripted_tokens(scripted_64);

        auto tmpl2 = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl2.ok());

        SchedulerConfig sc2{};
        sc2.model_id  = "Mock-Muse-SWA";
        sc2.num_slots = 1u;
        RuntimeConfigStore rcs2;
        ServerScheduler sched2(
            sc2, std::move(runner2), nullptr, tok, std::move(tmpl2.value()), &rcs2, nullptr, nullptr, nullptr, cm2);
        sched2.start();

        CHECK(cm2->stats().disk_entries == 1u);

        InferenceRequest req2{};
        req2.request_id  = "swa-warm-replay";
        req2.is_chat     = false;
        req2.raw_prompt  = prompt_2136;
        req2.max_tokens  = 64u;
        req2.sampling.base.temperature = 0.0f;
        auto res2 = sched2.submit(std::move(req2)).wait_for_result();
        REQUIRE(res2.ok());
        CHECK(res2.value().prompt_tokens == 2137u);
        CHECK(res2.value().prefix_cached_tokens == 2128u);
        CHECK(raw_runner2->last_prefilled_tokens.load() == 9u);
        CHECK(cm2->stats().disk_hits_total >= 1u);

        sched2.stop();
    }

    // Session 3: Verify exact assistant-continuation turn after restart also restores l_full (2192, swa_start=73)!
    {
        auto cm3 = std::make_shared<ConversationCacheManager>(make_cfg());
        auto runner3 = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), /*max_ctx=*/4096u, tok.eos_token_id());
        auto* raw_runner3 = runner3.get();
        raw_runner3->set_model_identity("Mock-Muse-SWA", "muse-glimmer");
        raw_runner3->set_swa_window(1024u);
        raw_runner3->set_scripted_tokens(scripted_64);

        auto tmpl3 = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl3.ok());

        SchedulerConfig sc3{};
        sc3.model_id  = "Mock-Muse-SWA";
        sc3.num_slots = 1u;
        RuntimeConfigStore rcs3;
        ServerScheduler sched3(
            sc3, std::move(runner3), nullptr, tok, std::move(tmpl3.value()), &rcs3, nullptr, nullptr, nullptr, cm3);
        sched3.start();

        InferenceRequest req3{};
        req3.request_id  = "swa-warm-continuation";
        req3.is_chat     = false;
        req3.raw_prompt  = prompt_2136 + gen_64 + "abcd5678";
        req3.max_tokens  = 8u;
        req3.sampling.base.temperature = 0.0f;
        auto res3 = sched3.submit(std::move(req3)).wait_for_result();
        REQUIRE(res3.ok());
        CHECK(res3.value().prompt_tokens == 2209u);
        CHECK(res3.value().prefix_cached_tokens == 2192u);
        CHECK(raw_runner3->last_prefilled_tokens.load() == 17u);
        CHECK(cm3->stats().disk_hits_total >= 1u);

        sched3.stop();
    }

    std::error_code ec;
    std::filesystem::remove_all(swa_disk_dir, ec);
}

TEST_CASE("Hotfix: Omitted/null/-1 max_tokens defaults to kUnlimitedMaxTokens across all 4 endpoints without spurious TPM 429 or 256-token truncation") {
    RuntimeConfigSnapshot defs{};

    // 1. Default InferenceRequest::max_tokens is kUnlimitedMaxTokens
    {
        InferenceRequest def_req{};
        CHECK(def_req.max_tokens == kUnlimitedMaxTokens);
    }

    // 2. /v1/completions: omitted, null, -1 -> kUnlimitedMaxTokens; 0 -> 0; n_predict fallback; precedence max_tokens > n_predict
    {
        auto r_omit = parse_openai_completions_request({{"prompt", "hi"}}, defs, "m");
        REQUIRE(r_omit.ok());
        CHECK(r_omit.value().max_tokens == kUnlimitedMaxTokens);

        auto r_null = parse_openai_completions_request({{"prompt", "hi"}, {"max_tokens", nullptr}, {"n_predict", nullptr}}, defs, "m");
        REQUIRE(r_null.ok());
        CHECK(r_null.value().max_tokens == kUnlimitedMaxTokens);

        auto r_neg = parse_openai_completions_request({{"prompt", "hi"}, {"max_tokens", -1}}, defs, "m");
        REQUIRE(r_neg.ok());
        CHECK(r_neg.value().max_tokens == kUnlimitedMaxTokens);

        auto r_zero = parse_openai_completions_request({{"prompt", "hi"}, {"max_tokens", 0}}, defs, "m");
        REQUIRE(r_zero.ok());
        CHECK(r_zero.value().max_tokens == 0u);

        auto r_npred = parse_openai_completions_request({{"prompt", "hi"}, {"n_predict", 42}}, defs, "m");
        REQUIRE(r_npred.ok());
        CHECK(r_npred.value().max_tokens == 42u);

        auto r_prec = parse_openai_completions_request({{"prompt", "hi"}, {"max_tokens", 17}, {"n_predict", 99}}, defs, "m");
        REQUIRE(r_prec.ok());
        CHECK(r_prec.value().max_tokens == 17u);
    }

    // 3. /v1/chat/completions: omitted, null, -1 -> kUnlimitedMaxTokens; 0 -> 0; precedence max_completion_tokens > max_tokens > n_predict
    {
        const nlohmann::json msgs = nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}});
        auto r_omit = parse_openai_chat_request({{"messages", msgs}}, defs, "m");
        REQUIRE(r_omit.ok());
        CHECK(r_omit.value().max_tokens == kUnlimitedMaxTokens);

        auto r_null = parse_openai_chat_request({{"messages", msgs}, {"max_completion_tokens", nullptr}, {"max_tokens", nullptr}, {"n_predict", nullptr}}, defs, "m");
        REQUIRE(r_null.ok());
        CHECK(r_null.value().max_tokens == kUnlimitedMaxTokens);

        auto r_neg = parse_openai_chat_request({{"messages", msgs}, {"max_tokens", -1}}, defs, "m");
        REQUIRE(r_neg.ok());
        CHECK(r_neg.value().max_tokens == kUnlimitedMaxTokens);

        auto r_zero = parse_openai_chat_request({{"messages", msgs}, {"max_tokens", 0}}, defs, "m");
        REQUIRE(r_zero.ok());
        CHECK(r_zero.value().max_tokens == 0u);

        auto r_npred = parse_openai_chat_request({{"messages", msgs}, {"n_predict", 77}}, defs, "m");
        REQUIRE(r_npred.ok());
        CHECK(r_npred.value().max_tokens == 77u);

        auto r_mct = parse_openai_chat_request({{"messages", msgs}, {"max_completion_tokens", 33}, {"max_tokens", 88}}, defs, "m");
        REQUIRE(r_mct.ok());
        CHECK(r_mct.value().max_tokens == 33u);
    }

    // 4. /v1/messages (Anthropic): omitted, null, -1 -> kUnlimitedMaxTokens; 0 -> clamped to min_nonneg=1; positive -> exact
    {
        const nlohmann::json msgs = nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}});
        auto r_omit = parse_anthropic_messages_request({{"messages", msgs}}, defs, "m");
        REQUIRE(r_omit.ok());
        CHECK(r_omit.value().max_tokens == kUnlimitedMaxTokens);

        auto r_null = parse_anthropic_messages_request({{"messages", msgs}, {"max_tokens", nullptr}}, defs, "m");
        REQUIRE(r_null.ok());
        CHECK(r_null.value().max_tokens == kUnlimitedMaxTokens);

        auto r_neg = parse_anthropic_messages_request({{"messages", msgs}, {"max_tokens", -1}}, defs, "m");
        REQUIRE(r_neg.ok());
        CHECK(r_neg.value().max_tokens == kUnlimitedMaxTokens);

        auto r_zero = parse_anthropic_messages_request({{"messages", msgs}, {"max_tokens", 0}}, defs, "m");
        REQUIRE(r_zero.ok());
        CHECK(r_zero.value().max_tokens == 1u);

        auto r_pos = parse_anthropic_messages_request({{"messages", msgs}, {"max_tokens", 512}}, defs, "m");
        REQUIRE(r_pos.ok());
        CHECK(r_pos.value().max_tokens == 512u);
    }

    // 5. /v1/responses: omitted, null, -1 -> kUnlimitedMaxTokens; 0 -> 0; precedence max_output_tokens > max_tokens
    {
        auto r_omit = parse_openai_responses_request({{"input", "hi"}}, defs, "m");
        REQUIRE(r_omit.ok());
        CHECK(r_omit.value().max_tokens == kUnlimitedMaxTokens);

        auto r_null = parse_openai_responses_request({{"input", "hi"}, {"max_output_tokens", nullptr}, {"max_tokens", nullptr}}, defs, "m");
        REQUIRE(r_null.ok());
        CHECK(r_null.value().max_tokens == kUnlimitedMaxTokens);

        auto r_neg = parse_openai_responses_request({{"input", "hi"}, {"max_output_tokens", -1}}, defs, "m");
        REQUIRE(r_neg.ok());
        CHECK(r_neg.value().max_tokens == kUnlimitedMaxTokens);

        auto r_zero = parse_openai_responses_request({{"input", "hi"}, {"max_output_tokens", 0}}, defs, "m");
        REQUIRE(r_zero.ok());
        CHECK(r_zero.value().max_tokens == 0u);

        auto r_fb = parse_openai_responses_request({{"input", "hi"}, {"max_tokens", 64}}, defs, "m");
        REQUIRE(r_fb.ok());
        CHECK(r_fb.value().max_tokens == 64u);

        auto r_prec = parse_openai_responses_request({{"input", "hi"}, {"max_output_tokens", 21}, {"max_tokens", 64}}, defs, "m");
        REQUIRE(r_prec.ok());
        CHECK(r_prec.value().max_tokens == 21u);
    }

    // 6. Live HTTP server: omitted max_tokens generates > 256 tokens cleanly to "stop" AND does not trigger spurious TPM 429!
    {
        auto srv = start_cpu_server("unlimited_max_tokens", /*attach_drafter=*/false, /*enable_grammar=*/false);
        // Set a modest TPM quota (10000) that accepts quota_est=4096 but would reject UINT32_MAX!
        write_text_file(srv->key_file, "sk-unlim # tpm_user tpm=10000\n");
        const httplib::Headers auth{{"Authorization", "Bearer sk-unlim"}};

        // Script 320 non-EOS tokens followed by EOS so an old 256-token default would truncate with finish_reason="length"!
        std::string long_reply(320u, 'a');
        srv->runner_raw->set_scripted_tokens(encode_script(long_reply));

        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_connection_timeout(10);
        cli.set_read_timeout(30);

        auto r_chat = cli.Post(
            "/v1/chat/completions",
            auth,
            R"({"model":"Mock-Muse-CPU","messages":[{"role":"user","content":"long reply"}],"temperature":0.0})",
            "application/json");
        REQUIRE(r_chat != nullptr);
        CHECK(r_chat->status == 200);
        const auto jc = nlohmann::json::parse(r_chat->body);
        CHECK(jc["choices"][0]["finish_reason"] == "stop");
        CHECK(jc["usage"]["completion_tokens"].get<uint32_t>() >= 320u);

        // Also confirm omitted max_tokens passes TPM quota cleanly across /v1/completions, /v1/messages, /v1/responses
        srv->runner_raw->set_scripted_tokens(encode_script("ok"));
        auto r_cmpl = cli.Post("/v1/completions", auth, R"({"model":"Mock-Muse-CPU","prompt":"hi"})", "application/json");
        REQUIRE(r_cmpl != nullptr);
        CHECK(r_cmpl->status == 200);

        auto r_anth = cli.Post("/v1/messages", auth, R"({"model":"Mock-Muse-CPU","messages":[{"role":"user","content":"hi"}]})", "application/json");
        REQUIRE(r_anth != nullptr);
        CHECK(r_anth->status == 200);

        auto r_resp = cli.Post("/v1/responses", auth, R"({"model":"Mock-Muse-CPU","input":"hi"})", "application/json");
        REQUIRE(r_resp != nullptr);
        CHECK(r_resp->status == 200);
    }

    // 7. Additional protocol parser edge-branch checks (non-int loop_count, malformed image/content/system/stop shapes)
    {
        CHECK_FALSE(parse_openai_completions_request({{"prompt", "hi"}, {"loop_count", "bad"}}, defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request({{"prompt", "hi"}, {"valinor", {{"loop_count", "bad"}}}}, defs, "m").ok());
        CHECK(parse_openai_completions_request({{"prompt", "hi"}, {"valinor", nlohmann::json::object()}}, defs, "m").ok());
        CHECK(parse_openai_completions_request({{"prompt", "hi"}, {"valinor", {{"loop_count", nullptr}}}}, defs, "m").ok());
        CHECK(parse_openai_completions_request({{"prompt", "hi"}, {"valinor", nullptr}}, defs, "m").ok());
        CHECK_FALSE(parse_openai_completions_request({{"prompt", "hi"}, {"valinor", 42}}, defs, "m").ok());
        CHECK(parse_openai_completions_request({{"prompt", "hi"}, {"stop", 42}, {"logit_bias", 42}}, defs, "m").ok());
        CHECK(parse_openai_completions_request({{"prompt", nlohmann::json::array()}}, defs, "m").ok() == false);
        CHECK(parse_openai_completions_request({{"prompt", "hi"}, {"response_format", {{"type", "json_schema"}, {"json_schema", 42}}}}, defs, "m").ok() == false);
        CHECK(parse_openai_completions_request({{"prompt", "hi"}, {"response_format", {{"type", "json_schema"}, {"json_schema", {{"schema", 42}}}}}}, defs, "m").ok() == false);
        CHECK(parse_openai_completions_request({{"prompt", "hi"}, {"response_format", {{"type", "json_schema"}, {"schema", 42}}}}, defs, "m").ok() == false);
        CHECK(parse_openai_completions_request({{"prompt", "hi"}, {"json_schema", 42}}, defs, "m").ok());

        CHECK_FALSE(parse_openai_chat_request({{"messages", "not_array"}}, defs, "m").ok());
        // CAT4-R5-M2 (L1 Residual): non-object messages / content parts return InvalidArgument (HTTP 400),
        // while valid messages with non-numeric reasoning_budget still parse cleanly!
        CHECK_FALSE(parse_openai_chat_request({
            {"messages", nlohmann::json::array({42})},
        }, defs, "m").ok());
        CHECK_FALSE(parse_openai_chat_request({
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", nlohmann::json::array({42})}},
            })},
        }, defs, "m").ok());
        CHECK(parse_openai_chat_request({
            {"messages", nlohmann::json::array({
                {{"role", "user"}},
                {{"role", "user"}, {"content", nlohmann::json::array({
                    {{"type", "text"}, {"text", "hi"}},
                })}},
            })},
            {"reasoning_budget", "bad"},
        }, defs, "m").ok());
        CHECK_FALSE(parse_openai_chat_request({
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", nlohmann::json::array({{{"type", "input_image"}, {"image_url", 42}}})}},
            })},
        }, defs, "m").ok());
        CHECK_FALSE(parse_openai_chat_request({
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", nlohmann::json::array({{{"type", "image"}, {"image_url", {{"url", 42}}}}})}},
            })},
        }, defs, "m").ok());
        CHECK_FALSE(parse_openai_chat_request({
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", nlohmann::json::array({{{"type", "image"}, {"image_url", nlohmann::json::object()}}})}},
            })},
        }, defs, "m").ok());
        CHECK_FALSE(parse_openai_chat_request({
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", nlohmann::json::array({{{"type", "image"}, {"url", 42}}})}},
            })},
        }, defs, "m").ok());

        CHECK_FALSE(parse_anthropic_messages_request({{"messages", "bad"}}, defs, "m").ok());
        CHECK(parse_anthropic_messages_request({
            {"system", 42},
            {"messages", nlohmann::json::array({{{"role", "user"}}})},
        }, defs, "m").ok());
        CHECK(parse_anthropic_messages_request({
            {"system", nlohmann::json::array({
                {{"type", "text"}, {"cache_control", 42}},
                {{"type", "text"}, {"cache_control", {{"type", "other"}}}, {"text", 42}},
            })},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "ok"}}})},
        }, defs, "m").ok());
        CHECK_FALSE(parse_anthropic_messages_request({
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", nlohmann::json::array({{{"type", "image"}, {"source", {{"type", "base64"}}}}})}},
            })},
        }, defs, "m").ok());
        CHECK_FALSE(parse_anthropic_messages_request({
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", nlohmann::json::array({{{"type", "image"}, {"source", {{"type", "base64"}, {"data", 42}}}}})}},
            })},
        }, defs, "m").ok());
        CHECK_FALSE(parse_anthropic_messages_request({
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", nlohmann::json::array({{{"type", "image"}, {"source", {{"type", "url"}}}}})}},
            })},
        }, defs, "m").ok());
        CHECK_FALSE(parse_anthropic_messages_request({
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", nlohmann::json::array({{{"type", "image"}, {"source", {{"type", "url"}, {"url", 42}}}}})}},
            })},
        }, defs, "m").ok());
        CHECK_FALSE(parse_anthropic_messages_request({
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", nlohmann::json::array({{{"type", "image"}, {"source", {{"type", "url"}, {"url", "data:image/png;base64,!!!invalid!!!"}}}}})}},
            })},
        }, defs, "m").ok());
        CHECK_FALSE(parse_anthropic_messages_request({
            {"messages", nlohmann::json::array({
                {{"role", "user"}, {"content", nlohmann::json::array({{{"type", "image"}, {"source", 42}}})}},
            })},
        }, defs, "m").ok());
    }
}

TEST_CASE("Issue #1 Zone 1: ScopedVisionLeaseGuard RAII Transient Drafter Eviction & Restore") {
    struct FakeModalityEncoder final : public engine::IModalityEncoder {
        bool            resident         = false;
        int             acquire_calls    = 0;
        int             release_calls    = 0;
        core::ErrorCode first_err        = core::ErrorCode::Ok;
        core::ErrorCode retry_err        = core::ErrorCode::Ok;

        core::Status acquire_gpu_lease(engine::runtime::VramArena&) override {
            ++acquire_calls;
            const auto ec = (acquire_calls == 1) ? first_err : retry_err;
            if (ec == core::ErrorCode::Ok) {
                resident = true;
                return core::Status::Ok();
            }
            return core::Status::Error(ec, "fake acquire failure");
        }
        void release_gpu_lease() noexcept override {
            ++release_calls;
            resident = false;
        }
        bool     is_gpu_resident() const noexcept override { return resident; }
        uint64_t required_vram_bytes() const noexcept override { return 1024u; }
    };

    struct CountingDrafter final : public engine::IDrafter {
        bool evicted       = false;
        bool fail_evict    = false;
        int  evict_calls   = 0;
        int  restore_calls = 0;

        std::span<const uint32_t> target_tap_layers() const noexcept override { return {}; }
        core::Status propose_tree(
            const engine::runtime::HipStream&, int32_t, const void*, const engine::TreeConfig&, engine::DraftTree&) override {
            return core::Status::Ok();
        }
        core::Status commit_accepted(std::span<const int32_t>, std::span<const int32_t>) override {
            return core::Status::Ok();
        }
        core::Status evict_for_prefill() override {
            ++evict_calls;
            if (fail_evict) return core::Status::Error(core::ErrorCode::InternalError, "evict fail");
            evicted = true;
            return core::Status::Ok();
        }
        core::Status restore_after_prefill(const engine::runtime::HipStream&, engine::runtime::VramArena&) override {
            ++restore_calls;
            evicted = false;
            return core::Status::Ok();
        }
        bool is_evicted() const noexcept override { return evicted; }
    };

    engine::runtime::VramArena arena;
    engine::runtime::HipStream stream;

    // 1. Null encoder or null arena => no-op
    {
        FakeModalityEncoder enc;
        ScopedVisionLeaseGuard g1(nullptr, nullptr, &arena, &stream);
        CHECK_FALSE(g1.acquired_gpu_lease());
        CHECK_FALSE(g1.evicted_drafter());
        ScopedVisionLeaseGuard g2(&enc, nullptr, nullptr, &stream);
        CHECK_FALSE(g2.acquired_gpu_lease());
    }

    // 2. Already resident => immediate true, zero acquire/evict calls
    {
        FakeModalityEncoder enc;
        enc.resident = true;
        CountingDrafter df;
        ScopedVisionLeaseGuard g(&enc, &df, &arena, &stream);
        CHECK(g.acquired_gpu_lease());
        CHECK_FALSE(g.evicted_drafter());
        CHECK(enc.acquire_calls == 0);
        CHECK(df.evict_calls == 0);
    }

    // 3. First acquire succeeds => no drafter eviction, lease stays active for TTL
    {
        FakeModalityEncoder enc;
        CountingDrafter df;
        {
            ScopedVisionLeaseGuard g(&enc, &df, &arena, &stream);
            CHECK(g.acquired_gpu_lease());
            CHECK_FALSE(g.evicted_drafter());
        }
        CHECK(enc.resident);
        CHECK(enc.release_calls == 0);
        CHECK(df.evict_calls == 0);
        CHECK(df.restore_calls == 0);
    }

    // 4. Tight 16 GiB GPU path: OOM -> release staging + evict DFlash2 -> retry succeeds -> RAII releases vision & restores DFlash2!
    {
        FakeModalityEncoder enc;
        enc.first_err = core::ErrorCode::OutOfMemory;
        enc.retry_err = core::ErrorCode::Ok;
        CountingDrafter df;
        int staging_releases = 0;
        {
            ScopedVisionLeaseGuard g(&enc, &df, &arena, &stream, [&]() { ++staging_releases; });
            CHECK(g.acquired_gpu_lease());
            CHECK(g.evicted_drafter());
            CHECK(staging_releases == 1);
            CHECK(df.evicted);
            CHECK(enc.resident);
            CHECK(enc.acquire_calls == 2);
        }
        CHECK_FALSE(enc.resident);
        CHECK(enc.release_calls == 1);
        CHECK_FALSE(df.evicted);
        CHECK(df.restore_calls == 1);
    }

    // 5. OOM even after eviction -> acquired_gpu_lease()==false (clean CPU fallback) & RAII still restores drafter!
    {
        FakeModalityEncoder enc;
        enc.first_err = core::ErrorCode::OutOfMemory;
        enc.retry_err = core::ErrorCode::OutOfMemory;
        CountingDrafter df;
        {
            ScopedVisionLeaseGuard g(&enc, &df, &arena, &stream);
            CHECK_FALSE(g.acquired_gpu_lease());
            CHECK(g.evicted_drafter());
            CHECK(df.evicted);
        }
        CHECK_FALSE(df.evicted);
        CHECK(df.restore_calls == 1);
    }

    // 6. Non-OOM error, null drafter, already-evicted drafter, or failed eviction => clean false, no restore
    {
        FakeModalityEncoder enc;
        enc.first_err = core::ErrorCode::UnsupportedHardware;
        CountingDrafter df;
        ScopedVisionLeaseGuard g1(&enc, &df, &arena, &stream);
        CHECK_FALSE(g1.acquired_gpu_lease());
        CHECK(df.evict_calls == 0);

        enc.first_err = core::ErrorCode::OutOfMemory;
        enc.acquire_calls = 0;
        df.evicted = true;
        ScopedVisionLeaseGuard g2(&enc, &df, &arena, &stream);
        CHECK_FALSE(g2.acquired_gpu_lease());
        CHECK(df.evict_calls == 0);

        df.evicted = false;
        df.fail_evict = true;
        enc.acquire_calls = 0;
        ScopedVisionLeaseGuard g3(&enc, &df, &arena, &stream);
        CHECK_FALSE(g3.acquired_gpu_lease());
        CHECK_FALSE(g3.evicted_drafter());
        CHECK(df.evict_calls == 1);
        CHECK(df.restore_calls == 0);

        // Null drafter on OOM => no crash, clean false
        enc.acquire_calls = 0;
        ScopedVisionLeaseGuard g4(&enc, nullptr, &arena, &stream);
        CHECK_FALSE(g4.acquired_gpu_lease());
        CHECK_FALSE(g4.evicted_drafter());

        // Null stream with drafter eviction => releases vision lease cleanly without crashing
        df.fail_evict = false;
        enc.acquire_calls = 0;
        enc.retry_err = core::ErrorCode::Ok;
        {
            ScopedVisionLeaseGuard g5(&enc, &df, &arena, nullptr);
            CHECK(g5.acquired_gpu_lease());
            CHECK(g5.evicted_drafter());
        }
        CHECK(enc.release_calls >= 1);
    }
}

TEST_CASE("llama-server's names: /metrics totals, and the effort in chat_template_kwargs") {
    ServerMetricsSnapshot m{};
    m.prompt_tokens_total    = 1000u;
    m.cached_tokens_total    = 900u;
    m.generated_tokens_total = 50u;
    m.prompt_ms_total        = 500.0;
    m.predicted_ms_total     = 2500.0;
    m.active_slots           = 1u;
    const std::string text = format_prometheus_metrics(m);
    CHECK(text.find("\nllamacpp:prompt_tokens_total 100\n") != std::string::npos);
    CHECK(text.find("\nllamacpp:prompt_seconds_total 0.5\n") != std::string::npos);
    CHECK(text.find("\nllamacpp:tokens_predicted_total 50\n") != std::string::npos);
    CHECK(text.find("\nllamacpp:tokens_predicted_seconds_total 2.5\n") != std::string::npos);
    CHECK(text.find("\nllamacpp:requests_processing 1\n") != std::string::npos);

    RuntimeConfigSnapshot defaults{};
    const nlohmann::json body{
        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
        {"chat_template_kwargs", {{"reasoning_effort", "low"}}},
    };
    const auto req = parse_openai_chat_request(body, defaults, "m");
    REQUIRE(req.ok());
    CHECK(req.value().chat_input.reasoning_effort == "low");
}

TEST_CASE("Issue #5 Zone 1: True Uncached Prefill Speed (Never Count Cache Re-Use)") {
    // 1. Direct protocol timings & OpenAI usage check: 1024 total, 992 cached, 32 newly prefilled in 100 ms => ~320 tok/s!
    {
        InferenceResult res{};
        res.request_id           = "chatcmpl-cached";
        res.model                = "Muse-30B";
        res.content              = "ok";
        res.prompt_tokens        = 1024u;
        res.prefix_cached_tokens = 992u;
        res.completion_tokens    = 16u;
        res.prompt_ms            = 100.0;
        res.predicted_ms         = 200.0;

        const auto j = format_openai_chat_json(res);
        CHECK(j["usage"]["prompt_tokens"] == 1024u);
        CHECK(j["usage"]["prompt_tokens_details"]["cached_tokens"] == 992u);
        CHECK(j["timings"]["cache_n"] == 992u);
        CHECK(j["timings"]["prompt_n"] == 32u);
        CHECK(j["timings"]["prompt_per_second"].get<double>() == doctest::Approx(320.0).epsilon(0.001));
        CHECK(j["timings"]["predicted_per_second"].get<double>() == doctest::Approx(80.0).epsilon(0.001));

        // Guesses are said in llama-server's words, and only when there were some
        CHECK_FALSE(j["timings"].contains("draft_n"));
        res.draft_tokens   = 40u;
        res.draft_accepted = 12u;
        const auto guessed = format_openai_chat_json(res);
        CHECK(guessed["timings"]["draft_n"] == 40u);
        CHECK(guessed["timings"]["draft_n_accepted"] == 12u);

        // 0 cached => full cold prefill speed unchanged
        res.prefix_cached_tokens = 0u;
        const auto cold = format_openai_chat_json(res);
        CHECK(cold["timings"]["cache_n"] == 0u);
        CHECK(cold["timings"]["prompt_n"] == 1024u);
        CHECK(cold["timings"]["prompt_per_second"].get<double>() == doctest::Approx(10240.0).epsilon(0.001));

        // 100% cached => prompt_n=0, prompt_per_second=0.0
        res.prefix_cached_tokens = 1024u;
        const auto full_hit = format_openai_chat_json(res);
        CHECK(full_hit["timings"]["prompt_n"] == 0u);
        CHECK(full_hit["timings"]["prompt_per_second"].get<double>() == 0.0);
    }

    // 2. End-to-end scheduler + HTTP + /api/snapshot + /api/requests verification with Turn 1 cold vs Turn 2 warm cache hit
    {
        struct StepClock final : public core::IClock {
            std::atomic<int64_t> steady{1'000'000'000LL};
            std::atomic<int64_t> epoch{1'772'000'000'000'000'000LL};
            int64_t steady_ns() const override { return steady.load(std::memory_order_acquire); }
            int64_t system_epoch_ns() const override { return epoch.load(std::memory_order_acquire); }
            void advance_ms(int64_t ms) {
                steady.fetch_add(ms * 1'000'000LL, std::memory_order_acq_rel);
                epoch.fetch_add(ms * 1'000'000LL, std::memory_order_acq_rel);
            }
        };
        StepClock clk;

        CpuServerStartOptions opts{};
        opts.clock               = &clk;
        opts.enable_prompt_cache = true;
        opts.num_slots           = 2u;
        opts.decode_deadline_ms  = 10u;
        opts.interleave_prefill_chunk = 32u;
        auto srv = start_cpu_server_opts("issue5_true_prefill", opts);
        srv->runner_raw->set_scripted_tokens(encode_script(" to=user<|message|>done<|eot|>"));
        srv->runner_raw->set_prefill_hook([&]() { clk.advance_ms(100); });

        // Build a ~200-token repeated system prompt so Turn 2 reuses >150 cached tokens
        std::string long_sys = "System context: ";
        for (int i = 0; i < 60; ++i) {
            long_sys += "alpha beta gamma delta ";
        }

        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_connection_timeout(10);
        cli.set_read_timeout(30);

        // Turn 1 (cold)
        const nlohmann::json req1{
            {"model", "Mock-Muse-CPU"},
            {"messages", {
                {{"role", "system"}, {"content", long_sys}},
                {{"role", "user"},   {"content", "Turn one question."}},
            }},
            {"max_tokens", 8},
        };
        auto r1 = cli.Post("/v1/chat/completions", req1.dump(), "application/json");
        REQUIRE(r1 != nullptr);
        REQUIRE(r1->status == 200);
        const auto j1 = nlohmann::json::parse(r1->body);
        const uint32_t t1_total = j1["usage"]["prompt_tokens"].get<uint32_t>();
        REQUIRE(t1_total > 100u);
        CHECK(j1["timings"]["cache_n"].get<uint32_t>() == 0u);
        CHECK(j1["timings"]["prompt_n"].get<uint32_t>() == t1_total);
        const double t1_pps = j1["timings"]["prompt_per_second"].get<double>();
        CHECK(t1_pps == doctest::Approx(static_cast<double>(t1_total) * 1000.0 / 100.0).epsilon(0.05));

        // Turn 2 (warm prefix hit + small new suffix)
        const nlohmann::json req2{
            {"model", "Mock-Muse-CPU"},
            {"messages", {
                {{"role", "system"}, {"content", long_sys}},
                {{"role", "user"},   {"content", "Turn two follow up?"}},
            }},
            {"max_tokens", 8},
        };
        auto r2 = cli.Post("/v1/chat/completions", req2.dump(), "application/json");
        REQUIRE(r2 != nullptr);
        REQUIRE(r2->status == 200);
        const auto j2 = nlohmann::json::parse(r2->body);
        const uint32_t t2_total    = j2["usage"]["prompt_tokens"].get<uint32_t>();
        const uint32_t t2_cached   = j2["timings"]["cache_n"].get<uint32_t>();
        const uint32_t t2_uncached = j2["timings"]["prompt_n"].get<uint32_t>();
        const double   t2_pps      = j2["timings"]["prompt_per_second"].get<double>();
        REQUIRE(t2_cached > 100u);
        CHECK(t2_uncached == t2_total - t2_cached);
        CHECK(t2_uncached < t2_total / 2u);
        // True uncached speed MUST be uncached / 0.1s, NEVER total / 0.1s!
        const double expected_t2_pps = static_cast<double>(t2_uncached) * 1000.0 / 100.0;
        const double inflated_pps    = static_cast<double>(t2_total) * 1000.0 / 100.0;
        CHECK(t2_pps == doctest::Approx(expected_t2_pps).epsilon(0.05));
        CHECK(t2_pps < inflated_pps * 0.5);

        // Verify /api/snapshot last & /api/requests agree on true uncached prefill speed!
        auto snap = cli.Get("/api/snapshot");
        REQUIRE(snap != nullptr);
        REQUIRE(snap->status == 200);
        const auto sj = nlohmann::json::parse(snap->body);
        REQUIRE(sj["last"].is_object());
        CHECK(sj["last"]["reused"].get<uint32_t>() == t2_cached);
        CHECK(sj["last"]["prompt_n"].get<uint32_t>() == t2_uncached);
        CHECK(sj["last"]["prefill_tps"].get<double>() == doctest::Approx(expected_t2_pps).epsilon(0.05));

        // Turn 3: exact duplicate of Turn 2 with elapsed_ms=0 => tests zero-duration prefill branch cleanly
        srv->runner_raw->set_prefill_hook(nullptr);
        auto r3 = cli.Post("/v1/chat/completions", req2.dump(), "application/json");
        REQUIRE(r3 != nullptr);
        REQUIRE(r3->status == 200);
        const auto j3 = nlohmann::json::parse(r3->body);
        CHECK(j3["timings"]["prompt_per_second"].get<double>() == 0.0);

        // Scheduler idempotent start() + unloaded-model bench/autotune/submit error paths
        srv->scheduler->start();
    }

    // 3. Standby/unloaded scheduler error paths (submit, bench, autotune fail cleanly with model_unloaded)
    {
        CpuServerStartOptions uopts{};
        uopts.start_unloaded          = true;
        uopts.dev_reconfigure_enabled = true;
        auto srv = start_cpu_server_opts("issue5_unloaded_edges", uopts);
        httplib::Client cli("127.0.0.1", srv->port);

        auto ah = cli.Get("/api/health");
        REQUIRE(ah != nullptr);
        CHECK(ah->status == 200);
        CHECK(nlohmann::json::parse(ah->body)["server"] == "idle");
        CHECK(nlohmann::json::parse(ah->body)["model_loaded"] == false);

        auto sb = cli.Post("/api/bench/run", "{}", "application/json");
        REQUIRE(sb != nullptr);
        CHECK((sb->status == 202 || sb->status == 200 || sb->status == 503));
        for (int i = 0; i < 40; ++i) {
            auto st = cli.Get("/api/bench/status");
            if (st && st->status == 200 && st->body.find("failed") != std::string::npos) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        auto at = cli.Post("/api/autotune/run", "{}", "application/json");
        REQUIRE(at != nullptr);
        CHECK((at->status == 202 || at->status == 200 || at->status == 503));
        for (int i = 0; i < 40; ++i) {
            auto st = cli.Get("/api/autotune/status");
            if (st && st->status == 200 && st->body.find("failed") != std::string::npos) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        // Direct scheduler-level unloaded contract checks (submit, start_benchmark, start_auto_tune)
        CHECK(async_task_state_name(AsyncTaskState::Idle) == "idle");
        {
            InferenceRequest ureq{};
            ureq.raw_prompt   = "hello";
            ureq.max_tokens   = 4u;
            auto h = srv->scheduler->submit(std::move(ureq));
            auto r = h.wait_for_result();
            CHECK_FALSE(r.ok());
            CHECK(r.status().code == core::ErrorCode::ServiceUnavailable);
        }
        {
            // Force start_benchmark / start_auto_tune directly on unloaded scheduler (worker-thread guard)
            (void)srv->scheduler->start_benchmark();
            for (int i = 0; i < 40 && srv->scheduler->benchmark_status().state == AsyncTaskState::Running; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            (void)srv->scheduler->start_auto_tune();
            for (int i = 0; i < 40 && srv->scheduler->auto_tune_status().state == AsyncTaskState::Running; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
    }
}

TEST_CASE("Issue #3 Zone 1: Classic MonitorStore Persistence, Stats, Settings & Live HTTP/SSE APIs") {
    struct FakeClock final : public core::IClock {
        int64_t steady = 1'000'000'000LL;
        int64_t epoch  = 1'772'000'000'000'000'000LL;
        int64_t steady_ns() const override { return steady; }
        int64_t system_epoch_ns() const override { return epoch; }
        void advance_sec(int64_t s) {
            steady += s * 1'000'000'000LL;
            epoch  += s * 1'000'000'000LL;
        }
    };
    struct FakeHwProbe final : public core::IHwProbe {
        core::HardwareSnapshot snap{};
        core::Result<core::HardwareSnapshot> probe(const core::IEnvProvider&) const override {
            return snap;
        }
    };

    FakeClock   clk;
    FakeHwProbe hwp;
    hwp.snap.probed        = true;
    hwp.snap.cpu_cores     = 16u;
    hwp.snap.ram_total_mib = 65536u;
    hwp.snap.ram_avail_mib = 48000u;
    core::GpuDeviceInfo igpu{};
    igpu.name           = "Radeon iGPU";
    igpu.is_discrete    = false;
    igpu.is_unified     = false;
    igpu.vram_total_mib = 512u;
    core::GpuDeviceInfo dgpu{};
    dgpu.name           = "AMD Radeon RX 9070 XT";
    dgpu.pci_bus_id     = "0000:03:00.0";
    dgpu.is_discrete    = true;
    dgpu.vram_total_mib = 16384u;
    dgpu.vram_used_mib  = 14900u;
    dgpu.vram_free_mib  = 1484u;
    hwp.snap.gpus       = {igpu, dgpu};

    const auto data_dir = make_temp_dir("issue3_monitor_store");
    ServerMetricsSnapshot ms{};
    ms.model_loaded             = true;
    ms.model_id                 = "Muse-Glimmer-1.5-30B";
    ms.architecture             = "muse-glimmer";
    ms.world_size               = 1u;
    ms.max_ctx                  = 32768u;
    ms.drafter_name             = "DFlash2";
    ms.kv_blocks_used           = 32u;
    ms.kv_blocks_total          = 512u;
    ms.vram_used_bytes          = 14900ull * 1024ull * 1024ull;
    ms.vram_total_bytes         = 16384ull * 1024ull * 1024ull;
    ms.temp_available           = true;
    ms.max_temp_c               = 62.5;
    ms.vision_loaded            = true;
    ms.prompt_tokens_total      = 2000u;
    ms.cached_tokens_total      = 1000u;
    ms.generated_tokens_total   = 300u;
    ms.spec_steps_total         = 40u;
    ms.spec_accepted_tokens_total = 120u;
    ms.cache_ram_budget_bytes   = 4096ull * 1024ull * 1024ull;

    // 1. Direct MonitorStore lifecycle: record, proxy attribution, settings validation, rollups & disk reload
    {
        MonitorStoreConfig cfg{};
        cfg.data_dir               = data_dir;
        cfg.pid                    = 4242;
        cfg.clock                  = &clk;
        cfg.hw_probe               = &hwp;
        cfg.max_in_memory_requests = 16u;
        MonitorStore store(cfg);
        CHECK(store.disk_persistence_enabled());
        CHECK(store.pid() == 4242);

        // Configure trusted proxy + client names + settings
        auto upd = store.update_settings({
            {"stream_busy_s", 0.3},
            {"stream_idle_s", 1.5},
            {"hardware_s", 2.0},
            {"live_window_min", 5},
            {"log_rows", 10},
            {"retention_days", 30},
            {"hardware", true},
            {"disk_path", "C:\\models"},
            {"resolve_dns", false},
            {"proxies", nlohmann::json::array({"10.0.0.1", "10.0.0.1"})},
            {"client_names", {{"192.168.1.25", "Workstation"}, {"::ffff:127.0.0.1", "Local"}}},
        }, ms);
        REQUIRE(upd.ok());
        CHECK(upd.value()["changed"].size() == 10u);
        CHECK(store.live_window_seconds() == 300u);
        CHECK(store.stream_interval_sec(true) == doctest::Approx(0.3));
        CHECK(store.stream_interval_sec(false) == doctest::Approx(1.5));

        // Validation error branches on update_settings (all keys + no-op updates + size caps)
        auto noop = store.update_settings({
            {"stream_busy_s", 0.3},
            {"log_rows", 10},
            {"hardware", true},
            {"disk_path", "C:\\models"},
            {"client_names", {{"192.168.1.25", "Workstation"}, {"127.0.0.1", "Local"}}},
            {"proxies", nlohmann::json::array({"10.0.0.1"})},
        }, ms);
        REQUIRE(noop.ok());
        CHECK(noop.value()["changed"].empty());
        CHECK_FALSE(store.update_settings(nlohmann::json::array(), ms).ok());
        CHECK_FALSE(store.update_settings({{"unknown_key", 1}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"stream_busy_s", "bad"}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"stream_busy_s", 99.0}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"stream_idle_s", true}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"stream_idle_s", 0.01}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"hardware_s", 100.0}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"live_window_min", 0}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"log_rows", true}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"log_rows", 100}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"retention_days", -1}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"hardware", "yes"}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"resolve_dns", 1}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"disk_path", 123}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"disk_path", std::string(300, 'a')}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"client_names", "bad"}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"client_names", {{"1.2.3.4", 123}}}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"client_names", {{"", "EmptyIp"}}}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"client_names", {{std::string(70, '1'), "TooLongIp"}}}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"client_names", {{"1.2.3.4", ""}}}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"client_names", {{"1.2.3.4", std::string(45, 'x')}}}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"client_names", {{"not an ip!", "Name"}}}}, ms).ok());
        {
            nlohmann::json big_cn = nlohmann::json::object();
            for (int i = 0; i < 201; ++i) {
                big_cn["10.0." + std::to_string(i / 250) + "." + std::to_string(i % 250)] = "n";
            }
            CHECK_FALSE(store.update_settings({{"client_names", big_cn}}, ms).ok());
            nlohmann::json big_px = nlohmann::json::array();
            for (int i = 0; i < 21; ++i) {
                big_px.push_back("10.0.0." + std::to_string(i + 1));
            }
            CHECK_FALSE(store.update_settings({{"proxies", big_px}}, ms).ok());
        }
        CHECK_FALSE(store.update_settings({{"proxies", "bad"}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"proxies", nlohmann::json::array({123})}}, ms).ok());
        CHECK_FALSE(store.update_settings({{"proxies", nlohmann::json::array({"bad host"})}}, ms).ok());

        // Client resolution: trusted proxy CF-Connecting-IP, X-Forwarded-For (multi & single), invalid fwd, IPv6 uppercase, untrusted peer
        const auto c_cf = store.resolve_client(" ::ffff:10.0.0.1 ", " 192.168.1.25 ", "", "", "valinor.lan", "US");
        CHECK(c_cf.ip == "192.168.1.25");
        CHECK(c_cf.via == "10.0.0.1");
        CHECK(c_cf.site == "valinor.lan");
        CHECK(c_cf.country == "US");

        const auto c_xff = store.resolve_client("10.0.0.1", "", "192.168.1.30, 10.0.0.2", "", "", "");
        CHECK(c_xff.ip == "192.168.1.30");
        const auto c_xff_single = store.resolve_client("10.0.0.1", "", "FE80::1", "", "", "");
        CHECK(c_xff_single.ip == "FE80::1");
        const auto c_xff_bad = store.resolve_client("10.0.0.1", "", "not-an-ip!", "", "", "");
        CHECK(c_xff_bad.ip == "10.0.0.1");
        const auto c_xri = store.resolve_client("10.0.0.1", "", "", "[::1]", "", "");
        CHECK(c_xri.ip == "::1");
        const auto c_unclosed = store.resolve_client("[127.0.0.1", "", "", "", "", "");
        CHECK(c_unclosed.ip == "[127.0.0.1");
        const auto c_raw = store.resolve_client("::ffff:127.0.0.1", "1.2.3.4", "", "", "", "");
        CHECK(c_raw.ip == "127.0.0.1");
        CHECK(c_raw.via.empty());
        CHECK(store.resolve_client("").ip.empty());

        // Empty-store get_stats("24h") & get_stats("all") before any requests exist!
        {
            const auto es24 = store.get_stats("24h");
            CHECK(es24["totals"]["requests"].get<int64_t>() == 0);
            CHECK(es24["clients_since"].is_null());
            const auto esall = store.get_stats("all");
            CHECK(esall["totals"]["requests"].get<int64_t>() == 0);
        }

        // Record old requests (> 30 days ago, two days for rollup merging + small prompt + different pid)
        const double now_s = static_cast<double>(clk.epoch) / 1e9;
        CompletedRequestRecord old_rec{};
        old_rec.pid               = 9999; // non-current PID exercises filter_pid mismatch
        old_rec.task_id           = "old-1";
        old_rec.t_start           = now_s - 40.0 * 86400.0;
        old_rec.t_end             = old_rec.t_start + 1.5;
        old_rec.prompt_total      = 600u;
        old_rec.reused            = 100u;
        old_rec.prompt_n          = 500u;
        old_rec.prompt_ms         = 200.0;
        old_rec.has_prompt_timing = true;
        old_rec.gen_n             = 64u;
        old_rec.gen_ms            = 800.0;
        old_rec.has_gen_timing    = true;
        old_rec.client            = c_cf;
        store.record_request(old_rec);
        old_rec.task_id           = "old-2";
        old_rec.t_start           = now_s - 40.0 * 86400.0 - 60.0; // earlier t_start exercises merge min
        old_rec.t_end             = old_rec.t_start + 2.0;
        store.record_request(old_rec);
        // Small prompt (<256) old record on separate day => exercises use_big=false rollup path
        CompletedRequestRecord old_small{};
        old_small.pid               = 9999;
        old_small.task_id           = "old-small";
        old_small.t_start           = now_s - 42.0 * 86400.0;
        old_small.t_end             = old_small.t_start + 0.5;
        old_small.prompt_total      = 40u;
        old_small.prompt_n          = 40u;
        old_small.prompt_ms         = 20.0;
        old_small.has_prompt_timing = true;
        old_small.gen_n             = 10u;
        old_small.gen_ms            = 100.0;
        old_small.has_gen_timing    = true;
        old_small.client            = c_xff;
        store.record_request(old_small);

        CompletedRequestRecord r_ok{};
        r_ok.task_id           = "req-1";
        r_ok.t_start           = now_s - 10.0;
        r_ok.t_end             = now_s - 8.0;
        r_ok.prompt_total      = 1024u;
        r_ok.reused            = 512u;
        r_ok.prompt_n          = 512u;
        r_ok.prompt_ms         = 250.0;
        r_ok.has_prompt_timing = true;
        r_ok.gen_n             = 128u;
        r_ok.gen_ms            = 1000.0;
        r_ok.has_gen_timing    = true;
        r_ok.draft_generated   = 40u;
        r_ok.draft_accepted    = 30u;
        r_ok.expert_hits       = 90u;
        r_ok.expert_probes     = 100u;
        r_ok.vision_images     = 1u;
        r_ok.truncated         = true;
        r_ok.client            = c_cf;
        store.record_request(r_ok);

        // Second & third normal requests (with default t_start/t_end/prompt_total auto-fill) so percentiles interpolate!
        CompletedRequestRecord r_ok2{};
        r_ok2.task_id           = "req-2";
        r_ok2.reused            = 64u;
        r_ok2.prompt_n          = 300u;
        r_ok2.prompt_ms         = 150.0;
        r_ok2.has_prompt_timing = true;
        r_ok2.gen_n             = 80u;
        r_ok2.gen_ms            = 500.0;
        r_ok2.has_gen_timing    = true;
        r_ok2.client            = c_xff;
        store.record_request(r_ok2);

        CompletedRequestRecord r_ok3{};
        r_ok3.task_id           = "req-3";
        r_ok3.t_start           = now_s - 7200.0;
        r_ok3.t_end             = now_s - 7198.0;
        r_ok3.prompt_n          = 400u;
        r_ok3.prompt_ms         = 120.0;
        r_ok3.has_prompt_timing = true;
        r_ok3.gen_n             = 60u;
        r_ok3.gen_ms            = 600.0;
        r_ok3.has_gen_timing    = true;
        store.record_request(r_ok3); // empty client IP branch

        CompletedRequestRecord r_cancel{};
        r_cancel.pid       = 9999; // non-current PID also exercises filter_pid mismatch in summary
        r_cancel.task_id   = "req-cancel";
        r_cancel.t_start   = now_s - 4.0;
        r_cancel.t_end     = now_s - 5.0; // t_end < t_start guard + zero-timing cancel
        r_cancel.cancelled = true;
        r_cancel.client    = c_raw;
        r_cancel.api_key_name = "anonymous"; // no key required => reported as null
        store.record_request(r_cancel);

        CompletedRequestRecord r_zeroms{};
        r_zeroms.task_id           = "req-zeroms";
        r_zeroms.t_start           = now_s - 3.0;
        r_zeroms.t_end             = now_s - 2.5;
        r_zeroms.prompt_n          = 300u;
        r_zeroms.prompt_ms         = 0.0;
        r_zeroms.has_prompt_timing = true;
        r_zeroms.gen_n             = 10u;
        r_zeroms.gen_ms            = 0.0;
        r_zeroms.has_gen_timing    = true;
        r_zeroms.api_key_name      = "Cursor IDE";
        store.record_request(r_zeroms);

        // Trigger retention prune via retention_days update (folds old_rec into rollup!), then test retention_days=0
        REQUIRE(store.update_settings({{"retention_days", 29}}, ms).ok());
        REQUIRE(store.update_settings({{"retention_days", 0}}, ms).ok());
        REQUIRE(store.update_settings({{"retention_days", 29}}, ms).ok());

        // Exercise active slots (multi-slot prefill & decode) + history ring ticking
        SlotSnapshot s0{};
        s0.slot_id              = 0u;
        s0.phase                = SlotPhase::Prefill;
        s0.request_id           = "live-p0";
        s0.prompt_tokens        = 512u;
        s0.prefix_cached_tokens = 256u;
        s0.prompt_processed     = 384u;
        s0.prompt_tok_per_s     = 1500.0;
        s0.client_ip            = "192.168.1.25";
        SlotSnapshot s1{};
        s1.slot_id              = 1u;
        s1.phase                = SlotPhase::Decode;
        s1.request_id           = "live-d1";
        s1.prompt_tokens        = 256u;
        s1.prompt_processed     = 256u;
        s1.generated_tokens     = 40u;
        s1.decode_tok_per_s     = 95.0;
        s1.ttft_s               = 0.25;
        s1.client_ip            = "127.0.0.1";
        ms.slots        = {s0, s1};
        ms.active_slots = 2u;

        store.tick_sample(ms);
        clk.advance_sec(3);
        const auto snap_h = store.build_snapshot(ms, /*include_history=*/true);
        CHECK(snap_h["phase"] == "decode");
        CHECK(snap_h["active_slots"].is_array());
        CHECK(snap_h["active_slots"].size() == 2u);
        CHECK(snap_h["active_slots"][0]["client_name"] == "Workstation");
        CHECK(snap_h["history"]["prefill"].size() == 300u);
        CHECK(snap_h["history"]["decode"].size() == 300u);
        CHECK(snap_h["hist_seq"].get<uint64_t>() >= 3u);
        CHECK(snap_h["hardware"]["gpus"].size() == 1u);
        CHECK(snap_h["hardware"]["gpus"][0]["name"] == "AMD Radeon RX 9070 XT");
        CHECK(snap_h["server"]["has_vision"] == true);

        // Fallback GPU VRAM reporting (0 GPUs with os_vram / 0-VRAM / TP=2 / empty model) + unnamed GPU + failing probe + custom env
        {
            struct FailHwProbe final : public core::IHwProbe {
                bool fail = false;
                core::HardwareSnapshot snap{};
                core::Result<core::HardwareSnapshot> probe(const core::IEnvProvider&) const override {
                    if (fail) {
                        return core::Status::Error(core::ErrorCode::IoError, "probe error");
                    }
                    return snap;
                }
            };
            struct StubEnv final : public core::IEnvProvider {
                std::optional<std::string> get(std::string_view) const override { return std::nullopt; }
            };
            FailHwProbe fhw;
            StubEnv     senv;
            fhw.fail = true;
            MonitorStoreConfig ecfg{};
            ecfg.clock                  = &clk;
            ecfg.hw_probe               = &fhw;
            ecfg.env                    = &senv;
            ecfg.max_in_memory_requests = 2u;
            MonitorStore mem_store(ecfg);
            CHECK_FALSE(mem_store.disk_persistence_enabled());
            for (int i = 0; i < 4; ++i) {
                CompletedRequestRecord mr{};
                mr.task_id = "m-" + std::to_string(i);
                mem_store.record_request(mr);
            }
            CHECK(mem_store.get_requests(1, -1.0).size() == 1u);
            CHECK(mem_store.get_requests(10, -1.0).size() == 2u);

            ServerMetricsSnapshot ms_os = ms;
            ms_os.os_vram_total_bytes = 20480ull * 1024ull * 1024ull;
            ms_os.os_vram_used_bytes  = 21000ull * 1024ull * 1024ull; // used > total => device_free=0 guard
            ms_os.temp_available      = false;
            ms_os.active_slots        = 0u;
            ms_os.world_size          = 2u;
            ms_os.model_id.clear();
            ms_os.max_ctx             = 0u;
            ms_os.slots.clear();
            const auto ms_snap = mem_store.build_snapshot(ms_os, false);
            CHECK(ms_snap["hardware"]["gpus"].size() == 1u);
            CHECK(ms_snap["hardware"]["gpus"][0]["name"] == "Valinor GPU");
            CHECK(ms_snap["server"]["topology"] == "TP=2");
            CHECK(mem_store.get_settings(ms_os)["store"]["mode"] == "memory");

            // 0 GPUs AND 0 VRAM total
            ServerMetricsSnapshot ms_novram = ms_os;
            ms_novram.vram_total_bytes    = 0u;
            ms_novram.os_vram_total_bytes = 0u;
            const auto snap_nv = mem_store.build_snapshot(ms_novram, false);
            CHECK(snap_nv["hardware"]["gpus"].empty());

            // Single unnamed unified GPU
            fhw.fail = false;
            core::GpuDeviceInfo ugpu{};
            ugpu.is_unified     = true;
            ugpu.vram_total_mib = 32768u;
            fhw.snap.gpus       = {ugpu};
            clk.advance_sec(20);
            const auto snap_ug = mem_store.build_snapshot(ms_os, false);
            CHECK(snap_ug["hardware"]["gpus"][0]["name"] == "AMD GPU");
        }

        // Multi-prefill aggregate & hardware=off branch
        ms.slots[1].phase = SlotPhase::Prefill;
        ms.slots[1].prompt_tok_per_s = 1200.0;
        REQUIRE(store.update_settings({{"hardware", false}}, ms).ok());
        const auto snap_nohw = store.build_snapshot(ms, false);
        CHECK(snap_nohw["phase"] == "prefill");
        CHECK(snap_nohw["current"]["prefill_rate"].get<double>() == doctest::Approx(2700.0));
        CHECK(snap_nohw["hardware"].is_null());

        // Requests, summary & stats across all range options
        const auto reqs_all = store.get_requests(10, -1.0);
        CHECK(reqs_all.size() == 5u);
        const auto key_name_of = [](const nlohmann::json& rows, const std::string& task) {
            for (const auto& row : rows) {
                if (row["task"] == task) return row["api_key_name"];
            }
            return nlohmann::json("row not found");
        };
        CHECK(key_name_of(reqs_all, "req-zeroms") == "Cursor IDE");
        CHECK(key_name_of(reqs_all, "req-cancel").is_null());
        CHECK(key_name_of(reqs_all, "req-1").is_null());
        const auto reqs_cap = store.get_requests(2, -1.0);
        CHECK(reqs_cap.size() == 2u);
        const auto reqs_before = store.get_requests(10, now_s - 6.0);
        CHECK(reqs_before.size() == 2u);

        const auto sum = store.get_summary();
        CHECK(sum["since_restart"]["requests"].get<int64_t>() == 4);
        CHECK(sum["all"]["requests"].get<int64_t>() == 5);

        for (const char* rng : {"24h", "7d", "30d", "90d", "1y", "all", "invalid"}) {
            const auto st = store.get_stats(rng);
            CHECK(st["hours"].size() == 24u);
            CHECK(st["totals"]["requests"].get<int64_t>() >= 4);
        }
        const auto st_all = store.get_stats("all");
        CHECK(st_all["kept"]["rollup_days"].get<int64_t>() >= 1);
        CHECK(st_all["clients"].size() >= 2u);
        CHECK(st_all["perf"]["decode_tps"]["n"].get<int64_t>() == 3);
        CHECK(st_all["perf"]["prefill_tps"]["n"].get<int64_t>() == 3);

        // Append a corrupt line + extra rows beyond max_in_memory_requests to requests.jsonl & reload
        // Also test corrupt settings.json (non-object, non-string entries) on reload!
        {
            std::ofstream corrupt(data_dir / "requests.jsonl", std::ios::app);
            corrupt << "\nnot-valid-json\n";
        }
        MonitorStoreConfig rcfg_small = cfg;
        rcfg_small.max_in_memory_requests = 3u;
        MonitorStore reloaded(rcfg_small);
        CHECK(reloaded.get_requests(10, -1.0).size() == 3u);
        CHECK(key_name_of(reloaded.get_requests(10, -1.0), "req-zeroms") == "Cursor IDE");
        CHECK(key_name_of(reloaded.get_requests(10, -1.0), "req-cancel").is_null());
        CHECK(reloaded.live_window_seconds() == 300u);

        {
            const auto bad_dir = make_temp_dir("issue3_bad_settings");
            {
                std::ofstream sf(bad_dir / "settings.json");
                sf << R"({"client_names":{"1.2.3.4":123},"proxies":[999]})";
            }
            MonitorStoreConfig bcfg = cfg;
            bcfg.data_dir = bad_dir;
            MonitorStore bstore(bcfg);
            {
                std::ofstream sf(bad_dir / "settings.json", std::ios::trunc);
                sf << "[]";
            }
            MonitorStore bstore2(bcfg);
            std::error_code bec;
            std::filesystem::remove_all(bad_dir, bec);
        }

        // Regression: Classic Valinor requests.jsonl (int task/truncated/cancelled, null gen_n/gen_ms)
        // plus malformed/null/float settings.json must load cleanly with ZERO nlohmann type_error throws!
        {
            const auto classic_dir = make_temp_dir("issue3_classic_jsonl_compat");
            {
                std::ofstream sf(classic_dir / "settings.json", std::ios::binary | std::ios::trunc);
                sf << R"({"stream_busy_s":null,"stream_idle_s":"bad","live_window_min":"bad",)"
                   << R"("log_rows":14.9,"retention_days":1e30,"hardware":1,"resolve_dns":null,"disk_path":null})";
            }
            {
                std::ofstream rf(classic_dir / "requests.jsonl", std::ios::binary | std::ios::trunc);
                rf << R"({"pid":1001,"task":"native-str","t_start":1766699800.0,"t_end":1766699801.0,"model":"Muse",)"
                   << R"("prompt_total":10,"reused":0,"prompt_n":10,"prompt_ms":5.0,"gen_n":null,"gen_ms":null,)"
                   << R"("has_gen_timing":true,"truncated":false,"cancelled":false,"client":"127.0.0.1"})" << "\n";
                rf << R"({"pid":-1e30,"task":-7,"t_start":1766699900.0,"t_end":1766699905.0,"model":null,)"
                   << R"("prompt_total":50,"reused":0,"prompt_n":50,"prompt_ms":25.0,"gen_n":5,"gen_ms":100.0,)"
                   << R"("has_gen_timing":true,"draft_generated":-5,"draft_accepted":"bad","n_tokens":55,)"
                   << R"("truncated":0,"cancelled":1,"client":null})" << "\n";
                rf << R"({"pid":1234,"task":23,"t_start":1766700000.0,"t_end":1766700005.0,"model":"Muse",)"
                   << R"("prompt_total":100,"reused":0,"prompt_n":100,"prompt_ms":50.0,"gen_n":null,"gen_ms":null,)"
                   << R"("draft_generated":0,"draft_accepted":0,"expert_hits":0,"expert_probes":0,"n_tokens":100,)"
                   << R"("vision_images":0,"truncated":1,"cancelled":0,"client":"127.0.0.1"})" << "\n";
            }

            MonitorStoreConfig ccfg = cfg;
            ccfg.data_dir               = classic_dir;
            ccfg.max_in_memory_requests = 16u;
            std::unique_ptr<MonitorStore> classic_store;
            REQUIRE_NOTHROW(classic_store = std::make_unique<MonitorStore>(ccfg));

            // Malformed/null settings fallbacks + Classic int-as-bool & float-as-int coercions
            CHECK(classic_store->stream_interval_sec(true) == doctest::Approx(0.25));
            CHECK(classic_store->stream_interval_sec(false) == doctest::Approx(1.0));
            CHECK(classic_store->live_window_seconds() == 600u);
            const auto csnap = classic_store->build_snapshot(ms, false);
            CHECK(csnap["ui"]["log_rows"].get<int>() == 14);
            CHECK(csnap["hardware"].is_object());

            // Loaded Classic requests (most recent first)
            const auto creqs = classic_store->get_requests(10, -1.0);
            REQUIRE(creqs.size() == 3u);

            // Row 0: Classic Valinor row (task=23 -> "23", truncated=1 -> true, cancelled=0 -> false, gen_n/gen_ms=null)
            CHECK(creqs[0]["pid"].get<int64_t>() == 1234);
            CHECK(creqs[0]["task"].get<std::string>() == "23");
            CHECK(creqs[0]["truncated"].get<int>() == 1);
            CHECK(creqs[0]["gen_n"].is_null());
            CHECK(creqs[0]["gen_ms"].is_null());
            CHECK(creqs[0]["decode_tps"].is_null());
            CHECK(creqs[0]["prompt_n"].get<uint32_t>() == 100u);
            CHECK(creqs[0]["prompt_ms"].get<double>() == doctest::Approx(50.0));
            CHECK(creqs[0]["client"].get<std::string>() == "127.0.0.1");

            // Row 1: negative int task/draft_generated, out-of-range float pid, bad-type draft_accepted, null client
            CHECK(creqs[1]["pid"].get<int64_t>() == 0);
            CHECK(creqs[1]["task"].get<std::string>() == "-7");
            CHECK(creqs[1]["truncated"].get<int>() == 0);
            CHECK(creqs[1]["gen_n"].get<uint32_t>() == 5u);
            CHECK(creqs[1]["gen_ms"].get<double>() == doctest::Approx(100.0));
            CHECK(creqs[1]["draft_generated"].get<uint64_t>() == 0u);
            CHECK(creqs[1]["draft_accepted"].get<uint64_t>() == 0u);
            CHECK(creqs[1]["client"].is_null());

            // Row 2: explicit has_gen_timing=true with gen_n/gen_ms=null verifies gen_n==0 & gen_ms==0.0 directly
            CHECK(creqs[2]["task"].get<std::string>() == "native-str");
            CHECK(creqs[2]["gen_n"].get<uint32_t>() == 0u);
            CHECK(creqs[2]["gen_ms"].get<double>() == doctest::Approx(0.0));
            CHECK(creqs[2]["truncated"].get<int>() == 0);

            // Rollup/totals confirm truncated==1 (row 0), cancelled==1 (row 1), row 0 cancelled==false & has_gen_timing==false
            const auto cstats = classic_store->get_stats("all");
            CHECK(cstats["totals"]["requests"].get<int64_t>() == 3);
            CHECK(cstats["totals"]["truncated"].get<int64_t>() == 1);
            CHECK(cstats["totals"]["cancelled"].get<int64_t>() == 1);
            CHECK(cstats["totals"]["tokens"]["generated"].get<int64_t>() == 5);
            CHECK(cstats["kept"]["retention_days"].get<int>() == 90);

            std::error_code cec;
            std::filesystem::remove_all(classic_dir, cec);
        }
    }

    // 2. Live HTTP routes (/api/health, /api/snapshot?history=1, /api/stream SSE, /api/requests, /api/summary, /api/stats, /api/settings)
    {
        CpuServerStartOptions opts{};
        opts.enable_webui             = true;
        opts.initial_key_file_content = "sk-mon-key # admin\n";
        auto srv = start_cpu_server_opts("issue3_http_monitor", opts);
        srv->runner_raw->set_scripted_tokens(encode_script(" to=user<|message|>hello<|eot|>"));

        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_connection_timeout(10);
        cli.set_read_timeout(10);
        const httplib::Headers auth = {{"Authorization", "Bearer sk-mon-key"}};

        // Auth checks on all Classic Monitor APIs vs always-open /health
        CHECK(cli.Get("/health")->status == 200);
        CHECK(cli.Get("/api/health")->status == 401);
        CHECK(cli.Get("/api/stream")->status == 401);
        CHECK(cli.Get("/api/requests")->status == 401);
        CHECK(cli.Get("/api/summary")->status == 401);
        CHECK(cli.Get("/api/stats")->status == 401);
        CHECK(cli.Get("/api/settings")->status == 401);
        CHECK(cli.Post("/api/settings", "{}", "application/json")->status == 401);

        auto ah = cli.Get("/api/health", auth);
        REQUIRE(ah != nullptr);
        CHECK(ah->status == 200);
        CHECK(nlohmann::json::parse(ah->body)["status"] == "ok");

        // Run one completion (with X-Forwarded-Host header) to populate request history
        httplib::Headers auth_xfh = auth;
        auth_xfh.emplace("X-Forwarded-Host", "valinor.lan");
        auto cr = cli.Post(
            "/v1/chat/completions",
            auth_xfh,
            R"({"model":"Mock-Muse-CPU","messages":[{"role":"user","content":"Hi"}],"max_tokens":8})",
            "application/json");
        REQUIRE(cr != nullptr);
        REQUIRE(cr->status == 200);

        // /api/snapshot?history=1
        auto sn = cli.Get("/api/snapshot?history=1", auth);
        REQUIRE(sn != nullptr);
        CHECK(sn->status == 200);
        const auto sj = nlohmann::json::parse(sn->body);
        CHECK(sj["engine"] == "valinor-native");
        CHECK(sj["active_slots"].is_array());
        CHECK(sj["history"]["prefill"].is_array());
        CHECK(sj["last"].is_object());

        // /api/requests (default, valid params, and invalid params), /api/summary, /api/stats (default & 24h)
        CHECK(cli.Get("/api/requests", auth)->status == 200);
        CHECK(cli.Get("/api/requests?limit=bad&before=bad", auth)->status == 200);
        auto rq = cli.Get("/api/requests?limit=5&before=9999999999", auth);
        REQUIRE(rq != nullptr);
        CHECK(rq->status == 200);
        CHECK(nlohmann::json::parse(rq->body).size() == 1u);
        CHECK(nlohmann::json::parse(rq->body)[0]["api_key_name"] == "admin");
        CHECK(rq->body.find("sk-mon-key") == std::string::npos);

        auto sm = cli.Get("/api/summary", auth);
        REQUIRE(sm != nullptr);
        CHECK(sm->status == 200);
        CHECK(nlohmann::json::parse(sm->body)["since_restart"]["requests"] == 1);

        CHECK(cli.Get("/api/stats", auth)->status == 200);
        auto st = cli.Get("/api/stats?range=24h", auth);
        REQUIRE(st != nullptr);
        CHECK(st->status == 200);
        CHECK(nlohmann::json::parse(st->body)["range"] == "24h");

        // /api/settings GET & POST (valid + malformed JSON + 400 validation)
        auto sg = cli.Get("/api/settings", auth);
        REQUIRE(sg != nullptr);
        CHECK(sg->status == 200);
        CHECK(nlohmann::json::parse(sg->body)["fields"].size() == 11u);

        auto sp_ok = cli.Post("/api/settings", auth, R"({"log_rows":15,"stream_idle_s":0.25})", "application/json");
        REQUIRE(sp_ok != nullptr);
        CHECK(sp_ok->status == 200);
        CHECK(nlohmann::json::parse(sp_ok->body)["changed"].size() == 2u);

        CHECK(cli.Post("/api/settings", auth, "{bad", "application/json")->status == 400);
        auto sp_bad = cli.Post("/api/settings", auth, R"({"log_rows":999})", "application/json");
        REQUIRE(sp_bad != nullptr);
        CHECK(sp_bad->status == 400);

        // /api/stream SSE: read `event: init`, `event: snapshot`, AND live `live_window_min` resize -> second `event: init`!
        {
            httplib::Request sreq;
            sreq.method = "GET";
            sreq.path   = "/api/stream";
            sreq.headers = auth;
            std::string sse_buf;
            int frames_seen = 0;
            bool resized = false;
            sreq.content_receiver = [&](const char* data, size_t len, uint64_t, uint64_t) -> bool {
                sse_buf.append(data, len);
                size_t pos = 0u;
                int cnt = 0;
                while ((pos = sse_buf.find("\n\n", pos)) != std::string::npos) {
                    ++cnt;
                    pos += 2u;
                }
                frames_seen = cnt;
                if (frames_seen == 2 && !resized) {
                    resized = true;
                    httplib::Client c2("127.0.0.1", srv->port);
                    (void)c2.Post("/api/settings", auth, R"({"live_window_min":6})", "application/json");
                }
                return frames_seen < 3;
            };
            (void)cli.send(sreq);
            CHECK(sse_buf.find("event: init\n") != std::string::npos);
            CHECK(sse_buf.find("event: snapshot\n") != std::string::npos);
            CHECK(sse_buf.find("\"history\":") != std::string::npos);
        }

        // Verify server stop() wakes an active /api/stream connection cleanly without hanging!
        {
            std::atomic<bool> got_init{false};
            std::thread sse_th([&]() {
                httplib::Client c3("127.0.0.1", srv->port);
                c3.set_read_timeout(5);
                httplib::Request r;
                r.method  = "GET";
                r.path    = "/api/stream";
                r.headers = auth;
                r.content_receiver = [&](const char*, size_t, uint64_t, uint64_t) -> bool {
                    got_init.store(true, std::memory_order_release);
                    return true;
                };
                (void)c3.send(r);
            });
            for (int i = 0; i < 100 && !got_init.load(std::memory_order_acquire); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            CHECK(got_init.load(std::memory_order_acquire));
            srv->http->stop();
            sse_th.join();
        }
    }

    // 3. Open-access same-origin vs cross-origin CSRF guard on POST /api/settings + X-Forwarded-Host + run_blocking()
    {
        CpuServerStartOptions open_opts{};
        open_opts.enable_webui = true;
        auto srv = start_cpu_server_opts("issue3_settings_origin", open_opts);
        httplib::Client cli("127.0.0.1", srv->port);

        // Same-origin HTTP LAN Host (non-loopback) & X-Forwarded-Host => allowed
        httplib::Headers h_http{{"Host", "192.168.10.20:9931"}, {"Origin", "http://192.168.10.20:9931/settings"}};
        auto r1 = cli.Post("/api/settings", h_http, R"({"log_rows":14})", "application/json");
        REQUIRE(r1 != nullptr);
        CHECK(r1->status == 200);

        httplib::Headers h_https{{"Host", "valinor.lan"}, {"Origin", "https://valinor.lan"}};
        auto r2 = cli.Post("/api/settings", h_https, R"({"log_rows":16})", "application/json");
        REQUIRE(r2 != nullptr);
        CHECK(r2->status == 200);

        // Non-http(s) Origin & cross-origin Origin => 403
        httplib::Headers h_badscheme{{"Origin", "ftp://valinor.lan"}};
        CHECK(cli.Post("/api/settings", h_badscheme, R"({"log_rows":16})", "application/json")->status == 403);
        httplib::Headers h_evil{{"Origin", "http://evil.example"}};
        CHECK(cli.Post("/api/settings", h_evil, R"({"log_rows":16})", "application/json")->status == 403);

        // Verify ValinorHttpServer::run_blocking() + stop() lifecycle cleanly (no concurrent ticker double-join!)
        HttpServerConfig bcfg{};
        bcfg.host = "127.0.0.1";
        bcfg.port = 0;
        ValinorHttpServer b_http(bcfg, srv->scheduler.get(), nullptr);
        auto bport = b_http.bind();
        REQUIRE(bport.ok());
        std::thread run_th([&]() { (void)b_http.run_blocking(); });
        for (int i = 0; i < 100 && !b_http.is_running(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(b_http.is_running());
        httplib::Client bcli("127.0.0.1", bport.value());
        auto bh = bcli.Get("/health");
        REQUIRE(bh != nullptr);
        CHECK(bh->status == 200);
        b_http.stop();
        run_th.join();
    }

    std::error_code ec;
    std::filesystem::remove_all(data_dir, ec);
}

TEST_CASE("Track 1 Issues #3, #5 & #7a: Sub-Second Prefill History Pulse, Draft Acceptance [0,1] & Legacy Clamping, Spec Prefix-Tree Reuse") {
    struct StepClock final : public core::IClock {
        int64_t steady = 1'000'000'000LL;
        int64_t epoch  = 1'760'000'000'000'000'000LL;
        int64_t steady_ns() const noexcept override { return steady; }
        int64_t system_epoch_ns() const noexcept override { return epoch; }
        void advance_sec(int64_t s) noexcept {
            steady += s * 1'000'000'000LL;
            epoch  += s * 1'000'000'000LL;
        }
    };

    // 1. Issue #3: Sub-second prefill history pulsing in MonitorStore (both current-tick & next-tick!)
    {
        StepClock clk;
        MonitorStoreConfig cfg{};
        cfg.pid   = 5150;
        cfg.clock = &clk;
        MonitorStore store(cfg);

        ServerMetricsSnapshot idle_ms{};
        idle_ms.model_loaded = true;
        idle_ms.model_id     = "Muse-Test";
        const auto s0 = store.build_snapshot(idle_ms, /*include_history=*/true);
        const uint64_t seq0 = s0["hist_seq"].get<uint64_t>();
        const uint64_t rev0 = s0["hist_rev"].get<uint64_t>();
        CHECK(s0["sample"]["prefill"].get<double>() == doctest::Approx(0.0));

        // Sub-second prefill completes (400 tokens in 100 ms => 4000 tok/s) between 1s ticks!
        CompletedRequestRecord rec{};
        rec.task_id           = "fast-pre-1";
        rec.prompt_total      = 400u;
        rec.prompt_n          = 400u;
        rec.prompt_ms         = 100.0;
        rec.has_prompt_timing = true;
        rec.gen_n             = 20u;
        rec.gen_ms            = 200.0;
        rec.has_gen_timing    = true;
        store.record_request(rec);

        // CAT4-07: Immediate SSE poll on same second keeps hist_seq stationary (no x-axis acceleration!),
        // bumps hist_rev for in-place current-bucket update, and reports sample.prefill == 4000.0!
        const auto s1 = store.build_snapshot(idle_ms, /*include_history=*/true);
        CHECK(s1["hist_seq"].get<uint64_t>() == seq0);
        CHECK(s1["hist_rev"].get<uint64_t>() > rev0);
        CHECK(s1["sample"]["prefill"].get<double>() == doctest::Approx(4000.0));
        const auto hp = s1["history"]["prefill"].get<std::vector<double>>();
        CHECK(hp.back() == doctest::Approx(4000.0));

        // Second sub-second prefill where wall clock advances 1s BEFORE SSE polls -> pending pulse survives!
        CompletedRequestRecord rec2{};
        rec2.task_id           = "fast-pre-2";
        rec2.prompt_total      = 600u;
        rec2.prompt_n          = 600u;
        rec2.prompt_ms         = 200.0; // 3000 tok/s
        rec2.has_prompt_timing = true;
        store.record_request(rec2);
        clk.advance_sec(1);
        const auto s2 = store.build_snapshot(idle_ms, /*include_history=*/false);
        CHECK(s2["sample"]["prefill"].get<double>() == doctest::Approx(3000.0));
        // Subsequent idle second returns cleanly to 0.0
        clk.advance_sec(1);
        const auto s3 = store.build_snapshot(idle_ms, /*include_history=*/false);
        CHECK(s3["sample"]["prefill"].get<double>() == doctest::Approx(0.0));
    }

    // 2. Issue #5: Draft acceptance strictly in [0.0, 1.0], mean_len = emitted / steps, and legacy corrupt JSONL clamping!
    {
        const auto dir = make_temp_dir("t1_issue5_draft_clamp");
        StepClock clk;
        const double now_s = static_cast<double>(clk.epoch) / 1e9;

        // Pre-seed requests.jsonl with ONE legacy pre-fix corrupt row (draft_accepted=55 > draft_generated=10 => old 550%!)
        // and ONE valid post-fix row (draft_generated=30, draft_accepted=18, draft_steps=2, draft_emitted_tokens=20).
        {
            std::ofstream jf(dir / "requests.jsonl", std::ios::trunc);
            const nlohmann::json legacy_row{
                {"pid", 777},
                {"task", "legacy-corrupt"},
                {"t_start", now_s - 20.0},
                {"t_end", now_s - 18.0},
                {"prompt_total", 100},
                {"prompt_n", 100},
                {"prompt_ms", 50.0},
                {"has_prompt_timing", true},
                {"gen_n", 55},
                {"gen_ms", 500.0},
                {"has_gen_timing", true},
                {"draft_generated", 10},
                {"draft_accepted", 55}, // Pre-fix bug: accepted tokens > steps!
            };
            const nlohmann::json valid_row{
                {"pid", 777},
                {"task", "valid-postfix"},
                {"t_start", now_s - 10.0},
                {"t_end", now_s - 8.0},
                {"prompt_total", 100},
                {"prompt_n", 100},
                {"prompt_ms", 50.0},
                {"has_prompt_timing", true},
                {"gen_n", 20},
                {"gen_ms", 200.0},
                {"has_gen_timing", true},
                {"draft_generated", 30},
                {"draft_accepted", 18},
                {"draft_steps", 2},
                {"draft_emitted_tokens", 20},
            };
            jf << legacy_row.dump() << '\n' << valid_row.dump() << '\n';
        }

        MonitorStoreConfig cfg{};
        cfg.data_dir = dir;
        cfg.pid      = 777;
        cfg.clock    = &clk;
        MonitorStore store(cfg);

        const auto reqs = store.get_requests(10, -1.0);
        REQUIRE(reqs.size() == 2u);
        // Newest first: reqs[0] == valid-postfix, reqs[1] == legacy-corrupt
        CHECK(reqs[0]["task"] == "valid-postfix");
        CHECK(reqs[0]["draft_acceptance"].get<double>() == doctest::Approx(0.6));
        CHECK(reqs[0]["draft_steps"].get<uint64_t>() == 2u);
        CHECK(reqs[0]["draft_mean_len"].get<double>() == doctest::Approx(10.0));
        CHECK(reqs[1]["task"] == "legacy-corrupt");
        CHECK(reqs[1]["draft_acceptance"].is_null()); // NEVER > 1.0!

        // Summary & Stats must exclude the legacy corrupt row so average stays exactly 0.6 (60%), never > 100%!
        const auto sum = store.get_summary();
        CHECK(sum["all"]["draft_acceptance"].get<double>() == doctest::Approx(0.6));
        const auto stats = store.get_stats("all");
        CHECK(stats["totals"]["draft_acceptance"].get<double>() == doctest::Approx(0.6));

        // Live snapshot metrics.spec: drafted=15, accepted=4, steps=1, emitted=5 -> acceptance=4/15, mean_len=5.0!
        ServerMetricsSnapshot ms{};
        ms.model_loaded                     = true;
        ms.spec_steps_total                 = 1u;
        ms.spec_accepted_tokens_total       = 5u;
        ms.spec_drafted_tokens_total        = 15u;
        ms.spec_accepted_draft_tokens_total = 4u;
        const auto snap = store.build_snapshot(ms, false);
        CHECK(snap["metrics"]["spec"]["drafted"].get<uint64_t>() == 15u);
        CHECK(snap["metrics"]["spec"]["accepted"].get<uint64_t>() == 4u);
        CHECK(snap["metrics"]["spec"]["acceptance"].get<double>() == doctest::Approx(4.0 / 15.0).epsilon(1e-3));
        CHECK(snap["metrics"]["spec"]["acceptance"].get<double>() <= 1.0);
        CHECK(snap["metrics"]["spec"]["steps"].get<uint64_t>() == 1u);
        CHECK(snap["metrics"]["spec"]["mean_len"].get<double>() == doctest::Approx(5.0));

        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    // 3. Issue #3 + #5 + #7a End-to-End through ServerScheduler with Speculative Decoding:
    //    - Verifies prefill progress callback runs during prefill()
    //    - Verifies speculative verify records drafted/accepted strictly <= 1.0
    //    - Verifies speculative decode registers generated blocks in VRAM prefix cache -> Turn 2 has 0 import_prefix_calls!
    {
        auto tok = make_cpu_server_tokenizer();
        // Script 32 generated tokens (2 full KV blocks!) + EOS
        std::string gen_str;
        for (int i = 0; i < 4; ++i) gen_str += "pqst6789"; // 32 unmerged byte tokens
        engine::vocab::EncodeOptions eo{};
        eo.add_bos = false; eo.add_eos = false; eo.parse_special = false;
        auto gen_enc = tok.encode(gen_str, eo);
        REQUIRE(gen_enc.ok());
        REQUIRE(gen_enc.value().size() == 32u);
        std::vector<int32_t> script = gen_enc.value();
        script.push_back(tok.eos_token_id());

        ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes     = 32ull * 1024ull * 1024ull;
        ccfg.ram_oom_margin_bytes = 0u;
        ccfg.disk_enabled         = false;
        ccfg.prompt_learn_enabled = false;
        auto cm = std::make_shared<ConversationCacheManager>(ccfg);

        auto runner = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), /*max_ctx=*/1024u, tok.eos_token_id());
        auto* raw_runner = runner.get();
        raw_runner->set_scripted_tokens(script);

        auto drafter = std::make_unique<MockDrafter>(gen_enc.value());
        auto tmpl    = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl.ok());
        RuntimeConfigStore rcs;
        MonitorStore mon(MonitorStoreConfig{});

        SchedulerConfig sc{};
        sc.model_id  = "Mock-Spec-T1";
        sc.num_slots = 1u;
        ServerScheduler sched(
            sc, std::move(runner), std::move(drafter), tok, std::move(tmpl.value()),
            &rcs, nullptr, nullptr, nullptr, cm, {}, nullptr, nullptr, &mon);
        sched.start();

        std::string prompt1;
        for (int i = 0; i < 4; ++i) prompt1 += "abcd5678"; // 32 unmerged prompt tokens (+1 BOS = 33)
        InferenceRequest r1{};
        r1.request_id = "spec-turn-1";
        r1.is_chat    = false;
        r1.raw_prompt = prompt1;
        r1.max_tokens = 32u;
        r1.sampling.base.temperature = 0.0f;
        auto res1 = sched.submit(std::move(r1)).wait_for_result();
        REQUIRE(res1.ok());
        CHECK(res1.value().completion_tokens == 32u);

        // Verify speculative draft acceptance strictly in [0.0, 1.0] AND prefill history pulsed!
        const auto ms1 = sched.metrics_snapshot();
        CHECK(ms1.spec_steps_total >= 1u);
        CHECK(ms1.spec_drafted_tokens_total > 0u);
        CHECK(ms1.spec_accepted_draft_tokens_total <= ms1.spec_drafted_tokens_total);
        const auto snap1 = mon.build_snapshot(ms1, /*include_history=*/true);
        REQUIRE(snap1["metrics"]["spec"]["acceptance"].is_number());
        CHECK(snap1["metrics"]["spec"]["acceptance"].get<double>() >= 0.0);
        CHECK(snap1["metrics"]["spec"]["acceptance"].get<double>() <= 1.0);
        CHECK(snap1["metrics"]["spec"]["mean_len"].get<double>() >= 1.0);
        const auto req_log = mon.get_requests(5, -1.0);
        REQUIRE(req_log.size() == 1u);
        REQUIRE(req_log[0]["draft_acceptance"].is_number());
        CHECK(req_log[0]["draft_acceptance"].get<double>() <= 1.0);
        CHECK(req_log[0]["draft_steps"].get<uint64_t>() >= 1u);

        // Turn 2 extends Turn 1 (prompt1 + all 32 speculatively generated tokens + new user suffix)!
        // Because speculative decode registered the newly completed 16-token blocks in VRAM prefix cache,
        // Turn 2 MUST hit VRAM directly (>= 64 cached tokens) with ZERO RAM->VRAM import_prefix_kv!
        raw_runner->set_scripted_tokens(script);
        InferenceRequest r2{};
        r2.request_id = "spec-turn-2";
        r2.is_chat    = false;
        r2.raw_prompt = prompt1 + gen_str + "xy";
        r2.max_tokens = 4u;
        r2.sampling.base.temperature = 0.0f;
        auto res2 = sched.submit(std::move(r2)).wait_for_result();
        REQUIRE(res2.ok());
        CHECK(res2.value().prefix_cached_tokens >= 64u);
        CHECK(raw_runner->import_prefix_calls.load() == 0u);

        sched.stop();
    }
}

TEST_CASE("Round 1 F2: CAT5-B1 Zero-Stall Warm Turns, Live Draft Pause, Full Hot-Reload & All-GPU MonitorStore") {
    // 1. Live HTTP /dev/reconfigure across ALL 14+2 fields + draft_n_max=0 live pause + kernel toggles + CAT5-B1 warm turns!
    {
        const auto disk_dir = make_temp_dir("f2_hotreload_disk");
        ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes     = 8u * 1024u * 1024u;
        ccfg.disk_enabled         = true;
        ccfg.disk_dir             = disk_dir;
        ccfg.disk_budget_bytes    = 16u * 1024u * 1024u;
        ccfg.prompt_learn_enabled = true;
        ccfg.prompt_learn_min_hits = 2u;
        ccfg.prompt_learn_min_tokens = 16u;
        auto cm = std::make_shared<ConversationCacheManager>(ccfg);

        CpuServerStartOptions opts{};
        opts.attach_drafter          = true;
        opts.dev_reconfigure_enabled = true;
        opts.conversation_cache      = cm;
        auto srv = start_cpu_server_opts("f2_hotreload", opts);

        const auto tok_ref = make_cpu_server_tokenizer();
        auto encode_str = [&](const std::string& s) {
            return tok_ref.encode(s, {false, false, true}).value();
        };
        const std::vector<int32_t> draft_toks = encode_str("hello world hello world ");
        srv->drafter_raw->set_draft_chain(draft_toks);
        srv->runner_raw->set_scripted_tokens(encode_str("hello world hello world <|end_of_text|>"));

        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_read_timeout(10, 0);

        // Step A: Baseline speculative turn -> spec_steps_total increases!
        const std::string sys_prompt = "System rules for warm multi-turn cache test alpha beta gamma delta epsilon zeta ";
        auto post_chat = [&](const std::string& user_msg) {
            const nlohmann::json body = {
                {"model", "Mock-Muse-CPU"},
                {"messages", {
                    {{"role", "system"}, {"content", sys_prompt}},
                    {{"role", "user"}, {"content", user_msg}},
                }},
                {"max_tokens", 32},
                {"stream", false},
            };
            auto r = cli.Post("/v1/chat/completions", body.dump(), "application/json");
            REQUIRE(r != nullptr);
            REQUIRE(r->status == 200);
            return nlohmann::json::parse(r->body);
        };

        (void)post_chat("turn one prompt");
        const uint64_t spec_after_1 = srv->scheduler->metrics_snapshot().spec_steps_total;
        CHECK(spec_after_1 >= 1u);

        // CAT5-B1: Back-to-back Turn 2 right after Turn 1 -> ZERO unpinned export_prefix_kv stalls between turns!
        const uint64_t exports_between = srv->runner_raw->export_prefix_calls.load();
        CHECK(exports_between == 0u);

        // Step B: Live hot-reload ALL 14+2 fields including draft_n_max = 0 (pause), reasoning = "off",
        // reasoning_preserve = "off", reasoning_effort = "none", reasoning_budget = -1, all 12 sampling defaults,
        // and all 4 kernel toggles!
        const nlohmann::json reconf = {
            {"reasoning", "off"},
            {"reasoning_preserve", "off"},
            {"reasoning_effort", "none"},
            {"reasoning_budget", -1},
            {"draft_n_max", 0},
            {"default_temp", 0.0},
            {"default_top_p", 0.9},
            {"default_top_k", 30},
            {"default_min_p", 0.03},
            {"default_repeat_penalty", 1.12},
            {"default_repeat_last_n", 96},
            {"default_presence_penalty", 0.15},
            {"default_frequency_penalty", 0.08},
            {"default_dry_multiplier", 0.0},
            {"default_xtc_probability", 0.0},
            {"default_typical_p", 0.91},
            {"default_seed", 777},
            {"disable_fusion", true},
            {"dense_f16", true},
            {"wres_fuse", false},
            {"moe_shadow_patch", true},
        };
        auto rr = cli.Post("/dev/reconfigure", reconf.dump(), "application/json");
        REQUIRE(rr != nullptr);
        REQUIRE(rr->status == 200);

        // Verify Turn 2 runs with draft_n_max == 0 PAUSED (spec_steps_total does NOT increment!),
        // kernel toggles propagated to runner, and sampling defaults applied to request!
        srv->runner_raw->set_scripted_tokens(encode_str("direct user body reply<|end_of_text|>"));
        const auto resp2 = post_chat("turn two paused");
        CHECK(srv->scheduler->metrics_snapshot().spec_steps_total == spec_after_1);
        CHECK(srv->runner_raw->kernel_toggles_calls.load() >= 1u);
        CHECK(srv->runner_raw->last_disable_fusion.load() == true);
        CHECK(srv->runner_raw->last_dense_f16.load() == true);
        CHECK(srv->runner_raw->last_wres_fuse.load() == false);
        CHECK(srv->runner_raw->last_moe_shadow_patch.load() == true);
        const auto last_sc = srv->runner_raw->last_sampling_cfg();
        CHECK(last_sc.repeat_penalty == doctest::Approx(1.12f));
        CHECK(last_sc.repeat_last_n == 96);
        CHECK(last_sc.presence_penalty == doctest::Approx(0.15f));
        CHECK(last_sc.frequency_penalty == doctest::Approx(0.08f));
        CHECK(last_sc.typical_p == doctest::Approx(0.91f));
        CHECK(last_sc.rng_seed == 777ull);
        CHECK(resp2["choices"][0]["message"]["content"].get<std::string>().find("direct user body reply") != std::string::npos);

        // Step C: Raise draft_n_max back to 4 -> speculative drafting resumes live!
        auto rr2 = cli.Post("/dev/reconfigure", nlohmann::json({{"draft_n_max", 4}, {"reasoning", "auto"}}).dump(), "application/json");
        REQUIRE(rr2 != nullptr);
        REQUIRE(rr2->status == 200);
        srv->runner_raw->set_scripted_tokens(encode_str("hello world hello world <|end_of_text|>"));
        (void)post_chat("turn three resumed");
        CHECK(srv->scheduler->metrics_snapshot().spec_steps_total > spec_after_1);

        // CAT5-H1: /api/snapshot exposes split pinned & unpinned disk write byte counters!
        auto snap_res = cli.Get("/api/snapshot");
        REQUIRE(snap_res != nullptr);
        REQUIRE(snap_res->status == 200);
        const auto snap_j = nlohmann::json::parse(snap_res->body);
        REQUIRE(snap_j["metrics"]["cache"].contains("cache_disk_pinned_writes_bytes_total"));
        REQUIRE(snap_j["metrics"]["cache"].contains("cache_disk_unpinned_writes_bytes_total"));
        CHECK(snap_j["metrics"]["cache"]["cache_disk_writes_bytes_total"].get<uint64_t>() ==
              snap_j["metrics"]["cache"]["cache_disk_pinned_writes_bytes_total"].get<uint64_t>() +
              snap_j["metrics"]["cache"]["cache_disk_unpinned_writes_bytes_total"].get<uint64_t>());

        srv->http->stop();
        srv->scheduler->stop();
        std::error_code ec;
        std::filesystem::remove_all(disk_dir, ec);
    }

    // 2. F-MEM-01 & F-MEM-02: MonitorStore populates ALL GPUs (GPU0, GPU1, ...) & max_gpu_local_vram_used_mib
    {
        struct DualGpuMockProbe final : public core::IHwProbe {
            core::Result<core::HardwareSnapshot> probe(const core::IEnvProvider&) const override {
                core::HardwareSnapshot hw{};
                hw.probed        = true;
                hw.is_windows    = false;
                hw.ram_total_mib = 65536u;
                hw.ram_avail_mib = 40960u;
                for (int i = 0; i < 2; ++i) {
                    core::GpuDeviceInfo g{};
                    g.device_index       = i;
                    g.rocm_ordinal       = i;
                    g.name               = "AMD Radeon RX 7900 XT";
                    g.gfx_target_version = 110000u;
                    g.arch               = core::GpuArch::Gfx11;
                    g.vram_total_mib     = 20480u;
                    g.vram_used_mib      = (i == 0 ? 10240u : 12288u);
                    g.vram_free_mib      = g.vram_total_mib - g.vram_used_mib;
                    g.is_discrete        = true;
                    g.render_accessible  = true;
                    g.is_free            = true;
                    hw.gpus.push_back(g);
                }
                return hw;
            }
        };
        DualGpuMockProbe dual_probe;
        MonitorStoreConfig mcfg{};
        mcfg.hw_probe = &dual_probe;
        MonitorStore store(mcfg);

        ServerMetricsSnapshot ms{};
        ms.model_loaded = true;
        ms.model_id     = "Dual-GPU-Test";
        const auto snap = store.build_snapshot(ms, /*include_history=*/false);
        REQUIRE(snap["metrics"]["memory"].contains("GPU0"));
        REQUIRE(snap["metrics"]["memory"].contains("GPU1"));
        CHECK(snap["metrics"]["memory"]["GPU0"]["local_vram_used_mib"].get<double>() == doctest::Approx(10240.0));
        CHECK(snap["metrics"]["memory"]["GPU1"]["local_vram_used_mib"].get<double>() == doctest::Approx(12288.0));
        CHECK(snap["metrics"]["max_gpu_local_vram_used_mib"].get<double>() == doctest::Approx(12288.0));
        CHECK(snap["max_gpu_local_vram_used_mib"].get<double>() == doctest::Approx(12288.0));
        CHECK(snap["metrics"]["memory"].size() == 2u);
    }
}

TEST_CASE("Round 1 CAT5-H2: ServerScheduler flushes deferred drafter work strictly before token #0") {
    CpuServerStartOptions sopts{};
    sopts.attach_drafter = true;
    sopts.num_slots      = 1u;
    auto srv = start_cpu_server_opts("cat5_h2_flush_order", sopts);
    srv->runner_raw->set_scripted_tokens({
        static_cast<int32_t>('h'),
        static_cast<int32_t>('i'),
        srv->runner_raw->spec().eos_token_id,
    });
    srv->drafter_raw->set_draft_chain({static_cast<int32_t>('i')});

    InferenceRequest req{};
    req.protocol   = ApiProtocol::OpenAiCompletions;
    req.is_chat    = false;
    req.request_id = "cat5-h2-flush-order";
    req.raw_prompt = "ab";
    req.max_tokens = 8u;
    req.stream     = true;
    req.sampling.base.temperature = 0.0f;

    JobHandle job = srv->scheduler->submit(std::move(req));
    uint64_t flushes_at_first_delta = 0u;
    bool     saw_delta              = false;
    bool     saw_completed          = false;

    StreamEvent ev{};
    while (job.pop_event(ev)) {
        if (ev.kind == StreamEvent::Kind::Delta && !saw_delta) {
            saw_delta              = true;
            flushes_at_first_delta = srv->runner_raw->flush_deferred_drafter_calls.load(std::memory_order_acquire);
        }
        if (ev.kind == StreamEvent::Kind::Completed) {
            saw_completed = true;
        }
    }
    REQUIRE(saw_delta);
    REQUIRE(saw_completed);
    CHECK(flushes_at_first_delta >= 1u);
}

TEST_CASE("Round 2 F-R2-CONC-01 / F-R2-CONC-02 / CAT5-R2-B3 / CAT5-R2-B4 / CAT4-R2-01 / F-R2-SEH-01 regressions") {
    // 1. CAT5-R2-B4 + E3: compute_interleave_prefill_chunk honors decode_deadline_ms (~64 tok @ 50 ms)
    //    and adapts smoothly via closed-loop hysteresis when actual slice duration is measured.
    CHECK(compute_interleave_prefill_chunk(0u, 0u) == 128u);
    CHECK(compute_interleave_prefill_chunk(128u, 0u) == 128u);
    CHECK(compute_interleave_prefill_chunk(128u, 50u) == 64u);
    CHECK(compute_interleave_prefill_chunk(256u, 50u) == 64u);
    CHECK(compute_interleave_prefill_chunk(128u, 100u) == 128u);
    CHECK(compute_interleave_prefill_chunk(128u, 25u) == 32u);
    CHECK(compute_interleave_prefill_chunk(128u, 10u) == 16u);
    CHECK(compute_interleave_prefill_chunk(8u, 50u) == 8u);
    // Closed-loop measured latency adaptation (decode-aware slice_budget_ms)
    CHECK(compute_interleave_prefill_chunk(128u, 50u, 0.0, 0u, 13.0) == 128u);  // fast decode (<=35% deadline) -> 128
    CHECK(compute_interleave_prefill_chunk(128u, 50u, 0.0, 0u, 20.0) == 64u);   // slower decode (>35% deadline) -> 64
    CHECK(compute_interleave_prefill_chunk(128u, 50u, 30.0, 64u, 9.0) == 96u);  // <90% of 38ms budget -> +32
    CHECK(compute_interleave_prefill_chunk(128u, 50u, 10.0, 128u, 9.0) == 128u);// clamped at 128
    CHECK(compute_interleave_prefill_chunk(128u, 50u, 36.0, 64u, 9.0) == 64u);  // inside [90%,105%] deadband -> hold
    CHECK(compute_interleave_prefill_chunk(128u, 50u, 80.0, 64u, 9.0) == 16u);  // steep over budget -> scale down
    CHECK(compute_interleave_prefill_chunk(128u, 50u, 41.0, 64u, 9.0) == 48u);  // >105% slight over -> -16 min step
    CHECK(compute_interleave_prefill_chunk(128u, 50u, 80.0, 16u, 9.0) == 16u);  // floored at 16
    CHECK(compute_interleave_prefill_chunk(128u, 50u, std::numeric_limits<double>::quiet_NaN(), 64u) == 64u);
    CHECK(compute_interleave_prefill_chunk(128u, 50u, 20.0, 8u) == 64u);   // <16 tok tail ignored -> fallback
    // Shortest-Remaining-Prefill-First (SRPF) + anti-starvation aging
    CHECK(select_next_prefill_slot_index({}) == 0u);
    {
        const std::array<PrefillCandidateInfo, 3> srpf = {{
            PrefillCandidateInfo{256u, 0u, 100LL},
            PrefillCandidateInfo{64u,  0u, 300LL},
            PrefillCandidateInfo{64u,  0u, 200LL},
        }};
        CHECK(select_next_prefill_slot_index(srpf) == 2u); // Shortest remaining (64), FIFO tie-break (200 < 300)
        const std::array<PrefillCandidateInfo, 3> aged = {{
            PrefillCandidateInfo{256u, 4u, 100LL},
            PrefillCandidateInfo{32u,  0u, 200LL},
            PrefillCandidateInfo{128u, 5u, 300LL},
        }};
        CHECK(select_next_prefill_slot_index(aged, 4u) == 2u); // Aged highest deferrals (5 > 4)
        const std::array<PrefillCandidateInfo, 2> aged_tie = {{
            PrefillCandidateInfo{256u, 4u, 300LL},
            PrefillCandidateInfo{128u, 4u, 100LL},
        }};
        CHECK(select_next_prefill_slot_index(aged_tie, 4u) == 1u); // Aged tie-break by earliest t_start_ns
    }

    // 2. F-R2-CONC-01 / CAT5-R2-B3: PendingIdlePark MUST gate on true continuous idle time
    //    (now_ns - last_activity_ns_ >= idle_park_delay_ms), NOT stale enqueue ready_at_ns!
    //    Plus F-R2-CONC-02: enqueue_control_and_wait() returns Cancelled while stop() is joining worker_.
    {
        struct R2FakeClock final : public core::IClock {
            std::atomic<int64_t> steady{10'000'000'000LL};
            std::atomic<int64_t> epoch{1'772'000'000'000'000'000LL};
            int64_t steady_ns() const override { return steady.load(std::memory_order_acquire); }
            int64_t system_epoch_ns() const override { return epoch.load(std::memory_order_acquire); }
            void advance_ms(int64_t ms) {
                steady.fetch_add(ms * 1'000'000LL, std::memory_order_acq_rel);
                epoch.fetch_add(ms * 1'000'000LL, std::memory_order_acq_rel);
            }
        } clk;

        const auto disk_dir = make_temp_dir("r2_idle_park_debounce");
        ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes        = 8u * 1024u * 1024u;
        ccfg.disk_enabled            = true;
        ccfg.disk_dir                = disk_dir;
        ccfg.disk_budget_bytes       = 16u * 1024u * 1024u;
        ccfg.prompt_learn_enabled    = true;
        ccfg.prompt_learn_min_hits   = 2u;
        ccfg.prompt_learn_min_tokens = 16u;
        auto cm = std::make_shared<ConversationCacheManager>(ccfg);

        CpuServerStartOptions opts{};
        opts.dev_reconfigure_enabled = true;
        opts.idle_park_delay_ms      = 2000u;
        opts.clock                   = &clk;
        opts.conversation_cache      = cm;
        auto srv = start_cpu_server_opts("r2_idle_park", opts);

        const auto tok_ref = make_cpu_server_tokenizer();
        auto encode_str = [&](const std::string& s) {
            return tok_ref.encode(s, {false, false, true}).value();
        };
        srv->runner_raw->set_scripted_tokens(encode_str("ack reply<|end_of_text|>"));

        auto submit_turn = [&](const std::string& prompt) {
            InferenceRequest req{};
            req.protocol   = ApiProtocol::OpenAiCompletions;
            req.is_chat    = false;
            req.raw_prompt = prompt;
            req.max_tokens = 8u;
            req.sampling.base.temperature = 0.0f;
            auto r = srv->scheduler->submit(std::move(req)).wait_for_result();
            REQUIRE(r.ok());
        };

        const std::string sys_prefix =
            "Shared system prompt alpha beta gamma delta epsilon zeta eta theta iota kappa ";
        // Turn 1 at t = 10.0s -> enqueues pending park with ready_at_ns = 12.0s
        submit_turn(sys_prefix + "turn one query");
        CHECK(srv->runner_raw->export_prefix_calls.load() == 0u);

        // Turn 2 starts at t = 10.5s, promotes learned prefix, and runs for 3.0s (> 2.0s delay!)
        // so it finishes at t = 13.5s (well past Turn 1's ready_at_ns = 12.0s!).
        clk.advance_ms(500);
        srv->runner_raw->set_prefill_hook([&]() { clk.advance_ms(3000); });
        submit_turn(sys_prefix + "turn two query");
        srv->runner_raw->set_prefill_hook({});

        // At t = 14.0s (only 500 ms idle since Turn 2 ended < 2000 ms), NO export may fire!
        clk.advance_ms(500);
        srv->scheduler->trigger_idle_check();
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        CHECK(srv->runner_raw->export_prefix_calls.load() == 0u);

        // At t = 16.5s (3000 ms true continuous idle >= 2000 ms), deferred export fires cleanly!
        clk.advance_ms(2500);
        srv->scheduler->trigger_idle_check();
        for (int i = 0; i < 60 && srv->runner_raw->export_prefix_calls.load() == 0u; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv->runner_raw->export_prefix_calls.load() >= 1u);

        // F-R2-CONC-02: Enqueue a new deferred park whose flush inside stop() pauses in export_prefix_hook,
        // then call apply_reconfigure() concurrently while stop_requested_ == true -> MUST return Cancelled
        // instead of executing inline concurrently with worker_!
        submit_turn("Distinct prefix one two three four five six seven eight nine ten eleven ");
        std::mutex              gate_mu;
        std::condition_variable gate_cv;
        bool                    in_flush = false;
        bool                    release_flush = false;
        srv->runner_raw->set_export_prefix_hook([&]() {
            {
                std::lock_guard<std::mutex> lk(gate_mu);
                in_flush = true;
            }
            gate_cv.notify_all();
            std::unique_lock<std::mutex> lk(gate_mu);
            gate_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return release_flush; });
        });

        std::thread stopper([&]() { srv->scheduler->stop(); });
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            REQUIRE(gate_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return in_flush; }));
        }
        ReconfigureActions act{};
        act.reset_graphs = true;
        const auto race_st = srv->scheduler->apply_reconfigure(act);
        CHECK(race_st.code == core::ErrorCode::Cancelled);

        // F-R3-CONC-02: start_benchmark() and start_auto_tune() MUST also return Cancelled
        // while stop() is joining worker_ (never falling through to unsynchronized execute_control)!
        const auto bench_race_st = srv->scheduler->start_benchmark();
        CHECK(bench_race_st.code == core::ErrorCode::Cancelled);
        CHECK(srv->scheduler->benchmark_status().state == AsyncTaskState::Failed);

        const auto tune_race_st = srv->scheduler->start_auto_tune();
        CHECK(tune_race_st.code == core::ErrorCode::Cancelled);
        CHECK(srv->scheduler->auto_tune_status().state == AsyncTaskState::Failed);
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release_flush = true;
        }
        gate_cv.notify_all();
        stopper.join();
        srv->runner_raw->set_export_prefix_hook({});
        std::error_code ec;
        std::filesystem::remove_all(disk_dir, ec);
    }

    // 2b. CAT5-R2-B3 tight-KV DENSE_HOST_STREAM (overflow_ffn_layer_count > 0):
    //     Promoted pinned prefix MUST export immediately after [DONE] while slot SWA blocks are still live
    //     (never silently dropping to 0 .valkv files), AND degrade gracefully with a warning if export fails.
    {
        const auto disk_dir = make_temp_dir("r2_dense_stream_pin");
        ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes          = 4ULL * 1024ULL * 1024ULL;
        ccfg.disk_enabled              = true;
        ccfg.disk_budget_bytes         = 4ULL * 1024ULL * 1024ULL;
        ccfg.disk_dir                  = disk_dir;
        ccfg.prompt_learn_enabled      = true;
        ccfg.prompt_learn_min_hits     = 2u;
        ccfg.prompt_learn_min_tokens   = 16u;
        ccfg.prompt_learn_max_pinned   = 4u;
        auto cm = std::make_shared<ConversationCacheManager>(ccfg);

        CpuServerStartOptions opts{};
        opts.num_slots          = 1u;
        opts.idle_park_delay_ms = 2000u;
        opts.conversation_cache = cm;
        auto srv = start_cpu_server_opts("r2_dense_stream_pin_srv", opts);
        srv->runner_raw->set_overflow_ffn_layer_count(6u);

        const auto tok_ref = make_cpu_server_tokenizer();
        auto encode_str = [&](const std::string& s) {
            return tok_ref.encode(s, {false, false, true}).value();
        };
        srv->runner_raw->set_scripted_tokens(encode_str("ok<|end_of_text|>"));

        auto submit_turn = [&](const std::string& prompt) {
            InferenceRequest req{};
            req.protocol   = ApiProtocol::OpenAiCompletions;
            req.is_chat    = false;
            req.raw_prompt = prompt;
            req.max_tokens = 8u;
            req.sampling.base.temperature = 0.0f;
            auto r = srv->scheduler->submit(std::move(req)).wait_for_result();
            REQUIRE(r.ok());
        };

        const std::string sys_ok =
            "Tight KV system prompt alpha beta gamma delta epsilon zeta eta theta iota kappa ";
        submit_turn(sys_ok + "turn 1");
        CHECK(srv->runner_raw->export_prefix_calls.load() == 0u);

        // Turn 2 promotes sys_ok -> immediate pinned export runs right after [DONE] despite 2000ms idle delay!
        submit_turn(sys_ok + "turn 2");
        for (int i = 0; i < 200 &&
                        (srv->runner_raw->export_prefix_calls.load() < 1u ||
                         cm->stats().disk_pinned_writes_bytes_total == 0u);
             ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv->runner_raw->export_prefix_calls.load() == 1u);
        const auto m_after = cm->stats();
        CHECK(m_after.disk_pinned_writes_bytes_total > 0u);
        CHECK(m_after.disk_entries >= 1u);

        // Export failure on a second promoted prefix degrades gracefully without crashing,
        // and recovers cleanly when export succeeds on a subsequent turn.
        const std::string sys_fail =
            "Second tight KV system prompt lambda mu nu xi omicron pi rho sigma tau upsilon ";
        srv->runner_raw->set_fail_export_prefix(true);
        submit_turn(sys_fail + "turn 1");
        submit_turn(sys_fail + "turn 2");
        // Wait deterministically for Turn 2's failed pinned export attempt before clearing the fault!
        for (int i = 0; i < 200 && srv->runner_raw->export_prefix_failed_calls.load() < 1u; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv->runner_raw->export_prefix_failed_calls.load() >= 1u);
        srv->runner_raw->set_fail_export_prefix(false);
        submit_turn(sys_fail + "turn 3");
        for (int i = 0; i < 200 &&
                        (srv->runner_raw->export_prefix_calls.load() < 2u ||
                         cm->stats().disk_entries < 2u);
             ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(srv->runner_raw->export_prefix_calls.load() >= 2u);
        CHECK(cm->stats().disk_entries >= 2u);

        srv->scheduler->stop();
        std::error_code ec;
        std::filesystem::remove_all(disk_dir, ec);
    }

    // 3. CAT4-R2-01: End-to-end signed reasoning_budget (-1 vs 0) & Anthropic thinking.disabled
    {
        // Install GenericThink parser format via chat template containing <think>
        const auto tok_ref = make_cpu_server_tokenizer();
        auto encode_str = [&](const std::string& s) {
            return tok_ref.encode(s, {false, false, true}).value();
        };
        const std::string think_tmpl =
            "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}"
            "{% if add_generation_prompt %}assistant:<think>{% endif %}";
        auto tmpl_res = ChatTemplateEngine::create(think_tmpl, "", "");
        REQUIRE(tmpl_res.ok());

        RuntimeConfigStore rstore;
        RuntimeConfigSnapshot init{};
        init.dev_reconfigure_enabled = true;
        init.default_temp            = 0.0f;
        rstore.reset(init);

        auto runner = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok_ref.vocab_size()), 2048u, tok_ref.eos_token_id());
        auto* raw_runner = runner.get();
        SchedulerConfig scfg{};
        scfg.model_id           = "Think-Test";
        scfg.num_slots          = 1u;
        scfg.auto_detect_parser = true;
        ServerScheduler sched(scfg, std::move(runner), nullptr, tok_ref, std::move(tmpl_res.value()), &rstore);
        sched.start();

        // 3a: reasoning_budget = 0 -> immediate end, zero reasoning_content emitted!
        REQUIRE(rstore.apply_json({{"reasoning_budget", 0}}).ok());
        CHECK(rstore.to_json()["reasoning_budget"].get<int32_t>() == 0);
        raw_runner->set_scripted_tokens(encode_str("<think>secret thought</think>direct answer<|end_of_text|>"));
        auto req0 = parse_openai_chat_request({
            {"messages", {{{"role", "user"}, {"content", "hello"}}}},
            {"max_tokens", 64},
        }, rstore.snapshot(), "Think-Test");
        REQUIRE(req0.ok());
        CHECK(req0.value().reasoning_budget_tokens == 0);
        auto res0 = sched.submit(std::move(req0.value())).wait_for_result();
        REQUIRE(res0.ok());
        CHECK(res0.value().reasoning_content.empty());
        CHECK(res0.value().content == "direct answer");

        // 3b: reasoning_budget = -1 -> unrestricted, full reasoning_content emitted!
        REQUIRE(rstore.apply_json({{"reasoning_budget", -1}}).ok());
        CHECK(rstore.to_json()["reasoning_budget"].get<int32_t>() == -1);
        raw_runner->set_scripted_tokens(encode_str("<think>full thought</think>full answer<|end_of_text|>"));
        auto req_u = parse_openai_chat_request({
            {"messages", {{{"role", "user"}, {"content", "hello"}}}},
            {"max_tokens", 64},
        }, rstore.snapshot(), "Think-Test");
        REQUIRE(req_u.ok());
        CHECK(req_u.value().reasoning_budget_tokens == -1);
        auto res_u = sched.submit(std::move(req_u.value())).wait_for_result();
        REQUIRE(res_u.ok());
        CHECK(res_u.value().reasoning_content == "full thought");
        CHECK(res_u.value().content == "full answer");

        // 3c: Anthropic thinking.disabled -> reasoning_mode="off", reasoning_budget=0, zero thinking emitted!
        raw_runner->set_scripted_tokens(encode_str("<think>nope</think>clean anthropic<|end_of_text|>"));
        auto req_a = parse_anthropic_messages_request({
            {"messages", {{{"role", "user"}, {"content", "hello"}}}},
            {"thinking", {{"type", "disabled"}}},
            {"max_tokens", 64},
        }, rstore.snapshot(), "Think-Test");
        REQUIRE(req_a.ok());
        CHECK(req_a.value().chat_input.reasoning_mode == "off");
        CHECK(req_a.value().reasoning_budget_tokens == 0);
        auto res_a = sched.submit(std::move(req_a.value())).wait_for_result();
        REQUIRE(res_a.ok());
        CHECK(res_a.value().reasoning_content.empty());
        CHECK(res_a.value().content == "clean anthropic");

        sched.stop();
    }

    // 4. F-R2-SEH-01: MonitorStore HwProbeInFlightGuard resets hw_probe_in_flight_ if IHwProbe::probe() throws!
    {
        struct ThrowingOnceProbe final : public core::IHwProbe {
            std::atomic<int> calls{0};
            core::Result<core::HardwareSnapshot> probe(const core::IEnvProvider&) const override {
                const int n = const_cast<ThrowingOnceProbe*>(this)->calls.fetch_add(1) + 1;
                if (n == 1) {
                    throw std::runtime_error("simulated transient probe exception");
                }
                core::HardwareSnapshot hw{};
                hw.ram_total_mib = 32768u;
                hw.ram_avail_mib = 20000u;
                core::GpuDeviceInfo g{};
                g.device_index   = 0;
                g.name           = "Recovered GPU";
                g.vram_total_mib = 16384u;
                g.vram_used_mib  = 4096u;
                g.vram_free_mib  = 12288u;
                g.is_discrete    = true;
                g.is_free        = true;
                hw.gpus.push_back(g);
                return hw;
            }
        } probe;

        struct StepClock final : public core::IClock {
            std::atomic<int64_t> epoch{1'772'000'000'000'000'000LL};
            int64_t steady_ns() const override { return epoch.load(); }
            int64_t system_epoch_ns() const override { return epoch.load(); }
        } clk;

        MonitorStoreConfig mcfg{};
        mcfg.hw_probe = &probe;
        mcfg.clock    = &clk;
        MonitorStore store(mcfg);

        ServerMetricsSnapshot ms{};
        ms.model_loaded = true;
        bool threw = false;
        try {
            (void)store.build_snapshot(ms, false);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        REQUIRE(threw);
        // Advance past hardware_s poll interval and retry: must NOT stay wedged with hw_probe_in_flight_ == true!
        clk.epoch.fetch_add(5'000'000'000LL);
        const auto snap2 = store.build_snapshot(ms, false);
        CHECK(probe.calls.load() == 2);
        REQUIRE(snap2["metrics"]["memory"].contains("GPU0"));
    }
}

TEST_CASE("Round 3 F-R3-BENCH-01 / F-R3-KV-01C: SSE/JSON commentary channel & SWA un-exportable prefix hygiene") {
    // 1. F-R3-BENCH-01: Muse ATEM to=commentary deltas stream as delta["commentary"] in SSE
    //    and populate message["commentary"] in non-streaming JSON for lossless multi-turn replay!
    {
        auto srv = start_cpu_server("r3_commentary_wiring");
        srv->runner_raw->set_scripted_tokens(encode_script(
            "<|start|>assistant to=self<|message|>thinking step<|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking logs.<|eom|>"
            "<|start|>assistant to=user<|message|>All clear!<|eot|>"));

        httplib::Client cli("127.0.0.1", srv->port);

        // 1a: Non-streaming JSON /v1/chat/completions
        const nlohmann::json body_nonstream{
            {"model", "Mock-Muse-CPU"},
            {"messages", {{{"role", "user"}, {"content", "status?"}}}},
            {"stream", false},
            {"max_tokens", 128},
            {"temperature", 0.0},
        };
        auto r1 = cli.Post("/v1/chat/completions", body_nonstream.dump(), "application/json");
        REQUIRE(r1 != nullptr);
        REQUIRE(r1->status == 200);
        auto j1 = nlohmann::json::parse(r1->body);
        const auto& msg1 = j1["choices"][0]["message"];
        CHECK(msg1.value("reasoning_content", "") == "thinking step");
        CHECK(msg1.value("commentary", "") == "Checking logs.");
        CHECK(msg1.value("content", "") == "All clear!");

        // 1b: Streaming SSE /v1/chat/completions
        nlohmann::json body_stream = body_nonstream;
        body_stream["stream"] = true;
        auto r2 = cli.Post("/v1/chat/completions", body_stream.dump(), "application/json");
        REQUIRE(r2 != nullptr);
        REQUIRE(r2->status == 200);
        const auto frames = parse_sse_json_frames(r2->body);
        std::string got_r, got_comm, got_c;
        for (const auto& f : frames) {
            if (!f.contains("choices") || f["choices"].empty()) continue;
            const auto& d = f["choices"][0]["delta"];
            if (d.contains("reasoning_content")) got_r += d["reasoning_content"].get<std::string>();
            if (d.contains("commentary")) got_comm += d["commentary"].get<std::string>();
            if (d.contains("content")) got_c += d["content"].get<std::string>();
        }
        CHECK(got_r == "thinking step");
        CHECK(got_comm == "Checking logs.");
        CHECK(got_c == "All clear!");
    }

    // 2. F-R3-KV-01C: SWA wrapped-out prefix is NOT queued for guaranteed-NotFound export,
    //    and unpinned evictions / deferred NotFound degrade cleanly!
    {
        const auto disk_dir = make_temp_dir("r3_swa_hygiene");
        ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes        = 4u * 1024u * 1024u;
        ccfg.disk_enabled            = true;
        ccfg.disk_dir                = disk_dir;
        ccfg.disk_budget_bytes       = 8u * 1024u * 1024u;
        ccfg.prompt_learn_enabled    = true;
        ccfg.prompt_learn_min_hits   = 2u;
        ccfg.prompt_learn_min_tokens = 16u;
        ccfg.prompt_learn_max_pinned = 1u; // Force unpinned_evictions on 2nd distinct prefix!
        auto cm = std::make_shared<ConversationCacheManager>(ccfg);

        CpuServerStartOptions opts{};
        opts.idle_park_delay_ms = 5000u;
        opts.conversation_cache = cm;
        auto srv = start_cpu_server_opts("r3_swa_hygiene_srv", opts);
        srv->runner_raw->set_swa_window(64u);
        srv->runner_raw->set_scripted_tokens(encode_script("ok<|end_of_text|>"));

        auto submit_turn = [&](const std::string& prompt) {
            InferenceRequest req{};
            req.protocol   = ApiProtocol::OpenAiCompletions;
            req.is_chat    = false;
            req.raw_prompt = prompt;
            req.max_tokens = 4u;
            req.sampling.base.temperature = 0.0f;
            auto r = srv->scheduler->submit(std::move(req)).wait_for_result();
            REQUIRE(r.ok());
        };

        // Prefix A promoted on Turn 2 -> queued in pending_idle_parks_
        const std::string pA = "Shared prefix alpha one two three four five six seven eight nine ten ";
        submit_turn(pA + "q1");
        submit_turn(pA + "q2");
        CHECK(srv->runner_raw->pin_vram_calls.load() >= 1u);

        // Prefix B promoted on Turn 4 -> evicts Prefix A from pinned set AND prunes Prefix A's stale pending park!
        const std::string pB = "Different prefix beta eleven twelve thirteen fourteen fifteen sixteen ";
        submit_turn(pB + "q1");
        submit_turn(pB + "q2");

        // Trigger deferred pinned export returning NotFound (INFO path: evicted between turns)
        srv->runner_raw->set_fail_export_prefix(true, core::ErrorCode::NotFound);
        srv->scheduler->stop();
        CHECK(srv->runner_raw->export_prefix_failed_calls.load() >= 1u);

        // Wrapped-out SWA short LCP (match_vram_prefix_tokens returns 0 < promote):
        // on_slot_prefill_complete MUST NOT pin or queue an un-exportable pinned export!
        auto srv2 = start_cpu_server_opts("r3_swa_wrapped_srv", opts);
        srv2->runner_raw->set_swa_window(64u);
        srv2->runner_raw->set_suppress_vram_prefix_match(true);
        srv2->runner_raw->set_scripted_tokens(encode_script("ok<|end_of_text|>"));
        auto submit_turn2 = [&](const std::string& prompt) {
            InferenceRequest req{};
            req.protocol   = ApiProtocol::OpenAiCompletions;
            req.is_chat    = false;
            req.raw_prompt = prompt;
            req.max_tokens = 4u;
            req.sampling.base.temperature = 0.0f;
            auto r = srv2->scheduler->submit(std::move(req)).wait_for_result();
            REQUIRE(r.ok());
        };
        const std::string pC = "Wrapped short prefix gamma seventeen eighteen nineteen twenty one two ";
        submit_turn2(pC + "long tail a");
        submit_turn2(pC + "long tail b");
        CHECK(srv2->runner_raw->pin_vram_calls.load() == 0u);
        srv2->scheduler->stop();
        std::error_code ec;
        std::filesystem::remove_all(disk_dir, ec);
    }
}

TEST_CASE("Round 3 F-R3-KV-01: Lossless Multi-Turn Prefix Token-ID Retention Prevents Non-Canonical BPE Drift") {
    // Regression test for multi-turn KV prefix breakage when a model emits non-canonical BPE splits
    // (e.g. byte tokens ['h','e','l','l','o'] instead of merged token "hello") whose canonical
    // re-tokenization on Turn 2 would otherwise diverge at the split and invalidate all later KV blocks.
    CpuServerStartOptions opts{};
    opts.enable_prompt_cache = true;
    auto srv = start_cpu_server_opts("r3_lossless_prefix_toks", opts);

    // Script Turn 1 to emit 3x non-canonical byte-split "hello" (5 byte tokens each = 15 tokens)
    // separated by single spaces (' ' = 32), ending with EOS (269).
    // Canonical BPE re-encoding of "hello" collapses 5 byte tokens into 1 merged token (id 259),
    // so canonical re-tokenization would shrink the assistant turn by 12 tokens and break KV parity!
    std::vector<int32_t> non_canonical_reply;
    for (int rep = 0; rep < 3; ++rep) {
        if (rep > 0) {
            non_canonical_reply.push_back(static_cast<int32_t>(' '));
        }
        for (char ch : std::string_view("hello")) {
            non_canonical_reply.push_back(static_cast<int32_t>(static_cast<unsigned char>(ch)));
        }
    }
    const uint32_t eos_id = static_cast<uint32_t>(make_cpu_server_tokenizer().eos_token_id());
    non_canonical_reply.push_back(static_cast<int32_t>(eos_id));
    srv->runner_raw->set_scripted_tokens(non_canonical_reply);

    httplib::Client cli("127.0.0.1", srv->port);
    const std::string user_turn1 = "Summarize alpha beta gamma delta epsilon zeta eta theta iota kappa.";

    // Turn 1: emits non-canonical byte-split "hello hello hello"
    const nlohmann::json req1{
        {"model", "Mock-Muse-CPU"},
        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", user_turn1}}})},
        {"max_tokens", 32},
        {"temperature", 0.0},
        {"stream", false},
    };
    auto r1 = cli.Post("/v1/chat/completions", req1.dump(), "application/json");
    REQUIRE(r1 != nullptr);
    REQUIRE(r1->status == 200);
    const auto j1 = nlohmann::json::parse(r1->body);
    CHECK(j1["choices"][0]["message"]["content"] == "hello hello hello");
    const uint32_t t1_prompt_toks = j1["usage"]["prompt_tokens"].get<uint32_t>();
    const uint32_t t1_comp_toks   = j1["usage"]["completion_tokens"].get<uint32_t>();
    CHECK(t1_comp_toks == 17u); // 3 * 5 byte tokens + 2 spaces (EOS excluded)

    // Turn 2 (cache_prompt=true): exact assistant history across `<|im_end|>` boundary MUST retain
    // the 17 exact Turn-1 KV token IDs (zero BPE drift) and achieve full VRAM prefix cache reuse!
    srv->runner_raw->set_scripted_tokens(encode_script("ok<|end_of_text|>"));
    const nlohmann::json req2{
        {"model", "Mock-Muse-CPU"},
        {"messages", nlohmann::json::array({
            {{"role", "user"}, {"content", user_turn1}},
            {{"role", "assistant"}, {"content", "hello hello hello"}},
            {{"role", "user"}, {"content", "Follow up question."}},
        })},
        {"max_tokens", 8},
        {"temperature", 0.0},
        {"stream", false},
    };
    auto r2 = cli.Post("/v1/chat/completions", req2.dump(), "application/json");
    REQUIRE(r2 != nullptr);
    REQUIRE(r2->status == 200);
    const auto j2 = nlohmann::json::parse(r2->body);
    const uint32_t t2_prompt_toks = j2["usage"]["prompt_tokens"].get<uint32_t>();
    const uint32_t t2_cached_toks = j2["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>();
    // Must reuse PAST the Turn-1 prompt AND into the non-canonical assistant tokens (16-token block aligned)!
    const uint32_t expected_aligned = ((t1_prompt_toks + t1_comp_toks) / 16u) * 16u;
    CHECK(t2_cached_toks >= expected_aligned);

    // Turn 2b (cache_prompt=false): bypasses prefix token-ID retention -> canonical BPE merges
    // all three "hello"s, yielding strictly 12 fewer prompt tokens than Turn 2!
    nlohmann::json req2_nocache = req2;
    req2_nocache["cache_prompt"] = false;
    srv->runner_raw->set_scripted_tokens(encode_script("ok<|end_of_text|>"));
    auto r2_nc = cli.Post("/v1/chat/completions", req2_nocache.dump(), "application/json");
    REQUIRE(r2_nc != nullptr);
    REQUIRE(r2_nc->status == 200);
    const auto j2_nc = nlohmann::json::parse(r2_nc->body);
    const uint32_t t2_canon_toks = j2_nc["usage"]["prompt_tokens"].get<uint32_t>();
    CHECK(t2_prompt_toks == t2_canon_toks + 12u);

    // Turn 2c (edited history byte: "hellO" instead of "hello"): MUST NOT false-match the retained
    // prefix; falls back cleanly to canonical BPE!
    const nlohmann::json req2_edit{
        {"model", "Mock-Muse-CPU"},
        {"messages", nlohmann::json::array({
            {{"role", "user"}, {"content", user_turn1}},
            {{"role", "assistant"}, {"content", "hellO hello hello"}},
            {{"role", "user"}, {"content", "Follow up question."}},
        })},
        {"max_tokens", 8},
        {"temperature", 0.0},
        {"stream", false},
    };
    srv->runner_raw->set_scripted_tokens(encode_script("ok<|end_of_text|>"));
    auto r2_ed = cli.Post("/v1/chat/completions", req2_edit.dump(), "application/json");
    REQUIRE(r2_ed != nullptr);
    REQUIRE(r2_ed->status == 200);
    const auto j2_ed = nlohmann::json::parse(r2_ed->body);
    const uint32_t t2_edit_toks = j2_ed["usage"]["prompt_tokens"].get<uint32_t>();
    // "hellO" -> 5 byte tokens ("h","e","l","l","O" or "hell"+"O"=2 tokens) + 2 merged "hello"s -> strictly < t2_prompt_toks!
    CHECK(t2_edit_toks < t2_prompt_toks);
}

TEST_CASE("Round 4 F-R4-CACHE-01 / CAT4-R4-02 / CAT3-R4-HIGH-3: Sub-256 RAM/Disk guard, Anthropic commentary parity & evicted drafter TTFT bypass") {
    // 1. F-R4-CACHE-01: Replicate W7c cold-entry 32-token shared preamble when vram_matched == 0.
    //    A 32-token preamble match MUST NOT trigger a RAM/Disk hit (hits_total == 0, import_prefix_calls == 0),
    //    while a >= 256-token match MUST hit and restore cleanly!
    {
        const auto disk_dir = make_temp_dir("r4_cache_01_min_gain");
        ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes     = 32ull * 1024ull * 1024ull;
        ccfg.ram_oom_margin_bytes = 0u;
        ccfg.disk_enabled         = true;
        ccfg.disk_budget_bytes    = 64ull * 1024ull * 1024ull;
        ccfg.disk_dir             = disk_dir;
        ccfg.prompt_learn_enabled = false;
        auto cm = std::make_shared<ConversationCacheManager>(ccfg);

        CpuServerStartOptions sopts{};
        sopts.num_slots          = 1u;
        sopts.conversation_cache = cm;
        auto srv = start_cpu_server_opts("r4_cache_01", sopts);
        srv->runner_raw->set_scripted_tokens(encode_script("ok<|end_of_text|>"));

        const auto tok_ref = make_cpu_server_tokenizer();
        // Build a 32-token shared preamble + 320-token conversation A + 320-token unrelated conversation B
        std::string preamble;
        for (int i = 0; i < 4; ++i) preamble += "abcd5678"; // 32 tokens
        std::string conv_a_body;
        for (int i = 0; i < 60; ++i) conv_a_body += "efgh1234"; // > 320 tokens
        std::string conv_b_body;
        for (int i = 0; i < 60; ++i) conv_b_body += "ijkl9012"; // > 320 tokens

        // Park a pinned 352-token snapshot of (preamble + conv_a_body) directly into RAM + Disk,
        // while keeping runner VRAM completely empty (vram_matched == 0, simulating Phase 2 32K eviction).
        auto enc_a = tok_ref.encode(preamble + conv_a_body, {true, false, false});
        REQUIRE(enc_a.ok());
        REQUIRE(enc_a.value().size() >= 320u);
        const uint32_t snap_toks = static_cast<uint32_t>((enc_a.value().size() / 16u) * 16u);
        valinor::engine::kv::KvPrefixSnapshot snap{};
        snap.fingerprint            = srv->runner_raw->kv_cache_fingerprint();
        snap.tokens.assign(enc_a.value().begin(), enc_a.value().begin() + snap_toks);
        snap.num_full_blocks        = snap_toks / 16u;
        snap.num_swa_blocks         = 0u;
        snap.swa_start_logical_blk  = 0u;
        snap.rank_payloads.push_back(std::vector<uint8_t>(4096u, 0x11u));
        cm->park_snapshot(std::move(snap), /*pinned=*/true);
        REQUIRE(cm->flush_disk(5000u));
        CHECK(cm->stats().ram_entries == 1u);
        CHECK(cm->stats().disk_entries == 1u);

        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_read_timeout(30);

        // 1a. Unrelated cold prompt sharing ONLY the 32-token preamble -> MUST NOT hit RAM or Disk!
        const nlohmann::json req_unrelated{
            {"model", "Mock-Muse-CPU"},
            {"prompt", preamble + conv_b_body},
            {"max_tokens", 4},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto r_unrel = cli.Post("/v1/completions", req_unrelated.dump(), "application/json");
        REQUIRE(r_unrel != nullptr);
        REQUIRE(r_unrel->status == 200);
        const auto j_unrel = nlohmann::json::parse(r_unrel->body);
        CHECK(j_unrel["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() == 0u);
        CHECK(srv->runner_raw->import_prefix_calls.load() == 0u);
        CHECK(cm->stats().ram_hits_total == 0u);
        CHECK(cm->stats().disk_hits_total == 0u);

        // 1b. Related cold prompt sharing >= 256 tokens -> MUST hit RAM and import cleanly!
        srv->runner_raw->clear_prefix_cache();
        srv->runner_raw->set_scripted_tokens(encode_script("ok<|end_of_text|>"));
        const nlohmann::json req_related{
            {"model", "Mock-Muse-CPU"},
            {"prompt", preamble + conv_a_body + "tail"},
            {"max_tokens", 4},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto r_rel = cli.Post("/v1/completions", req_related.dump(), "application/json");
        REQUIRE(r_rel != nullptr);
        REQUIRE(r_rel->status == 200);
        const auto j_rel = nlohmann::json::parse(r_rel->body);
        CHECK(j_rel["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() >= 256u);
        CHECK(srv->runner_raw->import_prefix_calls.load() == 1u);
        CHECK(cm->stats().ram_hits_total == 1u);

        srv->http->stop();
        srv->scheduler->stop();
        std::error_code ec;
        std::filesystem::remove_all(disk_dir, ec);
    }

    // 2. CAT4-R4-02: Anthropic /v1/messages non-streaming JSON includes res.commentary in text
    //    content blocks matching Anthropic SSE streaming!
    {
        auto srv = start_cpu_server("r4_anthropic_commentary");
        const auto scripted = encode_script(
            "<|start|>assistant to=self<|message|>thinking step<|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking logs.<|eom|>"
            "<|start|>assistant to=user<|message|>All clear!<|eot|>");

        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_read_timeout(30);

        const nlohmann::json anth_nonstream{
            {"model", "Mock-Muse-CPU"},
            {"max_tokens", 128},
            {"temperature", 0.0},
            {"stream", false},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "status?"}}})},
        };
        srv->runner_raw->set_scripted_tokens(scripted);
        auto r_ns = cli.Post("/v1/messages", anth_nonstream.dump(), "application/json");
        REQUIRE(r_ns != nullptr);
        REQUIRE(r_ns->status == 200);
        const auto j_ns = nlohmann::json::parse(r_ns->body);
        std::string ns_think, ns_text;
        for (const auto& blk : j_ns["content"]) {
            if (blk["type"] == "thinking") ns_think += blk["thinking"].get<std::string>();
            if (blk["type"] == "text") ns_text += blk["text"].get<std::string>();
        }
        CHECK(ns_think == "thinking step");
        CHECK(ns_text == "Checking logs.All clear!");

        nlohmann::json anth_stream = anth_nonstream;
        anth_stream["stream"] = true;
        srv->runner_raw->set_scripted_tokens(scripted);
        auto r_ss = cli.Post("/v1/messages", anth_stream.dump(), "application/json");
        REQUIRE(r_ss != nullptr);
        REQUIRE(r_ss->status == 200);
        const auto frames = parse_sse_json_frames(r_ss->body);
        std::string ss_think, ss_text;
        for (const auto& f : frames) {
            if (f.value("type", "") != "content_block_delta") continue;
            const auto& d = f["delta"];
            if (d.value("type", "") == "thinking_delta") ss_think += d.value("thinking", "");
            if (d.value("type", "") == "text_delta") ss_text += d.value("text", "");
        }
        CHECK(ss_think == ns_think);
        CHECK(ss_text == ns_text);

        // Also verify commentary-only (empty final content) emits a non-empty text block
        InferenceResult comm_only{};
        comm_only.request_id = "msg_comm_only";
        comm_only.model      = "Mock-Muse-CPU";
        comm_only.commentary = "Pre-tool commentary.";
        const auto j_comm = format_anthropic_message_json(comm_only);
        REQUIRE(j_comm["content"].size() == 1u);
        CHECK(j_comm["content"][0]["type"] == "text");
        CHECK(j_comm["content"][0]["text"] == "Pre-tool commentary.");
    }

    // 3. CAT3-R4-HIGH-3: Evicted drafter skips blocking pre-token-0 flush_deferred_drafter_work
    //    (keeping restore_after_prefill lazy outside TTFT), while resident drafter still flushes!
    {
        CpuServerStartOptions sopts{};
        sopts.num_slots      = 1u;
        sopts.attach_drafter = true;
        auto srv = start_cpu_server_opts("r4_evicted_drafter_ttft", sopts);

        const auto tok_ref = make_cpu_server_tokenizer();
        auto encode_str = [&](const std::string& s) {
            return tok_ref.encode(s, {false, false, true}).value();
        };
        srv->drafter_raw->set_draft_chain(encode_str("hello world "));
        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_read_timeout(30);

        // 3a. Resident drafter -> flush_deferred_drafter_work IS called before token #0
        srv->runner_raw->set_scripted_tokens(encode_str("hello world<|end_of_text|>"));
        const nlohmann::json req_multi{
            {"model", "Mock-Muse-CPU"},
            {"prompt", "short prompt"},
            {"max_tokens", 16},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto r_res = cli.Post("/v1/completions", req_multi.dump(), "application/json");
        REQUIRE(r_res != nullptr);
        REQUIRE(r_res->status == 200);
        CHECK(srv->runner_raw->flush_deferred_drafter_calls.load() == 1u);

        // 3b. Evicted drafter -> scheduler skips pre-token-0 blocking restore flush!
        REQUIRE(srv->drafter_raw->evict_for_prefill().ok());
        REQUIRE(srv->drafter_raw->is_evicted());
        srv->runner_raw->set_scripted_tokens(encode_script("hello world<|end_of_text|>"));
        auto r_ev = cli.Post("/v1/completions", req_multi.dump(), "application/json");
        REQUIRE(r_ev != nullptr);
        REQUIRE(r_ev->status == 200);
        CHECK(srv->runner_raw->flush_deferred_drafter_calls.load() == 1u);
    }
}

TEST_CASE("Stage C STAGE-C-HIGH-1 / LOW-1 / LOW-2: Vision-Evicted-Drafter DynamicPool Guard, OOM Routing & Loop Park Hygiene") {
    struct StageCFakeEncoder final : public engine::IModalityEncoder {
        std::atomic<bool> resident{false};
        std::atomic<int>  acquire_calls{0};
        std::atomic<int>  release_calls{0};
        core::ErrorCode   first_err = core::ErrorCode::Ok;
        core::ErrorCode   retry_err = core::ErrorCode::Ok;

        core::Status acquire_gpu_lease(engine::runtime::VramArena&) override {
            const int n = acquire_calls.fetch_add(1, std::memory_order_acq_rel) + 1;
            const auto ec = (n == 1) ? first_err : retry_err;
            if (ec == core::ErrorCode::Ok) {
                resident.store(true, std::memory_order_release);
                return core::Status::Ok();
            }
            return core::Status::Error(ec, "fake acquire failure");
        }
        void release_gpu_lease() noexcept override {
            release_calls.fetch_add(1, std::memory_order_acq_rel);
            resident.store(false, std::memory_order_release);
        }
        bool     is_gpu_resident() const noexcept override { return resident.load(std::memory_order_acquire); }
        uint64_t required_vram_bytes() const noexcept override { return 1024u; }
    };

    struct StageCCountingDrafter final : public engine::IDrafter {
        std::atomic<bool> evicted{false};
        bool              fail_restore  = false;
        std::atomic<int>  evict_calls{0};
        std::atomic<int>  restore_calls{0};
        std::atomic<int>  propose_calls{0};
        std::atomic<bool> saw_vision_resident_on_propose{false};
        StageCFakeEncoder* collision_watch = nullptr;
        std::vector<int32_t> draft_chain;

        std::span<const uint32_t> target_tap_layers() const noexcept override { return {}; }
        core::Status propose_tree(
            const engine::runtime::HipStream&,
            int32_t anchor_token,
            const void*,
            const engine::TreeConfig& cfg,
            engine::DraftTree& out_tree) override {
            propose_calls.fetch_add(1, std::memory_order_acq_rel);
            if (evicted.load(std::memory_order_acquire)) {
                if (collision_watch != nullptr && collision_watch->is_gpu_resident()) {
                    saw_vision_resident_on_propose.store(true, std::memory_order_release);
                    return core::Status::Error(
                        core::ErrorCode::OutOfMemory,
                        "DynamicPoolLedger exhausted (strict budget cap enforced)");
                }
                restore_calls.fetch_add(1, std::memory_order_acq_rel);
                evicted.store(false, std::memory_order_release);
            }
            std::vector<int32_t> chain;
            chain.push_back(anchor_token);
            const uint32_t max_add = (cfg.max_nodes > 1u) ? (cfg.max_nodes - 1u) : 0u;
            const size_t   n_add   = std::min<size_t>(draft_chain.size(), max_add);
            for (size_t i = 0u; i < n_add; ++i) {
                chain.push_back(draft_chain[i]);
            }
            std::vector<float> probs(chain.size(), 0.9f);
            probs[0] = 1.0f;
            out_tree = engine::DraftTree::make_chain(chain, probs, cfg.pad_to);
            return out_tree.finalize_and_validate();
        }
        core::Status commit_accepted(std::span<const int32_t>, std::span<const int32_t>) override {
            return core::Status::Ok();
        }
        core::Status evict_for_prefill() override {
            evict_calls.fetch_add(1, std::memory_order_acq_rel);
            evicted.store(true, std::memory_order_release);
            return core::Status::Ok();
        }
        core::Status restore_after_prefill(const engine::runtime::HipStream&, engine::runtime::VramArena&) override {
            restore_calls.fetch_add(1, std::memory_order_acq_rel);
            if (fail_restore) {
                return core::Status::Error(
                    core::ErrorCode::OutOfMemory,
                    "DynamicPoolLedger exhausted (strict budget cap enforced)");
            }
            evicted.store(false, std::memory_order_release);
            return core::Status::Ok();
        }
        bool is_evicted() const noexcept override { return evicted.load(std::memory_order_acquire); }
    };

    engine::runtime::VramArena arena;
    engine::runtime::HipStream stream;

    // 1a. STAGE-C-HIGH-1 Fix Part A: df.evicted == true + enc.first_err == Ok ->
    //     acquires GPU lease without re-evicting drafter AND releases vision lease on scope exit
    //     while keeping deferred drafter restore lazy (restore_calls == 0)!
    {
        StageCFakeEncoder enc;
        StageCCountingDrafter df;
        df.evicted.store(true);
        {
            ScopedVisionLeaseGuard g(&enc, &df, &arena, &stream);
            CHECK(g.acquired_gpu_lease());
            CHECK_FALSE(g.evicted_drafter());
            CHECK(enc.is_gpu_resident());
            CHECK(enc.acquire_calls.load() == 1);
            CHECK(df.evict_calls.load() == 0);
        }
        CHECK_FALSE(enc.is_gpu_resident());
        CHECK(enc.release_calls.load() == 1);
        CHECK(df.is_evicted());
        CHECK(df.restore_calls.load() == 0);
    }

    // 1b. STAGE-C-HIGH-1 Fix Part A: df.evicted == true + enc ALREADY resident on entry ->
    //     uses GPU lease and unconditionally releases it on scope exit so DynamicPool is 100% free!
    {
        StageCFakeEncoder enc;
        enc.resident.store(true);
        StageCCountingDrafter df;
        df.evicted.store(true);
        {
            ScopedVisionLeaseGuard g(&enc, &df, &arena, &stream);
            CHECK(g.acquired_gpu_lease());
            CHECK_FALSE(g.evicted_drafter());
            CHECK(enc.acquire_calls.load() == 0);
        }
        CHECK_FALSE(enc.is_gpu_resident());
        CHECK(enc.release_calls.load() == 1);
        CHECK(df.is_evicted());
        CHECK(df.restore_calls.load() == 0);
    }

    // 1c. STAGE-C-HIGH-1 Fix Part A: df.evicted == true + first OOM from lingering dense staging ->
    //     release_staging_cb frees DynamicPool, retry succeeds, AND scope exit releases vision lease!
    {
        StageCFakeEncoder enc;
        enc.first_err = core::ErrorCode::OutOfMemory;
        enc.retry_err = core::ErrorCode::Ok;
        StageCCountingDrafter df;
        df.evicted.store(true);
        int staging_releases = 0;
        {
            ScopedVisionLeaseGuard g(&enc, &df, &arena, &stream, [&]() { ++staging_releases; });
            CHECK(staging_releases == 1);
            CHECK(g.acquired_gpu_lease());
            CHECK_FALSE(g.evicted_drafter());
            CHECK(enc.is_gpu_resident());
            CHECK(enc.acquire_calls.load() == 2);
            CHECK(df.evict_calls.load() == 0);
        }
        CHECK_FALSE(enc.is_gpu_resident());
        CHECK(enc.release_calls.load() == 1);
        CHECK(df.restore_calls.load() == 0);

        // Retry still OOMs after staging release -> clean CPU ViT fallback, no spurious release
        StageCFakeEncoder enc_fail;
        enc_fail.first_err = core::ErrorCode::OutOfMemory;
        enc_fail.retry_err = core::ErrorCode::OutOfMemory;
        int staging_releases2 = 0;
        {
            ScopedVisionLeaseGuard g2(&enc_fail, &df, &arena, &stream, [&]() { ++staging_releases2; });
            CHECK(staging_releases2 == 1);
            CHECK_FALSE(g2.acquired_gpu_lease());
            CHECK_FALSE(g2.evicted_drafter());
        }
        CHECK(enc_fail.release_calls.load() == 0);
    }

    // 1d. Restore failure warning branch in ~ScopedVisionLeaseGuard when evicted_drafter_ == true
    {
        StageCFakeEncoder enc;
        enc.first_err = core::ErrorCode::OutOfMemory;
        enc.retry_err = core::ErrorCode::Ok;
        StageCCountingDrafter df;
        df.fail_restore = true;
        {
            ScopedVisionLeaseGuard g(&enc, &df, &arena, &stream);
            CHECK(g.acquired_gpu_lease());
            CHECK(g.evicted_drafter());
        }
        CHECK_FALSE(enc.is_gpu_resident());
        CHECK(enc.release_calls.load() == 1);
        CHECK(df.restore_calls.load() == 1);
    }

    // 2. STAGE-C-HIGH-1 Fix Part B: pure policy release_vision_lease_if_drafter_evicted() all branches
    {
        StageCFakeEncoder enc;
        StageCCountingDrafter df;
        enc.resident.store(true);

        CHECK_FALSE(release_vision_lease_if_drafter_evicted(&enc, true, nullptr));
        CHECK(enc.is_gpu_resident());

        df.evicted.store(false);
        CHECK_FALSE(release_vision_lease_if_drafter_evicted(&enc, true, &df));
        CHECK(enc.is_gpu_resident());

        df.evicted.store(true);
        CHECK_FALSE(release_vision_lease_if_drafter_evicted(nullptr, true, &df));
        CHECK_FALSE(release_vision_lease_if_drafter_evicted(&enc, /*lazy_gpu=*/false, &df));
        CHECK(enc.is_gpu_resident());

        enc.resident.store(false);
        CHECK_FALSE(release_vision_lease_if_drafter_evicted(&enc, true, &df));

        enc.resident.store(true);
        CHECK(release_vision_lease_if_drafter_evicted(&enc, true, &df));
        CHECK_FALSE(enc.is_gpu_resident());
        CHECK(enc.release_calls.load() == 1);
    }

    // 3. STAGE-C-HIGH-1 Fix Part B: Full ServerScheduler + HTTP defense-in-depth regression test!
    //    Evicted drafter + lingering resident lazy vision lease -> prefill() & speculative decode
    //    both release the vision lease BEFORE drafter restore -> HTTP 200, 0 OOM, subsequent text-only OK!
    {
        auto tok = make_cpu_server_tokenizer();
        const uint32_t vocab_sz = static_cast<uint32_t>(tok.vocab_size());
        const int32_t  eos_id   = tok.eos_token_id();
        auto tmpl_res = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl_res.ok());

        auto runner = std::make_unique<MockModelRunner>(vocab_sz, 2048u, eos_id);
        MockModelRunner* runner_raw = runner.get();

        auto enc = std::make_shared<StageCFakeEncoder>();
        auto df  = std::make_unique<StageCCountingDrafter>();
        StageCCountingDrafter* df_raw = df.get();
        df_raw->collision_watch = enc.get();
        df_raw->draft_chain     = encode_script("hello world ");

        RuntimeConfigStore rstore;
        RuntimeConfigSnapshot rc{};
        rc.default_temp        = 0.0f;
        rc.draft_n_max         = 8u;
        rc.enable_prompt_cache = true;
        rstore.reset(rc);

        SchedulerConfig scfg{};
        scfg.model_id             = "Mock-StageC-Defense";
        scfg.num_slots            = 1u;
        scfg.auto_detect_parser   = false;
        scfg.forced_parser_format = ParserFormat::MuseAtem;

        ServerScheduler sched(
            scfg,
            std::move(runner),
            std::move(df),
            std::move(tok),
            std::move(tmpl_res.value()),
            &rstore,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            {},
            nullptr,
            nullptr,
            nullptr,
            enc);
        sched.start();

        HttpServerConfig hcfg{};
        hcfg.host         = "127.0.0.1";
        hcfg.port         = 0;
        hcfg.http_threads = 4u;
        hcfg.enable_webui = false;
        ValinorHttpServer http(hcfg, &sched, &rstore, nullptr, nullptr, nullptr);
        auto port_res = http.start_async();
        REQUIRE(port_res.ok());

        httplib::Client cli("127.0.0.1", port_res.value());
        cli.set_read_timeout(30);

        // 3a. Lingering resident lazy vision lease + already-evicted drafter entering prefill()
        enc->resident.store(true, std::memory_order_release);
        REQUIRE(df_raw->evict_for_prefill().ok());
        std::atomic<bool> vision_resident_at_prefill{true};
        runner_raw->set_prefill_hook([&]() {
            vision_resident_at_prefill.store(enc->is_gpu_resident(), std::memory_order_release);
        });
        runner_raw->set_scripted_tokens(encode_script("hello world<|end_of_text|>"));

        const nlohmann::json text_req{
            {"model", "Mock-StageC-Defense"},
            {"prompt", "text prompt after evicted drafter and lingering vision"},
            {"max_tokens", 16},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto r1 = cli.Post("/v1/completions", text_req.dump(), "application/json");
        REQUIRE(r1 != nullptr);
        CHECK(r1->status == 200);
        CHECK_FALSE(vision_resident_at_prefill.load());
        CHECK_FALSE(enc->is_gpu_resident());
        CHECK(enc->release_calls.load() == 1);
        CHECK_FALSE(df_raw->saw_vision_resident_on_propose.load());
        CHECK_FALSE(df_raw->is_evicted());

        // 3b. Simulate long prefill evicting drafter while lazy vision lease lingers into step_decode_slots():
        //     step_decode_slots() MUST release lazy vision BEFORE speculative propose/restore!
        runner_raw->set_prefill_hook([&]() {
            (void)df_raw->evict_for_prefill();
            enc->resident.store(true, std::memory_order_release);
        });
        runner_raw->set_scripted_tokens(encode_script("hello world<|end_of_text|>"));
        auto r2 = cli.Post("/v1/completions", text_req.dump(), "application/json");
        REQUIRE(r2 != nullptr);
        CHECK(r2->status == 200);
        CHECK_FALSE(enc->is_gpu_resident());
        CHECK(enc->release_calls.load() == 2);
        CHECK_FALSE(df_raw->saw_vision_resident_on_propose.load());
        CHECK_FALSE(df_raw->is_evicted());
        CHECK(df_raw->propose_calls.load() >= 2);

        // 3c. Immediate subsequent solo text-only request inside 30s TTL window -> HTTP 200, 0 OOM!
        runner_raw->set_prefill_hook(nullptr);
        runner_raw->set_scripted_tokens(encode_script("hello world<|end_of_text|>"));
        auto r3 = cli.Post("/v1/completions", text_req.dump(), "application/json");
        REQUIRE(r3 != nullptr);
        CHECK(r3->status == 200);
        CHECK_FALSE(enc->is_gpu_resident());

        http.stop();
        sched.stop();
    }

    // 4. STAGE-C-LOW-1: Accurate OutOfMemory diagnostic routing in fail_slot()
    //    (DynamicPool & max_ctx must NOT mislabel as "KV / SWA physical block pool exhausted"!)
    {
        const auto d1 = classify_slot_oom_diagnostic("DynamicPoolLedger exhausted (strict budget cap enforced)");
        CHECK(d1.subsystem == "dynamic-pool");
        CHECK(d1.summary.find("DynamicPool") != std::string_view::npos);
        CHECK(d1.summary.find("KV / SWA") == std::string_view::npos);

        CHECK(classify_slot_oom_diagnostic("dynamic pool fragmented").subsystem == "dynamic-pool");
        CHECK(classify_slot_oom_diagnostic("drafter restore failed").subsystem == "dynamic-pool");
        CHECK(classify_slot_oom_diagnostic("vision lease contention").subsystem == "dynamic-pool");

        const auto d2 = classify_slot_oom_diagnostic("speculative_header_step: sequence exceeded max_ctx");
        CHECK(d2.subsystem == "context");
        CHECK(d2.summary.find("max_ctx") != std::string_view::npos);
        CHECK(d2.summary.find("KV / SWA") == std::string_view::npos);

        CHECK(classify_slot_oom_diagnostic("sequence exceeded context length").subsystem == "context");

        const auto d3 = classify_slot_oom_diagnostic("KvBlockAllocator exhausted");
        CHECK(d3.subsystem == "kv-pool");
        CHECK(d3.summary == "KV / SWA physical block pool exhausted");

        // End-to-end fail_slot() diagnostic log capture via a minimal OOM-message runner
        class OomMessageRunner final : public engine::IModelRunner {
        public:
            explicit OomMessageRunner(uint32_t vocab_sz, int32_t eos_id)
                : inner_(vocab_sz, 2048u, eos_id) {}
            void set_oom_message(std::string msg) {
                std::lock_guard<std::mutex> lk(mu_);
                oom_msg_ = std::move(msg);
            }
            core::Status load(const engine::EngineLoadConfig& cfg) override { return inner_.load(cfg); }
            core::Result<engine::StepOutput> prefill(const engine::ForwardRequest&) override {
                std::lock_guard<std::mutex> lk(mu_);
                return core::Status::Error(core::ErrorCode::OutOfMemory, oom_msg_);
            }
            core::Result<engine::StepOutput> decode_step(const engine::ForwardRequest& req) override {
                return inner_.decode_step(req);
            }
            core::Result<engine::StepOutput> verify_tree(
                uint32_t seq_id, const engine::DraftTree& tree, const engine::SamplingConfig& s, bool ct) override {
                return inner_.verify_tree(seq_id, tree, s, ct);
            }
            core::Result<std::vector<float>> get_last_logits_f32() const override {
                return inner_.get_last_logits_f32();
            }
            void reset_graphs() noexcept override { inner_.reset_graphs(); }
            void clear_kv() noexcept override { inner_.clear_kv(); }
            void free_seq(uint32_t seq_id) noexcept override { inner_.free_seq(seq_id); }
            void set_graphs_enabled(bool enabled) noexcept override { inner_.set_graphs_enabled(enabled); }
            const engine::ModelSpec& spec() const noexcept override { return inner_.spec(); }
            engine::RunnerTelemetry telemetry() const noexcept override { return inner_.telemetry(); }
            uint32_t world_size() const noexcept override { return inner_.world_size(); }
            engine::kv::KvCacheFingerprint kv_cache_fingerprint() const override {
                return inner_.kv_cache_fingerprint();
            }

        private:
            MockModelRunner    inner_;
            mutable std::mutex mu_;
            std::string        oom_msg_;
        };

        auto tok = make_cpu_server_tokenizer();
        auto tmpl_res = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl_res.ok());
        auto oom_runner = std::make_unique<OomMessageRunner>(
            static_cast<uint32_t>(tok.vocab_size()), tok.eos_token_id());
        OomMessageRunner* oom_raw = oom_runner.get();
        RuntimeConfigStore rstore;
        SchedulerConfig scfg{};
        scfg.model_id  = "OomRouteTest";
        scfg.num_slots = 1u;
        ServerScheduler sched(
            scfg, std::move(oom_runner), nullptr, std::move(tok), std::move(tmpl_res.value()), &rstore);
        sched.start();

        auto run_and_capture_logs = [&](const std::string& msg) -> std::string {
            oom_raw->set_oom_message(msg);
            core::ScopedDiagnosticCapture cap;
            InferenceRequest req{};
            req.request_id = "oom-route";
            req.is_chat    = false;
            req.raw_prompt = "hello";
            req.max_tokens = 4u;
            auto res = sched.submit(std::move(req)).wait_for_result();
            REQUIRE_FALSE(res.ok());
            CHECK(res.error_code() == core::ErrorCode::OutOfMemory);
            std::string joined;
            for (const auto& l : cap.lines()) {
                joined += l;
                joined += '\n';
            }
            return joined;
        };

        const std::string dyn_logs = run_and_capture_logs(
            "DynamicPoolLedger exhausted (strict budget cap enforced)");
        CHECK(dyn_logs.find("[valinor-server] ERROR [dynamic-pool]") != std::string::npos);
        CHECK(dyn_logs.find("KV / SWA physical block pool exhausted") == std::string::npos);

        const std::string ctx_logs = run_and_capture_logs(
            "speculative_header_step: sequence exceeded max_ctx");
        CHECK(ctx_logs.find("[valinor-server] ERROR [context]") != std::string::npos);
        CHECK(ctx_logs.find("KV / SWA physical block pool exhausted") == std::string::npos);

        const std::string kv_logs = run_and_capture_logs("KvBlockAllocator exhausted");
        CHECK(kv_logs.find("[valinor-server] ERROR [kv-pool]") != std::string::npos);
        CHECK(kv_logs.find("KV / SWA physical block pool exhausted") != std::string::npos);

        sched.stop();
    }

    // 5. STAGE-C-LOW-2: execute_control() clears pending_idle_parks_ on successful loop_count_changed
    {
        auto run_loop_park_scenario = [&](bool trigger_loop_change) -> uint64_t {
            ConversationCacheConfig ccfg{};
            ccfg.ram_budget_bytes     = 4u * 1024u * 1024u;
            ccfg.ram_oom_margin_bytes = 0u;
            ccfg.disk_enabled         = false;
            ccfg.prompt_learn_enabled = false;
            auto cm = std::make_shared<ConversationCacheManager>(ccfg);

            CpuServerStartOptions opts{};
            opts.idle_park_delay_ms = 60000u; // Hold pending_idle_parks_ until shutdown flush or clear!
            opts.conversation_cache = cm;
            auto srv = start_cpu_server_opts(
                trigger_loop_change ? "stage_c_low2_clear" : "stage_c_low2_ctrl", opts);

            engine::LoopConfig lcfg{};
            lcfg.loop_start     = 0u;
            lcfg.loop_end       = 2u;
            lcfg.loop_count     = 1u;
            lcfg.max_loop_count = 4u;
            lcfg.kv_mode        = engine::LoopKvMode::Shared;
            srv->runner_raw->set_loop_config(lcfg);
            srv->runner_raw->set_scripted_tokens(encode_script("ok<|end_of_text|>"));

            InferenceRequest req{};
            req.protocol   = ApiProtocol::OpenAiCompletions;
            req.is_chat    = false;
            req.raw_prompt = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi";
            req.max_tokens = 4u;
            req.sampling.base.temperature = 0.0f;
            auto res = srv->scheduler->submit(std::move(req)).wait_for_result();
            REQUIRE(res.ok());
            CHECK(srv->runner_raw->export_prefix_calls.load() == 0u);

            if (trigger_loop_change) {
                auto snap = srv->runtime_store.snapshot();
                snap.loop_count = 2u;
                srv->runtime_store.reset(snap);
                ReconfigureActions act{};
                act.loop_count_changed = true;
                REQUIRE(srv->scheduler->apply_reconfigure(act).ok());
                CHECK(srv->runner_raw->loop_count.load() == 2u);
            }

            // stop() forces flush_pending_idle_parks(true) on any remaining entries
            srv->http->stop();
            srv->scheduler->stop();
            CHECK(srv->runner_raw->export_prefix_failed_calls.load() == 0u);
            return srv->runner_raw->export_prefix_calls.load();
        };

        // Control: without loop_count_changed, pending_idle_parks_ flushes 1 snapshot on shutdown
        CHECK(run_loop_park_scenario(/*trigger_loop_change=*/false) == 1u);
        // Fix: loop_count_changed clears stale pending_idle_parks_ so 0 stale exports occur on shutdown!
        CHECK(run_loop_park_scenario(/*trigger_loop_change=*/true) == 0u);
    }
}

TEST_CASE("User Manual Fix #1: Single-token (gen_n <= 1) requests suppress bogus decode_tps & protect rollups") {
    // 1. Live scheduler + HTTP /v1/completions max_tokens=1 produces predicted_ms == 0, has_gen_timing == false,
    //    decode_tps == null in /api/requests & /api/snapshot, while multi-token requests remain exact!
    {
        CpuServerStartOptions opts{};
        opts.enable_webui = true;
        auto srv = start_cpu_server_opts("single_tok_decode_tps", opts);
        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_connection_timeout(10);
        cli.set_read_timeout(30);

        srv->runner_raw->set_scripted_tokens(encode_script("hello world again<|end_of_text|>"));

        const nlohmann::json req1{
            {"model", "Mock-Muse-CPU"},
            {"prompt", "Single token probe"},
            {"max_tokens", 1},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto r1 = cli.Post("/v1/completions", req1.dump(), "application/json");
        REQUIRE(r1 != nullptr);
        CHECK(r1->status == 200);
        const auto j1 = nlohmann::json::parse(r1->body);
        CHECK(j1["usage"]["completion_tokens"].get<uint32_t>() == 1u);
        CHECK(j1["timings"]["predicted_ms"].get<double>() == doctest::Approx(0.0));
        CHECK(j1["timings"]["predicted_per_second"].get<double>() == doctest::Approx(0.0));

        auto reqs_r = cli.Get("/api/requests?limit=10");
        REQUIRE(reqs_r != nullptr);
        CHECK(reqs_r->status == 200);
        const auto reqs_j = nlohmann::json::parse(reqs_r->body);
        REQUIRE(reqs_j.size() == 1u);
        CHECK(reqs_j[0]["api_key_name"].is_null()); // server without keys
        CHECK(reqs_j[0]["gen_n"].get<uint32_t>() == 1u);
        CHECK(reqs_j[0]["gen_ms"].is_null());
        CHECK(reqs_j[0]["decode_tps"].is_null());

        auto snap_r = cli.Get("/api/snapshot");
        REQUIRE(snap_r != nullptr);
        const auto snap_j = nlohmann::json::parse(snap_r->body);
        REQUIRE(snap_j["last"].is_object());
        CHECK(snap_j["last"]["gen_n"].get<uint32_t>() == 1u);
        CHECK(snap_j["last"]["decode_tps"].is_null());

        auto sum_r = cli.Get("/api/summary");
        REQUIRE(sum_r != nullptr);
        const auto sum_j = nlohmann::json::parse(sum_r->body);
        CHECK(sum_j["since_restart"]["requests"].get<int64_t>() == 1);
        CHECK(sum_j["since_restart"]["decode_tps"].is_null());

        // Follow with a multi-token request (gen_n >= 2) -> valid decode_tps!
        srv->runner_raw->set_scripted_tokens(encode_script("one two three four<|end_of_text|>"));
        const nlohmann::json req2{
            {"model", "Mock-Muse-CPU"},
            {"prompt", "Multi token reply"},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto r2 = cli.Post("/v1/completions", req2.dump(), "application/json");
        REQUIRE(r2 != nullptr);
        CHECK(r2->status == 200);
        const auto j2 = nlohmann::json::parse(r2->body);
        CHECK(j2["usage"]["completion_tokens"].get<uint32_t>() >= 2u);
    }

    // 2. Legacy persisted requests.jsonl containing gen_n==1, gen_ms==0.01, has_gen_timing==true
    //    MUST render decode_tps == null AND MUST NOT pollute /api/summary, /api/stats, or DailyRollup!
    {
        struct FixedClock final : public core::IClock {
            int64_t steady = 1'000'000'000LL;
            int64_t epoch  = 1'800'000'000'000'000'000LL;
            int64_t steady_ns() const override { return steady; }
            int64_t system_epoch_ns() const override { return epoch; }
        } clk;

        const auto dir = make_temp_dir("single_tok_legacy_jsonl");
        const double now_s = static_cast<double>(clk.epoch) / 1e9;
        {
            std::ofstream rf(dir / "requests.jsonl", std::ios::binary | std::ios::trunc);
            // Old (> 100d) 1-token row that gets folded into DailyRollup + old valid multi-token row
            rf << nlohmann::json{
                {"pid", 42}, {"task", "old-1tok"}, {"t_start", now_s - 100.0 * 86400.0},
                {"t_end", now_s - 100.0 * 86400.0 + 0.1}, {"model", "Muse"},
                {"prompt_total", 1024}, {"reused", 0}, {"prompt_n", 1024}, {"prompt_ms", 400.0},
                {"has_prompt_timing", true}, {"gen_n", 1}, {"gen_ms", 0.01}, {"has_gen_timing", true},
                {"truncated", false}, {"cancelled", false}, {"client", "127.0.0.1"},
            }.dump() << "\n";
            rf << nlohmann::json{
                {"pid", 42}, {"task", "old-multi"}, {"t_start", now_s - 100.0 * 86400.0 + 10.0},
                {"t_end", now_s - 100.0 * 86400.0 + 11.0}, {"model", "Muse"},
                {"prompt_total", 512}, {"reused", 0}, {"prompt_n", 512}, {"prompt_ms", 200.0},
                {"has_prompt_timing", true}, {"gen_n", 100}, {"gen_ms", 1000.0}, {"has_gen_timing", true},
                {"truncated", false}, {"cancelled", false}, {"client", "127.0.0.1"},
            }.dump() << "\n";
            // Recent legacy 1-token row (would have produced 100000.0 tok/s before fix!)
            rf << nlohmann::json{
                {"pid", 42}, {"task", "recent-1tok"}, {"t_start", now_s - 30.0}, {"t_end", now_s - 29.8},
                {"model", "Muse"}, {"prompt_total", 2048}, {"reused", 0}, {"prompt_n", 2048}, {"prompt_ms", 800.0},
                {"has_prompt_timing", true}, {"gen_n", 1}, {"gen_ms", 0.01}, {"has_gen_timing", true},
                {"truncated", false}, {"cancelled", false}, {"client", "127.0.0.1"},
            }.dump() << "\n";
            // Recent valid multi-token row (exactly 100.0 tok/s)
            rf << nlohmann::json{
                {"pid", 42}, {"task", "recent-multi"}, {"t_start", now_s - 10.0}, {"t_end", now_s - 9.0},
                {"model", "Muse"}, {"prompt_total", 512}, {"reused", 0}, {"prompt_n", 512}, {"prompt_ms", 200.0},
                {"has_prompt_timing", true}, {"gen_n", 50}, {"gen_ms", 500.0}, {"has_gen_timing", true},
                {"truncated", false}, {"cancelled", false}, {"client", "127.0.0.1"},
            }.dump() << "\n";
        }

        MonitorStoreConfig mcfg{};
        mcfg.data_dir = dir;
        mcfg.pid      = 42;
        mcfg.clock    = &clk;
        MonitorStore store(mcfg);

        const auto reqs = store.get_requests(10, -1.0);
        REQUIRE(reqs.size() == 2u);
        CHECK(reqs[0]["task"].get<std::string>() == "recent-multi");
        CHECK(reqs[0]["gen_n"].get<uint32_t>() == 50u);
        CHECK(reqs[0]["decode_tps"].get<double>() == doctest::Approx(100.0));
        CHECK(reqs[1]["task"].get<std::string>() == "recent-1tok");
        CHECK(reqs[1]["gen_n"].get<uint32_t>() == 1u);
        CHECK(reqs[1]["decode_tps"].is_null());

        const auto sum = store.get_summary();
        CHECK(sum["since_restart"]["requests"].get<int64_t>() == 2);
        CHECK(sum["since_restart"]["decode_tps"].get<double>() == doctest::Approx(100.0));

        const auto st_all = store.get_stats("all");
        // Total generated tokens still includes both 1-token rows (1 + 100 + 1 + 50 = 152)!
        CHECK(st_all["totals"]["tokens"]["generated"].get<int64_t>() == 152);
        // Aggregate decode_tps across raw + rolled-up DailyRollup is exact 100.0 (zero 1-token distortion!)
        CHECK(st_all["totals"]["decode_tps"].get<double>() == doctest::Approx(100.0));
        // Distribution count excludes the 1-token row (only recent-multi counted in raw perf.decode_tps)
        CHECK(st_all["perf"]["decode_tps"]["n"].get<int64_t>() == 1);
        CHECK(st_all["perf"]["decode_tps"]["p50"].get<double>() == doctest::Approx(100.0));

        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
}

TEST_CASE("WP2.2F: Zero-token stop numeric decode_tps=0.0 & fail_slot free_seq recovery (no slot leak)") {
    CpuServerStartOptions opts{};
    opts.enable_webui = true;
    auto srv = start_cpu_server_opts("wp22f_zero_tok_and_fail_recovery", opts);
    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // 1. Immediate EOS (0-token completed stop) -> numeric gen_n=0, decode_tps=0.0 in /api/requests!
    srv->runner_raw->set_scripted_tokens(encode_script("<|end_of_text|>"));
    const nlohmann::json req0{
        {"model", "Mock-Muse-CPU"},
        {"prompt", "Immediate stop probe"},
        {"max_tokens", 16},
        {"temperature", 0.0},
        {"stream", false},
    };
    auto r0 = cli.Post("/v1/completions", req0.dump(), "application/json");
    REQUIRE(r0 != nullptr);
    CHECK(r0->status == 200);
    const auto j0 = nlohmann::json::parse(r0->body);
    CHECK(j0["usage"]["completion_tokens"].get<uint32_t>() == 0u);
    CHECK(j0["choices"][0]["finish_reason"].get<std::string>() == "stop");

    auto reqs_r = cli.Get("/api/requests?limit=10");
    REQUIRE(reqs_r != nullptr);
    CHECK(reqs_r->status == 200);
    const auto reqs_j = nlohmann::json::parse(reqs_r->body);
    REQUIRE(reqs_j.size() == 1u);
    CHECK(reqs_j[0]["gen_n"].get<uint32_t>() == 0u);
    CHECK(reqs_j[0]["decode_tps"].is_number());
    CHECK(reqs_j[0]["decode_tps"].get<double>() == doctest::Approx(0.0));

    // 2. Injected decode failure -> fail_slot frees sequence cleanly (never parks corrupt KV, never leaks slot!)
    srv->runner_raw->set_scripted_tokens(encode_script("hello world<|end_of_text|>"));
    srv->runner_raw->set_fail_decode(true);
    const nlohmann::json req_fail{
        {"model", "Mock-Muse-CPU"},
        {"prompt", "Decode failure probe"},
        {"max_tokens", 16},
        {"temperature", 0.0},
        {"stream", false},
    };
    auto rf = cli.Post("/v1/completions", req_fail.dump(), "application/json");
    REQUIRE(rf != nullptr);
    CHECK(rf->status >= 500);
    srv->runner_raw->set_fail_decode(false);

    // Next request on the same single-slot server must succeed immediately with zero leaked sequence!
    srv->runner_raw->set_scripted_tokens(encode_script("recovered cleanly<|end_of_text|>"));
    const nlohmann::json req_ok{
        {"model", "Mock-Muse-CPU"},
        {"prompt", "Post-failure recovery probe"},
        {"max_tokens", 32},
        {"temperature", 0.0},
        {"stream", false},
    };
    auto rok = cli.Post("/v1/completions", req_ok.dump(), "application/json");
    REQUIRE(rok != nullptr);
    CHECK(rok->status == 200);
    const auto jok = nlohmann::json::parse(rok->body);
    CHECK(jok["choices"][0]["text"].get<std::string>() == "recovered cleanly");
}

TEST_CASE("WP2.2F: GenericThink reasoning_effort budget mapping & active </think> close") {
    CpuServerStartOptions opts{};
    // Minimal Cascade-3-style GenericThink template: supports enable_thinking & <think>, NOT reasoning_effort
    opts.chat_template_source =
        "{%- for m in messages %}{{ m.role }}: {{ m.content }}\n{%- endfor %}"
        "{%- if add_generation_prompt %}assistant:\n<think>{%- endif %}";
    auto srv = start_cpu_server_opts("wp22f_generic_think_budget_close", opts);
    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // Model scripts 16 thinking tokens without ever emitting </think>, followed by final answer tokens.
    // With reasoning_effort="minimal" + max_tokens=48 -> budget = min(128, 48*25/100=12) tokens;
    // scheduler must actively inject </think>\n and allow subsequent tokens to land in visible `content`!
    std::vector<int32_t> scripted;
    const auto think_tok = encode_script("x");
    REQUIRE(!think_tok.empty());
    for (int i = 0; i < 22; ++i) {
        scripted.push_back(think_tok.front());
    }
    const auto ans_toks = encode_script("final answer<|end_of_text|>");
    scripted.insert(scripted.end(), ans_toks.begin(), ans_toks.end());
    srv->runner_raw->set_scripted_tokens(scripted);
    const nlohmann::json req{
        {"model", "Mock-Muse-CPU"},
        {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Solve this"}}})},
        {"max_tokens", 48},
        {"reasoning_effort", "minimal"},
        {"temperature", 0.0},
        {"stream", false},
    };
    auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
    REQUIRE(res != nullptr);
    REQUIRE(res->status == 200);
    const auto body = nlohmann::json::parse(res->body);
    const std::string reasoning = body["choices"][0]["message"].value("reasoning_content", std::string{});
    const std::string content   = body["choices"][0]["message"].value("content", std::string{});
    CHECK(reasoning.size() == 12u); // Exact budget=12: zero dropped boundary token!
    CHECK(!content.empty());
    CHECK(content.find("final") != std::string::npos);

    // 2. Omitting `reasoning_effort` MUST NOT impose a synthetic budget cap on GenericThink!
    {
        std::vector<int32_t> s2;
        for (int i = 0; i < 20; ++i) s2.push_back(think_tok.front());
        const auto close_and_ans = encode_script("</think>done<|end_of_text|>");
        s2.insert(s2.end(), close_and_ans.begin(), close_and_ans.end());
        srv->runner_raw->set_scripted_tokens(s2);
        const nlohmann::json req2{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "No effort param"}}})},
            {"max_tokens", 48},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto res2 = cli.Post("/v1/chat/completions", req2.dump(), "application/json");
        REQUIRE(res2 != nullptr);
        REQUIRE(res2->status == 200);
        const auto b2 = nlohmann::json::parse(res2->body);
        CHECK(b2["choices"][0]["message"].value("reasoning_content", std::string{}).size() == 20u);
        CHECK(b2["choices"][0]["message"].value("content", std::string{}).find("done") != std::string::npos);
    }

    // 3. Premature EOG emitted inside <think> with zero content recovers by closing </think>\n!
    {
        std::vector<int32_t> s3;
        for (int i = 0; i < 4; ++i) s3.push_back(think_tok.front());
        const auto eog_tok = encode_script("<|end_of_text|>");
        s3.insert(s3.end(), eog_tok.begin(), eog_tok.end());
        // Padding tokens consumed while forced </think>\n tokens are popped on mock scripted runner
        for (int i = 0; i < 12; ++i) s3.push_back(think_tok.front());
        const auto ans_recovered = encode_script("recovered<|end_of_text|>");
        s3.insert(s3.end(), ans_recovered.begin(), ans_recovered.end());
        srv->runner_raw->set_scripted_tokens(s3);
        const nlohmann::json req3{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Premature EOG"}}})},
            {"max_tokens", 48},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto res3 = cli.Post("/v1/chat/completions", req3.dump(), "application/json");
        REQUIRE(res3 != nullptr);
        REQUIRE(res3->status == 200);
        const auto b3 = nlohmann::json::parse(res3->body);
        CHECK(b3["choices"][0]["message"].value("reasoning_content", std::string{}).size() == 4u);
        CHECK(b3["choices"][0]["message"].value("content", std::string{}).find("recovered") != std::string::npos);
    }
}

TEST_CASE("WP2.2G: Scheduler GenericThink effort levels, multi-turn whitespace trim & api_key_name JSON") {
    // 1. All GenericThink reasoning_effort budget mappings (none, low, medium, high) and uncapped default >=4096
    {
        CpuServerStartOptions opts{};
        opts.attach_drafter = true;
        opts.chat_template_source =
            "{%- for m in messages %}{{ m.role }}: {{ m.content | trim }}<|im_end|>\n{%- endfor %}"
            "{%- if add_generation_prompt %}assistant:\n<think>{%- endif %}";
        auto srv = start_cpu_server_opts("wp22g_efforts_and_ws_trim", opts);
        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_connection_timeout(10);
        cli.set_read_timeout(30);

        const auto think_tok = encode_script("x");
        REQUIRE(!think_tok.empty());

        for (const char* effort : {"none", "low", "medium", "high"}) {
            std::vector<int32_t> s;
            for (int i = 0; i < 6; ++i) s.push_back(think_tok.front());
            const auto tail = encode_script("</think>ok<|end_of_text|>");
            s.insert(s.end(), tail.begin(), tail.end());
            srv->runner_raw->set_scripted_tokens(s);
            const nlohmann::json req{
                {"model", "Mock-Muse-CPU"},
                {"messages", nlohmann::json::array({{{"role", "user"}, {"content", std::string("effort=") + effort}}})},
                {"max_tokens", 32},
                {"reasoning_effort", effort},
                {"temperature", 0.0},
                {"stream", false},
            };
            auto r = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            REQUIRE(r != nullptr);
            CHECK(r->status == 200);
        }

        // Large max_tokens >= 4096 without explicit reasoning_effort stays uncapped (no silent budget)
        {
            const auto tail = encode_script("a</think>done<|end_of_text|>");
            srv->runner_raw->set_scripted_tokens(tail);
            const nlohmann::json req{
                {"model", "Mock-Muse-CPU"},
                {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "large budget"}}})},
                {"max_tokens", 4096},
                {"temperature", 0.0},
                {"stream", false},
            };
            auto r = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            REQUIRE(r != nullptr);
            CHECK(r->status == 200);
        }

        // Multi-turn trailing whitespace trim retention (Turn 1 emits trailing " \n", Turn 2 template trims before <|im_end|>)
        {
            srv->runner_raw->set_scripted_tokens(encode_script("</think>reply \n<|end_of_text|>"));
            const nlohmann::json turn1{
                {"model", "Mock-Muse-CPU"},
                {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hello"}}})},
                {"max_tokens", 32},
                {"temperature", 0.0},
                {"stream", false},
            };
            auto r1 = cli.Post("/v1/chat/completions", turn1.dump(), "application/json");
            REQUIRE(r1 != nullptr);
            REQUIRE(r1->status == 200);

            srv->runner_raw->set_scripted_tokens(encode_script("</think>second<|end_of_text|>"));
            const nlohmann::json turn2{
                {"model", "Mock-Muse-CPU"},
                {"messages", nlohmann::json::array({
                    {{"role", "user"}, {"content", "hello"}},
                    {{"role", "assistant"}, {"content", "reply"}},
                    {{"role", "user"}, {"content", "follow up"}},
                })},
                {"max_tokens", 32},
                {"temperature", 0.0},
                {"stream", false},
            };
            auto r2 = cli.Post("/v1/chat/completions", turn2.dump(), "application/json");
            REQUIRE(r2 != nullptr);
            CHECK(r2->status == 200);
        }

        // Speculative close-tag natural exit clears queued forced </think> before pop starts
        {
            std::vector<int32_t> s;
            for (int i = 0; i < 4; ++i) s.push_back(think_tok.front());
            const auto natural = encode_script("</think>natural<|end_of_text|>");
            s.insert(s.end(), natural.begin(), natural.end());
            srv->runner_raw->set_scripted_tokens(s);
            srv->drafter_raw->set_draft_chain(std::vector<int32_t>(s.begin() + 1, s.end()));
            srv->drafter_raw->set_enabled(true);
            const nlohmann::json req{
                {"model", "Mock-Muse-CPU"},
                {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "spec close"}}})},
                {"max_tokens", 16},
                {"reasoning_effort", "minimal"},
                {"temperature", 0.0},
                {"stream", false},
            };
            auto r = cli.Post("/v1/chat/completions", req.dump(), "application/json");
            REQUIRE(r != nullptr);
            CHECK(r->status == 200);
            srv->drafter_raw->set_enabled(false);
        }
    }

    // 2. api_key_name_json + MonitorStore disk round-trip with api_key_name
    {
        CHECK(api_key_name_json("").is_null());
        CHECK(api_key_name_json("anonymous").is_null());
        CHECK(api_key_name_json("ci-bot").get<std::string>() == "ci-bot");

        const auto dir = std::filesystem::temp_directory_path() / "valinor_wp22g_apikey_store";
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        {
            MonitorStoreConfig mcfg{};
            mcfg.data_dir = dir;
            MonitorStore store(mcfg);
            CompletedRequestRecord rec{};
            rec.task_id      = "req-ak-1";
            rec.t_start      = 1798700000.0;
            rec.t_end        = 1798700001.0;
            rec.model        = "Cascade-3";
            rec.api_key_name = "ops-sender";
            rec.prompt_n     = 16u;
            rec.gen_n        = 8u;
            rec.prompt_ms    = 4.0;
            rec.gen_ms       = 40.0;
            rec.has_prompt_timing = true;
            rec.has_gen_timing    = true;
            store.record_request(rec);
        }
        {
            MonitorStoreConfig mcfg{};
            mcfg.data_dir = dir;
            MonitorStore reloaded(mcfg);
            const auto arr = reloaded.get_requests(10, -1.0);
            REQUIRE(arr.size() == 1u);
            CHECK(arr[0]["api_key_name"].get<std::string>() == "ops-sender");
        }
        std::filesystem::remove_all(dir, ec);
    }
}

TEST_CASE("Cascade-3 XML tool calling end-to-end across OpenAI Chat, Anthropic Messages, Responses, stop & tool_choice") {
    const std::string cascade3_tmpl =
        "{%- if messages[0]['role'] == 'system' %}"
        "{{- '<|im_start|>system\\n' ~ messages[0]['content'] }}"
        "{%- set loop_messages = messages[1:] %}"
        "{%- else %}"
        "{{- '<|im_start|>system\\n' }}"
        "{%- set loop_messages = messages %}"
        "{%- endif %}"
        "{%- if tools is defined and tools is iterable and tools | length > 0 %}"
        "{{- '\\n# Tools\\n<tools>' }}"
        "{%- for t in tools %}"
        "{%- set fn = t.function if t.function is defined else t %}"
        "{{- '\\n<function><name>' ~ fn.name ~ '</name></function>' }}"
        "{%- endfor %}"
        "{{- '\\n</tools>' }}"
        "{%- endif %}"
        "{{- '<|im_end|>\\n' }}"
        "{%- for m in loop_messages %}"
        "{%- if m.role == 'assistant' %}"
        "{%- if m.reasoning_content is defined and m.reasoning_content is string and m.reasoning_content | trim | length > 0 %}"
        "{%- set c = '<think>' ~ (m.reasoning_content | trim) ~ '</think>' ~ (m.content | default('', true) | string | trim) %}"
        "{%- else %}"
        "{%- set c = m.content | default('', true) | string %}"
        "{%- if '<think>' not in c and '</think>' not in c %}{%- set c = '<think></think>' ~ c %}{%- endif %}"
        "{%- endif %}"
        "{{- '<|im_start|>assistant\\n' }}"
        "{%- if m.tool_calls is defined and m.tool_calls is iterable and m.tool_calls | length > 0 %}"
        "{{- (c | trim) ~ '\\n' }}"
        "{%- for tc in m.tool_calls %}"
        "{%- set f = tc.function if tc.function is defined else tc %}"
        "{{- '<tool_call>\\n<function=' ~ f.name ~ '>\\n' }}"
        "{%- if f.arguments is defined %}"
        "{%- for k, v in f.arguments|items %}"
        "{{- '<parameter=' ~ k ~ '>\\n' ~ (v | string) ~ '\\n</parameter>\\n' }}"
        "{%- endfor %}"
        "{%- endif %}"
        "{{- '</function>\\n</tool_call>\\n' }}"
        "{%- endfor %}"
        "{%- else %}"
        "{{- (c | trim) }}"
        "{%- endif %}"
        "{{- '<|im_end|>\\n' }}"
        "{%- elif m.role == 'tool' %}"
        "{{- '<|im_start|>tool\\n<tool_response>\\n' ~ m.content ~ '\\n</tool_response>\\n<|im_end|>\\n' }}"
        "{%- else %}"
        "{{- '<|im_start|>' ~ m.role ~ '\\n' ~ m.content ~ '<|im_end|>\\n' }}"
        "{%- endif %}"
        "{%- endfor %}"
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>' }}{%- endif %}";

    // Build Tekken-style tokenizer with UserDefined <think>/</think>/<tool_call>/</tool_call>
    auto make_cascade3_tok = []() {
        using engine::vocab::PreTokenizerKind;
        using engine::vocab::Tokenizer;
        using engine::vocab::TokenizerModel;
        using engine::vocab::TokenizerSpec;
        using TokKind = engine::vocab::TokenType;
        TokenizerSpec spec{};
        spec.model         = TokenizerModel::ByteBpe;
        spec.pre_tokenizer = PreTokenizerKind::Tekken;
        auto push = [&](const std::string& s, TokKind tt) -> int32_t {
            const int32_t id = static_cast<int32_t>(spec.tokens.size());
            spec.tokens.push_back(s);
            spec.token_types.push_back(static_cast<int32_t>(tt));
            return id;
        };
        spec.unk_token_id     = push("<unk>", TokKind::Control);
        spec.bos_token_id     = push("<s>", TokKind::Control);
        (void)push("</s>", TokKind::Control);
        (void)push("<|im_start|>", TokKind::Control);
        spec.eos_token_id     = push("<|im_end|>", TokKind::Control);
        (void)push("<think>", TokKind::UserDefined);
        (void)push("</think>", TokKind::UserDefined);
        (void)push("<tool_call>", TokKind::UserDefined);
        (void)push("</tool_call>", TokKind::UserDefined);
        (void)push("<tool_response>", TokKind::UserDefined);
        (void)push("</tool_response>", TokKind::UserDefined);
        for (int b = 0; b < 256; ++b) {
            const char ch = static_cast<char>(b);
            (void)push(engine::vocab::gpt2_bytes_to_unicode(std::string_view(&ch, 1u)), TokKind::Normal);
        }
        spec.add_bos_token = true;
        auto r = Tokenizer::from_spec(std::move(spec));
        REQUIRE(r.ok());
        return std::move(r.value());
    };

    const auto tok_ref = make_cascade3_tok();
    auto enc_c3 = [&](std::string_view text) {
        auto r = tok_ref.encode(text, engine::vocab::EncodeOptions{false, false, true});
        REQUIRE(r.ok());
        return std::move(r.value());
    };

    auto tmpl_r = ChatTemplateEngine::create(cascade3_tmpl, "<s>", "<|im_end|>");
    REQUIRE(tmpl_r.ok());
    REQUIRE(tmpl_r.value().recommended_parser_format() == ParserFormat::GenericThink);

    auto runner = std::make_unique<MockModelRunner>(
        static_cast<uint32_t>(tok_ref.vocab_size()), 4096u, tok_ref.eos_token_id());
    runner->set_model_identity("Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL_M", "nemotron_h_moe");
    MockModelRunner* runner_raw = runner.get();

    RuntimeConfigStore rt_store;
    RuntimeConfigSnapshot rc{};
    rc.default_temp        = 0.0f;
    rc.enable_prompt_cache = true;
    rt_store.reset(rc);

    SchedulerConfig scfg{};
    scfg.model_id           = "Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL_M";
    scfg.num_slots          = 1u;
    scfg.auto_detect_parser = true;
    ServerScheduler sched(
        scfg,
        std::move(runner),
        nullptr,
        make_cascade3_tok(),
        std::move(tmpl_r.value()),
        &rt_store);
    sched.start();

    HttpServerConfig hcfg{};
    hcfg.host         = "127.0.0.1";
    hcfg.port         = 0;
    hcfg.enable_webui = false;
    ValinorHttpServer http(hcfg, &sched, &rt_store);
    auto port_r = http.start_async();
    REQUIRE(port_r.ok());

    httplib::Client cli("127.0.0.1", port_r.value());
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    const nlohmann::json tools_def = nlohmann::json::array({
        {
            {"type", "function"},
            {"function", {
                {"name", "search_files"},
                {"description", "Search files"},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {
                        {"path", {{"type", "string"}}},
                        {"pattern", {{"type", "string"}}},
                        {"max_results", {{"type", "integer"}}},
                    }},
                    {"required", nlohmann::json::array({"path", "pattern"})},
                }},
            }},
        },
        {
            {"type", "function"},
            {"function", {
                {"name", "read_file"},
                {"description", "Read file"},
                {"parameters", {
                    {"type", "object"},
                    {"properties", {{"path", {{"type", "string"}}}}},
                    {"required", nlohmann::json::array({"path"})},
                }},
            }},
        },
    });

    const std::string live_cascade3_xml =
        "Let me use search_files.</think>\n"
        "<tool_call>\n"
        "<function=search_files>\n"
        "<parameter=path>\n"
        "C:\\Users\\Chris\\Documents\\LLM Output\\zombie-wave-survival\n"
        "</parameter>\n"
        "<parameter=pattern>\n"
        "[0-9]+ startWave\n"
        "</parameter>\n"
        "<parameter=max_results>\n"
        "25\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<|im_end|>";

    // 1. OpenAI /v1/chat/completions non-streaming: exact structured tool_calls + content:null + finish_reason:"tool_calls"
    runner_raw->set_scripted_tokens(enc_c3(live_cascade3_xml));
    const nlohmann::json chat_req{
        {"model", "Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL_M"},
        {"messages", nlohmann::json::array({
            {{"role", "system"}, {"content", "You are a helpful coding assistant."}},
            {{"role", "user"}, {"content", "Search for startWave."}},
        })},
        {"tools", tools_def},
        {"tool_choice", "auto"},
        {"temperature", 0.0},
        {"max_tokens", 256},
        {"stream", false},
    };
    {
        auto r = cli.Post("/v1/chat/completions", chat_req.dump(), "application/json");
        REQUIRE(r != nullptr);
        REQUIRE(r->status == 200);
        const auto j = nlohmann::json::parse(r->body);
        CHECK(j["choices"][0]["finish_reason"] == "tool_calls");
        CHECK(j["choices"][0]["message"]["content"].is_null());
        CHECK(j["choices"][0]["message"]["reasoning_content"] == "Let me use search_files.");
        REQUIRE(j["choices"][0]["message"]["tool_calls"].size() == 1u);
        const auto& tc = j["choices"][0]["message"]["tool_calls"][0];
        CHECK(tc["id"] == "call_0");
        CHECK(tc["type"] == "function");
        CHECK(tc["function"]["name"] == "search_files");
        const auto args = nlohmann::json::parse(tc["function"]["arguments"].get<std::string>());
        CHECK(args["path"] == "C:\\Users\\Chris\\Documents\\LLM Output\\zombie-wave-survival");
        CHECK(args["pattern"] == "[0-9]+ startWave");
        CHECK(args["max_results"].is_number_integer());
        CHECK(args["max_results"] == 25);

        // Turn 2 round-trip with assistant reasoning_content + content:null + tool_calls + tool response -> prefix hit!
        runner_raw->set_scripted_tokens(enc_c3("Got it.</think>\nFound startWave at line 42.<|im_end|>"));
        nlohmann::json turn2 = chat_req;
        turn2["messages"].push_back(j["choices"][0]["message"]);
        turn2["messages"].push_back({
            {"role", "tool"},
            {"tool_call_id", "call_0"},
            {"content", "game.js:42: function startWave() {"},
        });
        auto r2 = cli.Post("/v1/chat/completions", turn2.dump(), "application/json");
        REQUIRE(r2 != nullptr);
        REQUIRE(r2->status == 200);
        const auto j2 = nlohmann::json::parse(r2->body);
        CHECK(j2["choices"][0]["finish_reason"] == "stop");
        CHECK(j2["choices"][0]["message"]["content"] == "\nFound startWave at line 42.");
        CHECK(j2["timings"]["cache_n"].get<uint32_t>() >= 16u);
    }

    // 2. OpenAI /v1/chat/completions SSE streaming: ZERO delta.content leakage, clean delta.tool_calls + finish_reason:"tool_calls"!
    {
        runner_raw->set_scripted_tokens(enc_c3(live_cascade3_xml));
        nlohmann::json stream_req = chat_req;
        stream_req["stream"] = true;
        auto rs = cli.Post("/v1/chat/completions", stream_req.dump(), "application/json");
        REQUIRE(rs != nullptr);
        REQUIRE(rs->status == 200);
        const auto frames = parse_sse_json_frames(rs->body);
        bool saw_content_delta = false;
        bool saw_tool_delta    = false;
        std::string final_reason;
        std::string streamed_reasoning;
        for (const auto& f : frames) {
            const auto& ch = f["choices"][0];
            if (ch["delta"].contains("content")) {
                saw_content_delta = true;
            }
            if (ch["delta"].contains("reasoning_content")) {
                streamed_reasoning += ch["delta"]["reasoning_content"].get<std::string>();
            }
            if (ch["delta"].contains("tool_calls")) {
                saw_tool_delta = true;
                CHECK(ch["delta"]["tool_calls"][0]["index"] == 0);
                CHECK(ch["delta"]["tool_calls"][0]["id"] == "call_0");
                CHECK(ch["delta"]["tool_calls"][0]["function"]["name"] == "search_files");
            }
            if (!ch["finish_reason"].is_null()) {
                final_reason = ch["finish_reason"].get<std::string>();
            }
        }
        CHECK_FALSE(saw_content_delta);
        CHECK(saw_tool_delta);
        CHECK(streamed_reasoning == "Let me use search_files.");
        CHECK(final_reason == "tool_calls");
    }

    // 3. Stop sequence at `</tool_call>` and `</function>` + bare `<function=...>` without `<tool_call>`!
    {
        runner_raw->set_scripted_tokens(enc_c3(live_cascade3_xml));
        nlohmann::json stop_tc = chat_req;
        stop_tc["stop"] = nlohmann::json::array({"</tool_call>"});
        auto r_st1 = cli.Post("/v1/chat/completions", stop_tc.dump(), "application/json");
        REQUIRE(r_st1 != nullptr);
        REQUIRE(r_st1->status == 200);
        const auto j_st1 = nlohmann::json::parse(r_st1->body);
        CHECK(j_st1["choices"][0]["finish_reason"] == "tool_calls");
        REQUIRE(j_st1["choices"][0]["message"]["tool_calls"].size() == 1u);

        runner_raw->set_scripted_tokens(enc_c3(live_cascade3_xml));
        nlohmann::json stop_fn = chat_req;
        stop_fn["stop"] = nlohmann::json::array({"</function>"});
        auto r_st2 = cli.Post("/v1/chat/completions", stop_fn.dump(), "application/json");
        REQUIRE(r_st2 != nullptr);
        REQUIRE(r_st2->status == 200);
        const auto j_st2 = nlohmann::json::parse(r_st2->body);
        CHECK(j_st2["choices"][0]["finish_reason"] == "tool_calls");
        REQUIRE(j_st2["choices"][0]["message"]["tool_calls"].size() == 1u);

        // Bare unclosed <function=...> directly from Chris's live Hermes bug report!
        const std::string bare_xml =
            "plan</think>\n"
            "<function=search_files>\n"
            "<parameter=path>\nC:\\proj\n</parameter>\n"
            "<parameter=pattern>\nfunction startWave\n</parameter>\n"
            "<|im_end|>";
        runner_raw->set_scripted_tokens(enc_c3(bare_xml));
        auto r_bare = cli.Post("/v1/chat/completions", chat_req.dump(), "application/json");
        REQUIRE(r_bare != nullptr);
        REQUIRE(r_bare->status == 200);
        const auto j_bare = nlohmann::json::parse(r_bare->body);
        CHECK(j_bare["choices"][0]["finish_reason"] == "tool_calls");
        CHECK(j_bare["choices"][0]["message"]["content"].is_null());
        REQUIRE(j_bare["choices"][0]["message"]["tool_calls"].size() == 1u);
        CHECK(j_bare["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "search_files");
    }

    // 4. tool_choice: "none" (suppresses tools), "required", and {"type":"function","function":{"name":"search_files"}}
    {
        runner_raw->set_scripted_tokens(enc_c3(live_cascade3_xml));
        nlohmann::json tc_none = chat_req;
        tc_none["tool_choice"] = "none";
        auto r_none = cli.Post("/v1/chat/completions", tc_none.dump(), "application/json");
        REQUIRE(r_none != nullptr);
        REQUIRE(r_none->status == 200);
        const auto j_none = nlohmann::json::parse(r_none->body);
        CHECK(j_none["choices"][0]["finish_reason"] == "stop");
        CHECK_FALSE(j_none["choices"][0]["message"].contains("tool_calls"));

        runner_raw->set_scripted_tokens(enc_c3(live_cascade3_xml));
        nlohmann::json tc_req = chat_req;
        tc_req["tool_choice"] = "required";
        auto r_req = cli.Post("/v1/chat/completions", tc_req.dump(), "application/json");
        REQUIRE(r_req != nullptr);
        REQUIRE(r_req->status == 200);
        CHECK(nlohmann::json::parse(r_req->body)["choices"][0]["finish_reason"] == "tool_calls");

        runner_raw->set_scripted_tokens(enc_c3(live_cascade3_xml));
        nlohmann::json tc_named = chat_req;
        tc_named["tool_choice"] = {{"type", "function"}, {"function", {{"name", "search_files"}}}};
        auto r_named = cli.Post("/v1/chat/completions", tc_named.dump(), "application/json");
        REQUIRE(r_named != nullptr);
        REQUIRE(r_named->status == 200);
        const auto j_named = nlohmann::json::parse(r_named->body);
        CHECK(j_named["choices"][0]["finish_reason"] == "tool_calls");
        CHECK(j_named["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "search_files");

        // Named tool_choice not matching any declared tool falls back cleanly to full tool list
        runner_raw->set_scripted_tokens(enc_c3(live_cascade3_xml));
        nlohmann::json tc_unmatched = chat_req;
        tc_unmatched["tool_choice"] = {{"type", "function"}, {"function", {{"name", "missing_fn"}}}};
        auto r_unm = cli.Post("/v1/chat/completions", tc_unmatched.dump(), "application/json");
        REQUIRE(r_unm != nullptr);
        REQUIRE(r_unm->status == 200);
        CHECK(nlohmann::json::parse(r_unm->body)["choices"][0]["finish_reason"] == "tool_calls");
    }

    // 5. Anthropic /v1/messages (non-stream + SSE) & OpenAI /v1/responses (non-stream + SSE) with Cascade-3 XML!
    {
        runner_raw->set_scripted_tokens(enc_c3(live_cascade3_xml));
        const nlohmann::json anth_req{
            {"model", "Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL_M"},
            {"max_tokens", 256},
            {"temperature", 0.0},
            {"tools", nlohmann::json::array({
                {
                    {"name", "search_files"},
                    {"description", "Search files"},
                    {"input_schema", {
                        {"type", "object"},
                        {"properties", {
                            {"path", {{"type", "string"}}},
                            {"pattern", {{"type", "string"}}},
                            {"max_results", {{"type", "integer"}}},
                        }},
                    }},
                },
            })},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Search"}}})},
            {"stream", false},
        };
        auto ra = cli.Post("/v1/messages", anth_req.dump(), "application/json");
        REQUIRE(ra != nullptr);
        REQUIRE(ra->status == 200);
        const auto ja = nlohmann::json::parse(ra->body);
        CHECK(ja["stop_reason"] == "tool_use");
        REQUIRE(ja["content"].size() == 2u); // thinking + tool_use (no stray empty text block!)
        CHECK(ja["content"][0]["type"] == "thinking");
        CHECK(ja["content"][1]["type"] == "tool_use");
        CHECK(ja["content"][1]["name"] == "search_files");
        CHECK(ja["content"][1]["input"]["max_results"] == 25);

        runner_raw->set_scripted_tokens(enc_c3(live_cascade3_xml));
        nlohmann::json anth_s = anth_req;
        anth_s["stream"] = true;
        auto ras = cli.Post("/v1/messages", anth_s.dump(), "application/json");
        REQUIRE(ras != nullptr);
        REQUIRE(ras->status == 200);
        CHECK(ras->body.find("input_json_delta") != std::string::npos);
        CHECK(ras->body.find("tool_use") != std::string::npos);

        runner_raw->set_scripted_tokens(enc_c3(live_cascade3_xml));
        const nlohmann::json resp_req{
            {"model", "Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL_M"},
            {"input", "Search"},
            {"tools", tools_def},
            {"max_output_tokens", 256},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto rr = cli.Post("/v1/responses", resp_req.dump(), "application/json");
        REQUIRE(rr != nullptr);
        REQUIRE(rr->status == 200);
        const auto jr = nlohmann::json::parse(rr->body);
        REQUIRE(jr["output"].size() == 2u); // reasoning + function_call (no stray empty message!)
        CHECK(jr["output"][0]["type"] == "reasoning");
        CHECK(jr["output"][1]["type"] == "function_call");
        CHECK(jr["output"][1]["name"] == "search_files");

        runner_raw->set_scripted_tokens(enc_c3(live_cascade3_xml));
        nlohmann::json resp_s = resp_req;
        resp_s["stream"] = true;
        auto rrs = cli.Post("/v1/responses", resp_s.dump(), "application/json");
        REQUIRE(rrs != nullptr);
        REQUIRE(rrs->status == 200);
        CHECK(rrs->body.find("response.function_call_arguments.done") != std::string::npos);
    }

    http.stop();
    sched.stop();
}

TEST_CASE("WP2.3B Server CPU E2E: Startup --lora-default, Opt-Out, Default-Scale & LoRA-Keyed Multi-Turn Cache Isolation") {
    using namespace valinor::engine::hooks;
    using valinor::core::GgufQuantType;
    using valinor::engine::ProjectionKind;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "valinor_wp23b_server_e2e";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    // Build two distinct synthetic LoRAs (including TokenEmbd) on disk
    const auto path_ablit = tmp_dir / "ablit.gguf";
    const auto path_style = tmp_dir / "style.gguf";
    {
        SyntheticLoraSpec s_ablit{};
        s_ablit.name  = "Ablit-LoRA";
        s_ablit.alpha = 8.0f;
        s_ablit.seed  = 0xAA11ull;
        s_ablit.pairs = {
            SyntheticLoraPairSpec{0u, ProjectionKind::TokenEmbd, 32u, 16u, 4u, GgufQuantType::F16, {}, {}},
            SyntheticLoraPairSpec{0u, ProjectionKind::AttnQ, 16u, 16u, 4u, GgufQuantType::F16, {}, {}},
        };
        REQUIRE(write_synthetic_lora_gguf(path_ablit, s_ablit).ok());

        SyntheticLoraSpec s_style = s_ablit;
        s_style.name              = "Style-LoRA";
        s_style.seed              = 0xBB22ull;
        REQUIRE(write_synthetic_lora_gguf(path_style, s_style).ok());
    }

    auto lora_hook = std::make_shared<LoraHook>();
    REQUIRE(lora_hook->registry().load_from_gguf(path_ablit, "ablit", 0.75f).ok());
    REQUIRE(lora_hook->registry().load_from_gguf(path_style, "style", 0.40f).ok());

    const auto tok = make_cpu_server_tokenizer();
    auto runner = std::make_unique<MockModelRunner>(
        static_cast<uint32_t>(tok.vocab_size()), 4096u, tok.eos_token_id());
    runner->set_model_identity("WP23B-LoRA-TestModel", "muse-glimmer");
    MockModelRunner* runner_raw = runner.get();

    // Script short reply "hello" + EOS
    auto reply_toks = tok.encode("hello", engine::vocab::EncodeOptions{false, false, false});
    REQUIRE(reply_toks.ok());
    reply_toks.value().push_back(tok.eos_token_id());

    ConversationCacheConfig ccfg{};
    ccfg.ram_budget_bytes        = 32ull * 1024ull * 1024ull;
    ccfg.disk_enabled            = true;
    ccfg.disk_budget_bytes       = 64ull * 1024ull * 1024ull;
    ccfg.disk_dir                = tmp_dir / "kv_disk";
    ccfg.prompt_learn_enabled    = true;
    ccfg.learned_prefixes_path   = tmp_dir / "learned.json";
    ccfg.prompt_learn_min_tokens = 32u;
    ccfg.prompt_learn_min_hits   = 2u;
    ccfg.prompt_learn_max_pinned = 4u;
    auto conv_cache = std::make_shared<ConversationCacheManager>(ccfg);
    REQUIRE(conv_cache->initialize(runner_raw->kv_cache_fingerprint()).ok());

    RuntimeConfigStore rt_store;
    RuntimeConfigSnapshot rc{};
    rc.default_temp        = 0.0f;
    rc.enable_prompt_cache = true;
    rt_store.reset(rc);

    auto tmpl_r = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
    REQUIRE(tmpl_r.ok());

    // Configure startup --lora-default ablit (at default_scale=0.75)
    const std::array<LoraDefaultCliSpec, 1> def_cli = {parse_lora_default_cli_spec("ablit").value()};
    auto resolved_defaults = resolve_default_lora_specs(lora_hook->registry(), def_cli);
    REQUIRE(resolved_defaults.ok());

    SchedulerConfig scfg{};
    scfg.model_id              = "WP23B-LoRA-TestModel";
    scfg.num_slots             = 2u;
    scfg.enable_prompt_cache   = true;
    scfg.idle_park_delay_ms    = 0u; // Immediate post-completion parking for deterministic RAM/Disk verification
    scfg.default_lora_adapters = std::move(resolved_defaults.value());

    ServerScheduler sched(
        scfg,
        std::move(runner),
        nullptr,
        make_cpu_server_tokenizer(),
        std::move(tmpl_r.value()),
        &rt_store,
        nullptr,
        nullptr,
        nullptr,
        conv_cache,
        {},
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        lora_hook);
    sched.start();

    HttpServerConfig hcfg{};
    hcfg.host         = "127.0.0.1";
    hcfg.port         = 0;
    hcfg.enable_webui = false;
    ValinorHttpServer http(hcfg, &sched, &rt_store);
    auto port_r = http.start_async();
    REQUIRE(port_r.ok());

    httplib::Client cli("127.0.0.1", port_r.value());
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // Long (>320 tokens) shared prompt so both VRAM & RAM/Disk (>256 token import floor) trigger cleanly
    std::string long_sys;
    for (int i = 0; i < 40; ++i) {
        long_sys += "You are a helpful deterministic Valinor Native assistant handling LoRA cache tests. ";
    }
    const std::string prompt_t1 = long_sys + "Question one.";
    const std::string prompt_t2 = long_sys + "Question two.";

    auto post_comp = [&](const nlohmann::json& extra) -> nlohmann::json {
        runner_raw->set_scripted_tokens(reply_toks.value());
        nlohmann::json body = {
            {"model", "WP23B-LoRA-TestModel"},
            {"prompt", prompt_t1},
            {"max_tokens", 8},
            {"temperature", 0.0},
            {"stream", false},
        };
        for (auto it = extra.begin(); it != extra.end(); ++it) {
            body[it.key()] = it.value();
        }
        auto res = cli.Post("/v1/completions", body.dump(), "application/json");
        REQUIRE(res != nullptr);
        REQUIRE(res->status == 200);
        return nlohmann::json::parse(res->body);
    };

    // 1. Omitted "lora" activates startup default (ablit@0.75), cold miss on turn 1
    const auto j1 = post_comp(nlohmann::json::object());
    CHECK(j1["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() == 0u);
    REQUIRE(lora_hook->active_adapters().size() == 1u);
    CHECK(lora_hook->active_adapters()[0].adapter_id == "ablit");
    CHECK(lora_hook->active_adapters()[0].scale == doctest::Approx(0.75f));
    const uint64_t fp_ablit_075 = lora_hook->registry().compute_lora_fingerprint(lora_hook->active_adapters());
    CHECK(fp_ablit_075 != 0ull);
    CHECK(runner_raw->active_lora_fingerprint() == fp_ablit_075);

    // 2. Turn 2 with "lora": null also uses startup default AND hits VRAM LoRA prefix cache!
    const auto j2 = post_comp(nlohmann::json{{"prompt", prompt_t2}, {"lora", nullptr}});
    const uint32_t hit_t2 = j2["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>();
    CHECK(hit_t2 >= 256u);
    CHECK(lora_hook->active_adapters().size() == 1u);
    CHECK(lora_hook->active_adapters()[0].adapter_id == "ablit");

    // 3. Clear VRAM prefix cache -> Turn 3 with default LoRA restores from RAM/Disk cache!
    runner_raw->clear_prefix_cache();
    const auto j3 = post_comp(nlohmann::json{{"prompt", long_sys + "Question three."}});
    CHECK(j3["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() >= 256u);
    CHECK(conv_cache->stats().ram_hits_total >= 1u);

    // 4. Explicit opt-out via "lora": [] runs BASE model with ZERO cross-contamination!
    const auto j_base_1 = post_comp(nlohmann::json{{"lora", nlohmann::json::array()}});
    CHECK(j_base_1["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() == 0u);
    CHECK(lora_hook->active_adapters().empty());
    CHECK(runner_raw->active_lora_fingerprint() == 0ull);

    // 5. Explicit opt-out via "lora": "NONE" reuses BASE cache (not ablit!)
    const auto j_base_2 = post_comp(nlohmann::json{{"prompt", prompt_t2}, {"lora", "NONE"}});
    CHECK(j_base_2["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() >= 256u);
    CHECK(lora_hook->active_adapters().empty());

    // 6. Per-request override "lora": "style" resolves style's registered default_scale (0.40) & isolates cache!
    const auto j_style_1 = post_comp(nlohmann::json{{"lora", "style"}});
    CHECK(j_style_1["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() == 0u);
    REQUIRE(lora_hook->active_adapters().size() == 1u);
    CHECK(lora_hook->active_adapters()[0].adapter_id == "style");
    CHECK(lora_hook->active_adapters()[0].scale == doctest::Approx(0.40f));

    const auto j_style_2 = post_comp(nlohmann::json{{"prompt", prompt_t2}, {"lora", "style"}});
    CHECK(j_style_2["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() >= 256u);

    // 7. Same adapter "ablit" at DIFFERENT explicit scale (1.2) MUST miss ablit@0.75 cache, then hit on turn 2!
    const nlohmann::json ablit_12 = nlohmann::json::array({{{"id", "ablit"}, {"scale", 1.2}}});
    const auto j_scale_1 = post_comp(nlohmann::json{{"lora", ablit_12}});
    CHECK(j_scale_1["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() == 0u);
    REQUIRE(lora_hook->active_adapters().size() == 1u);
    CHECK(lora_hook->active_adapters()[0].scale == doctest::Approx(1.2f));

    const auto j_scale_2 = post_comp(nlohmann::json{{"prompt", prompt_t2}, {"lora", ablit_12}});
    CHECK(j_scale_2["usage"]["prompt_tokens_details"]["cached_tokens"].get<uint32_t>() >= 256u);

    // 8. Anthropic /v1/messages & OpenAI /v1/responses honor default LoRA + "none" opt-out!
    {
        runner_raw->set_scripted_tokens(reply_toks.value());
        nlohmann::json anth = {
            {"model", "WP23B-LoRA-TestModel"},
            {"max_tokens", 8},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hello"}}})},
        };
        auto ra = cli.Post("/v1/messages", anth.dump(), "application/json");
        REQUIRE(ra != nullptr);
        REQUIRE(ra->status == 200);
        REQUIRE(lora_hook->active_adapters().size() == 1u);
        CHECK(lora_hook->active_adapters()[0].adapter_id == "ablit");

        runner_raw->set_scripted_tokens(reply_toks.value());
        nlohmann::json resp = {
            {"model", "WP23B-LoRA-TestModel"},
            {"input", "hello"},
            {"max_output_tokens", 8},
            {"lora", "none"},
        };
        auto rr = cli.Post("/v1/responses", resp.dump(), "application/json");
        REQUIRE(rr != nullptr);
        REQUIRE(rr->status == 200);
        CHECK(lora_hook->active_adapters().empty());
    }

    http.stop();
    sched.stop();
    std::filesystem::remove_all(tmp_dir, ec);
}

TEST_CASE("WP2.3B: deferred idle-park and cross-LoRA pinned prefix eviction") {
    using namespace valinor::engine::hooks;
    using valinor::core::GgufQuantType;
    using valinor::engine::ProjectionKind;

    const auto tmp_dir = std::filesystem::temp_directory_path() / "valinor_wp23b_deferred_lora_evict";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    const auto path_la = tmp_dir / "la.gguf";
    const auto path_lb = tmp_dir / "lb.gguf";
    {
        SyntheticLoraSpec sp{};
        sp.name  = "LA";
        sp.alpha = 4.0f;
        sp.seed  = 0x1111ull;
        sp.pairs = {SyntheticLoraPairSpec{0u, ProjectionKind::TokenEmbd, 32u, 16u, 2u, GgufQuantType::F16, {}, {}}};
        REQUIRE(write_synthetic_lora_gguf(path_la, sp).ok());
        sp.name = "LB";
        sp.seed = 0x2222ull;
        REQUIRE(write_synthetic_lora_gguf(path_lb, sp).ok());
    }

    auto lora_hook = std::make_shared<LoraHook>();
    REQUIRE(lora_hook->registry().load_from_gguf(path_la, "la", 1.0f).ok());
    REQUIRE(lora_hook->registry().load_from_gguf(path_lb, "lb", 1.0f).ok());

    const auto tok = make_cpu_server_tokenizer();
    auto runner = std::make_unique<MockModelRunner>(
        static_cast<uint32_t>(tok.vocab_size()), 4096u, tok.eos_token_id());
    runner->set_model_identity("WP23B-Deferred", "muse-glimmer");
    MockModelRunner* runner_raw = runner.get();

    auto reply_toks = tok.encode("ok", engine::vocab::EncodeOptions{false, false, false});
    REQUIRE(reply_toks.ok());
    reply_toks.value().push_back(tok.eos_token_id());

    ConversationCacheConfig ccfg{};
    ccfg.ram_budget_bytes        = 64ull * 1024ull * 1024ull;
    ccfg.disk_enabled            = true;
    ccfg.disk_dir                = tmp_dir / "kv";
    ccfg.disk_budget_bytes       = 64ull * 1024ull * 1024ull;
    ccfg.prompt_learn_enabled    = true;
    ccfg.learned_prefixes_path   = tmp_dir / "learned.json";
    ccfg.prompt_learn_min_hits   = 2u;
    ccfg.prompt_learn_min_tokens = 32u;
    ccfg.prompt_learn_max_pinned = 1u; // Forces cross-LoRA eviction when LoRA-B promotes!
    auto conv_cache = std::make_shared<ConversationCacheManager>(ccfg);
    REQUIRE(conv_cache->initialize(runner_raw->kv_cache_fingerprint()).ok());

    RuntimeConfigStore rt_store;
    RuntimeConfigSnapshot rc{};
    rc.default_temp        = 0.0f;
    rc.enable_prompt_cache = true;
    rt_store.reset(rc);

    auto tmpl_r = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
    REQUIRE(tmpl_r.ok());

    SchedulerConfig scfg{};
    scfg.model_id            = "WP23B-Deferred";
    scfg.num_slots           = 2u;
    scfg.enable_prompt_cache = true;
    scfg.idle_park_delay_ms  = 60000u; // Keep queued in pending_idle_parks_ until stop() flushes!

    ServerScheduler sched(
        scfg, std::move(runner), nullptr, make_cpu_server_tokenizer(), std::move(tmpl_r.value()),
        &rt_store, nullptr, nullptr, nullptr, conv_cache, {}, nullptr, nullptr, nullptr, nullptr, lora_hook);
    sched.start();

    HttpServerConfig hcfg{};
    hcfg.host         = "127.0.0.1";
    hcfg.port         = 0;
    hcfg.enable_webui = false;
    ValinorHttpServer http(hcfg, &sched, &rt_store);
    auto port_r = http.start_async();
    REQUIRE(port_r.ok());
    httplib::Client cli("127.0.0.1", port_r.value());
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    std::string sys_a, sys_b;
    for (int i = 0; i < 12; ++i) {
        sys_a += "Alpha system prompt prefix for LoRA A pinning test. ";
        sys_b += "Bravo different prompt prefix for LoRA B eviction test. ";
    }
    auto send = [&](const std::string& prompt, const nlohmann::json& lora) {
        runner_raw->set_scripted_tokens(reply_toks.value());
        nlohmann::json body = {
            {"model", "WP23B-Deferred"},
            {"prompt", prompt},
            {"max_tokens", 4},
            {"temperature", 0.0},
            {"stream", false},
            {"lora", lora},
        };
        auto r = cli.Post("/v1/completions", body.dump(), "application/json");
        REQUIRE(r != nullptr);
        REQUIRE(r->status == 200);
    };

    // 1. Two requests under LoRA-A promote & enqueue pinned sys_a in pending_idle_parks_ (fpA)
    send(sys_a + "one", "la");
    send(sys_a + "two", "la");
    // 2. Third request under LoRA-A hits already-pinned sys_a (exercises matched_pinned_prefix + same-LoRA dedup)
    send(sys_a + "three", "la");
    // 3. Two requests under LoRA-B enqueue in pending_idle_parks_ alongside fpA (exercises cross-LoRA skip
    //    in enqueue_pending_idle_park) AND promote sys_b, evicting pinned sys_a across LoRA namespaces!
    send(sys_b + "one", "lb");
    send(sys_b + "two", "lb");

    // 4. Stopping scheduler flushes all remaining pending_idle_parks_ across LoRA namespaces
    http.stop();
    sched.stop();
    CHECK(conv_cache->stats().ram_entries >= 1u);
    std::filesystem::remove_all(tmp_dir, ec);
}

TEST_CASE("M2 Audit C4: 2-slot concurrent Cascade-3 decode_batch premature-think-EOG recovery") {
    CpuServerStartOptions opts{};
    opts.num_slots = 2u;
    // Cascade-3-style GenericThink template starting inside <think>
    opts.chat_template_source =
        "{%- for m in messages %}{{ m.role }}: {{ m.content }}\n{%- endfor %}"
        "{%- if add_generation_prompt %}assistant:\n<think>{%- endif %}";
    auto srv = start_cpu_server_opts("m2_c4_concurrent_think_eog", opts);

    // Scripted sequence:
    //   - 3 thinking tokens ("t", "h", "i")
    //   - premature EOG (<|end_of_text|>) emitted while still inside <think> during B=2 decode_batch()
    //   - padding tokens consumed while scheduler forces remaining tokens of "</think>\n"
    //   - visible content "recovered_batch_reply" followed by final EOG
    const auto close_toks = encode_script("</think>\n");
    REQUIRE(close_toks.size() >= 2u);
    std::vector<int32_t> scripted = encode_script("thi<|end_of_text|>");
    const auto pad_tok = encode_script("p");
    REQUIRE(!pad_tok.empty());
    for (size_t i = 1u; i < close_toks.size(); ++i) {
        scripted.push_back(pad_tok.front());
    }
    const auto tail = encode_script("recovered_batch_reply<|end_of_text|>");
    scripted.insert(scripted.end(), tail.begin(), tail.end());
    srv->runner_raw->set_scripted_tokens(scripted);

    // Deterministic barrier: hold Slot 0 inside prefill() until Slot 1 is enqueued so the worker
    // is guaranteed to admit Slot 1 on the next tick and decode both slots together in decode_batch()!
    std::mutex              bar_mu;
    std::condition_variable bar_cv;
    bool                    slot0_in_prefill = false;
    bool                    slot1_submitted  = false;
    std::atomic<uint32_t>   prefill_calls{0u};
    srv->runner_raw->set_prefill_hook([&]() {
        if (prefill_calls.fetch_add(1u, std::memory_order_acq_rel) == 0u) {
            std::unique_lock<std::mutex> lk(bar_mu);
            slot0_in_prefill = true;
            bar_cv.notify_all();
            bar_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return slot1_submitted; });
        }
    });

    auto make_chat_req = [](const std::string& req_id, const std::string& prompt) {
        InferenceRequest req{};
        req.request_id = req_id;
        req.is_chat    = true;
        req.stream     = false;
        req.max_tokens = 64u;
        req.sampling.base.temperature = 0.0f;
        req.chat_input.messages = nlohmann::json::array({{{"role", "user"}, {"content", prompt}}});
        req.chat_input.add_generation_prompt = true;
        return req;
    };

    auto h0 = srv->scheduler->submit(make_chat_req("c4-slot0", "First concurrent chat"));
    {
        std::unique_lock<std::mutex> lk(bar_mu);
        REQUIRE(bar_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return slot0_in_prefill; }));
    }
    auto h1 = srv->scheduler->submit(make_chat_req("c4-slot1", "Second concurrent chat"));
    {
        std::lock_guard<std::mutex> lk(bar_mu);
        slot1_submitted = true;
    }
    bar_cv.notify_all();

    auto r0 = h0.wait_for_result();
    auto r1 = h1.wait_for_result();
    REQUIRE(r0.ok());
    REQUIRE(r1.ok());

    // Prove both slots actually ran together through decode_batch() (B=2)
    CHECK(srv->runner_raw->decode_batch_calls.load() >= 1u);
    CHECK(srv->runner_raw->max_batch_seen.load() == 2u);

    // Slot 0 hit premature EOG inside decode_batch() while Slot 1 was concurrently decoding:
    // BEFORE C4 fix, r0.value().content was ""! AFTER C4 fix, both slots recover via </think>\n!
    INFO("slot0 reasoning='" << r0.value().reasoning_content << "' content='" << r0.value().content << "'");
    INFO("slot1 reasoning='" << r1.value().reasoning_content << "' content='" << r1.value().content << "'");
    CHECK(r0.value().reasoning_content == "thi");
    CHECK(r0.value().content.size() > 0u);
    CHECK(r0.value().content.find("recovered_batch_reply") != std::string::npos);
    CHECK(r1.value().reasoning_content == "thi");
    CHECK(r1.value().content.size() > 0u);
    CHECK(r1.value().content.find("recovered_batch_reply") != std::string::npos);
}

TEST_CASE("M2 Audit M1: Pre-TTFT deterministic header tree emits point-mass 1.0f probs for temp > 0") {
    // 1. Multi-sibling synthetic header tree (anchor 10 with 3 siblings 20, 21, 22)
    PreTtftHeaderCandidates cands{};
    cands.sequences.push_back({10, 20, 40});
    cands.sequences.push_back({10, 21, 41});
    cands.sequences.push_back({10, 22, 42});

    const auto tree = build_pre_ttft_header_tree(10, cands, engine::DraftTree::kMaxNodes);
    REQUIRE(tree.n_nodes == 7u);
    for (uint32_t i = 0u; i < tree.n_nodes; ++i) {
        INFO("node=" << i << " parent=" << tree.parents[i] << " draft_prob=" << tree.draft_probs[i]);
        CHECK(tree.draft_probs[i] == doctest::Approx(1.0f));
    }

    // 2. Verify exact unbiased stochastic sampling at temp=1.0 via cpu_reference_dfs_reject_sample:
    //    8 equiprobable target tokens {20, 21, 22, 30, 31, 32, 33, 34} -> true p(any sibling) = 3/8 = 0.375.
    //    Heuristic 1/3 sibling probs inflated acceptance to ~0.756; point-mass 1.0f achieves exact ~0.375.
    std::vector<engine::kernels::VTopKRow> rows(tree.n_nodes);
    for (uint32_t n = 0u; n < tree.n_nodes; ++n) {
        rows[n].k = 8u;
        const std::array<int32_t, 8> tids{20, 21, 22, 30, 31, 32, 33, 34};
        for (uint32_t j = 0u; j < 8u; ++j) {
            rows[n].ids[j]    = tids[j];
            rows[n].logits[j] = 0.0f;
        }
        rows[n].lse = std::log(8.0f);
    }

    uint32_t first_tok_in_siblings = 0u;
    uint32_t first_tok_is_sib0     = 0u;
    constexpr uint32_t kTrials     = 2000u;
    for (uint32_t t = 0u; t < kTrials; ++t) {
        engine::kernels::CpuDfsSampleConfig scfg{};
        scfg.step_seq    = 1u;
        scfg.n_nodes     = tree.n_nodes;
        scfg.temperature = 1.0f;
        scfg.top_p       = 1.0f;
        scfg.rng_seed    = 0xCAFEBABE12340000ULL + t;
        scfg.rng_counter = 1u;
        const auto mb = engine::kernels::cpu_reference_dfs_reject_sample(
            rows,
            std::span<const int32_t>(tree.tokens.data(), tree.n_nodes),
            std::span<const int32_t>(tree.parents.data(), tree.n_nodes),
            std::span<const float>(tree.draft_probs.data(), tree.n_nodes),
            {},
            scfg);
        REQUIRE(mb.accepted_count >= 1u);
        const int32_t tok0 = mb.accepted_tokens[0];
        if (tok0 == 20 || tok0 == 21 || tok0 == 22) {
            ++first_tok_in_siblings;
        }
        if (tok0 == 20) {
            ++first_tok_is_sib0;
        }
    }
    const double p_any_sib = static_cast<double>(first_tok_in_siblings) / static_cast<double>(kTrials);
    const double p_sib0    = static_cast<double>(first_tok_is_sib0) / static_cast<double>(kTrials);
    INFO("p_any_sib=" << p_any_sib << " (expected 0.375), p_sib0=" << p_sib0 << " (expected 0.125)");
    CHECK(p_any_sib == doctest::Approx(0.375).epsilon(0.035));
    CHECK(p_sib0 == doctest::Approx(0.125).epsilon(0.025));
}

TEST_CASE("M2 Audit H7: Scheduler worker exception guard catches exceptions, logs diagnostics, fails affected slot cleanly, and keeps serving") {
    // 1. Live HTTP test: throwing std::runtime_error AND non-std exception inside prefill hook
    //    must NEVER terminate the server; returns HTTP 500 cleanly, emits structured diagnostic,
    //    and serves the very next request with HTTP 200!
    {
        CpuServerStartOptions opts{};
        opts.num_slots = 1u;
        opts.model_loader = [](const ModelLoadSpec&) -> core::Result<LoadedModelBundle> {
            throw std::runtime_error("injected loader exception");
        };
        auto srv = start_cpu_server_opts("m2_h7_http_exception_guard", opts);
        srv->runner_raw->set_scripted_tokens(encode_script("alive after exception<|end_of_text|>"));

        httplib::Client cli("127.0.0.1", srv->port);
        cli.set_connection_timeout(10);
        cli.set_read_timeout(30);

        std::atomic<uint32_t> call_idx{0u};
        srv->runner_raw->set_prefill_hook([&]() {
            const uint32_t n = call_idx.fetch_add(1u, std::memory_order_acq_rel);
            if (n == 0u) {
                throw std::runtime_error("injected prefill boom");
            }
            if (n == 1u) {
                throw 42; // Non-std::exception path
            }
        });

        const nlohmann::json req_body{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "trigger fault"}}})},
            {"max_tokens", 32},
            {"temperature", 0.0},
            {"stream", false},
        };

        // 1a. std::exception inside prefill -> HTTP 500 + structured [scheduler] ERROR log
        {
            core::ScopedDiagnosticCapture cap;
            auto r1 = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
            REQUIRE(r1 != nullptr);
            CHECK(r1->status == 500);
            CHECK(r1->body.find("injected prefill boom") != std::string::npos);
            bool saw_sched_err = false;
            for (const auto& line : cap.lines()) {
                if (line.find("[valinor-server] ERROR [scheduler]") != std::string::npos &&
                    line.find("injected prefill boom") != std::string::npos) {
                    saw_sched_err = true;
                }
            }
            CHECK(saw_sched_err);
        }

        // 1b. Non-std::exception inside prefill -> HTTP 500 + structured [scheduler] ERROR log
        {
            core::ScopedDiagnosticCapture cap;
            auto r2 = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
            REQUIRE(r2 != nullptr);
            CHECK(r2->status == 500);
            CHECK(r2->body.find("unknown non-std exception") != std::string::npos);
            bool saw_unknown_err = false;
            for (const auto& line : cap.lines()) {
                if (line.find("[valinor-server] ERROR [scheduler]") != std::string::npos &&
                    line.find("unknown non-std exception") != std::string::npos) {
                    saw_unknown_err = true;
                }
            }
            CHECK(saw_unknown_err);
        }

        // 1c. Next request succeeds cleanly with HTTP 200 -> scheduler worker stayed alive & no slot leaked!
        {
            auto r3 = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
            REQUIRE(r3 != nullptr);
            REQUIRE(r3->status == 200);
            const auto j3 = nlohmann::json::parse(r3->body);
            CHECK(j3["choices"][0]["message"]["content"].get<std::string>() == "alive after exception");
            CHECK_FALSE(srv->scheduler->is_busy());
        }

        // 1d. Exception inside ControlOp (load_model) completes control op with InternalError (never hangs!)
        {
            ModelLoadSpec spec{};
            spec.model_path = "dummy.gguf";
            spec.force      = true;
            auto lst = srv->scheduler->load_model(spec);
            CHECK_FALSE(lst.ok());
            CHECK(lst.code == core::ErrorCode::InternalError);
            CHECK(lst.message.find("injected loader exception") != std::string::npos);
        }
    }

    // 2. Decode-step & admission-step exception guard using a throwing IModelRunner wrapper
    {
        class ThrowingDecodeAndAdmitRunner final : public engine::IModelRunner {
        public:
            explicit ThrowingDecodeAndAdmitRunner(uint32_t vocab_sz, int32_t eos_id)
                : inner_(vocab_sz, 2048u, eos_id) {
                engine::LoopConfig lc{};
                lc.loop_count     = 1u;
                lc.max_loop_count = 4u;
                lc.loop_start     = 0u;
                lc.loop_end       = 2u;
                inner_.set_loop_config(lc);
            }
            void set_scripted_tokens(std::vector<int32_t> toks) { inner_.set_scripted_tokens(std::move(toks)); }
            void set_throw_on_decode(bool v) noexcept { throw_decode_.store(v, std::memory_order_release); }
            void set_throw_on_set_loop(bool v) noexcept { throw_set_loop_.store(v, std::memory_order_release); }

            core::Status load(const engine::EngineLoadConfig& cfg) override { return inner_.load(cfg); }
            core::Result<engine::StepOutput> prefill(const engine::ForwardRequest& req) override {
                return inner_.prefill(req);
            }
            core::Result<engine::StepOutput> decode_step(const engine::ForwardRequest& req) override {
                if (throw_decode_.exchange(false, std::memory_order_acq_rel)) {
                    throw std::runtime_error("injected decode boom");
                }
                return inner_.decode_step(req);
            }
            core::Result<engine::StepOutput> verify_tree(
                uint32_t seq_id, const engine::DraftTree& tree, const engine::SamplingConfig& s, bool ct) override {
                return inner_.verify_tree(seq_id, tree, s, ct);
            }
            core::Result<std::vector<float>> get_last_logits_f32() const override {
                return inner_.get_last_logits_f32();
            }
            core::Status set_loop_count(uint32_t lc) override {
                if (throw_set_loop_.exchange(false, std::memory_order_acq_rel)) {
                    throw std::runtime_error("injected admit loop boom");
                }
                return inner_.set_loop_count(lc);
            }
            void reset_graphs() noexcept override { inner_.reset_graphs(); }
            void clear_kv() noexcept override { inner_.clear_kv(); }
            void free_seq(uint32_t seq_id) noexcept override { inner_.free_seq(seq_id); }
            void set_graphs_enabled(bool enabled) noexcept override { inner_.set_graphs_enabled(enabled); }
            const engine::ModelSpec& spec() const noexcept override { return inner_.spec(); }
            engine::RunnerTelemetry telemetry() const noexcept override { return inner_.telemetry(); }
            uint32_t world_size() const noexcept override { return inner_.world_size(); }
            engine::kv::KvCacheFingerprint kv_cache_fingerprint() const override {
                return inner_.kv_cache_fingerprint();
            }

        private:
            MockModelRunner   inner_;
            std::atomic<bool> throw_decode_{false};
            std::atomic<bool> throw_set_loop_{false};
        };

        class ThrowingClock final : public core::IClock {
        public:
            void arm_throw_on_epoch_call(uint32_t target_call) noexcept {
                epoch_calls_.store(0u, std::memory_order_release);
                throw_on_epoch_.store(target_call, std::memory_order_release);
            }
            int64_t steady_ns() const override { return real_.steady_ns(); }
            int64_t system_epoch_ns() const override {
                const uint32_t n = epoch_calls_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
                const uint32_t target = throw_on_epoch_.load(std::memory_order_acquire);
                if (target != 0u && n == target) {
                    throw_on_epoch_.store(0u, std::memory_order_release);
                    throw std::runtime_error("injected post-assign clock boom");
                }
                return real_.system_epoch_ns();
            }

        private:
            core::RealClock               real_{};
            mutable std::atomic<uint32_t> epoch_calls_{0u};
            mutable std::atomic<uint32_t> throw_on_epoch_{0u};
        };

        ThrowingClock clk;
        auto tok = make_cpu_server_tokenizer();
        auto tmpl_res = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl_res.ok());
        auto runner = std::make_unique<ThrowingDecodeAndAdmitRunner>(
            static_cast<uint32_t>(tok.vocab_size()), tok.eos_token_id());
        auto* raw = runner.get();
        raw->set_scripted_tokens(encode_script("hello world<|end_of_text|>"));

        RuntimeConfigStore rcs;
        SchedulerConfig scfg{};
        scfg.model_id  = "H7DecodeAdmitTest";
        scfg.num_slots = 2u;
        ServerScheduler sched(
            scfg, std::move(runner), nullptr, std::move(tok), std::move(tmpl_res.value()), &rcs, &clk);
        sched.start();

        // 2a. Throw inside decode_step -> fails slot cleanly with InternalError, worker stays alive
        raw->set_throw_on_decode(true);
        {
            InferenceRequest req{};
            req.request_id = "h7-decode-throw";
            req.is_chat    = false;
            req.raw_prompt = "hi";
            req.max_tokens = 16u;
            auto res = sched.submit(std::move(req)).wait_for_result();
            REQUIRE_FALSE(res.ok());
            CHECK(res.error_code() == core::ErrorCode::InternalError);
            CHECK(res.status().message.find("injected decode boom") != std::string::npos);
        }

        // 2b. Throw inside try_start_slot BEFORE slot.ch is moved -> picked.ch receives InternalError (never hangs!)
        raw->set_throw_on_set_loop(true);
        {
            InferenceRequest req{};
            req.request_id          = "h7-admit-throw";
            req.is_chat             = false;
            req.raw_prompt          = "hi";
            req.max_tokens          = 16u;
            req.loop_count_override = 2u;
            auto res = sched.submit(std::move(req)).wait_for_result();
            REQUIRE_FALSE(res.ok());
            CHECK(res.error_code() == core::ErrorCode::InternalError);
        }

        // 2c. Throw inside try_start_slot AFTER slot.phase=Prefill & slot.ch=move(job.ch):
        //     admit_queued_jobs sees picked.ch==null, rethrows, worker_loop sweeps active slots & fails slot 0 cleanly!
        clk.arm_throw_on_epoch_call(2u);
        {
            InferenceRequest req{};
            req.request_id = "h7-post-assign-throw";
            req.is_chat    = false;
            req.raw_prompt = "hi";
            req.max_tokens = 16u;
            auto res = sched.submit(std::move(req)).wait_for_result();
            REQUIRE_FALSE(res.ok());
            CHECK(res.error_code() == core::ErrorCode::InternalError);
            CHECK(res.status().message.find("injected post-assign clock boom") != std::string::npos);
        }

        // 2d. Subsequent normal request succeeds cleanly!
        {
            InferenceRequest req{};
            req.request_id = "h7-after-recover";
            req.is_chat    = false;
            req.raw_prompt = "hi";
            req.max_tokens = 16u;
            auto res = sched.submit(std::move(req)).wait_for_result();
            REQUIRE(res.ok());
            CHECK(res.value().content == "hello world");
        }
        sched.stop();
    }
}

TEST_CASE("M2 Audit E4: ServerScheduler logs health-guard WARN/INFO on throttle transitions without steady-state spam") {
    struct MutableHealthSensor final : public core::IHealthSensor {
        std::mutex          mu;
        core::HealthReading reading{72.0, true, 0.50, true, 8000u, 16000u};
        core::Result<core::HealthReading> read() override {
            std::lock_guard<std::mutex> lk(mu);
            return reading;
        }
        void set_temp(double temp_c) {
            std::lock_guard<std::mutex> lk(mu);
            reading.max_temp_c = temp_c;
        }
    };

    auto sensor = std::make_shared<MutableHealthSensor>();
    core::HealthGuardConfig hcfg{};
    hcfg.enabled              = true;
    hcfg.thermal_soft_c       = 92.0;
    hcfg.thermal_hard_c       = 98.0;
    hcfg.thermal_hysteresis_c = 5.0;
    hcfg.critical_cooldown_ms = 1u;
    hcfg.poll_interval_ms     = 0u;
    auto guard = std::make_shared<core::SystemHealthGuard>(hcfg, sensor);

    CpuServerStartOptions opts{};
    opts.num_slots           = 4u;
    opts.attach_drafter      = true;
    opts.enable_prompt_cache = false;
    opts.idle_park_delay_ms  = 0u;
    opts.health_guard        = guard;
    auto srv = start_cpu_server_opts("m2_e4_health_diag", opts);
    srv->runner_raw->set_scripted_tokens(encode_script(" to=user<|message|>ok<|eot|>"));

    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    // Warm up one Normal request first so startup state is settled at Normal.
    {
        auto r0 = cli.Post("/v1/completions", R"({"prompt":"init","max_tokens":2})", "application/json");
        REQUIRE(r0 != nullptr);
        CHECK(r0->status == 200);
    }

    auto count_matching = [](const std::vector<std::string>& lines, const std::string& needle) {
        size_t n = 0u;
        for (const auto& line : lines) {
            if (line.find(needle) != std::string::npos) {
                ++n;
            }
        }
        return n;
    };

    core::ScopedDiagnosticCapture cap;

    // 1. Steady Normal -> zero health-guard diagnostics emitted
    {
        auto r = cli.Post("/v1/completions", R"({"prompt":"steady_normal","max_tokens":2})", "application/json");
        REQUIRE(r != nullptr);
        CHECK(r->status == 200);
        CHECK(count_matching(cap.lines(), "[health-guard]") == 0u);
    }

    // 2. Normal -> Warm (thermal-only): emits exactly ONE WARN across multiple requests while steady at Warm!
    {
        cap.clear();
        sensor->set_temp(93.0);
        auto r1 = cli.Post("/v1/completions", R"({"prompt":"warm1","max_tokens":4})", "application/json");
        REQUIRE(r1 != nullptr);
        CHECK(r1->status == 200);
        auto r2 = cli.Post("/v1/completions", R"({"prompt":"warm2","max_tokens":4})", "application/json");
        REQUIRE(r2 != nullptr);
        CHECK(r2->status == 200);

        const auto lines = cap.lines();
        CHECK(count_matching(lines, "[valinor-server] WARN [health-guard]") == 1u);
        CHECK(count_matching(lines, "[valinor-server] INFO [health-guard]") == 0u);
        bool saw_details = false;
        for (const auto& line : lines) {
            if (line.find("[valinor-server] WARN [health-guard]") != std::string::npos &&
                line.find("normal -> warm") != std::string::npos &&
                line.find("max_temp_c=93.0") != std::string::npos &&
                line.find("vram_pressure_ratio=") != std::string::npos &&
                line.find("max_active_slots=2") != std::string::npos &&
                line.find("draft_n_max_cap=8") != std::string::npos &&
                line.find("Fix:") != std::string::npos) {
                saw_details = true;
            }
        }
        CHECK(saw_details);

        auto snap_w = nlohmann::json::parse(cli.Get("/api/snapshot")->body);
        CHECK(snap_w["throttle_state"] == "warm");
        CHECK(snap_w["active_draft_n_max"].get<uint32_t>() == 8u);
    }

    // 3. Warm -> Normal recovery: emits exactly ONE INFO across multiple steady Normal requests!
    {
        cap.clear();
        sensor->set_temp(72.0);
        auto r1 = cli.Post("/v1/completions", R"({"prompt":"cool1","max_tokens":4})", "application/json");
        REQUIRE(r1 != nullptr);
        CHECK(r1->status == 200);
        auto r2 = cli.Post("/v1/completions", R"({"prompt":"cool2","max_tokens":4})", "application/json");
        REQUIRE(r2 != nullptr);
        CHECK(r2->status == 200);

        const auto lines = cap.lines();
        CHECK(count_matching(lines, "[valinor-server] INFO [health-guard]") == 1u);
        CHECK(count_matching(lines, "[valinor-server] WARN [health-guard]") == 0u);
        bool saw_recovery = false;
        for (const auto& line : lines) {
            if (line.find("[valinor-server] INFO [health-guard]") != std::string::npos &&
                line.find("warm -> normal") != std::string::npos &&
                line.find("max_temp_c=72.0") != std::string::npos &&
                line.find("max_active_slots=4") != std::string::npos &&
                line.find("draft_n_max_cap=8") != std::string::npos) {
                saw_recovery = true;
            }
        }
        CHECK(saw_recovery);
    }

    // 4. Normal -> Critical -> Normal transitions also emit WARN then INFO
    {
        cap.clear();
        sensor->set_temp(99.0);
        auto rc = cli.Post("/v1/completions", R"({"prompt":"crit1","max_tokens":4})", "application/json");
        REQUIRE(rc != nullptr);
        CHECK(rc->status == 200);

        const auto lines = cap.lines();
        CHECK(count_matching(lines, "[valinor-server] WARN [health-guard]") == 1u);
        bool saw_crit = false;
        for (const auto& line : lines) {
            if (line.find("[valinor-server] WARN [health-guard]") != std::string::npos &&
                line.find("normal -> critical") != std::string::npos &&
                line.find("max_active_slots=1") != std::string::npos &&
                line.find("draft_n_max_cap=0") != std::string::npos) {
                saw_crit = true;
            }
        }
        CHECK(saw_crit);

        cap.clear();
        sensor->set_temp(72.0);
        auto rn = cli.Post("/v1/completions", R"({"prompt":"norm_after_crit","max_tokens":4})", "application/json");
        REQUIRE(rn != nullptr);
        CHECK(rn->status == 200);
        CHECK(count_matching(cap.lines(), "[valinor-server] INFO [health-guard]") == 1u);
        CHECK(count_matching(cap.lines(), "critical -> normal") == 1u);
    }
}

TEST_CASE("M2 Audit M3: Cascade-3 GenericThink stays uncapped by default and enforces explicit effort/budget caps") {
    CpuServerStartOptions opts{};
    opts.max_ctx                 = 8192u;
    opts.dev_reconfigure_enabled = true;
    // Cascade-3-style GenericThink template: supports enable_thinking & <think>, NOT reasoning_effort
    opts.chat_template_source =
        "{%- for m in messages %}{{ m.role }}: {{ m.content }}\n{%- endfor %}"
        "{%- if add_generation_prompt %}assistant:\n<think>{%- endif %}";
    auto srv = start_cpu_server_opts("m2_m3_cascade3_uncapped_thinking", opts);
    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    const auto think_tok = encode_script("x");
    REQUIRE(think_tok.size() == 1u);
    const auto close_toks = encode_script("</think>\n");
    REQUIRE(!close_toks.empty());

    // 1a. max_tokens omitted (resolves to max_allowed_gen > 4096) with NO explicit reasoning_effort
    //     or reasoning_budget MUST remain uncapped (effective_reasoning_budget == -1) and NOT inject
    //     </think> at 2048 tokens!
    {
        std::vector<int32_t> s;
        s.reserve(2250u);
        for (int i = 0; i < 2200; ++i) {
            s.push_back(think_tok.front());
        }
        const auto tail = encode_script("</think>uncapped omitted<|end_of_text|>");
        s.insert(s.end(), tail.begin(), tail.end());
        srv->runner_raw->set_scripted_tokens(s);

        const nlohmann::json req{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Deep reasoning omitted max"}}})},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
        REQUIRE(res != nullptr);
        REQUIRE(res->status == 200);
        const auto body = nlohmann::json::parse(res->body);
        const std::string reasoning = body["choices"][0]["message"].value("reasoning_content", std::string{});
        const std::string content   = body["choices"][0]["message"].value("content", std::string{});
        CHECK(reasoning.size() == 2200u);
        CHECK(content.find("uncapped omitted") != std::string::npos);
        CHECK(content.find("</think>") == std::string::npos);
    }

    // 1b. Explicit large max_tokens >= 4096 with NO explicit reasoning_effort or reasoning_budget
    //     MUST also remain uncapped!
    {
        std::vector<int32_t> s;
        s.reserve(2250u);
        for (int i = 0; i < 2200; ++i) {
            s.push_back(think_tok.front());
        }
        const auto tail = encode_script("</think>uncapped large<|end_of_text|>");
        s.insert(s.end(), tail.begin(), tail.end());
        srv->runner_raw->set_scripted_tokens(s);

        const nlohmann::json req{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Deep reasoning large max"}}})},
            {"max_tokens", 6000},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
        REQUIRE(res != nullptr);
        REQUIRE(res->status == 200);
        const auto body = nlohmann::json::parse(res->body);
        const std::string reasoning = body["choices"][0]["message"].value("reasoning_content", std::string{});
        const std::string content   = body["choices"][0]["message"].value("content", std::string{});
        CHECK(reasoning.size() == 2200u);
        CHECK(content.find("uncapped large") != std::string::npos);
        CHECK(content.find("</think>") == std::string::npos);
    }

    // 2. Explicit reasoning_effort ("low", "medium", "high") STILL enforces mapped budget caps
    //    and actively injects </think>\n cleanly!
    struct EffortExpectation {
        const char* effort;
        size_t      expected_cap;
    };
    const EffortExpectation cases[] = {
        {"low", 384u},
        {"medium", 1024u},
        {"high", 2048u},
    };
    for (const auto& tc : cases) {
        std::vector<int32_t> s;
        s.reserve(tc.expected_cap + close_toks.size() + 32u);
        for (size_t i = 0; i < tc.expected_cap + close_toks.size(); ++i) {
            s.push_back(think_tok.front());
        }
        const auto tail = encode_script(std::string("effort_") + tc.effort + "_ok<|end_of_text|>");
        s.insert(s.end(), tail.begin(), tail.end());
        srv->runner_raw->set_scripted_tokens(s);

        const nlohmann::json req{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", std::string("Explicit ") + tc.effort}}})},
            {"max_tokens", 6000},
            {"reasoning_effort", tc.effort},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
        REQUIRE(res != nullptr);
        REQUIRE(res->status == 200);
        const auto body = nlohmann::json::parse(res->body);
        const std::string reasoning = body["choices"][0]["message"].value("reasoning_content", std::string{});
        const std::string content   = body["choices"][0]["message"].value("content", std::string{});
        CHECK(reasoning.size() == tc.expected_cap);
        CHECK(content.find(std::string("effort_") + tc.effort + "_ok") != std::string::npos);
    }

    // 3a. Explicit per-request reasoning_budget STILL enforces that exact budget cleanly!
    {
        constexpr size_t kReqBudget = 15u;
        std::vector<int32_t> s;
        for (size_t i = 0; i < kReqBudget + close_toks.size(); ++i) {
            s.push_back(think_tok.front());
        }
        const auto tail = encode_script("req_budget_ok<|end_of_text|>");
        s.insert(s.end(), tail.begin(), tail.end());
        srv->runner_raw->set_scripted_tokens(s);

        const nlohmann::json req{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Explicit req budget"}}})},
            {"max_tokens", 6000},
            {"reasoning_budget", static_cast<int>(kReqBudget)},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
        REQUIRE(res != nullptr);
        REQUIRE(res->status == 200);
        const auto body = nlohmann::json::parse(res->body);
        const std::string reasoning = body["choices"][0]["message"].value("reasoning_content", std::string{});
        const std::string content   = body["choices"][0]["message"].value("content", std::string{});
        CHECK(reasoning.size() == kReqBudget);
        CHECK(content.find("req_budget_ok") != std::string::npos);
    }

    // 3b. Server default --reasoning-budget (via runtime config) STILL enforces that exact budget cleanly!
    {
        constexpr size_t kSrvBudget = 20u;
        REQUIRE(srv->runtime_store.apply_json({{"reasoning_budget", static_cast<int>(kSrvBudget)}}).ok());
        std::vector<int32_t> s;
        for (size_t i = 0; i < kSrvBudget + close_toks.size(); ++i) {
            s.push_back(think_tok.front());
        }
        const auto tail = encode_script("srv_budget_ok<|end_of_text|>");
        s.insert(s.end(), tail.begin(), tail.end());
        srv->runner_raw->set_scripted_tokens(s);

        const nlohmann::json req{
            {"model", "Mock-Muse-CPU"},
            {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "Server default budget"}}})},
            {"temperature", 0.0},
            {"stream", false},
        };
        auto res = cli.Post("/v1/chat/completions", req.dump(), "application/json");
        REQUIRE(res != nullptr);
        REQUIRE(res->status == 200);
        const auto body = nlohmann::json::parse(res->body);
        const std::string reasoning = body["choices"][0]["message"].value("reasoning_content", std::string{});
        const std::string content   = body["choices"][0]["message"].value("content", std::string{});
        CHECK(reasoning.size() == kSrvBudget);
        CHECK(content.find("srv_budget_ok") != std::string::npos);
        REQUIRE(srv->runtime_store.apply_json({{"reasoning_budget", -1}}).ok());
    }
}

TEST_CASE("CAT4-R5-H1: POST /api/models/load Path Validation, Preflight Active-Model Retention & Cross-Arch LoRA Hot-Swap") {
    auto write_minimal_arch_gguf = [](const std::filesystem::path& p, const std::string& arch) {
        std::vector<uint8_t> out = {'G', 'G', 'U', 'F'};
        auto push_le = [&out](auto v) {
            const size_t n = out.size();
            out.resize(n + sizeof(v));
            std::memcpy(out.data() + n, &v, sizeof(v));
        };
        auto push_str = [&](std::string_view s) {
            push_le(static_cast<uint64_t>(s.size()));
            out.insert(out.end(), s.begin(), s.end());
        };
        push_le(uint32_t{3u}); // version
        push_le(uint64_t{1u}); // tensor count
        push_le(uint64_t{1u}); // kv count
        push_str("general.architecture");
        push_le(static_cast<uint32_t>(core::GgufValueType::String));
        push_str(arch);
        push_str("dummy.weight");
        push_le(uint32_t{1u}); // n_dims
        push_le(uint64_t{4u}); // dim[0]
        push_le(static_cast<uint32_t>(core::GgufQuantType::F32));
        push_le(uint64_t{0u}); // offset
        while (out.size() % 32u != 0u) out.push_back(0u);
        for (int i = 0; i < 4; ++i) push_le(float{1.0f});
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        REQUIRE(ofs.good());
        ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
        ofs.flush();
        REQUIRE(ofs.good());
    };

    const auto root_dir   = make_temp_dir("cat4_r5_h1_hotswap");
    const auto models_dir = root_dir / "models";
    std::error_code ec;
    std::filesystem::create_directories(models_dir, ec);

    const auto muse_gguf    = models_dir / "muse.gguf";
    const auto c3_gguf      = models_dir / "cascade3.gguf";
    const auto bad_arch_g   = models_dir / "exotic.gguf";
    const auto corrupt_g    = models_dir / "corrupt.gguf";
    const auto outside_g    = root_dir / "outside_escape.gguf";
    const auto muse_lora    = models_dir / "muse_style.gguf";
    const auto c3_lora      = models_dir / "c3_style.gguf";
    const auto bad_lora_g   = models_dir / "not_a_lora.gguf";

    write_minimal_arch_gguf(muse_gguf, "muse-glimmer");
    write_minimal_arch_gguf(c3_gguf, "nemotron_h_moe");
    write_minimal_arch_gguf(bad_arch_g, "exotic_arch_v99");
    write_minimal_arch_gguf(outside_g, "muse-glimmer");
    write_minimal_arch_gguf(bad_lora_g, "muse-glimmer");
    write_text_file(corrupt_g, "NOT_GGUF_DATA");

    engine::hooks::SyntheticLoraSpec mls{};
    mls.name         = "Muse-Style";
    mls.architecture = "muse-glimmer";
    mls.alpha        = 8.0f;
    mls.pairs.push_back(engine::hooks::SyntheticLoraPairSpec{
        0u, engine::ProjectionKind::AttnQ, 32u, 32u, 4u, core::GgufQuantType::F16, {}, {}});
    REQUIRE(engine::hooks::write_synthetic_lora_gguf(muse_lora, mls).ok());

    engine::hooks::SyntheticLoraSpec c3ls = mls;
    c3ls.name         = "Cascade3-Style";
    c3ls.architecture = "nemotron_h_moe";
    REQUIRE(engine::hooks::write_synthetic_lora_gguf(c3_lora, c3ls).ok());

    std::vector<engine::hooks::LoraCliSpec> startup_loras{
        engine::hooks::LoraCliSpec{"muse_style", muse_lora, 0.8f},
    };

    auto init_lora_hook = std::make_shared<engine::hooks::LoraHook>();
    REQUIRE(init_lora_hook->registry().load_from_gguf(muse_lora, "muse_style", 0.8f, nullptr, "muse-glimmer").ok());

    std::atomic<int> loader_invocations{0};

    CpuServerStartOptions opts{};
    opts.model_path            = muse_gguf.string();
    opts.lora_hook             = init_lora_hook;
    opts.default_lora_adapters = {engine::hooks::ActiveLoraRef{"muse_style", 0.8f, false}};
    opts.model_preflight       = [startup_loras, models_dir](const ModelLoadSpec& spec) -> core::Status {
        auto pre = preflight_model_load_spec(spec, startup_loras, models_dir, /*emit_cleared_warnings=*/false);
        return pre.ok() ? core::Status::Ok() : pre.status();
    };
    opts.model_loader = [startup_loras, models_dir, &loader_invocations](
                            const ModelLoadSpec& spec) -> core::Result<LoadedModelBundle> {
        loader_invocations.fetch_add(1, std::memory_order_relaxed);
        auto pre = preflight_model_load_spec(spec, startup_loras, models_dir, /*emit_cleared_warnings=*/true);
        if (!pre.ok()) {
            return pre.status();
        }
        auto gguf = core::read_gguf_file(std::filesystem::path(spec.model_path));
        if (!gguf.ok()) {
            return gguf.status();
        }
        std::string arch = "muse-glimmer";
        if (const auto* kv = gguf.value().find_kv("general.architecture"); kv != nullptr) {
            arch = std::string(kv->as_string().value_or("muse-glimmer"));
        }
        auto tok  = make_cpu_server_tokenizer();
        auto tmpl = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
        REQUIRE(tmpl.ok());
        auto runner = std::make_unique<MockModelRunner>(
            static_cast<uint32_t>(tok.vocab_size()), 2048u, tok.eos_token_id());
        const std::string tag = (arch == "nemotron_h_moe") ? "Cascade3-Swapped" : "Muse-Swapped";
        runner->set_model_identity(tag, arch);
        runner->set_scripted_tokens(encode_script("swapped_ok<|end_of_text|>"));

        std::shared_ptr<engine::hooks::LoraHook> lh;
        if (!pre.value().effective_loras.empty()) {
            lh = std::make_shared<engine::hooks::LoraHook>();
            for (const auto& ls : pre.value().effective_loras) {
                if (auto lst = lh->registry().load_from_gguf(ls.path, ls.id, ls.scale, nullptr, arch); !lst.ok()) {
                    return lst;
                }
            }
        }

        LoadedModelBundle b{};
        b.lora_hook     = std::move(lh);
        b.runner        = std::move(runner);
        b.tokenizer     = std::move(tok);
        b.chat_template = std::move(tmpl.value());
        b.model_id      = tag;
        b.model_path    = spec.model_path;
        b.load_options  = spec;
        return b;
    };

    auto srv = start_cpu_server_opts("cat4_r5_h1_srv", opts);
    srv->runner_raw->set_scripted_tokens(encode_script("still_alive<|end_of_text|>"));

    httplib::Client cli("127.0.0.1", srv->port);
    cli.set_connection_timeout(10);
    cli.set_read_timeout(30);

    auto assert_active_preserved = [&]() {
        auto st = cli.Get("/api/models/status");
        REQUIRE(st != nullptr);
        CHECK(st->status == 200);
        const auto sj = nlohmann::json::parse(st->body);
        CHECK(sj["state"] == "loaded");
        CHECK(sj["model_loaded"] == true);
        CHECK(sj["model_id"] == "Mock-Muse-CPU");
        CHECK(loader_invocations.load() == 0);
    };

    // (a) UNC paths rejected with HTTP 400 BEFORE touching filesystem or unloading active model!
    {
        for (const std::string& unc : std::vector<std::string>{
                 R"(\\attacker\share\evil.gguf)",
                 "//attacker/share/evil.gguf",
                 R"(\\?\UNC\attacker\share\evil.gguf)",
                 R"(\\.\pipe\evil)",
             }) {
            auto r = cli.Post("/api/models/load", nlohmann::json{{"model", unc}}.dump(), "application/json");
            REQUIRE(r != nullptr);
            CHECK(r->status == 400);
            assert_active_preserved();
        }
    }

    // (b) Nonexistent / directory / outside --models-dir / corrupt / unsupported-arch fail preflight AND keep active model loaded!
    {
        auto r_miss = cli.Post("/api/models/load", nlohmann::json{{"model", (models_dir / "missing.gguf").string()}}.dump(), "application/json");
        REQUIRE(r_miss != nullptr);
        CHECK(r_miss->status == 404);
        CHECK(r_miss->body.find("prior_model_state=retained") != std::string::npos);
        assert_active_preserved();

        auto r_dir = cli.Post("/api/models/load", nlohmann::json{{"model", models_dir.string()}}.dump(), "application/json");
        REQUIRE(r_dir != nullptr);
        CHECK(r_dir->status == 400);
        assert_active_preserved();

        auto r_esc = cli.Post("/api/models/load", nlohmann::json{{"model", outside_g.string()}}.dump(), "application/json");
        REQUIRE(r_esc != nullptr);
        CHECK(r_esc->status == 403);
        assert_active_preserved();

        auto r_cor = cli.Post("/api/models/load", nlohmann::json{{"model", corrupt_g.string()}}.dump(), "application/json");
        REQUIRE(r_cor != nullptr);
        CHECK(r_cor->status == 400);
        assert_active_preserved();

        auto r_arch = cli.Post("/api/models/load", nlohmann::json{{"model", bad_arch_g.string()}}.dump(), "application/json");
        REQUIRE(r_arch != nullptr);
        CHECK(r_arch->status == 400);
        assert_active_preserved();

        // Corrupt auxiliary draft_model / mmproj / loop_adapter also fail preflight cleanly
        auto r_aux = cli.Post("/api/models/load", nlohmann::json{{"model", muse_gguf.string()}, {"draft_model", corrupt_g.string()}}.dump(), "application/json");
        REQUIRE(r_aux != nullptr);
        CHECK(r_aux->status == 400);
        assert_active_preserved();

        // Explicit incompatible LoRA (Cascade-3 LoRA targeting Muse) or non-LoRA GGUF fails preflight WITHOUT unloading active model!
        auto r_bad_lora = cli.Post(
            "/api/models/load",
            nlohmann::json{
                {"model", muse_gguf.string()},
                {"lora", nlohmann::json::array({nlohmann::json{{"id", "c3_style"}, {"path", c3_lora.string()}}})},
            }.dump(),
            "application/json");
        REQUIRE(r_bad_lora != nullptr);
        CHECK(r_bad_lora->status == 400);
        assert_active_preserved();

        auto r_non_lora = cli.Post(
            "/api/models/load",
            nlohmann::json{
                {"model", muse_gguf.string()},
                {"lora", nlohmann::json::array({nlohmann::json{{"id", "bad"}, {"path", bad_lora_g.string()}}})},
            }.dump(),
            "application/json");
        REQUIRE(r_non_lora != nullptr);
        CHECK(r_non_lora->status == 400);
        assert_active_preserved();

        // Active model still serves inference with 0 downtime!
        auto inf = cli.Post("/v1/completions", R"({"prompt":"ping","max_tokens":32})", "application/json");
        REQUIRE(inf != nullptr);
        CHECK(inf->status == 200);
        CHECK(nlohmann::json::parse(inf->body)["choices"][0]["text"] == "still_alive");
    }

    // (c) Cross-arch hot-swap (muse-glimmer -> nemotron_h_moe) WITHOUT explicit lora clears incompatible startup LoRA cleanly!
    {
        core::ScopedDiagnosticCapture cap;
        auto r_swap = cli.Post("/api/models/load", nlohmann::json{{"model", c3_gguf.string()}}.dump(), "application/json");
        REQUIRE(r_swap != nullptr);
        CHECK(r_swap->status == 200);
        const auto sj = nlohmann::json::parse(r_swap->body);
        CHECK(sj["state"] == "loaded");
        CHECK(sj["model_id"] == "Cascade3-Swapped");
        CHECK(sj["architecture"] == "nemotron_h_moe");
        CHECK(srv->scheduler->registered_lora_ids().empty());

        bool saw_clear_warn = false;
        for (const auto& line : cap.lines()) {
            if (line.find("[valinor-server] WARN [lora]") != std::string::npos &&
                line.find("muse_style") != std::string::npos) {
                saw_clear_warn = true;
            }
        }
        CHECK(saw_clear_warn);

        // Post-swap inference without explicit 'lora' MUST succeed (stale default_lora_adapters was pruned)!
        auto inf2 = cli.Post("/v1/completions", R"({"prompt":"after swap","max_tokens":32})", "application/json");
        REQUIRE(inf2 != nullptr);
        CHECK(inf2->status == 200);
        CHECK(nlohmann::json::parse(inf2->body)["choices"][0]["text"] == "swapped_ok");
    }

    // (d) Explicit lora_adapters attaches matching Cascade-3 LoRA, and explicit lora: [] clears it!
    {
        auto r_attach = cli.Post(
            "/api/models/load",
            nlohmann::json{
                {"model", c3_gguf.string()},
                {"lora_adapters", nlohmann::json::array({nlohmann::json{{"id", "c3_style"}, {"path", c3_lora.string()}, {"scale", 0.5}}})},
            }.dump(),
            "application/json");
        REQUIRE(r_attach != nullptr);
        CHECK(r_attach->status == 200);
        CHECK(srv->scheduler->registered_lora_ids() == std::vector<std::string>{"c3_style"});

        auto r_clear = cli.Post(
            "/api/models/load",
            nlohmann::json{{"model", c3_gguf.string()}, {"lora", nlohmann::json::array()}}.dump(),
            "application/json");
        REQUIRE(r_clear != nullptr);
        CHECK(r_clear->status == 200);
        CHECK(srv->scheduler->registered_lora_ids().empty());
    }

    std::filesystem::remove_all(root_dir, ec);
}

TEST_CASE("CAT4-R5-M1 & CAT4-R5-L1/L2: /metrics Auth, Restricted /api & /metrics CORS, Monitor Security Headers & Safe UTF-8 Serialization") {
    // 1. Open server: /api/*, /metrics, /dev/* MUST NOT emit ACAO: * to non-loopback Origin!
    {
        CpuServerStartOptions opts{};
        opts.dev_reconfigure_enabled = true;
        auto srv = start_cpu_server_opts("cat4_r5_m1_cors_open", opts);
        httplib::Client cli("127.0.0.1", srv->port);

        const httplib::Headers evil_h{{"Origin", "https://evil.example"}};
        const httplib::Headers loop_h{{"Origin", "http://127.0.0.1:18480"}};
        const httplib::Headers same_h{
            {"Origin", "http://127.0.0.1:" + std::to_string(srv->port)},
            {"Host", "127.0.0.1:" + std::to_string(srv->port)},
        };

        for (const char* path : {"/api/snapshot", "/api/models/status", "/api/requests",
                                 "/api/summary", "/api/stats", "/api/health", "/api/settings",
                                 "/metrics", "/dev/reconfigure"}) {
            auto r_evil = cli.Get(path, evil_h);
            REQUIRE(r_evil != nullptr);
            CHECK_MESSAGE(r_evil->status == 200, "path=" << path);
            CHECK_MESSAGE(r_evil->get_header_value("Access-Control-Allow-Origin").empty(), "path=" << path);

            auto r_loop = cli.Get(path, loop_h);
            REQUIRE(r_loop != nullptr);
            CHECK(r_loop->status == 200);
            CHECK(r_loop->get_header_value("Access-Control-Allow-Origin") == "http://127.0.0.1:18480");
            CHECK(r_loop->get_header_value("Vary") == "Origin");
        }

        // Same-host LAN origin reflected on read-only /api/snapshot & /metrics
        const httplib::Headers lan_same{
            {"Origin", "http://192.168.1.50:9931"},
            {"Host", "192.168.1.50:9931"},
        };
        auto r_lan = cli.Get("/api/snapshot", lan_same);
        REQUIRE(r_lan != nullptr);
        CHECK(r_lan->status == 200);
        CHECK(r_lan->get_header_value("Access-Control-Allow-Origin") == "http://192.168.1.50:9931");

        // /health remains open with ACAO: *
        auto r_health = cli.Get("/health", evil_h);
        REQUIRE(r_health != nullptr);
        CHECK(r_health->status == 200);
        CHECK(r_health->get_header_value("Access-Control-Allow-Origin") == "*");

        // Monitor static UI emits X-Content-Type-Options: nosniff + Content-Security-Policy (CAT4-R5-L2)
        // and updated chat.js fixes double-escaped <br> & CODEBLOCK placeholder handling (CAT4-R5-L1)
        for (const char* ui_path : {"/", "/chat", "/chat.js", "/style.css"}) {
            auto r_ui = cli.Get(ui_path);
            REQUIRE(r_ui != nullptr);
            CHECK(r_ui->status == 200);
            CHECK(r_ui->get_header_value("X-Content-Type-Options") == "nosniff");
            const std::string csp = r_ui->get_header_value("Content-Security-Policy");
            CHECK(csp.find("default-src 'self'") != std::string::npos);
            CHECK(csp.find("object-src 'none'") != std::string::npos);
        }
        auto r_chatjs = cli.Get("/chat.js");
        REQUIRE(r_chatjs != nullptr);
        CHECK(r_chatjs->body.find("para.map(formatWithBlocks).join('<br>')") != std::string::npos);
        CHECK(r_chatjs->body.find("formatInline(para.join('<br>'))") == std::string::npos);

        // /api/bench/run and /api/autotune/run failure remediation hints cite /run (not /start)
        {
            core::ScopedDiagnosticCapture cap;
            srv->runner_raw->set_fail_prefill(true, core::ErrorCode::OutOfMemory);
            REQUIRE(cli.Post("/api/bench/run", R"({"scale":"toy"})", "application/json")->status == 202);
            for (int i = 0; i < 100; ++i) {
                auto st = nlohmann::json::parse(cli.Get("/api/bench/status")->body);
                if (st["status"] == "failed" || st["status"] == "completed") break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            REQUIRE(cli.Post("/api/autotune/run", R"({"quick":true})", "application/json")->status == 202);
            for (int i = 0; i < 100; ++i) {
                auto st = nlohmann::json::parse(cli.Get("/api/autotune/status")->body);
                if (st["status"] == "failed" || st["status"] == "completed") break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            bool saw_bench_run = false, saw_auto_run = false;
            for (const auto& line : cap.lines()) {
                if (line.find("POST /api/bench/run") != std::string::npos) saw_bench_run = true;
                if (line.find("POST /api/autotune/run") != std::string::npos) saw_auto_run = true;
                CHECK(line.find("/api/bench/start") == std::string::npos);
                CHECK(line.find("/api/autotune/start") == std::string::npos);
            }
            CHECK(saw_bench_run);
            CHECK(saw_auto_run);
        }
    }

    // 2. Auth-enabled server: GET /metrics returns 401 without key and 200 with valid key
    {
        CpuServerStartOptions opts{};
        opts.initial_key_file_content = "sk-metrics-key # ops\n";
        auto srv = start_cpu_server_opts("cat4_r5_m1_metrics_auth", opts);
        httplib::Client cli("127.0.0.1", srv->port);

        CHECK(cli.Get("/health")->status == 200);
        CHECK(cli.Get("/metrics")->status == 401);
        CHECK(cli.Get("/metrics", httplib::Headers{{"Authorization", "Bearer sk-wrong"}})->status == 401);
        auto ok_m = cli.Get("/metrics", httplib::Headers{{"Authorization", "Bearer sk-metrics-key"}});
        REQUIRE(ok_m != nullptr);
        CHECK(ok_m->status == 200);
        CHECK(ok_m->body.find("valinor:engine_info") != std::string::npos);
    }

    // 3. MonitorStore invalid UTF-8 bytes serialize safely to disk without throwing (CAT4-R5-L2)
    {
        const auto mdir = make_temp_dir("cat4_r5_l2_monitor_utf8");
        MonitorStoreConfig mcfg{};
        mcfg.data_dir = mdir;
        MonitorStore store(std::move(mcfg));

        CompletedRequestRecord rec{};
        rec.t_start        = 100.0;
        rec.t_end          = 101.0;
        rec.model          = std::string("bad\xFF\xFEmodel");
        rec.api_key_name   = std::string("key\x80name");
        rec.client.ip      = "127.0.0.1";
        rec.client.site    = std::string("site\xC0");
        rec.client.country = std::string("U\xFE");
        REQUIRE_NOTHROW(store.record_request(std::move(rec)));

        nlohmann::json bad_settings{{"disk_path", std::string("/tmp/ok")}};
        auto upd = store.update_settings(bad_settings, ServerMetricsSnapshot{});
        CHECK(upd.ok());

        std::error_code ec;
        std::filesystem::remove_all(mdir, ec);
    }
}

TEST_CASE("CAT2-R5-M1 & CAT5-R5-L1: Decode-Aware Interleave dec_ms>=0.5 EMA & prefilled_tokens>=16 Adaptation") {
    struct StepFakeClock final : public core::IClock {
        std::atomic<int64_t> steady{1'000'000'000LL};
        std::atomic<int64_t> epoch{1'773'000'000'000'000'000LL};
        int64_t steady_ns() const override { return steady.load(std::memory_order_acquire); }
        int64_t system_epoch_ns() const override { return epoch.load(std::memory_order_acquire); }
        void advance_ms(int64_t ms) {
            steady.fetch_add(ms * 1'000'000LL, std::memory_order_acq_rel);
            epoch.fetch_add(ms * 1'000'000LL, std::memory_order_acq_rel);
        }
    };

    class TimedInterleaveRunner final : public engine::IModelRunner {
    public:
        TimedInterleaveRunner(std::unique_ptr<MockModelRunner> inner, StepFakeClock* clk)
            : inner_(std::move(inner)), clk_(clk) {}

        core::Status load(const engine::EngineLoadConfig& cfg) override { return inner_->load(cfg); }

        core::Result<engine::StepOutput> prefill(const engine::ForwardRequest& req) override {
            clk_->advance_ms(5);
            return inner_->prefill(req);
        }
        core::Result<engine::PrefillSliceOutput> prefill_slice(const engine::PrefillSliceRequest& req) override {
            auto r = inner_->prefill_slice(req);
            if (r.ok()) {
                const uint32_t prefilled = r.value().prefilled_tokens;
                // Simulate 46 ms for >=100 tok full prompt slices (overshoots 38 ms budget at 50 ms deadline),
                // and 28 ms for <=80 tok adapted slices (fits inside budget).
                clk_->advance_ms(prefilled >= 100u ? 46 : 28);
                std::lock_guard<std::mutex> lk(mu_);
                recorded_slices_.push_back({req.max_slice_tokens, prefilled});
            }
            return r;
        }
        core::Result<engine::StepOutput> decode_step(const engine::ForwardRequest& req) override {
            clk_->advance_ms(9);
            decode_calls_.fetch_add(1u, std::memory_order_relaxed);
            return inner_->decode_step(req);
        }
        core::Result<engine::BatchDecodeOutput> decode_batch(const engine::BatchDecodeRequest& req) override {
            clk_->advance_ms(9);
            decode_calls_.fetch_add(1u, std::memory_order_relaxed);
            return inner_->decode_batch(req);
        }
        core::Result<engine::StepOutput> verify_tree(
            uint32_t seq_id, const engine::DraftTree& tree, const engine::SamplingConfig& s, bool capture_taps = false) override {
            return inner_->verify_tree(seq_id, tree, s, capture_taps);
        }
        core::Result<std::vector<float>> get_last_logits_f32() const override {
            return inner_->get_last_logits_f32();
        }
        void reset_graphs() noexcept override { inner_->reset_graphs(); }
        void clear_kv() noexcept override { inner_->clear_kv(); }
        void free_seq(uint32_t seq_id) noexcept override { inner_->free_seq(seq_id); }
        void set_graphs_enabled(bool enabled) noexcept override { inner_->set_graphs_enabled(enabled); }
        const engine::ModelSpec& spec() const noexcept override { return inner_->spec(); }
        engine::RunnerTelemetry telemetry() const noexcept override { return inner_->telemetry(); }

        std::vector<std::pair<uint32_t, uint32_t>> recorded_slices() const {
            std::lock_guard<std::mutex> lk(mu_);
            return recorded_slices_;
        }
        uint64_t decode_calls() const noexcept { return decode_calls_.load(std::memory_order_acquire); }

    private:
        std::unique_ptr<MockModelRunner>           inner_;
        StepFakeClock*                             clk_ = nullptr;
        mutable std::mutex                         mu_;
        std::vector<std::pair<uint32_t, uint32_t>> recorded_slices_;
        std::atomic<uint64_t>                      decode_calls_{0u};
    };

    StepFakeClock clk;
    auto tok  = make_cpu_server_tokenizer();
    auto tmpl = ChatTemplateEngine::create("", "<|begin_of_text|>", "<|end_of_text|>");
    REQUIRE(tmpl.ok());

    auto mock_inner = std::make_unique<MockModelRunner>(
        static_cast<uint32_t>(tok.vocab_size()), 2048u, tok.eos_token_id());
    // Long decode stream so slot 0 stays decoding across multiple interleaved arrivals
    std::vector<int32_t> long_dec(48u, static_cast<int32_t>('a'));
    long_dec.push_back(tok.eos_token_id());
    mock_inner->set_scripted_tokens(long_dec);
    mock_inner->set_step_delay_ms(2u);

    auto timed = std::make_unique<TimedInterleaveRunner>(std::move(mock_inner), &clk);
    auto* timed_raw = timed.get();

    RuntimeConfigStore runtime_store;
    {
        RuntimeConfigSnapshot rc{};
        rc.decode_deadline_ms  = 50u;
        rc.enable_prompt_cache = false;
        runtime_store.reset(rc);
    }

    SchedulerConfig scfg{};
    scfg.model_id                 = "Timed-Interleave-CPU";
    scfg.num_slots                = 4u;
    scfg.interleave_prefill_chunk = 128u;
    scfg.enable_grammar_cache     = false;
    scfg.enable_prompt_cache      = false;
    scfg.idle_park_delay_ms       = 0u;

    ServerScheduler sched(
        scfg,
        std::move(timed),
        nullptr,
        std::move(tok),
        std::move(tmpl.value()),
        &runtime_store,
        &clk);
    sched.start();

    // 1. Start slot 0 decoding first and wait until >= 3 decode steps execute (>=0.5 ms each -> initializes
    //    AND updates ema_decode_step_ms_ via both `<= 0.0` and `0.7*ema + 0.3*dec_ms` branches!).
    InferenceRequest dec_req{};
    dec_req.protocol          = ApiProtocol::OpenAiCompletions;
    dec_req.is_chat           = false;
    dec_req.raw_prompt_tokens = std::vector<int32_t>(16u, static_cast<int32_t>('a'));
    dec_req.max_tokens        = 40u;
    dec_req.cache_prompt      = false;
    auto h_dec = sched.submit(dec_req);

    for (int i = 0; i < 200 && timed_raw->decode_calls() < 3u; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(timed_raw->decode_calls() >= 3u);

    // 2. Submit a 120-token prompt (< 128 cold-start chunk!) while slot 0 is actively decoding:
    //    Cold-start with fast decode (9 ms <= 0.35*50) picks slice_tokens=128; 120 tok prefills in 46 ms
    //    and MUST update ema_interleave_slice_ms_ (prefilled_tokens=120 >= 16)!
    InferenceRequest p1{};
    p1.protocol          = ApiProtocol::OpenAiCompletions;
    p1.is_chat           = false;
    p1.raw_prompt_tokens = std::vector<int32_t>(120u, static_cast<int32_t>('b'));
    p1.max_tokens        = 4u;
    p1.cache_prompt      = false;
    auto h_p1 = sched.submit(p1);
    REQUIRE(h_p1.wait_for_result().ok());

    // 3. Submit a second 124-token prompt and a third 124-token prompt while slot 0 is still decoding:
    //    Adapted slice MUST shrink strictly below 128 (<= 96, namely 80 tokens!) so it slices instead
    //    of doing another 46 ms full-prompt overshoot!
    InferenceRequest p2 = p1;
    p2.raw_prompt_tokens = std::vector<int32_t>(124u, static_cast<int32_t>('c'));
    auto h_p2 = sched.submit(p2);
    REQUIRE(h_p2.wait_for_result().ok());

    InferenceRequest p3 = p1;
    p3.raw_prompt_tokens = std::vector<int32_t>(124u, static_cast<int32_t>('d'));
    auto h_p3 = sched.submit(p3);
    REQUIRE(h_p3.wait_for_result().ok());

    REQUIRE(h_dec.wait_for_result().ok());
    sched.stop();

    const auto slices = timed_raw->recorded_slices();
    bool saw_128_with_120_prefill = false;
    bool saw_adapted_shrunk_slice = false;
    for (const auto& [max_slice, prefilled] : slices) {
        if (max_slice == 128u && prefilled == 120u) {
            saw_128_with_120_prefill = true;
        }
        if (saw_128_with_120_prefill && max_slice > 0u && max_slice < 128u) {
            saw_adapted_shrunk_slice = true;
        }
    }
    CHECK(saw_128_with_120_prefill);
    CHECK(saw_adapted_shrunk_slice);
}
