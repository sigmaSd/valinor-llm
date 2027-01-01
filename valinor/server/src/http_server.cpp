#include "valinor/server/http_server.hpp"

#include "valinor/core/diagnostics.hpp"
#include "valinor/monitor/assets.hpp"
#include "valinor/server/protocol.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace valinor::server {

namespace {

int64_t current_epoch_sec(const core::IClock* clk) {
    if (clk != nullptr) {
        return clk->system_epoch_ns() / 1'000'000'000LL;
    }
    core::RealClock rc;
    return rc.system_epoch_ns() / 1'000'000'000LL;
}

void set_json_response(httplib::Response& res, int status, const nlohmann::json& j) {
    res.status = status;
    // logprobs list raw token bytes, and one token can be part of a character: replace it, don't throw.
    res.set_content(
        j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace),
        "application/json; charset=utf-8");
}

void set_sse_headers(httplib::Response& res) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
}

bool write_sse(httplib::DataSink& sink, const std::string& frame) {
    if (frame.empty()) {
        return true;
    }
    return sink.write(frame.data(), frame.size());
}

bool parse_json_object_body(
    const httplib::Request& req,
    httplib::Response& res,
    nlohmann::json& out,
    bool allow_empty = false) {
    if (req.body.empty()) {
        if (allow_empty) {
            out = nlohmann::json::object();
            return true;
        }
        (void)core::log_diag_warn(
            "server",
            "http-json",
            "Empty JSON request body rejected",
            "path=" + req.path + " bytes=0 fallback=none",
            "Send a non-empty UTF-8 JSON object with Content-Type: application/json.");
        set_json_response(res, 400, format_error_json("invalid_request_error", "empty JSON request body"));
        return false;
    }
    try {
        out = nlohmann::json::parse(req.body);
    } catch (const nlohmann::json::parse_error& ex) {
        const std::string detail = std::string(ex.what());
        (void)core::log_diag_warn(
            "server",
            "http-json",
            "Malformed JSON request body",
            "path=" + req.path + " bytes=" + std::to_string(req.body.size()) +
                " parse_error=" + detail + " fallback=none",
            "Send a valid UTF-8 JSON object with Content-Type: application/json.");
        set_json_response(
            res,
            400,
            format_error_json("invalid_request_error", "malformed JSON request body: " + detail));
        return false;
    }
    if (!out.is_object()) {
        (void)core::log_diag_warn(
            "server",
            "http-json",
            "JSON request body is not a JSON object",
            "path=" + req.path + " bytes=" + std::to_string(req.body.size()) + " fallback=none",
            "Send a top-level JSON object ({...}) with Content-Type: application/json.");
        set_json_response(res, 400, format_error_json("invalid_request_error", "malformed JSON request body (expected JSON object)"));
        return false;
    }
    return true;
}

bool parse_json_body(const httplib::Request& req, httplib::Response& res, nlohmann::json& out) {
    return parse_json_object_body(req, res, out, /*allow_empty=*/false);
}

std::string extract_presented_secret(const httplib::Request& req) {
    const std::string auth_hdr = req.get_header_value("Authorization");
    if (auth_hdr.size() > 7u) {
        // Strip leading "Bearer " case-insensitively without ever logging the raw value directly.
        std::string prefix = auth_hdr.substr(0u, 7u);
        for (char& c : prefix) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        if (prefix == "bearer ") {
            return auth_hdr.substr(7u);
        }
    }
    const std::string xkey = req.get_header_value("x-api-key");
    if (!xkey.empty()) {
        return xkey;
    }
    return auth_hdr;
}

bool check_auth(
    ApiKeyStore* api_keys,
    const httplib::Request& req,
    httplib::Response& res,
    AuthResult& out_auth) {
    if (api_keys == nullptr) {
        out_auth = AuthResult{true, "anonymous", {}, ApiKeyQuota{}};
        return true;
    }
    out_auth = api_keys->authorize(
        req.get_header_value("Authorization"),
        req.get_header_value("x-api-key"));
    if (!out_auth.allowed) {
        const std::string presented = extract_presented_secret(req);
        (void)core::emit_diagnostic(core::format_auth_failure(
            "server",
            out_auth.error_message,
            "",
            presented,
            req.path));
        set_json_response(res, 401, format_error_json("authentication_error", out_auth.error_message));
        return false;
    }
    return true;
}

class QuotaLease {
public:
    QuotaLease(ApiKeyStore* store, std::string key_name, uint64_t reserved_tokens, bool active)
        : store_(store), key_name_(std::move(key_name)), reserved_(reserved_tokens), active_(active) {}

    ~QuotaLease() { release(0u); }

    QuotaLease(const QuotaLease&) = delete;
    QuotaLease& operator=(const QuotaLease&) = delete;

    void release(uint64_t actual_tokens) noexcept {
        bool expected = true;
        if (active_.compare_exchange_strong(expected, false, std::memory_order_acq_rel) && store_ != nullptr) {
            store_->release_request(key_name_, actual_tokens, reserved_);
        }
    }

private:
    ApiKeyStore*      store_    = nullptr;
    std::string       key_name_;
    uint64_t          reserved_ = 0u;
    std::atomic<bool> active_{false};
};

uint64_t quota_estimate_for_max_tokens(uint32_t max_tokens) noexcept {
    return (max_tokens == kUnlimitedMaxTokens) ? 4096u : static_cast<uint64_t>(max_tokens);
}

std::shared_ptr<QuotaLease> check_and_acquire_quota(
    ApiKeyStore* api_keys,
    const AuthResult& auth,
    uint64_t estimated_tokens,
    httplib::Response& res,
    bool& allowed_out) {
    allowed_out = true;
    if (api_keys == nullptr ||
        (auth.quota.max_concurrent == 0u && auth.quota.rpm == 0u && auth.quota.tpm == 0u)) {
        return std::make_shared<QuotaLease>(nullptr, auth.key_name, 0u, false);
    }
    const auto qres = api_keys->try_acquire_request(auth.key_name, auth.quota, estimated_tokens);
    if (!qres.allowed) {
        allowed_out = false;
        const uint32_t retry_s = std::max<uint32_t>(1u, qres.retry_after_sec);
        (void)core::log_diag_warn(
            "server",
            "auth-quota",
            "API key rate/concurrency quota exceeded",
            "key_name=" + auth.key_name + " detail=\"" + qres.reason +
                "\" retry_after_sec=" + std::to_string(retry_s),
            "Wait Retry-After seconds or raise rpm/tpm/max_concurrent limits for key '" +
                auth.key_name + "' in --api-key-file.");
        res.set_header("Retry-After", std::to_string(retry_s));
        set_json_response(res, 429, format_error_json("rate_limit_error", qres.reason));
        return nullptr;
    }
    return std::make_shared<QuotaLease>(api_keys, auth.key_name, estimated_tokens, true);
}

int status_to_http_code(core::ErrorCode code, bool for_model_load = false) noexcept {
    switch (code) {
        case core::ErrorCode::InvalidArgument:
        case core::ErrorCode::CorruptFormat:
        case core::ErrorCode::UnsupportedFormat:  return 400;
        case core::ErrorCode::PermissionDenied:   return 403;
        case core::ErrorCode::NotFound:           return 404;
        case core::ErrorCode::OutOfMemory:        return for_model_load ? 507 : 503;
        case core::ErrorCode::ServiceUnavailable: return 503;
        case core::ErrorCode::Cancelled:          return 503;
        default:                                  return 500;
    }
}

std::string_view status_to_error_type(const core::Status& st) noexcept {
    if (st.code == core::ErrorCode::InvalidArgument &&
        st.message.find("context_length_exceeded") != std::string::npos) {
        return "context_length_exceeded";
    }
    switch (st.code) {
        case core::ErrorCode::InvalidArgument:
        case core::ErrorCode::CorruptFormat:
        case core::ErrorCode::UnsupportedFormat:  return "invalid_request_error";
        case core::ErrorCode::PermissionDenied:   return "permission_denied";
        case core::ErrorCode::NotFound:           return "not_found";
        case core::ErrorCode::OutOfMemory:        return "out_of_memory";
        case core::ErrorCode::ServiceUnavailable: return "model_unloaded";
        case core::ErrorCode::Cancelled:          return "cancelled";
        default:                                  return "server_error";
    }
}

nlohmann::json build_status_error_json(const core::Status& st, int http_code) {
    const std::string_view etype = status_to_error_type(st);
    nlohmann::json j = format_error_json(etype, st.message);
    if (etype == "context_length_exceeded") {
        j["error"]["code"] = "context_length_exceeded";
    }
    if (http_code == 503) {
        j["error"]["retryable"] = true;
    }
    return j;
}

void send_status_error_response(
    const httplib::Request& req,
    httplib::Response& res,
    const core::Status& st,
    bool for_model_load = false,
    std::string_view subsystem = "http") {
    const int http_code = status_to_http_code(st.code, for_model_load);
    if (http_code == 503) {
        res.set_header("Retry-After", "1");
    }
    if (http_code >= 500 || for_model_load) {
        const std::string_view fix =
            (http_code == 507)
                ? "Reduce VRAM demand (--dense-host-stream, --ctx-size, -ctk q8 -ctv q4, disable -md, or smaller quant) and retry."
                : ((http_code == 503)
                       ? "Retry after Retry-After seconds, load a model via POST /api/models/load, or lower --ctx-size / --parallel."
                       : "Inspect the server diagnostic details above, verify model/GPU health, and retry.");
        (void)core::log_diag_error(
            "server",
            subsystem,
            "HTTP " + std::to_string(http_code) + " error response on " + req.path,
            "http_status=" + std::to_string(http_code) + " error=" + st.to_string(),
            fix);
    }
    set_json_response(res, http_code, build_status_error_json(st, http_code));
}

void send_scheduler_unavailable(const httplib::Request& req, httplib::Response& res) {
    (void)core::log_diag_error(
        "server",
        "http",
        "HTTP 503: inference scheduler unavailable",
        "path=" + req.path + " http_status=503",
        "Wait for server startup to complete or restart valinor-server.");
    res.set_header("Retry-After", "1");
    nlohmann::json err = format_error_json("server_error", "scheduler unavailable");
    err["error"]["retryable"] = true;
    set_json_response(res, 503, err);
}

bool is_loopback_origin(std::string_view origin) noexcept {
    if (origin.starts_with("http://")) {
        origin.remove_prefix(7u);
    } else if (origin.starts_with("https://")) {
        origin.remove_prefix(8u);
    } else {
        return false;
    }
    std::string_view rest;
    if (origin.starts_with("localhost")) {
        rest = origin.substr(9u);
    } else if (origin.starts_with("127.0.0.1")) {
        rest = origin.substr(9u);
    } else if (origin.starts_with("[::1]")) {
        rest = origin.substr(5u);
    } else {
        return false;
    }
    if (rest.empty()) {
        return true;
    }
    if (rest[0] != ':' || rest.size() < 2u || rest.size() > 6u) {
        return false;
    }
    for (size_t i = 1u; i < rest.size(); ++i) {
        if (rest[i] < '0' || rest[i] > '9') {
            return false;
        }
    }
    return true;
}

bool is_same_host_origin(std::string_view origin, std::string_view host) noexcept {
    if (host.empty()) {
        return false;
    }
    if (origin.starts_with("http://")) {
        origin.remove_prefix(7u);
    } else if (origin.starts_with("https://")) {
        origin.remove_prefix(8u);
    } else {
        return false;
    }
    const size_t slash = origin.find('/');
    if (slash != std::string_view::npos) {
        origin = origin.substr(0u, slash);
    }
    return origin == host;
}

bool is_mutating_control_path(std::string_view path) noexcept {
    return path == "/api/models/load" ||
           path == "/api/models/unload" ||
           path == "/api/bench/run" ||
           path == "/api/autotune/run" ||
           path == "/api/settings" ||
           path == "/dev/reconfigure";
}

bool is_restricted_cors_path(std::string_view path) noexcept {
    return path == "/metrics" ||
           path == "/api" || path.starts_with("/api/") ||
           path == "/dev" || path.starts_with("/dev/");
}

void attach_client_info(
    const MonitorStore* monitor_store,
    const httplib::Request& req,
    InferenceRequest& ireq) {
    const std::string fhost = req.get_header_value("X-Forwarded-Host");
    const auto ci = monitor_store->resolve_client(
        req.remote_addr,
        req.get_header_value("CF-Connecting-IP"),
        req.get_header_value("X-Forwarded-For"),
        req.get_header_value("X-Real-IP"),
        fhost.empty() ? req.get_header_value("Host") : fhost,
        req.get_header_value("CF-IPCountry"));
    ireq.client_ip      = ci.ip;
    ireq.client_via     = ci.via;
    ireq.client_site    = ci.site;
    ireq.client_country = ci.country;
}

ServerMetricsSnapshot safe_metrics_snapshot(const ServerScheduler* scheduler) {
    return (scheduler != nullptr) ? scheduler->metrics_snapshot() : ServerMetricsSnapshot{};
}

} // namespace

struct ValinorHttpServer::Impl {
    httplib::Server               server;
    std::unique_ptr<MonitorStore> owned_monitor;
    std::thread                   listen_thread;
    std::thread                   ticker_thread;
    std::mutex                    stop_mu;
    std::condition_variable       stop_cv;
    std::atomic<bool>             stopping{false};
    std::atomic<bool>             bound{false};
    std::atomic<bool>             started_async{false};

    void start_ticker(MonitorStore* ms, ServerScheduler* sched) {
        std::lock_guard<std::mutex> lk(stop_mu);
        stopping.store(false, std::memory_order_release);
        if (!ticker_thread.joinable()) {
            ticker_thread = std::thread([this, ms, sched]() {
                while (!stopping.load(std::memory_order_acquire)) {
                    ms->tick_sample(safe_metrics_snapshot(sched));
                    std::unique_lock<std::mutex> wlk(stop_mu);
                    (void)stop_cv.wait_for(wlk, std::chrono::milliseconds(1000), [this]() {
                        return stopping.load(std::memory_order_acquire);
                    });
                }
            });
        }
    }

    void stop_ticker() {
        std::thread th;
        {
            std::lock_guard<std::mutex> lk(stop_mu);
            stopping.store(true, std::memory_order_release);
            th = std::move(ticker_thread);
        }
        stop_cv.notify_all();
        if (th.joinable()) {
            th.join();
        }
    }
};

ValinorHttpServer::ValinorHttpServer(
    HttpServerConfig cfg,
    ServerScheduler* scheduler,
    RuntimeConfigStore* runtime_config,
    ApiKeyStore* api_keys,
    const core::IClock* clock,
    MonitorStore* monitor_store)
    : cfg_(std::move(cfg)),
      scheduler_(scheduler),
      runtime_config_(runtime_config),
      api_keys_(api_keys),
      clock_(clock),
      monitor_store_(monitor_store),
      impl_(std::make_unique<Impl>()) {
    if (monitor_store_ == nullptr) {
        MonitorStoreConfig mcfg{};
        mcfg.clock = clock_;
        impl_->owned_monitor = std::make_unique<MonitorStore>(std::move(mcfg));
        monitor_store_       = impl_->owned_monitor.get();
    }
    const uint32_t pool_threads = std::max<uint32_t>(32u, cfg_.http_threads);
    impl_->server.new_task_queue = [pool_threads]() {
        return new httplib::ThreadPool(pool_threads);
    };
    impl_->server.set_read_timeout(60, 0);
    impl_->server.set_write_timeout(600, 0);
    impl_->server.set_keep_alive_max_count(100);
    impl_->server.set_tcp_nodelay(true);
    impl_->server.set_default_headers({
        {"Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key, anthropic-version"},
        {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
    });
    impl_->server.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        const std::string origin = req.get_header_value("Origin");
        if (is_mutating_control_path(req.path)) {
            if (!origin.empty()) {
                if (is_loopback_origin(origin) ||
                    (req.path == "/api/settings" && is_same_host_origin(origin, req.get_header_value("Host")))) {
                    res.set_header("Access-Control-Allow-Origin", origin);
                    res.set_header("Vary", "Origin");
                } else if (req.method == "POST") {
                    bool authed = false;
                    if (api_keys_ != nullptr) {
                        const auto a = api_keys_->authorize(
                            req.get_header_value("Authorization"),
                            req.get_header_value("x-api-key"));
                        authed = api_keys_->auth_enabled() && a.allowed;
                    }
                    if (!authed) {
                        set_json_response(
                            res,
                            403,
                            format_error_json(
                                "forbidden_origin",
                                "cross-origin POST to control endpoint requires loopback Origin or valid API key"));
                        return httplib::Server::HandlerResponse::Handled;
                    }
                }
            }
        } else if (is_restricted_cors_path(req.path)) {
            if (!origin.empty() &&
                (is_loopback_origin(origin) || is_same_host_origin(origin, req.get_header_value("Host")))) {
                res.set_header("Access-Control-Allow-Origin", origin);
                res.set_header("Vary", "Origin");
            }
        } else {
            res.set_header("Access-Control-Allow-Origin", "*");
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    register_routes();
}

ValinorHttpServer::~ValinorHttpServer() {
    stop();
}

void ValinorHttpServer::register_routes() {
    auto& srv = impl_->server;

    // CORS preflight handler
    srv.Options(R"(.*)", [](const httplib::Request&, httplib::Response& res) {
        res.status = 204;
    });

    // -----------------------------------------------------------------------
    // Classic Valinor Zero-NPM Web UI (enabled by default; opt-out --no-webui)
    // -----------------------------------------------------------------------
    if (cfg_.enable_webui) {
        auto serve_asset = [&](const char* path, std::string_view (*getter)() noexcept, const char* ctype) {
            srv.Get(path, [getter, ctype](const httplib::Request&, httplib::Response& res) {
                const auto body = getter();
                res.status      = 200;
                res.set_header("X-Content-Type-Options", "nosniff");
                res.set_header(
                    "Content-Security-Policy",
                    "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                    "img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; "
                    "base-uri 'self'; frame-ancestors 'self'");
                res.set_content(body.data(), body.size(), ctype);
            });
        };
        serve_asset("/",              &monitor::index_html,    "text/html; charset=utf-8");
        serve_asset("/index.html",    &monitor::index_html,    "text/html; charset=utf-8");
        serve_asset("/chat",          &monitor::chat_html,     "text/html; charset=utf-8");
        serve_asset("/chat.html",     &monitor::chat_html,     "text/html; charset=utf-8");
        serve_asset("/stats",         &monitor::stats_html,    "text/html; charset=utf-8");
        serve_asset("/stats.html",    &monitor::stats_html,    "text/html; charset=utf-8");
        serve_asset("/settings",      &monitor::settings_html, "text/html; charset=utf-8");
        serve_asset("/settings.html", &monitor::settings_html, "text/html; charset=utf-8");
        serve_asset("/style.css",     &monitor::style_css,     "text/css; charset=utf-8");
        serve_asset("/common.js",     &monitor::common_js,     "application/javascript; charset=utf-8");
        serve_asset("/chat.js",       &monitor::chat_js,       "application/javascript; charset=utf-8");
        serve_asset("/favicon.svg",   &monitor::favicon_svg,   "image/svg+xml");
    }

    // -----------------------------------------------------------------------
    // Control Plane: GET /health (ALWAYS OPEN — no API key required!)
    // -----------------------------------------------------------------------
    srv.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        const bool        loaded = scheduler_ ? scheduler_->is_model_loaded() : false;
        const std::string model  = scheduler_ ? scheduler_->model_id() : "";
        const std::string arch   = scheduler_ ? scheduler_->architecture() : "none";
        const uint32_t    ws     = scheduler_ ? scheduler_->world_size() : 0u;
        set_json_response(res, 200, format_health_json(model, arch, ws, loaded));
    });

    // -----------------------------------------------------------------------
    // Control Plane: GET /api/models/status, POST /api/models/load, POST /api/models/unload
    // -----------------------------------------------------------------------
    srv.Get("/api/models/status", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        const auto st = scheduler_ ? scheduler_->model_status() : ModelStatusSnapshot{};
        set_json_response(res, 200, format_model_status_json(st));
    });

    srv.Post("/api/models/load", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        if (scheduler_ == nullptr) {
            send_scheduler_unavailable(req, res);
            return;
        }
        nlohmann::json body;
        if (!parse_json_body(req, res, body)) {
            return;
        }
        auto spec_res = parse_model_load_spec(body);
        if (!spec_res.ok()) {
            const std::string prior_state =
                scheduler_->is_model_loaded() ? ("retained (" + scheduler_->model_id() + ")") : std::string("unloaded");
            (void)core::log_diag_error(
                "server",
                "hot-swap",
                "Rejected invalid /api/models/load payload",
                "error=" + spec_res.status().to_string() + " prior_model_state=" + prior_state,
                "Provide a valid JSON payload with a non-empty 'model' path and retry POST /api/models/load.");
            set_json_response(
                res,
                400,
                format_error_json(
                    "invalid_request_error",
                    spec_res.status().message + " (prior_model_state=" + prior_state + ")"));
            return;
        }
        if (auto st = scheduler_->load_model(spec_res.value()); !st.ok()) {
            send_status_error_response(req, res, st, /*for_model_load=*/true, "hot-swap");
            return;
        }
        auto resp = format_model_status_json(scheduler_->model_status());
        resp["status"] = "loaded";
        set_json_response(res, 200, resp);
    });

    srv.Post("/api/models/unload", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        if (scheduler_ == nullptr) {
            send_scheduler_unavailable(req, res);
            return;
        }
        bool force = false;
        if (!req.body.empty()) {
            nlohmann::json body;
            if (!parse_json_object_body(req, res, body, /*allow_empty=*/true)) {
                return;
            }
            if (body.contains("force")) {
                if (!body["force"].is_boolean()) {
                    set_json_response(res, 400, format_error_json("invalid_request_error", "force must be boolean"));
                    return;
                }
                force = body["force"].get<bool>();
            }
        }
        if (auto st = scheduler_->unload_model(force); !st.ok()) {
            send_status_error_response(req, res, st, /*for_model_load=*/false, "hot-swap");
            return;
        }
        const auto mstat = scheduler_->model_status();
        set_json_response(res, 200, nlohmann::json{
            {"status",          "unloaded"},
            {"model_loaded",    mstat.model_loaded},
            {"vram_used_bytes", mstat.vram_used_bytes},
        });
    });

    // -----------------------------------------------------------------------
    // Control Plane: GET /metrics (Prometheus text exposition — auth-checked!)
    // -----------------------------------------------------------------------
    srv.Get("/metrics", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        const auto snap = scheduler_ ? scheduler_->metrics_snapshot() : ServerMetricsSnapshot{};
        res.status      = 200;
        res.set_content(format_prometheus_metrics(snap), "text/plain; version=0.0.4; charset=utf-8");
    });

    // -----------------------------------------------------------------------
    // Control Plane: Classic Monitor & Live Telemetry APIs
    // -----------------------------------------------------------------------
    srv.Get("/api/health", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        const bool loaded = scheduler_ != nullptr && scheduler_->is_model_loaded();
        set_json_response(res, 200, nlohmann::json{
            {"status",           "ok"},
            {"engine",           "valinor-native"},
            {"server",           loaded ? "up" : "idle"},
            {"model_loaded",     loaded},
            {"disk_persistence", monitor_store_->disk_persistence_enabled()},
        });
    });

    srv.Get("/api/snapshot", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        const auto snap      = safe_metrics_snapshot(scheduler_);
        const bool with_hist = req.has_param("history");
        set_json_response(res, 200, monitor_store_->build_snapshot(snap, with_hist));
    });

    srv.Get("/api/stream", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        set_sse_headers(res);
        struct StreamCtx {
            bool     sent_init   = false;
            uint32_t last_window = 0u;
        };
        auto ctx = std::make_shared<StreamCtx>();
        res.set_chunked_content_provider(
            "text/event-stream; charset=utf-8",
            [this, ctx](size_t, httplib::DataSink& sink) -> bool {
                if (impl_->stopping.load(std::memory_order_acquire) || !sink.is_writable()) {
                    sink.done();
                    return false;
                }
                if (!ctx->sent_init) {
                    ctx->sent_init   = true;
                    ctx->last_window = monitor_store_->live_window_seconds();
                    const auto snap  = safe_metrics_snapshot(scheduler_);
                    return write_sse(sink, format_sse_event("init", monitor_store_->build_snapshot(snap, true)));
                }

                const bool busy   = scheduler_ != nullptr && scheduler_->is_busy();
                const int wait_ms = std::max(100, static_cast<int>(monitor_store_->stream_interval_sec(busy) * 1000.0));
                {
                    std::unique_lock<std::mutex> lk(impl_->stop_mu);
                    (void)impl_->stop_cv.wait_for(lk, std::chrono::milliseconds(wait_ms), [this]() {
                        return impl_->stopping.load(std::memory_order_acquire);
                    });
                }
                if (impl_->stopping.load(std::memory_order_acquire) || !sink.is_writable()) {
                    sink.done();
                    return false;
                }
                const uint32_t cur_win = monitor_store_->live_window_seconds();
                const bool need_hist   = (cur_win != ctx->last_window);
                ctx->last_window       = cur_win;
                const auto snap        = safe_metrics_snapshot(scheduler_);
                return write_sse(
                    sink,
                    format_sse_event(need_hist ? "init" : "snapshot", monitor_store_->build_snapshot(snap, need_hist)));
            });
    });

    srv.Get("/api/requests", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        int    limit  = 50;
        double before = -1.0;
        if (req.has_param("limit")) {
            const std::string raw = req.get_param_value("limit");
            try {
                limit = std::stoi(raw);
            } catch (const std::exception& ex) {
                (void)core::log_diag_warn(
                    "server",
                    "http",
                    "Invalid 'limit' query parameter on GET /api/requests; using default limit=50",
                    "raw_limit=" + raw + " error=" + std::string(ex.what()),
                    "Pass an integer 'limit' query parameter (e.g. ?limit=50).");
            }
        }
        if (req.has_param("before")) {
            const std::string raw = req.get_param_value("before");
            try {
                before = std::stod(raw);
            } catch (const std::exception& ex) {
                (void)core::log_diag_warn(
                    "server",
                    "http",
                    "Invalid 'before' query parameter on GET /api/requests; ignoring cursor",
                    "raw_before=" + raw + " error=" + std::string(ex.what()),
                    "Pass a numeric UNIX epoch timestamp for 'before'.");
            }
        }
        set_json_response(res, 200, monitor_store_->get_requests(limit, before));
    });

    srv.Get("/api/summary", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        set_json_response(res, 200, monitor_store_->get_summary());
    });

    srv.Get("/api/stats", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        const std::string range = req.has_param("range") ? req.get_param_value("range") : std::string("7d");
        set_json_response(res, 200, monitor_store_->get_stats(range));
    });

    srv.Get("/api/settings", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        set_json_response(res, 200, monitor_store_->get_settings(safe_metrics_snapshot(scheduler_)));
    });

    srv.Post("/api/settings", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        nlohmann::json body;
        if (!parse_json_body(req, res, body)) {
            return;
        }
        auto upd = monitor_store_->update_settings(body, safe_metrics_snapshot(scheduler_));
        if (!upd.ok()) {
            set_json_response(res, 400, nlohmann::json{{"error", upd.status().message}});
            return;
        }
        set_json_response(res, 200, upd.value());
    });

    // -----------------------------------------------------------------------
    // Control Plane: One-Click Benchmark & Auto-Tune (POST/GET /api/bench/*, /api/autotune/*)
    // -----------------------------------------------------------------------
    srv.Post("/api/bench/run", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        if (scheduler_ == nullptr) {
            send_scheduler_unavailable(req, res);
            return;
        }
        engine::bench::BenchConfig bcfg{};
        bcfg.scale = engine::bench::BenchScale::Quick;
        if (!req.body.empty()) {
            nlohmann::json body;
            if (!parse_json_object_body(req, res, body, /*allow_empty=*/true)) {
                return;
            }
            if (body.contains("scale") && body["scale"].is_string()) {
                auto sc = engine::bench::parse_bench_scale(body["scale"].get<std::string>());
                if (!sc.has_value()) {
                    set_json_response(res, 400, format_error_json("invalid_request_error", "invalid bench scale (expected toy|quick|standard)"));
                    return;
                }
                bcfg.scale = *sc;
            }
            if (body.contains("decode_tokens") && body["decode_tokens"].is_number_integer() &&
                body["decode_tokens"].get<int64_t>() > 0) {
                bcfg.decode_tokens_override = static_cast<uint32_t>(body["decode_tokens"].get<int64_t>());
            }
            if (body.contains("skip_prefill_sweep") && body["skip_prefill_sweep"].is_boolean()) {
                bcfg.skip_prefill_sweep = body["skip_prefill_sweep"].get<bool>();
            }
        }
        if (auto st = scheduler_->start_benchmark(std::move(bcfg)); !st.ok()) {
            if (st.code == core::ErrorCode::InvalidArgument) {
                set_json_response(res, 409, format_error_json("server_busy", st.message));
            } else {
                send_status_error_response(req, res, st, /*for_model_load=*/false, "bench");
            }
            return;
        }
        const auto bs = scheduler_->benchmark_status();
        set_json_response(res, 202, nlohmann::json{
            {"status", std::string(async_task_state_name(bs.state))},
            {"run_id", bs.run_id},
        });
    });

    srv.Get("/api/bench/status", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        const auto bs = scheduler_ ? scheduler_->benchmark_status() : BenchJobStatus{};
        nlohmann::json out{
            {"status", std::string(async_task_state_name(bs.state))},
            {"run_id", bs.run_id},
        };
        if (bs.state == AsyncTaskState::Completed) {
            auto rep = nlohmann::json::parse(bs.report_json, nullptr, false);
            out["report"]   = rep.is_discarded() ? nlohmann::json::object() : std::move(rep);
            out["markdown"] = bs.markdown;
        } else if (bs.state == AsyncTaskState::Failed) {
            out["error"] = bs.error;
        }
        set_json_response(res, 200, out);
    });

    srv.Post("/api/autotune/run", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        if (scheduler_ == nullptr) {
            send_scheduler_unavailable(req, res);
            return;
        }
        engine::bench::AutoTuneConfig tcfg{};
        tcfg.quick_mode = true;
        if (!req.body.empty()) {
            nlohmann::json body;
            if (!parse_json_object_body(req, res, body, /*allow_empty=*/true)) {
                return;
            }
            if (body.contains("quick") && body["quick"].is_boolean()) {
                tcfg.quick_mode = body["quick"].get<bool>();
            }
            if (body.contains("probe_decode_tokens") && body["probe_decode_tokens"].is_number_integer() &&
                body["probe_decode_tokens"].get<int64_t>() > 0) {
                tcfg.probe_decode_tokens = static_cast<uint32_t>(body["probe_decode_tokens"].get<int64_t>());
            }
        }
        if (auto st = scheduler_->start_auto_tune(std::move(tcfg)); !st.ok()) {
            if (st.code == core::ErrorCode::InvalidArgument) {
                set_json_response(res, 409, format_error_json("server_busy", st.message));
            } else {
                send_status_error_response(req, res, st, /*for_model_load=*/false, "autotune");
            }
            return;
        }
        const auto ts = scheduler_->auto_tune_status();
        set_json_response(res, 202, nlohmann::json{
            {"status", std::string(async_task_state_name(ts.state))},
            {"run_id", ts.run_id},
        });
    });

    srv.Get("/api/autotune/status", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        const auto ts = scheduler_ ? scheduler_->auto_tune_status() : AutoTuneJobStatus{};
        nlohmann::json out{
            {"status", std::string(async_task_state_name(ts.state))},
            {"run_id", ts.run_id},
        };
        if (ts.state == AsyncTaskState::Completed) {
            auto rep = nlohmann::json::parse(ts.report_json, nullptr, false);
            out["report"]             = rep.is_discarded() ? nlohmann::json::object() : std::move(rep);
            out["saved_profile_path"] = ts.saved_profile_path;
        } else if (ts.state == AsyncTaskState::Failed) {
            out["error"] = ts.error;
        }
        set_json_response(res, 200, out);
    });

    // -----------------------------------------------------------------------
    // Control Plane: GET & POST /dev/reconfigure (auth-checked + 403 when disabled!)
    // -----------------------------------------------------------------------
    srv.Get("/dev/reconfigure", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        if (runtime_config_ == nullptr || !runtime_config_->dev_reconfigure_enabled()) {
            set_json_response(
                res,
                403,
                format_error_json(
                    "feature_disabled",
                    "/dev/reconfigure is disabled (enable via --enable-dev-reconfigure or VALINOR_DEV_RECONFIGURE=1)"));
            return;
        }
        nlohmann::json resp = runtime_config_->to_json();
        if (scheduler_ != nullptr) {
            const auto snap = scheduler_->metrics_snapshot();
            if (snap.roofline_profile.has_value()) {
                resp["roofline_profile"] = nlohmann::json::parse(
                    engine::bench::format_roofline_json(*snap.roofline_profile));
            }
        }
        set_json_response(res, 200, resp);
    });

    srv.Post("/dev/reconfigure", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        if (runtime_config_ == nullptr || !runtime_config_->dev_reconfigure_enabled()) {
            set_json_response(
                res,
                403,
                format_error_json(
                    "feature_disabled",
                    "/dev/reconfigure is disabled (enable via --enable-dev-reconfigure or VALINOR_DEV_RECONFIGURE=1)"));
            return;
        }
        nlohmann::json body;
        if (!parse_json_body(req, res, body)) {
            return;
        }
        if (body.contains("wait")) {
            if (!body["wait"].is_boolean()) {
                set_json_response(res, 400, format_error_json("invalid_request_error", "wait must be boolean"));
                return;
            }
            if (!body["wait"].get<bool>() && scheduler_ != nullptr && scheduler_->is_busy()) {
                set_json_response(
                    res,
                    409,
                    format_error_json("server_busy", "scheduler is busy; retry later or omit wait:false"));
                return;
            }
        }
        auto act_res = runtime_config_->apply_json(body);
        if (!act_res.ok()) {
            const int code = status_to_http_code(act_res.error_code());
            if (code >= 500) {
                (void)core::log_diag_error(
                    "server",
                    "reconfigure",
                    "Failed applying /dev/reconfigure payload",
                    "http_status=" + std::to_string(code) + " error=" + act_res.status().to_string(),
                    "Inspect the /dev/reconfigure payload and server runtime state.");
            }
            set_json_response(
                res,
                code,
                format_error_json(
                    code == 403 ? "feature_disabled" : "invalid_request_error",
                    act_res.status().message));
            return;
        }
        if (scheduler_ != nullptr) {
            if (auto st = scheduler_->apply_reconfigure(act_res.value()); !st.ok()) {
                const int code = status_to_http_code(st.code);
                if (code >= 500) {
                    (void)core::log_diag_error(
                        "server",
                        "reconfigure",
                        "Scheduler failed applying /dev/reconfigure action",
                        "http_status=" + std::to_string(code) + " error=" + st.to_string(),
                        "Inspect scheduler state and retry POST /dev/reconfigure.");
                }
                set_json_response(res, code, format_error_json("reconfigure_error", st.message));
                return;
            }
        }
        nlohmann::json resp = runtime_config_->to_json();
        resp["status"]      = "ok";
        if (scheduler_ != nullptr) {
            const auto snap = scheduler_->metrics_snapshot();
            if (snap.roofline_profile.has_value()) {
                resp["roofline_profile"] = nlohmann::json::parse(
                    engine::bench::format_roofline_json(*snap.roofline_profile));
            }
        }
        set_json_response(res, 200, resp);
    });

    // -----------------------------------------------------------------------
    // OpenAI: GET /v1/models
    // -----------------------------------------------------------------------
    srv.Get("/v1/models", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        const bool        loaded = scheduler_ ? scheduler_->is_model_loaded() : false;
        const std::string model  = scheduler_ ? scheduler_->model_id() : "";
        const std::string arch   = scheduler_ ? scheduler_->architecture() : "none";
        const uint32_t    ctx    = scheduler_ ? scheduler_->max_ctx() : 0u;
        set_json_response(res, 200, format_models_json(model, arch, ctx, current_epoch_sec(clock_), loaded));
    });

    // -----------------------------------------------------------------------
    // OpenAI: POST /v1/completions
    // -----------------------------------------------------------------------
    srv.Post("/v1/completions", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        nlohmann::json body;
        if (!parse_json_body(req, res, body)) {
            return;
        }
        if (scheduler_ == nullptr) {
            send_scheduler_unavailable(req, res);
            return;
        }

        const auto defaults = runtime_config_ ? runtime_config_->snapshot() : RuntimeConfigSnapshot{};
        auto parsed = parse_openai_completions_request(body, defaults, scheduler_->model_id());
        if (!parsed.ok()) {
            set_json_response(res, 400, format_error_json("invalid_request_error", parsed.status().message));
            return;
        }
        auto ireq         = std::move(parsed.value());
        ireq.api_key_name = auth.key_name;
        ireq.priority     = auth.quota.priority;
        attach_client_info(monitor_store_, req, ireq);
        bool quota_ok     = true;
        const uint64_t quota_est = quota_estimate_for_max_tokens(ireq.max_tokens);
        auto lease        = check_and_acquire_quota(api_keys_, auth, quota_est, res, quota_ok);
        if (!quota_ok) {
            return;
        }
        const bool stream = ireq.stream;
        const std::string model_name = ireq.model;
        const int64_t created_ts     = current_epoch_sec(clock_);

        auto handle = std::make_shared<JobHandle>(scheduler_->submit(std::move(ireq)));
        if (!stream) {
            auto r = handle->wait_for_result();
            if (!r.ok()) {
                lease->release(0u);
                send_status_error_response(req, res, r.status());
                return;
            }
            lease->release(static_cast<uint64_t>(r.value().prompt_tokens) + r.value().completion_tokens);
            set_json_response(res, 200, format_openai_completions_json(r.value()));
            return;
        }

        set_sse_headers(res);
        const std::string req_id = handle->request_id();
        res.set_chunked_content_provider(
            "text/event-stream",
            [handle, lease, req_id, model_name, created_ts](size_t, httplib::DataSink& sink) mutable -> bool {
                StreamEvent ev{};
                while (handle->pop_event(ev)) {
                    if (ev.kind == StreamEvent::Kind::Delta) {
                        const std::string frame = format_openai_completion_chunk(
                            req_id, model_name, created_ts, ev.delta.text);
                        if (!write_sse(sink, frame)) {
                            handle->cancel();
                            lease->release(0u);
                            return false;
                        }
                    } else if (ev.kind == StreamEvent::Kind::Completed) {
                        lease->release(static_cast<uint64_t>(ev.result.prompt_tokens) + ev.result.completion_tokens);
                        const std::string final_frame = format_openai_completion_chunk(
                            ev.result.request_id,
                            ev.result.model,
                            ev.result.created_unix,
                            "",
                            ev.result.finish_reason,
                            &ev.result);
                        if (!write_sse(sink, final_frame) || !write_sse(sink, "data: [DONE]\n\n")) {
                            handle->cancel();
                            return false;
                        }
                        sink.done();
                        return true;
                    } else {
                        lease->release(0u);
                        const int http_code = status_to_http_code(ev.error.code);
                        if (http_code >= 500) {
                            (void)core::log_diag_error(
                                "server",
                                "sse",
                                "SSE /v1/completions stream failed with server error",
                                "http_status=" + std::to_string(http_code) + " error=" + ev.error.to_string(),
                                "Inspect preceding scheduler/engine diagnostics for the root cause.");
                        }
                        const std::string err_frame = format_sse_data(build_status_error_json(ev.error, http_code));
                        (void)write_sse(sink, err_frame);
                        (void)write_sse(sink, "data: [DONE]\n\n");
                        sink.done();
                        return true;
                    }
                }
                lease->release(0u);
                sink.done();
                return true;
            },
            [handle, lease](bool) {
                handle->cancel();
                lease->release(0u);
            });
    });

    // -----------------------------------------------------------------------
    // OpenAI: POST /v1/chat/completions
    // -----------------------------------------------------------------------
    srv.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        nlohmann::json body;
        if (!parse_json_body(req, res, body)) {
            return;
        }
        if (scheduler_ == nullptr) {
            send_scheduler_unavailable(req, res);
            return;
        }

        const auto defaults = runtime_config_ ? runtime_config_->snapshot() : RuntimeConfigSnapshot{};
        auto parsed = parse_openai_chat_request(body, defaults, scheduler_->model_id());
        if (!parsed.ok()) {
            set_json_response(res, 400, format_error_json("invalid_request_error", parsed.status().message));
            return;
        }
        auto ireq         = std::move(parsed.value());
        ireq.api_key_name = auth.key_name;
        ireq.priority     = auth.quota.priority;
        attach_client_info(monitor_store_, req, ireq);
        bool quota_ok     = true;
        const uint64_t quota_est = quota_estimate_for_max_tokens(ireq.max_tokens);
        auto lease        = check_and_acquire_quota(api_keys_, auth, quota_est, res, quota_ok);
        if (!quota_ok) {
            return;
        }
        const bool stream = ireq.stream;
        const std::string model_name = ireq.model;
        const int64_t created_ts     = current_epoch_sec(clock_);

        auto handle = std::make_shared<JobHandle>(scheduler_->submit(std::move(ireq)));
        if (!stream) {
            auto r = handle->wait_for_result();
            if (!r.ok()) {
                lease->release(0u);
                send_status_error_response(req, res, r.status());
                return;
            }
            lease->release(static_cast<uint64_t>(r.value().prompt_tokens) + r.value().completion_tokens);
            set_json_response(res, 200, format_openai_chat_json(r.value()));
            return;
        }

        set_sse_headers(res);
        const std::string req_id = handle->request_id();
        res.set_chunked_content_provider(
            "text/event-stream",
            [handle, lease, req_id, model_name, created_ts, sent_role = false](size_t, httplib::DataSink& sink) mutable -> bool {
                if (!sent_role) {
                    sent_role = true;
                    const std::string role_frame = format_openai_chat_chunk(
                        req_id, model_name, created_ts, nlohmann::json{{"role", "assistant"}});
                    if (!write_sse(sink, role_frame)) {
                        handle->cancel();
                        lease->release(0u);
                        return false;
                    }
                }
                StreamEvent ev{};
                while (handle->pop_event(ev)) {
                    if (ev.kind == StreamEvent::Kind::Delta) {
                        nlohmann::json delta = nlohmann::json::object();
                        if (ev.delta.is_commentary) {
                            delta["commentary"] = ev.delta.text;
                        } else if (ev.delta.kind == DeltaKind::Content) {
                            delta["content"] = ev.delta.text;
                        } else if (ev.delta.kind == DeltaKind::Reasoning) {
                            delta["reasoning_content"] = ev.delta.text;
                        } else if (ev.delta.kind == DeltaKind::ToolCall) {
                            delta["tool_calls"] = nlohmann::json::array({
                                nlohmann::json{
                                    {"index", ev.delta.tool_call.index},
                                    {"id",    ev.delta.tool_call.id},
                                    {"type",  "function"},
                                    {"function", {
                                        {"name",      ev.delta.tool_call.name},
                                        {"arguments", ev.delta.tool_call.arguments},
                                    }},
                                },
                            });
                        }
                        const std::string frame = format_openai_chat_chunk(
                            req_id, model_name, created_ts, delta);
                        if (!write_sse(sink, frame)) {
                            handle->cancel();
                            lease->release(0u);
                            return false;
                        }
                    } else if (ev.kind == StreamEvent::Kind::Completed) {
                        lease->release(static_cast<uint64_t>(ev.result.prompt_tokens) + ev.result.completion_tokens);
                        const std::string final_frame = format_openai_chat_chunk(
                            ev.result.request_id,
                            ev.result.model,
                            ev.result.created_unix,
                            nlohmann::json::object(),
                            ev.result.finish_reason,
                            &ev.result);
                        if (!write_sse(sink, final_frame) || !write_sse(sink, "data: [DONE]\n\n")) {
                            handle->cancel();
                            return false;
                        }
                        sink.done();
                        return true;
                    } else {
                        lease->release(0u);
                        const int http_code = status_to_http_code(ev.error.code);
                        if (http_code >= 500) {
                            (void)core::log_diag_error(
                                "server",
                                "sse",
                                "SSE /v1/chat/completions stream failed with server error",
                                "http_status=" + std::to_string(http_code) + " error=" + ev.error.to_string(),
                                "Inspect preceding scheduler/engine diagnostics for the root cause.");
                        }
                        (void)write_sse(
                            sink,
                            format_sse_data(build_status_error_json(ev.error, http_code)));
                        (void)write_sse(sink, "data: [DONE]\n\n");
                        sink.done();
                        return true;
                    }
                }
                lease->release(0u);
                sink.done();
                return true;
            },
            [handle, lease](bool) {
                handle->cancel();
                lease->release(0u);
            });
    });

    // -----------------------------------------------------------------------
    // Anthropic: POST /v1/messages (ADR-0009)
    // -----------------------------------------------------------------------
    srv.Post("/v1/messages", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        nlohmann::json body;
        if (!parse_json_body(req, res, body)) {
            return;
        }
        if (scheduler_ == nullptr) {
            send_scheduler_unavailable(req, res);
            return;
        }

        const auto defaults = runtime_config_ ? runtime_config_->snapshot() : RuntimeConfigSnapshot{};
        auto parsed = parse_anthropic_messages_request(body, defaults, scheduler_->model_id());
        if (!parsed.ok()) {
            set_json_response(res, 400, format_error_json("invalid_request_error", parsed.status().message));
            return;
        }
        auto ireq         = std::move(parsed.value());
        ireq.api_key_name = auth.key_name;
        ireq.priority     = auth.quota.priority;
        attach_client_info(monitor_store_, req, ireq);
        bool quota_ok     = true;
        const uint64_t quota_est = quota_estimate_for_max_tokens(ireq.max_tokens);
        auto lease        = check_and_acquire_quota(api_keys_, auth, quota_est, res, quota_ok);
        if (!quota_ok) {
            return;
        }
        const bool stream = ireq.stream;
        const std::string model_name = ireq.model;

        auto handle = std::make_shared<JobHandle>(scheduler_->submit(std::move(ireq)));
        if (!stream) {
            auto r = handle->wait_for_result();
            if (!r.ok()) {
                lease->release(0u);
                send_status_error_response(req, res, r.status());
                return;
            }
            lease->release(static_cast<uint64_t>(r.value().prompt_tokens) + r.value().completion_tokens);
            set_json_response(res, 200, format_anthropic_message_json(r.value()));
            return;
        }

        struct AnthropicStreamState {
            bool        started          = false;
            int         active_block_idx = -1;
            int         next_block_idx   = 0;
            std::string active_block_type; // "", "thinking", "text"
        };
        auto st = std::make_shared<AnthropicStreamState>();

        set_sse_headers(res);
        const std::string req_id = handle->request_id();
        res.set_chunked_content_provider(
            "text/event-stream",
            [handle, lease, st, req_id, model_name](size_t, httplib::DataSink& sink) mutable -> bool {
                auto ensure_started = [&]() -> bool {
                    if (st->started) return true;
                    st->started = true;
                    const nlohmann::json ms{
                        {"type", "message_start"},
                        {"message", {
                            {"id",      req_id},
                            {"type",    "message"},
                            {"role",    "assistant"},
                            {"model",   model_name},
                            {"content", nlohmann::json::array()},
                            {"stop_reason", nullptr},
                            {"usage", {{"input_tokens", 0}, {"output_tokens", 0}}},
                        }},
                    };
                    return write_sse(sink, format_sse_event("message_start", ms));
                };
                auto close_active_block = [&]() -> bool {
                    if (st->active_block_idx < 0) return true;
                    const nlohmann::json stop_ev{
                        {"type",  "content_block_stop"},
                        {"index", st->active_block_idx},
                    };
                    st->active_block_idx = -1;
                    st->active_block_type.clear();
                    return write_sse(sink, format_sse_event("content_block_stop", stop_ev));
                };

                if (!ensure_started()) {
                    handle->cancel();
                    lease->release(0u);
                    return false;
                }

                StreamEvent ev{};
                while (handle->pop_event(ev)) {
                    if (ev.kind == StreamEvent::Kind::Delta) {
                        if (ev.delta.kind == DeltaKind::Reasoning) {
                            if (st->active_block_type != "thinking") {
                                if (!close_active_block()) { handle->cancel(); lease->release(0u); return false; }
                                st->active_block_idx  = st->next_block_idx++;
                                st->active_block_type = "thinking";
                                const nlohmann::json cbs{
                                    {"type",  "content_block_start"},
                                    {"index", st->active_block_idx},
                                    {"content_block", {{"type", "thinking"}, {"thinking", ""}}},
                                };
                                if (!write_sse(sink, format_sse_event("content_block_start", cbs))) {
                                    handle->cancel();
                                    lease->release(0u);
                                    return false;
                                }
                            }
                            const nlohmann::json cbd{
                                {"type",  "content_block_delta"},
                                {"index", st->active_block_idx},
                                {"delta", {{"type", "thinking_delta"}, {"thinking", ev.delta.text}}},
                            };
                            if (!write_sse(sink, format_sse_event("content_block_delta", cbd))) {
                                handle->cancel();
                                lease->release(0u);
                                return false;
                            }
                        } else if (ev.delta.kind == DeltaKind::Content) {
                            if (st->active_block_type != "text") {
                                if (!close_active_block()) { handle->cancel(); lease->release(0u); return false; }
                                st->active_block_idx  = st->next_block_idx++;
                                st->active_block_type = "text";
                                const nlohmann::json cbs{
                                    {"type",  "content_block_start"},
                                    {"index", st->active_block_idx},
                                    {"content_block", {{"type", "text"}, {"text", ""}}},
                                };
                                if (!write_sse(sink, format_sse_event("content_block_start", cbs))) {
                                    handle->cancel();
                                    lease->release(0u);
                                    return false;
                                }
                            }
                            const nlohmann::json cbd{
                                {"type",  "content_block_delta"},
                                {"index", st->active_block_idx},
                                {"delta", {{"type", "text_delta"}, {"text", ev.delta.text}}},
                            };
                            if (!write_sse(sink, format_sse_event("content_block_delta", cbd))) {
                                handle->cancel();
                                lease->release(0u);
                                return false;
                            }
                        } else if (ev.delta.kind == DeltaKind::ToolCall) {
                            if (!close_active_block()) { handle->cancel(); lease->release(0u); return false; }
                            const int idx = st->next_block_idx++;
                            const nlohmann::json cbs{
                                {"type",  "content_block_start"},
                                {"index", idx},
                                {"content_block", {
                                    {"type",  "tool_use"},
                                    {"id",    ev.delta.tool_call.id},
                                    {"name",  ev.delta.tool_call.name},
                                    {"input", nlohmann::json::object()},
                                }},
                            };
                            const nlohmann::json cbd{
                                {"type",  "content_block_delta"},
                                {"index", idx},
                                {"delta", {
                                    {"type",         "input_json_delta"},
                                    {"partial_json", ev.delta.tool_call.arguments},
                                }},
                            };
                            const nlohmann::json cb_stop{
                                {"type",  "content_block_stop"},
                                {"index", idx},
                            };
                            if (!write_sse(sink, format_sse_event("content_block_start", cbs)) ||
                                !write_sse(sink, format_sse_event("content_block_delta", cbd)) ||
                                !write_sse(sink, format_sse_event("content_block_stop", cb_stop))) {
                                handle->cancel();
                                lease->release(0u);
                                return false;
                            }
                        }
                    } else if (ev.kind == StreamEvent::Kind::Completed) {
                        lease->release(static_cast<uint64_t>(ev.result.prompt_tokens) + ev.result.completion_tokens);
                        if (!close_active_block()) { handle->cancel(); return false; }
                        const std::string stop_reason =
                            (ev.result.finish_reason == "tool_calls")
                                ? "tool_use"
                                : ((ev.result.finish_reason == "length") ? "max_tokens" : "end_turn");
                        const nlohmann::json md{
                            {"type",  "message_delta"},
                            {"delta", {{"stop_reason", stop_reason}, {"stop_sequence", nullptr}}},
                            {"usage", {
                                {"input_tokens",            ev.result.prompt_tokens},
                                {"output_tokens",           ev.result.completion_tokens},
                                {"cache_read_input_tokens", ev.result.prefix_cached_tokens},
                            }},
                        };
                        const nlohmann::json mstop{{"type", "message_stop"}};
                        if (!write_sse(sink, format_sse_event("message_delta", md)) ||
                            !write_sse(sink, format_sse_event("message_stop", mstop))) {
                            handle->cancel();
                            return false;
                        }
                        sink.done();
                        return true;
                    } else {
                        lease->release(0u);
                        const int http_code = status_to_http_code(ev.error.code);
                        if (http_code >= 500) {
                            (void)core::log_diag_error(
                                "server",
                                "sse",
                                "SSE /v1/messages stream failed with server error",
                                "http_status=" + std::to_string(http_code) + " error=" + ev.error.to_string(),
                                "Inspect preceding scheduler/engine diagnostics for the root cause.");
                        }
                        (void)write_sse(
                            sink,
                            format_sse_event("error", build_status_error_json(ev.error, http_code)));
                        sink.done();
                        return true;
                    }
                }
                lease->release(0u);
                sink.done();
                return true;
            },
            [handle, lease](bool) {
                handle->cancel();
                lease->release(0u);
            });
    });

    // -----------------------------------------------------------------------
    // OpenAI Responses API: POST /v1/responses (ADR-0009)
    // -----------------------------------------------------------------------
    srv.Post("/v1/responses", [this](const httplib::Request& req, httplib::Response& res) {
        AuthResult auth{};
        if (!check_auth(api_keys_, req, res, auth)) {
            return;
        }
        nlohmann::json body;
        if (!parse_json_body(req, res, body)) {
            return;
        }
        if (scheduler_ == nullptr) {
            send_scheduler_unavailable(req, res);
            return;
        }

        const auto defaults = runtime_config_ ? runtime_config_->snapshot() : RuntimeConfigSnapshot{};
        auto parsed = parse_openai_responses_request(body, defaults, scheduler_->model_id());
        if (!parsed.ok()) {
            set_json_response(res, 400, format_error_json("invalid_request_error", parsed.status().message));
            return;
        }
        auto ireq         = std::move(parsed.value());
        ireq.api_key_name = auth.key_name;
        ireq.priority     = auth.quota.priority;
        attach_client_info(monitor_store_, req, ireq);
        bool quota_ok     = true;
        const uint64_t quota_est = quota_estimate_for_max_tokens(ireq.max_tokens);
        auto lease        = check_and_acquire_quota(api_keys_, auth, quota_est, res, quota_ok);
        if (!quota_ok) {
            return;
        }
        const bool stream = ireq.stream;
        const std::string model_name = ireq.model;

        auto handle = std::make_shared<JobHandle>(scheduler_->submit(std::move(ireq)));
        if (!stream) {
            auto r = handle->wait_for_result();
            if (!r.ok()) {
                lease->release(0u);
                send_status_error_response(req, res, r.status());
                return;
            }
            lease->release(static_cast<uint64_t>(r.value().prompt_tokens) + r.value().completion_tokens);
            set_json_response(res, 200, format_openai_responses_json(r.value()));
            return;
        }

        set_sse_headers(res);
        const std::string req_id = handle->request_id();
        res.set_chunked_content_provider(
            "text/event-stream",
            [handle, lease, req_id, model_name, created_sent = false](size_t, httplib::DataSink& sink) mutable -> bool {
                if (!created_sent) {
                    created_sent = true;
                    const nlohmann::json cr{
                        {"type", "response.created"},
                        {"response", {
                            {"id",     req_id},
                            {"object", "response"},
                            {"status", "in_progress"},
                            {"model",  model_name},
                        }},
                    };
                    if (!write_sse(sink, format_sse_event("response.created", cr))) {
                        handle->cancel();
                        lease->release(0u);
                        return false;
                    }
                }
                StreamEvent ev{};
                while (handle->pop_event(ev)) {
                    if (ev.kind == StreamEvent::Kind::Delta) {
                        if (ev.delta.kind == DeltaKind::Content) {
                            const nlohmann::json d{
                                {"type",  "response.output_text.delta"},
                                {"delta", ev.delta.text},
                            };
                            if (!write_sse(sink, format_sse_event("response.output_text.delta", d))) {
                                handle->cancel();
                                lease->release(0u);
                                return false;
                            }
                        } else if (ev.delta.kind == DeltaKind::Reasoning) {
                            const nlohmann::json d{
                                {"type",  "response.reasoning_summary_text.delta"},
                                {"delta", ev.delta.text},
                            };
                            if (!write_sse(sink, format_sse_event("response.reasoning_summary_text.delta", d))) {
                                handle->cancel();
                                lease->release(0u);
                                return false;
                            }
                        } else if (ev.delta.kind == DeltaKind::ToolCall) {
                            const nlohmann::json d{
                                {"type",      "response.function_call_arguments.done"},
                                {"call_id",   ev.delta.tool_call.id},
                                {"name",      ev.delta.tool_call.name},
                                {"arguments", ev.delta.tool_call.arguments},
                            };
                            if (!write_sse(sink, format_sse_event("response.function_call_arguments.done", d))) {
                                handle->cancel();
                                lease->release(0u);
                                return false;
                            }
                        }
                    } else if (ev.kind == StreamEvent::Kind::Completed) {
                        lease->release(static_cast<uint64_t>(ev.result.prompt_tokens) + ev.result.completion_tokens);
                        const nlohmann::json done_ev{
                            {"type",     "response.completed"},
                            {"response", format_openai_responses_json(ev.result)},
                        };
                        if (!write_sse(sink, format_sse_event("response.completed", done_ev))) {
                            handle->cancel();
                            return false;
                        }
                        sink.done();
                        return true;
                    } else {
                        lease->release(0u);
                        const int http_code = status_to_http_code(ev.error.code);
                        if (http_code >= 500) {
                            (void)core::log_diag_error(
                                "server",
                                "sse",
                                "SSE /v1/responses stream failed with server error",
                                "http_status=" + std::to_string(http_code) + " error=" + ev.error.to_string(),
                                "Inspect preceding scheduler/engine diagnostics for the root cause.");
                        }
                        (void)write_sse(
                            sink,
                            format_sse_event("error", build_status_error_json(ev.error, http_code)));
                        sink.done();
                        return true;
                    }
                }
                lease->release(0u);
                sink.done();
                return true;
            },
            [handle, lease](bool) {
                handle->cancel();
                lease->release(0u);
            });
    });
}

core::Result<int> ValinorHttpServer::bind() {
    if (impl_->bound.load(std::memory_order_acquire)) {
        return bound_port_;
    }
    if (cfg_.port == 0) {
        const int port = impl_->server.bind_to_any_port(cfg_.host);
        if (port <= 0) {
            return core::Status::Error(
                core::ErrorCode::IoError,
                "failed to bind HTTP server to ephemeral port on " + cfg_.host);
        }
        bound_port_ = port;
    } else {
        if (!impl_->server.bind_to_port(cfg_.host, cfg_.port)) {
            return core::Status::Error(
                core::ErrorCode::IoError,
                "failed to bind HTTP server on " + cfg_.host + ":" + std::to_string(cfg_.port));
        }
        bound_port_ = cfg_.port;
    }
    impl_->bound.store(true, std::memory_order_release);
    return bound_port_;
}

core::Result<int> ValinorHttpServer::start_async() {
    auto port_res = bind();
    if (!port_res.ok()) {
        return port_res.status();
    }
    if (!impl_->started_async.exchange(true, std::memory_order_acq_rel)) {
        impl_->start_ticker(monitor_store_, scheduler_);
        impl_->listen_thread = std::thread([this]() {
            (void)impl_->server.listen_after_bind();
        });
        // Wait briefly until httplib's accept loop sets is_running()
        for (int i = 0; i < 200 && !impl_->server.is_running(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    return bound_port_;
}

core::Status ValinorHttpServer::run_blocking() {
    auto port_res = bind();
    if (!port_res.ok()) {
        return port_res.status();
    }
    impl_->start_ticker(monitor_store_, scheduler_);
    const bool ok = impl_->server.listen_after_bind();
    impl_->stop_ticker();
    if (!ok) {
        return core::Status::Error(core::ErrorCode::IoError, "HTTP server listen loop terminated with error");
    }
    return core::Status::Ok();
}

void ValinorHttpServer::stop() {
    if (!impl_) {
        return;
    }
    impl_->stopping.store(true, std::memory_order_release);
    impl_->stop_cv.notify_all();
    impl_->server.stop();
    if (impl_->listen_thread.joinable()) {
        impl_->listen_thread.join();
    }
    impl_->stop_ticker();
    impl_->started_async.store(false, std::memory_order_release);
    impl_->bound.store(false, std::memory_order_release);
}

bool ValinorHttpServer::is_running() const noexcept {
    return impl_ && impl_->server.is_running();
}

} // namespace valinor::server
