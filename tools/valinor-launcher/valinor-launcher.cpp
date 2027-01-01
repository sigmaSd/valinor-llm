#include "launcher-assets.h"
#include "launcher-core.h"
#include "platform-dialogs.h"
#include "updater.h"
#include "webview-host.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#include <bcrypt.h>
#include <shellapi.h>
#endif

using json = nlohmann::json;

namespace {

static std::atomic<bool> g_sig_exit{ false };

static void handle_signal(int) {
    g_sig_exit.store(true);
}

static void send_json(httplib::Response & res, const json & j, int status = 200) {
    res.status = status;
    res.set_header("Cache-Control", "no-store");
    res.set_content(j.dump(), "application/json; charset=utf-8");
}

static json parse_body_or_empty(const httplib::Request & req) {
    if (req.body.empty()) return json::object();
    try {
        json j = json::parse(req.body);
        return j.is_object() ? j : json::object();
    } catch (...) {
        return json::object();
    }
}

struct UiSecurityConfig {
    std::string token;
    bool        bound_to_loopback = true;
    bool        headless          = false;
    int         bound_port        = 0;
};

static std::string sec_trim_ascii(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static std::string sec_to_lower(std::string s) {
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static std::string generate_ui_session_token() {
    static constexpr char kHex[] = "0123456789abcdef";
    unsigned char raw[32] = {};
    bool ok = false;
#if defined(_WIN32)
    ok = (BCryptGenRandom(nullptr, raw, static_cast<ULONG>(sizeof(raw)), BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0);
#else
    std::ifstream urand("/dev/urandom", std::ios::binary);
    if (urand) {
        urand.read(reinterpret_cast<char *>(raw), static_cast<std::streamsize>(sizeof(raw)));
        ok = (urand.gcount() == static_cast<std::streamsize>(sizeof(raw)));
    }
#endif
    if (!ok) {
        std::random_device rd;
        for (size_t i = 0; i < sizeof(raw); ++i) {
            raw[i] = static_cast<unsigned char>(rd() & 0xFFu);
        }
    }
    std::string out;
    out.reserve(sizeof(raw) * 2);
    for (unsigned char b : raw) {
        out.push_back(kHex[(b >> 4) & 0xFu]);
        out.push_back(kHex[b & 0xFu]);
    }
    return out;
}

static std::string sanitize_user_ui_token(const std::string & raw) {
    const std::string s = sec_trim_ascii(raw);
    if (s.empty()) return "";
    for (unsigned char c : s) {
        if (c < 0x20u || c == 0x7Fu) return "";
    }
    return s;
}

static bool constant_time_equals(const std::string & a, const std::string & b) {
    if (a.empty() || b.empty()) return false;
    const size_t max_len = std::max(a.size(), b.size());
    volatile unsigned char diff = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0; i < max_len; ++i) {
        const unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0u;
        const unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0u;
        diff = static_cast<unsigned char>(diff | static_cast<unsigned char>(ca ^ cb));
    }
    return diff == 0u;
}

static bool is_ipv4_loopback(const std::string & s) {
    // Strictly 4 dotted decimal octets: 127.x.y.z (each 0..255, digits only)
    int parts = 0;
    size_t pos = 0;
    while (pos <= s.size() && parts < 4) {
        const size_t dot = s.find('.', pos);
        const std::string seg = (dot == std::string::npos) ? s.substr(pos) : s.substr(pos, dot - pos);
        if (seg.empty() || seg.size() > 3) return false;
        int val = 0;
        for (char c : seg) {
            if (c < '0' || c > '9') return false;
            val = val * 10 + (c - '0');
        }
        if (val < 0 || val > 255) return false;
        if (parts == 0 && val != 127) return false;
        ++parts;
        if (dot == std::string::npos) {
            pos = s.size() + 1;
        } else {
            pos = dot + 1;
            if (pos == s.size()) return false; // trailing dot
        }
    }
    return parts == 4 && pos > s.size();
}

static bool is_loopback_host_name(const std::string & host_lower) {
    if (host_lower == "localhost" || host_lower == "::1" || host_lower == "[::1]") {
        return true;
    }
    return is_ipv4_loopback(host_lower);
}

static bool is_loopback_bind_host(const std::string & raw_host) {
    const std::string h = sec_to_lower(sec_trim_ascii(raw_host));
    return h.empty() || is_loopback_host_name(h);
}

static bool is_loopback_peer_addr(const std::string & raw_addr) {
    std::string a = sec_to_lower(sec_trim_ascii(raw_addr));
    if (a.size() >= 2 && a.front() == '[' && a.back() == ']') {
        a = a.substr(1, a.size() - 2);
    }
    if (a.rfind("::ffff:", 0) == 0) {
        a = a.substr(7);
    }
    return a == "::1" || is_ipv4_loopback(a);
}

static bool parse_host_authority(
    const std::string & raw_authority,
    std::string & out_host_lower,
    bool & out_has_port,
    int & out_port) {
    out_host_lower.clear();
    out_has_port = false;
    out_port     = 0;
    const std::string s = sec_trim_ascii(raw_authority);
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (c <= 0x20u || c == 0x7Fu || c == '/' || c == '?' || c == '#' || c == '@') {
            return false;
        }
    }
    std::string host_part;
    std::string port_part;
    if (s.front() == '[') {
        const size_t close = s.find(']');
        if (close == std::string::npos || close == 1) return false;
        host_part = s.substr(1, close - 1);
        if (close + 1 < s.size()) {
            if (s[close + 1] != ':') return false;
            port_part = s.substr(close + 2);
            if (port_part.empty()) return false;
        }
    } else {
        const size_t colon = s.find(':');
        if (colon != std::string::npos) {
            if (s.find(':', colon + 1) != std::string::npos) return false; // unbracketed IPv6
            host_part = s.substr(0, colon);
            port_part = s.substr(colon + 1);
            if (port_part.empty()) return false;
        } else {
            host_part = s;
        }
    }
    if (host_part.empty()) return false;
    if (!port_part.empty()) {
        if (port_part.size() > 5) return false;
        int p = 0;
        for (char c : port_part) {
            if (c < '0' || c > '9') return false;
            p = p * 10 + (c - '0');
        }
        if (p < 1 || p > 65535) return false;
        out_has_port = true;
        out_port     = p;
    }
    out_host_lower = sec_to_lower(host_part);
    return true;
}

static bool is_valid_loopback_host_header(const std::string & host_hdr, int bound_port) {
    std::string host_lower;
    bool has_port = false;
    int port = 0;
    if (!parse_host_authority(host_hdr, host_lower, has_port, port)) {
        return false;
    }
    if (!is_loopback_host_name(host_lower)) {
        return false;
    }
    if (has_port && bound_port > 0 && port != bound_port) {
        return false;
    }
    return true;
}

static bool is_same_origin_header(
    const std::string & origin_hdr,
    const std::string & host_hdr,
    bool bound_to_loopback,
    int bound_port) {
    const std::string orig = sec_trim_ascii(origin_hdr);
    if (orig.empty() || sec_to_lower(orig) == "null") return false;
    const size_t sep = orig.find("://");
    if (sep == std::string::npos) return false;
    const std::string scheme = sec_to_lower(orig.substr(0, sep));
    if (scheme != "http") return false; // Launcher UI serves plain HTTP only
    const std::string orig_auth = orig.substr(sep + 3);
    std::string orig_host;
    bool orig_has_port = false;
    int orig_port = 0;
    if (!parse_host_authority(orig_auth, orig_host, orig_has_port, orig_port)) {
        return false;
    }
    const int orig_eff_port = orig_has_port ? orig_port : 80;

    std::string req_host;
    bool req_has_port = false;
    int req_port = 0;
    if (!parse_host_authority(host_hdr, req_host, req_has_port, req_port)) {
        return false;
    }
    const int req_eff_port = req_has_port ? req_port : 80;

    if (orig_host != req_host || orig_eff_port != req_eff_port) {
        return false;
    }
    if (bound_to_loopback) {
        if (!is_loopback_host_name(orig_host)) return false;
        if (bound_port > 0 && orig_eff_port != bound_port) return false;
    }
    return true;
}

static bool is_json_content_type(const std::string & ct_hdr) {
    const size_t semi = ct_hdr.find(';');
    const std::string media = sec_to_lower(sec_trim_ascii(semi == std::string::npos ? ct_hdr : ct_hdr.substr(0, semi)));
    return media == "application/json";
}

static std::string extract_presented_ui_token(const httplib::Request & req) {
    const std::string xtok = sec_trim_ascii(req.get_header_value("X-Valinor-Ui-Token"));
    if (!xtok.empty()) return xtok;
    const std::string auth = sec_trim_ascii(req.get_header_value("Authorization"));
    if (auth.size() > 7) {
        const std::string pfx = sec_to_lower(auth.substr(0, 7));
        if (pfx == "bearer ") {
            return sec_trim_ascii(auth.substr(7));
        }
    }
    return "";
}

static std::string html_escape_attr(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '&':  out += "&amp;"; break;
            case '<':  out += "&lt;"; break;
            case '>':  out += "&gt;"; break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

static std::string inject_ui_token_meta(const std::string & html, const std::string & token) {
    const std::string meta = "<meta name=\"valinor-ui-token\" content=\"" + html_escape_attr(token) + "\">\n";
    size_t pos = html.find("<head>");
    if (pos != std::string::npos) {
        pos += 6;
        if (pos < html.size() && html[pos] == '\r') ++pos;
        if (pos < html.size() && html[pos] == '\n') ++pos;
        std::string out;
        out.reserve(html.size() + meta.size());
        out.append(html, 0, pos);
        out.append(meta);
        out.append(html, pos, std::string::npos);
        return out;
    }
    return meta + html;
}

static void register_routes(httplib::Server & svr, ValinorLauncherCore & core, const UiSecurityConfig & sec) {
    // Pre-routing security middleware (CAT4-R5-H2):
    //   1. Security headers on all responses (zero ACAO: *)
    //   2. Strict loopback Host validation (defeats DNS rebinding)
    //   3. Strict same-origin Origin & Sec-Fetch-Site validation (defeats cross-origin CSRF)
    //   4. Constant-time UI session token required on EVERY /api/* route (GET & POST)
    //   5. Strict Content-Type: application/json on mutating /api/* routes (defeats form/simple-POST CSRF)
    svr.set_pre_routing_handler([sec](const httplib::Request & req, httplib::Response & res) {
        res.set_header("X-Content-Type-Options", "nosniff");
        res.set_header("X-Frame-Options", "DENY");
        res.set_header("Referrer-Policy", "no-referrer");

        const std::string host_hdr = req.get_header_value("Host");
        if (sec.bound_to_loopback && !is_valid_loopback_host_header(host_hdr, sec.bound_port)) {
            send_json(res, { { "ok", false }, { "error", "Forbidden: invalid Host header" } }, 403);
            return httplib::Server::HandlerResponse::Handled;
        }

        if (req.has_header("Origin")) {
            const std::string origin_hdr = req.get_header_value("Origin");
            if (!is_same_origin_header(origin_hdr, host_hdr, sec.bound_to_loopback, sec.bound_port)) {
                send_json(res, { { "ok", false }, { "error", "Forbidden: cross-origin request rejected" } }, 403);
                return httplib::Server::HandlerResponse::Handled;
            }
        }

        const bool is_api = (req.path == "/api" || req.path.rfind("/api/", 0) == 0);
        if (is_api) {
            if (req.has_header("Sec-Fetch-Site")) {
                const std::string sfs = sec_to_lower(sec_trim_ascii(req.get_header_value("Sec-Fetch-Site")));
                if (sfs == "cross-site") {
                    send_json(res, { { "ok", false }, { "error", "Forbidden: cross-site API request rejected" } }, 403);
                    return httplib::Server::HandlerResponse::Handled;
                }
            }

            const std::string presented = extract_presented_ui_token(req);
            if (!constant_time_equals(presented, sec.token)) {
                res.set_header("WWW-Authenticate", "Bearer realm=\"Valinor Launcher\"");
                send_json(res, {
                    { "ok", false },
                    { "error", "Unauthorized: missing or invalid UI access token" },
                    { "auth_required", true },
                }, 401);
                return httplib::Server::HandlerResponse::Handled;
            }

            const bool is_mutating =
                req.method == "POST" || req.method == "PUT" ||
                req.method == "DELETE" || req.method == "PATCH";
            if (is_mutating) {
                const bool has_ct = req.has_header("Content-Type");
                if (!req.body.empty() || has_ct) {
                    if (!is_json_content_type(req.get_header_value("Content-Type"))) {
                        send_json(res, {
                            { "ok", false },
                            { "error", "Unsupported Media Type: Content-Type must be application/json" },
                        }, 415);
                        return httplib::Server::HandlerResponse::Handled;
                    }
                }
            }
        }

        return httplib::Server::HandlerResponse::Unhandled;
    });

    // Embedded static web UI assets
    svr.Get(R"(^/(|index\.html|style\.css|app\.js|tooltips\.js|favicon\.svg)$)",
        [sec](const httplib::Request & req, httplib::Response & res) {
            const auto * a = valinor_launcher_find_asset(req.path.c_str());
            if (!a) {
                res.status = 404;
                res.set_content("Not found", "text/plain");
                return;
            }
            res.set_header("Cache-Control", "no-store");
            res.set_header("X-Content-Type-Options", "nosniff");
            const bool is_root_html = (req.path == "/" || req.path == "/index.html");
            if (is_root_html) {
                // Embed the per-launch UI session token ONLY for unproxied local loopback sessions.
                // Headless non-loopback binds (--headless --ui-host 0.0.0.0) NEVER leak the token in HTML;
                // remote callers authenticate via X-Valinor-Ui-Token / Authorization: Bearer <token>.
                const bool allow_inject =
                    (sec.bound_to_loopback || !sec.headless) &&
                    is_loopback_peer_addr(req.remote_addr) &&
                    is_valid_loopback_host_header(req.get_header_value("Host"), sec.bound_port) &&
                    !req.has_header("X-Forwarded-For") &&
                    !req.has_header("Forwarded");
                std::string html(reinterpret_cast<const char *>(a->data), a->size);
                if (allow_inject) {
                    html = inject_ui_token_meta(html, sec.token);
                }
                res.set_content(html, a->content_type);
                return;
            }
            res.set_content(reinterpret_cast<const char *>(a->data), a->size, a->content_type);
        });

    // Core State & Telemetry
    svr.Get("/api/state",         [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_full_state_json()); });
    svr.Get("/api/telemetry",     [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_telemetry_json()); });
    svr.Get("/api/vram-estimate", [&](const httplib::Request & req, httplib::Response & res) {
        if (req.has_param("refresh") && req.get_param_value("refresh") != "0") {
            core.force_refresh_vram_estimate();
        }
        send_json(res, core.get_vram_estimate_json());
    });
    svr.Get("/api/cli",           [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_cli_preview_json()); });
    svr.Get("/api/models",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_models_json()); });
    svr.Get("/api/profiles",  [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_profiles_json()); });
    svr.Get("/api/api-keys",  [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_api_keys_json()); });
    svr.Get("/api/settings",  [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_settings_json()); });
    svr.Get("/api/update",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_update_json()); });

    svr.Get("/api/logs", [&](const httplib::Request & req, httplib::Response & res) {
        uint64_t since = 0;
        if (req.has_param("since")) {
            since = std::strtoull(req.get_param_value("since").c_str(), nullptr, 10);
        }
        send_json(res, core.get_logs_json(since));
    });

    svr.Post("/api/logs/clear", [&](const httplib::Request &, httplib::Response & res) {
        core.clear_logs();
        send_json(res, { { "ok", true } });
    });

    // Config & Profiles
    svr.Post("/api/config", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        json patch = b.contains("patch") && b["patch"].is_object() ? b["patch"] : b;
        bool recompute = b.value("recompute", true);
        bool overwrite = b.value("overwrite_safe", false);
        json st = core.update_config(patch, recompute, overwrite);
        send_json(res, { { "ok", true }, { "state", st }, { "models", core.get_models_json() } });
    });

    svr.Post("/api/reset-defaults", [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, { { "ok", true }, { "state", core.reset_safe_defaults() } });
    });

    svr.Post("/api/copy-cli", [&](const httplib::Request &, httplib::Response & res) {
        json cli = core.get_cli_preview_json();
        bool ok = valinor_copy_to_clipboard(cli.value("cli", ""));
        send_json(res, { { "ok", ok }, { "cli", cli.value("cli", "") } });
    });

    svr.Post("/api/models/rescan", [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, { { "ok", true }, { "models", core.rescan_local_models() } });
    });

    svr.Post("/api/profiles/save", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.save_profile(b.value("name", "")));
    });
    svr.Post("/api/profiles/load", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.load_profile(b.value("name", "")));
    });
    svr.Post("/api/profiles/delete", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.delete_profile(b.value("name", "")));
    });

    // Managed Named API Keys
    svr.Post("/api/api-keys/generate", [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, core.generate_api_key_json());
    });
    svr.Post("/api/api-keys/settings", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.set_api_keys_require_auth(b.value("require_auth", false)));
    });
    svr.Post("/api/api-keys/add", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.add_api_key(b.value("name", ""), b.value("key", "")));
    });
    svr.Post("/api/api-keys/update", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.update_api_key(b.value("id", ""), b));
    });
    svr.Post("/api/api-keys/delete", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.delete_api_key(b.value("id", "")));
    });
    svr.Post("/api/api-keys/copy", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        json sec = core.get_api_key_secret(b.value("id", ""));
        if (!sec.value("ok", false)) {
            send_json(res, sec);
            return;
        }
        bool copied = valinor_copy_to_clipboard(sec.value("key", ""));
        send_json(res, {
            { "ok", true },
            { "copied_native", copied },
            { "name", sec.value("name", "") },
            { "key", sec.value("key", "") },
        });
    });

    svr.Post("/api/settings", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        if (b.contains("update_repo")) {
            if (!b["update_repo"].is_string() ||
                !valinor_is_trusted_update_repo(b["update_repo"].get<std::string>())) {
                send_json(res, {
                    { "ok", false },
                    { "error", "Forbidden: update_repo is locked to trusted repositories (chaples55/valinor-llm). Use --update-repo on CLI to override." },
                }, 403);
                return;
            }
        }
        send_json(res, { { "ok", true }, { "settings", core.update_settings(b) }, { "state", core.get_full_state_json() } });
    });

    // Native OS Dialogs & URL launcher
    svr.Post("/api/dialog/file", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        std::string p = valinor_dialog_open_file(b.value("title", "Select File"), b.value("filter", "gguf"), b.value("initial_dir", ""));
        send_json(res, { { "ok", !p.empty() }, { "path", p }, { "has_gui", valinor_has_gui_display() } });
    });

    svr.Post("/api/dialog/folder", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        std::string p = valinor_dialog_open_folder(b.value("title", "Select Folder"), b.value("initial_dir", ""));
        send_json(res, { { "ok", !p.empty() }, { "path", p }, { "has_gui", valinor_has_gui_display() } });
    });

    svr.Post("/api/open-url", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        std::string url = b.value("url", "");
        bool ok = (!url.empty() && (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0))
            ? valinor_open_url(url) : false;
        send_json(res, { { "ok", ok } });
    });

    // Server Control & Hot Reload
    svr.Post("/api/server/start",      [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.start_server()); });
    svr.Post("/api/server/stop",       [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.stop_server()); });
    svr.Post("/api/server/restart",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.restart_server()); });
    svr.Post("/api/server/hot-reload", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.trigger_hot_reload(b.value("clear_kv", false), b.value("clear_prompt_cache", false)));
    });

    // ROCm Management
    svr.Post("/api/rocm/set", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.set_rocm_dir(b.value("dir", "")));
    });
    svr.Post("/api/rocm/recheck", [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, core.recheck_rocm());
    });
    svr.Post("/api/rocm/download", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        const std::string fam = b.value("gpu_family", "");
        if (!fam.empty() && !valinor_is_allowed_rocm_family(fam)) {
            send_json(res, {
                { "ok", false },
                { "error", "Invalid gpu_family (expected gfx103X, gfx110X, or gfx120X)." },
            }, 400);
            return;
        }
        send_json(res, core.start_therock_download(fam));
    });

    // Self-Updater & Rollback
    svr.Post("/api/update/check",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.check_for_updates_now()); });
    svr.Post("/api/update/apply",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.start_apply_update()); });
    svr.Post("/api/update/rollback", [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.trigger_rollback()); });
}

// ============================================================================
// Minimal Clean-Room Synthetic Toy Muse-Glimmer GGUF v3 Writer (--self-test-live)
// ============================================================================
struct ToyGgufBinWriter {
    std::vector<uint8_t> buf;
    uint64_t kv_n = 0;

    template <typename T>
    void write_le(T v) {
        uint8_t bytes[sizeof(T)];
        std::memcpy(bytes, &v, sizeof(T));
        buf.insert(buf.end(), bytes, bytes + sizeof(T));
    }

    void write_str(const std::string & s) {
        write_le<uint64_t>((uint64_t) s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }

    void write_kv_u32(const std::string & k, uint32_t v) {
        write_str(k);
        write_le<uint32_t>(4u); // GGUF_TYPE_UINT32
        write_le<uint32_t>(v);
        ++kv_n;
    }

    void write_kv_f32(const std::string & k, float v) {
        write_str(k);
        write_le<uint32_t>(6u); // GGUF_TYPE_FLOAT32
        write_le<float>(v);
        ++kv_n;
    }

    void write_kv_string(const std::string & k, const std::string & v) {
        write_str(k);
        write_le<uint32_t>(8u); // GGUF_TYPE_STRING
        write_str(v);
        ++kv_n;
    }

    void write_kv_bool_array(const std::string & k, const std::vector<bool> & arr) {
        write_str(k);
        write_le<uint32_t>(9u); // GGUF_TYPE_ARRAY
        write_le<uint32_t>(7u); // GGUF_TYPE_BOOL
        write_le<uint64_t>((uint64_t) arr.size());
        for (bool b : arr) write_le<uint8_t>(b ? 1u : 0u);
        ++kv_n;
    }

    void write_kv_string_array(const std::string & k, const std::vector<std::string> & arr) {
        write_str(k);
        write_le<uint32_t>(9u); // GGUF_TYPE_ARRAY
        write_le<uint32_t>(8u); // GGUF_TYPE_STRING
        write_le<uint64_t>((uint64_t) arr.size());
        for (const auto & s : arr) write_str(s);
        ++kv_n;
    }

    void pad_to(uint64_t align) {
        const uint64_t rem = (uint64_t) buf.size() % align;
        if (rem != 0) buf.resize(buf.size() + (size_t) (align - rem), 0u);
    }
};

static uint16_t toy_f32_to_f16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t) (sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7C00u);
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | ((mant + 0x00001000u) >> 13));
}

static bool write_synthetic_toy_muse_gguf(const std::filesystem::path & out_path, std::string & err_out) {
    constexpr uint32_t kAlign  = 32u;
    constexpr uint32_t n_lay   = 2u;
    constexpr uint32_t H       = 256u;
    constexpr uint32_t FFN     = 512u;
    constexpr uint32_t n_hq    = 4u;
    constexpr uint32_t n_hkv   = 2u;
    constexpr uint32_t hd      = 64u;
    constexpr uint32_t Q_DIM   = n_hq * hd;  // 256
    constexpr uint32_t K_DIM   = n_hkv * hd; // 128
    constexpr uint32_t V       = 512u;
    constexpr uint32_t n_ctx   = 2048u;

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_f32 = [&](float scale) -> float {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const uint64_t r = rng * 0x2545F4914F6CDD1DULL;
        const float u = (float) ((r >> 40) & 0xFFFFFFu) / 16777216.0f; // [0, 1)
        return (u * 2.0f - 1.0f) * scale;
    };

    struct StagedTensor {
        std::string           name;
        std::vector<uint64_t> dims;
        uint32_t              qtype = 0; // 0=F32, 8=Q8_0
        std::vector<uint8_t>  data;
        uint64_t              rel_offset = 0;
    };
    std::vector<StagedTensor> tensors;

    auto add_norm = [&](const std::string & name, uint32_t dim) {
        StagedTensor t;
        t.name  = name;
        t.dims  = { dim };
        t.qtype = 0u; // F32
        t.data.resize((size_t) dim * sizeof(float));
        for (uint32_t i = 0; i < dim; ++i) {
            float v = 1.0f + next_f32(0.05f);
            std::memcpy(t.data.data() + (size_t) i * sizeof(float), &v, sizeof(float));
        }
        tensors.push_back(std::move(t));
    };

    auto add_q8_0 = [&](const std::string & name, uint32_t rows, uint32_t cols, float scale_mult, bool suppress_eog_rows = false) {
        StagedTensor t;
        t.name  = name;
        t.dims  = { cols, rows }; // GGUF [ne0 = cols, ne1 = rows]
        t.qtype = 8u;             // Q8_0 (34 bytes per 32 weights)
        const uint32_t nb_row = cols / 32u;
        t.data.resize((size_t) rows * nb_row * 34u, 0u);
        const float std_w = scale_mult / std::sqrt((float) cols);
        for (uint32_t r = 0; r < rows; ++r) {
            // Suppress EOG rows (<|eos|>=1, <|im_end|>=99) in output.weight so greedy decode never halts at 0 tokens
            const bool zero_row = suppress_eog_rows && (r == 0u || r == 1u || r == 98u || r == 99u);
            for (uint32_t b = 0; b < nb_row; ++b) {
                float blk[32];
                float amax = 0.0f;
                for (uint32_t k = 0; k < 32u; ++k) {
                    blk[k] = zero_row ? 0.0f : next_f32(std_w);
                    amax = std::max(amax, std::fabs(blk[k]));
                }
                const float d = amax / 127.0f;
                const uint16_t d16 = toy_f32_to_f16(d);
                uint8_t * dst = t.data.data() + ((size_t) r * nb_row + b) * 34u;
                std::memcpy(dst, &d16, 2u);
                const float inv_d = (d > 1e-12f) ? (1.0f / d) : 0.0f;
                for (uint32_t k = 0; k < 32u; ++k) {
                    int q = (int) std::lround(blk[k] * inv_d);
                    if (q < -127) q = -127;
                    if (q >  127) q =  127;
                    dst[2u + k] = (uint8_t) (int8_t) q;
                }
            }
        }
        tensors.push_back(std::move(t));
    };

    add_q8_0("token_embd.weight", V, H, 1.5f);
    add_q8_0("output.weight",     V, H, 1.8f, /*suppress_eog_rows=*/true);
    add_norm("output_norm.weight", H);

    for (uint32_t l = 0; l < n_lay; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_q8_0(p + "attn_q.weight",      Q_DIM, H,     0.7f);
        add_q8_0(p + "attn_k.weight",      K_DIM, H,     0.7f);
        add_q8_0(p + "attn_v.weight",      K_DIM, H,     0.7f);
        add_q8_0(p + "attn_gate.weight",   Q_DIM, H,     0.7f);
        add_q8_0(p + "attn_output.weight", H,     Q_DIM, 0.5f);
        add_q8_0(p + "ffn_gate.weight",    FFN,   H,     0.6f);
        add_q8_0(p + "ffn_up.weight",      FFN,   H,     0.6f);
        add_q8_0(p + "ffn_down.weight",    H,     FFN,   0.5f);
        add_norm(p + "attn_norm.weight",           H);
        add_norm(p + "ffn_norm.weight",            H);
        add_norm(p + "post_attention_norm.weight", H);
        add_norm(p + "post_ffw_norm.weight",       H);
        add_norm(p + "attn_q_norm.weight",         hd);
        add_norm(p + "attn_k_norm.weight",         hd);
    }

    uint64_t rel_cursor = 0;
    for (auto & t : tensors) {
        const uint64_t rem = rel_cursor % kAlign;
        if (rem != 0) rel_cursor += (kAlign - rem);
        t.rel_offset = rel_cursor;
        rel_cursor  += t.data.size();
    }

    std::vector<std::string> vocab;
    vocab.reserve(V);
    for (uint32_t i = 0; i < V; ++i) {
        if (i == 0u)       vocab.emplace_back("<|bos|>");
        else if (i == 1u)  vocab.emplace_back("<|eos|>");
        else if (i < 97u)  vocab.emplace_back(1, (char) (32 + (i - 2u)));
        else if (i == 97u) vocab.emplace_back("\n");
        else if (i == 98u) vocab.emplace_back("<|im_start|>");
        else if (i == 99u) vocab.emplace_back("<|im_end|>");
        else               vocab.emplace_back("tok_" + std::to_string(i));
    }

    ToyGgufBinWriter kv;
    kv.write_kv_string("general.architecture", "muse-glimmer");
    kv.write_kv_string("general.name", "Toy-Muse-Live-SelfTest");
    kv.write_kv_u32("general.alignment", kAlign);
    kv.write_kv_u32("general.file_type", 7u);
    kv.write_kv_u32("muse-glimmer.block_count", n_lay);
    kv.write_kv_u32("muse-glimmer.embedding_length", H);
    kv.write_kv_u32("muse-glimmer.feed_forward_length", FFN);
    kv.write_kv_u32("muse-glimmer.attention.head_count", n_hq);
    kv.write_kv_u32("muse-glimmer.attention.head_count_kv", n_hkv);
    kv.write_kv_u32("muse-glimmer.attention.key_length", hd);
    kv.write_kv_u32("muse-glimmer.attention.value_length", hd);
    kv.write_kv_u32("muse-glimmer.rope.dimension_count", hd);
    kv.write_kv_f32("muse-glimmer.rope.freq_base", 500000.0f);
    kv.write_kv_f32("muse-glimmer.rope.freq_base_swa", 500000.0f);
    kv.write_kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.write_kv_u32("muse-glimmer.attention.sliding_window", 32u);
    kv.write_kv_bool_array("muse-glimmer.attention.sliding_window_pattern", { true, false });
    kv.write_kv_f32("muse-glimmer.logit_scale", 0.5f);
    kv.write_kv_f32("muse-glimmer.final_logit_softcapping", 20.0f);
    kv.write_kv_u32("muse-glimmer.vocab_size", V);
    kv.write_kv_u32("muse-glimmer.context_length", n_ctx);
    kv.write_kv_string("tokenizer.ggml.model", "gpt2");
    kv.write_kv_string("tokenizer.ggml.pre", "inkling2");
    kv.write_kv_string_array("tokenizer.ggml.tokens", vocab);
    kv.write_kv_string_array("tokenizer.ggml.merges", { "t h", "e r", "i n" });
    kv.write_kv_u32("tokenizer.ggml.bos_token_id", 0u);
    kv.write_kv_u32("tokenizer.ggml.eos_token_id", 1u);
    kv.write_kv_string("tokenizer.chat_template",
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");

    ToyGgufBinWriter file;
    file.write_le<uint32_t>(0x46554747u); // "GGUF"
    file.write_le<uint32_t>(3u);          // version 3
    file.write_le<uint64_t>((uint64_t) tensors.size());
    file.write_le<uint64_t>(kv.kv_n);
    file.buf.insert(file.buf.end(), kv.buf.begin(), kv.buf.end());

    for (const auto & t : tensors) {
        file.write_str(t.name);
        file.write_le<uint32_t>((uint32_t) t.dims.size());
        for (uint64_t d : t.dims) file.write_le<uint64_t>(d);
        file.write_le<uint32_t>(t.qtype);
        file.write_le<uint64_t>(t.rel_offset);
    }

    file.pad_to(kAlign);
    const size_t data_base = file.buf.size();
    file.buf.resize(data_base + (size_t) rel_cursor, 0u);
    for (const auto & t : tensors) {
        std::memcpy(file.buf.data() + data_base + t.rel_offset, t.data.data(), t.data.size());
    }

    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        err_out = "Failed to open toy GGUF for writing: " + out_path.u8string();
        return false;
    }
    ofs.write(reinterpret_cast<const char *>(file.buf.data()), (std::streamsize) file.buf.size());
    if (!ofs.good()) {
        err_out = "Failed while writing toy GGUF: " + out_path.u8string();
        return false;
    }
    return true;
}

static int run_self_test_live(const std::string & server_bin_arg, const std::string & model_arg) {
    namespace fs = std::filesystem;
    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed_s = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };

    // Build an isolated temporary directory tree so user %APPDATA%\Valinor is NEVER touched.
    std::error_code ec;
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
#if defined(_WIN32)
    const uint32_t my_pid = (uint32_t) GetCurrentProcessId();
#else
    const uint32_t my_pid = (uint32_t) getpid();
#endif
    const fs::path tmp_root   = fs::temp_directory_path(ec) / ("valinor_launcher_live_" + std::to_string(my_pid) + "_" + std::to_string(now_ms));
    const fs::path tmp_cfg    = tmp_root / "config";
    const fs::path tmp_data   = tmp_root / "data";
    const fs::path tmp_models = tmp_root / "models";
    fs::create_directories(tmp_cfg / "profiles", ec);
    fs::create_directories(tmp_data, ec);
    fs::create_directories(tmp_models, ec);

    struct TempDirGuard {
        fs::path root;
        ~TempDirGuard() {
            valinor_set_config_dir_override("");
            valinor_set_data_dir_override("");
            std::error_code dec;
            fs::remove_all(root, dec);
        }
    } guard{ tmp_root };

    valinor_set_config_dir_override(tmp_cfg.u8string());
    valinor_set_data_dir_override(tmp_data.u8string());

    // Resolve server binary
    fs::path server_bin;
    if (!server_bin_arg.empty()) {
        server_bin = fs::u8path(server_bin_arg);
    } else {
#if defined(_WIN32)
        server_bin = fs::u8path(valinor_get_exe_dir()) / "valinor-server.exe";
#else
        server_bin = fs::path(valinor_get_exe_dir()) / "valinor-server";
#endif
    }
    if (!fs::is_regular_file(server_bin, ec)) {
        std::printf("SELF-TEST-LIVE FAIL | step=setup | server binary not found: %s\n", server_bin.u8string().c_str());
        return 1;
    }

    // Resolve or synthesize ~1.6 MiB Muse-Glimmer GGUF
    std::string model_path = model_arg;
    if (model_path.empty()) {
        fs::path toy_p = tmp_models / "toy-muse-glimmer-live.gguf";
        std::string gerr;
        if (!write_synthetic_toy_muse_gguf(toy_p, gerr)) {
            std::printf("SELF-TEST-LIVE FAIL | step=setup | %s\n", gerr.c_str());
            return 1;
        }
        model_path = toy_p.u8string();
    } else if (!fs::is_regular_file(fs::u8path(model_path), ec)) {
        std::printf("SELF-TEST-LIVE FAIL | step=setup | model file not found: %s\n", model_path.c_str());
        return 1;
    }

    // Pre-write dirty/legacy launcher.json & legacy "Qwen4 35b" profile BEFORE booting LauncherCore
    {
        json legacy_launcher = {
            { "schema", 1 },
            { "active_profile", "Qwen4 35b" },
            { "config", {
                { "model_path", "" },
                { "mmproj_lazy_gpu", "off" },
                { "kv_preset", "q8_0 / q4_0" },
                { "legacy_qwen4_ple_hack", true },
                { "deprecated_moe_bias", 42 },
            } },
            { "settings", {
                { "engine_mode", "native" },
                { "auto_check_updates", false },
                { "enable_hot_reload", true },
                { "scan_dirs", json::array({ tmp_models.u8string() }) },
            } },
        };
        std::ofstream ofs(tmp_cfg / "launcher.json", std::ios::trunc);
        ofs << legacy_launcher.dump(2);

        json legacy_prof = {
            { "name", "Qwen4 35b" },
            { "config", {
                { "model_path", "C:/legacy/qwen4-35b-a3b.gguf" },
                { "mmproj_lazy_gpu", "off" },
                { "ple_ram", 1 },
            } },
        };
        std::ofstream pfs(tmp_cfg / "profiles" / "Qwen4 35b.json", std::ios::trunc);
        pfs << legacy_prof.dump(2);
    }

    ValinorLauncherCore core;
    core.set_native_server_override(server_bin.u8string());
    core.init(/*simulate_no_rocm=*/false);

    httplib::Server svr;
    const int ui_port = svr.bind_to_any_port("127.0.0.1");
    if (ui_port <= 0) {
        core.shutdown();
        std::printf("SELF-TEST-LIVE FAIL | step=setup | failed to bind launcher loopback port\n");
        return 1;
    }
    UiSecurityConfig live_sec;
    live_sec.token             = generate_ui_session_token();
    live_sec.bound_to_loopback = true;
    live_sec.headless          = false;
    live_sec.bound_port        = ui_port;
    register_routes(svr, core, live_sec);
    std::thread http_thread([&]() { svr.listen_after_bind(); });

    auto cleanup = [&]() {
        core.stop_server();
        svr.stop();
        if (http_thread.joinable()) http_thread.join();
        core.shutdown();
    };

    auto fail_live = [&](const char * step, const std::string & detail) -> int {
        // Dump last few server logs to help diagnose any failure cleanly
        json logs = core.get_logs_json(0);
        std::string tail;
        if (logs.contains("lines") && logs["lines"].is_array()) {
            const auto & arr = logs["lines"];
            const size_t start = arr.size() > 12 ? arr.size() - 12 : 0;
            for (size_t i = start; i < arr.size(); ++i) {
                if (!tail.empty()) tail += " || ";
                tail += arr[i].value("text", "");
            }
        }
        cleanup();
        std::printf("SELF-TEST-LIVE FAIL | elapsed=%.2fs | step=%s | detail=%s | logs=%s\n",
            elapsed_s(), step, detail.c_str(), tail.c_str());
        return 1;
    };

    httplib::Client cli("127.0.0.1", ui_port);
    cli.set_default_headers({ { "X-Valinor-Ui-Token", live_sec.token } });
    cli.set_connection_timeout(5);
    cli.set_read_timeout(30);

    // ------------------------------------------------------------------------
    // Assertion 1: Dirty/Legacy Config Migration (CAT4-08 auto-migration v1 -> v2)
    // ------------------------------------------------------------------------
    {
        auto r_st = cli.Get("/api/state");
        if (!r_st || r_st->status != 200) {
            return fail_live("migration", "GET /api/state failed");
        }
        json st = json::parse(r_st->body);
        const int cache_disk = st["config"].value("cache_disk_mib", -1);
        const std::string lazy_migrated = st["config"].value("mmproj_lazy_gpu", "");
        const std::string act_prof = st.value("active_profile", "");
        bool saw_qwen4_prof = false;
        if (st.contains("profiles") && st["profiles"].is_array()) {
            for (const auto & p : st["profiles"]) {
                if (p.is_string() && p.get<std::string>() == "Qwen4 35b") saw_qwen4_prof = true;
            }
        }
        if (cache_disk != 16384 || lazy_migrated != "auto" || act_prof != "Qwen4 35b" || !saw_qwen4_prof) {
            return fail_live("migration",
                "unexpected migrated state: cache_disk_mib=" + std::to_string(cache_disk) +
                " mmproj_lazy_gpu=" + lazy_migrated + " active_profile=" + act_prof);
        }
        // Verify explicit post-migration "off" is respected, and Reset Defaults restores "auto"
        auto r_off = cli.Post("/api/config", json({ { "patch", { { "mmproj_lazy_gpu", "off" } } } }).dump(), "application/json");
        if (!r_off || r_off->status != 200 || json::parse(r_off->body)["state"]["config"].value("mmproj_lazy_gpu", "") != "off") {
            return fail_live("migration", "explicit post-migration mmproj_lazy_gpu=off was not respected");
        }
        auto r_rst = cli.Post("/api/reset-defaults", "{}", "application/json");
        if (!r_rst || r_rst->status != 200) {
            return fail_live("migration", "POST /api/reset-defaults failed");
        }
        json rst = json::parse(r_rst->body);
        const std::string lazy_after = rst["state"]["config"].value("mmproj_lazy_gpu", "");
        const int cache_after = rst["state"]["config"].value("cache_disk_mib", -1);
        if (lazy_after != "auto" || cache_after != 16384) {
            return fail_live("migration",
                "safe reset failed: mmproj_lazy_gpu=" + lazy_after + " cache_disk_mib=" + std::to_string(cache_after));
        }
    }

    // Reserve a guaranteed-free ephemeral port for valinor-server
    int srv_port = 0;
    {
        httplib::Server port_probe;
        srv_port = port_probe.bind_to_any_port("127.0.0.1");
        port_probe.stop();
    }
    if (srv_port <= 0) {
        return fail_live("lifecycle", "failed to allocate ephemeral port for valinor-server");
    }

    // ------------------------------------------------------------------------
    // Assertion 2: Real Server Lifecycle & Readiness (STOPPED -> LOADING -> READY)
    // ------------------------------------------------------------------------
    uint32_t server_pid = 0;
    {
        json cfg_patch = {
            { "patch", {
                { "model_path", model_path },
                { "host", "127.0.0.1" },
                { "port", srv_port },
                { "n_ctx", 2048 },
                { "autopilot", true },
                { "topology", 1 },
                { "cache_disk_mib", 16384 },
                { "parallel", 1 },
            } },
            { "recompute", true },
            { "overwrite_safe", false },
        };
        auto r_cfg = cli.Post("/api/config", cfg_patch.dump(), "application/json");
        if (!r_cfg || r_cfg->status != 200) {
            return fail_live("lifecycle", "POST /api/config failed");
        }
        auto r_set = cli.Post("/api/settings", json({ { "engine_mode", "native" } }).dump(), "application/json");
        if (!r_set || r_set->status != 200) {
            return fail_live("lifecycle", "POST /api/settings failed");
        }
        json st0 = json::parse(r_set->body)["state"];
        if (!st0["native_eligibility"].value("eligible", false) || st0.value("effective_engine", "") != "valinor-native") {
            return fail_live("lifecycle",
                "model/server not native-eligible: " + st0["native_eligibility"].value("lock_reason", "unknown"));
        }
        if (st0.value("phase", "") != "Stopped" || st0.value("server_running", true)) {
            return fail_live("lifecycle", "expected initial phase Stopped, got " + st0.value("phase", ""));
        }

        auto r_start = cli.Post("/api/server/start", "{}", "application/json");
        if (!r_start || r_start->status != 200) {
            return fail_live("lifecycle", "POST /api/server/start HTTP failure");
        }
        json sj = json::parse(r_start->body);
        if (!sj.value("ok", false)) {
            return fail_live("lifecycle", "start_server error: " + sj.value("error", ""));
        }
        server_pid = core.last_server_pid();
        if (server_pid == 0) {
            return fail_live("lifecycle", "server_pid was 0 after start_server()");
        }

        const auto ready_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(45);
        bool reached_ready = false;
        std::string last_phase;
        while (std::chrono::steady_clock::now() < ready_deadline) {
            auto r_st = cli.Get("/api/state");
            if (r_st && r_st->status == 200) {
                json st = json::parse(r_st->body);
                last_phase = st.value("phase", "");
                const bool running = st.value("server_running", false);
                const bool loaded  = st.value("active_model_loaded", false);
                const std::string eng = st.value("active_engine", "");
                if (!running) {
                    return fail_live("lifecycle", "valinor-server exited prematurely while loading");
                }
                if ((last_phase == "Ready (Idle)" || last_phase == "Ready") && loaded && eng == "valinor-native") {
                    reached_ready = true;
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (!reached_ready) {
            return fail_live("lifecycle", "timed out waiting for READY (last phase=" + last_phase + ")");
        }
    }

    // ------------------------------------------------------------------------
    // Assertion 3: Busy-GPU Dry-Run Pre-Load VRAM Estimation
    // ------------------------------------------------------------------------
    uint64_t vram_total_mib = 0;
    uint64_t vram_budget_mib = 0;
    {
        uint64_t rev_before = 0;
        if (auto r_st = cli.Get("/api/state"); r_st && r_st->status == 200) {
            rev_before = json::parse(r_st->body).value("vram_estimate_revision", (uint64_t) 0);
        }
        // Trigger a fresh dry-run WHILE valinor-server is running and holding GPU VRAM
        auto r_trig = cli.Get("/api/vram-estimate?refresh=1");
        if (!r_trig || r_trig->status != 200) {
            return fail_live("busy_vram_est", "GET /api/vram-estimate?refresh=1 failed");
        }

        const auto vram_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        bool vram_done = false;
        json vj;
        while (std::chrono::steady_clock::now() < vram_deadline) {
            auto r_st = cli.Get("/api/state");
            auto r_vr = cli.Get("/api/vram-estimate");
            if (r_st && r_st->status == 200 && r_vr && r_vr->status == 200) {
                const uint64_t rev_now = json::parse(r_st->body).value("vram_estimate_revision", (uint64_t) 0);
                vj = json::parse(r_vr->body);
                if (!vj.value("pending", true) && rev_now >= rev_before + 2) {
                    vram_done = true;
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (!vram_done) {
            return fail_live("busy_vram_est", "timed out waiting for busy-GPU native-dry-run completion");
        }
        const bool avail = vj.value("available", false);
        const std::string src = vj.value("source", "");
        vram_total_mib  = vj.value("total_vram_mib", (uint64_t) 0);
        vram_budget_mib = vj.value("budget_vram_mib", (uint64_t) 0);
        const std::string sum = vj.value("summary", "");
        if (!avail || src != "native-dry-run" || vram_total_mib == 0 || vram_budget_mib == 0 || sum.empty()) {
            return fail_live("busy_vram_est", "unexpected vram-estimate payload: " + vj.dump());
        }
    }

    // ------------------------------------------------------------------------
    // Assertion 4: Live Request -> Telemetry -> Launcher UI Round-Trip & Clean Shutdown
    // ------------------------------------------------------------------------
    double rep_pp_tps = 0.0;
    double rep_tg_tps = 0.0;
    double rep_draft_acc = 0.0;
    size_t rep_reqs = 0;
    {
        httplib::Client srv_cli("127.0.0.1", srv_port);
        srv_cli.set_connection_timeout(5);
        srv_cli.set_read_timeout(30);

        const char * prompts[2] = {
            "Summarize AMD RDNA3 Wave32 compute shaders, cache hierarchy, and memory bandwidth cleanly.",
            "Explain paged key value attention buffers and continuous batching for transformer inference."
        };
        for (int i = 0; i < 2; ++i) {
            json req_body = {
                { "model", "toy-muse-live" },
                { "messages", json::array({ { { "role", "user" }, { "content", prompts[i] } } }) },
                { "max_tokens", 16 },
                { "temperature", 0.0 },
                { "stream", false },
            };
            auto r_chat = srv_cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
            if (!r_chat || r_chat->status != 200) {
                return fail_live("telemetry_roundtrip",
                    "chat completion #" + std::to_string(i + 1) + " failed (status=" +
                    std::to_string(r_chat ? r_chat->status : -1) + ")");
            }
            json cj = json::parse(r_chat->body);
            if (!cj.contains("choices") || !cj["choices"].is_array() || cj["choices"].empty()) {
                return fail_live("telemetry_roundtrip", "chat completion #" + std::to_string(i + 1) + " returned empty choices");
            }
        }

        const auto tel_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        bool telem_ok = false;
        json last_tel;
        while (std::chrono::steady_clock::now() < tel_deadline) {
            auto r_st  = cli.Get("/api/state");
            auto r_tel = cli.Get("/api/telemetry");
            if (r_st && r_st->status == 200 && r_tel && r_tel->status == 200) {
                last_tel = json::parse(r_tel->body);
                const auto & inf = last_tel["inference"];
                const auto & reqs = last_tel["recent_requests"];
                const double pp = inf.value("current_pp_tps", 0.0);
                const double tg = inf.value("current_tg_tps", 0.0);
                const double da = inf.value("last_draft_acc_pct", 0.0);
                if (pp > 0.0 && reqs.is_array() && reqs.size() >= 2 &&
                    std::isfinite(da) && da >= 0.0 && da <= 100.0) {
                    bool all_nonzero = true;
                    for (size_t k = 0; k < 2; ++k) {
                        if (reqs[k].value("pp_tps", 0.0) <= 0.0 || reqs[k].value("tg_tps", 0.0) <= 0.0) {
                            all_nonzero = false;
                        }
                    }
                    if (all_nonzero) {
                        rep_pp_tps    = pp;
                        rep_tg_tps    = tg > 0.0 ? tg : reqs[0].value("tg_tps", 0.0);
                        rep_draft_acc = da;
                        rep_reqs      = reqs.size();
                        telem_ok      = true;
                        break;
                    }
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
        }
        if (!telem_ok) {
            return fail_live("telemetry_roundtrip",
                "Launcher telemetry did not reflect 2 completed requests with non-zero pp/tg: " +
                last_tel.dump().substr(0, 400));
        }

        auto r_stop = cli.Post("/api/server/stop", "{}", "application/json");
        if (!r_stop || r_stop->status != 200) {
            return fail_live("clean_shutdown", "POST /api/server/stop failed");
        }
        const auto stop_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < stop_deadline) {
            if (!valinor_is_pid_running(server_pid)) {
                auto r_st = cli.Get("/api/state");
                if (r_st && r_st->status == 200 && !json::parse(r_st->body).value("server_running", true)) {
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (valinor_is_pid_running(server_pid)) {
            return fail_live("clean_shutdown", "orphaned valinor-server child process still alive (pid=" + std::to_string(server_pid) + ")");
        }
    }

    cleanup();
    std::printf(
        "SELF-TEST-LIVE PASS | elapsed=%.2fs | migration=PASS | lifecycle=PASS | "
        "busy_vram_est=PASS(%llu/%llu MiB) | telemetry_roundtrip=PASS(reqs=%zu, pp=%.1f, tg=%.1f, draft_acc=%.1f%%) | "
        "clean_shutdown=PASS(pid=%u, orphans=0)\n",
        elapsed_s(),
        (unsigned long long) vram_total_mib,
        (unsigned long long) vram_budget_mib,
        rep_reqs,
        rep_pp_tps,
        rep_tg_tps,
        rep_draft_acc,
        server_pid);
    return 0;
}

static int run_launcher_main(const std::vector<std::string> & args) {
    bool headless         = false;
    bool autostart        = false;
    bool open_browser     = false;
    bool simulate_no_rocm = false;
    bool self_test        = false;
    bool self_test_live   = false;
    bool cli_version      = false;
    bool cli_check_update = false;
    bool cli_update       = false;
    bool cli_rollback     = false;
    std::string ui_host   = "127.0.0.1";
    int         ui_port   = 0; // 0 = ephemeral guaranteed-free port
    bool        has_ui_host = false;
    bool        has_ui_port = false;
    std::string ui_token_cli;
    std::string update_repo_cli;
    std::string test_model;
    std::string server_bin;

    for (size_t i = 1; i < args.size(); ++i) {
        const std::string & a = args[i];
        if (a == "--headless" || a == "--web")              headless = true;
        else if (a == "--autostart")                        autostart = true;
        else if (a == "--open-browser")                     open_browser = true;
        else if (a == "--simulate-no-rocm")                 simulate_no_rocm = true;
        else if (a == "--self-test")                        self_test = true;
        else if (a == "--self-test-live")                   self_test_live = true;
        else if (a == "--version" || a == "-v")             cli_version = true;
        else if (a == "--check-update")                     cli_check_update = true;
        else if (a == "--update")                           cli_update = true;
        else if (a == "--rollback")                         cli_rollback = true;
        else if ((a == "--ui-host" || a == "--bind") && i + 1 < args.size()) { ui_host = args[++i]; has_ui_host = true; }
        else if (a == "--ui-port" && i + 1 < args.size())   { ui_port = std::atoi(args[++i].c_str()); has_ui_port = true; }
        else if (a == "--ui-token" && i + 1 < args.size())  { ui_token_cli = args[++i]; }
        else if (a == "--update-repo" && i + 1 < args.size()) { update_repo_cli = args[++i]; }
        else if (a == "--model" && i + 1 < args.size())     test_model = args[++i];
        else if (a == "--server-bin" && i + 1 < args.size()) server_bin = args[++i];
        else if (a == "--help" || a == "-h") {
            std::printf(
                "Valinor Launcher (%s, built %s)\n"
                "Usage: valinor-launcher [options]\n"
                "  --headless              Run web UI server without native desktop window\n"
                "  --autostart             Start llama-server with the last saved configuration\n"
                "  --ui-host <ip>          Bind UI server address (default: 127.0.0.1)\n"
                "  --ui-port <port>        Bind UI server port (default: auto/ephemeral)\n"
                "  --ui-token <token>      UI control-plane auth token (or env VALINOR_LAUNCHER_UI_TOKEN)\n"
                "  --update-repo <o/r>     Allowlist and use custom GitHub owner/repo for updates\n"
                "  --open-browser          Open default browser in headless mode\n"
                "  --version               Print build version and commit SHA\n"
                "  --check-update          Check GitHub Releases for a newer version\n"
                "  --update                Download, verify SHA-256, and apply update\n"
                "  --rollback              Roll back to previous installed version\n"
                "  --simulate-no-rocm      Test ROCm-not-found UI banner & downloader\n"
                "  --self-test             Run non-interactive API & probe verification\n"
                "  --self-test-live        Run real-binary live integration gate against valinor-server\n"
                "  --server-bin <path>     Path to valinor-server binary (for --self-test-live)\n"
                "  --model <path>          Optional GGUF model path (for --self-test / --self-test-live)\n",
                valinor_build_git_short_sha().c_str(), valinor_build_date().c_str());
            return 0;
        }
    }

    if (!update_repo_cli.empty()) {
        if (!valinor_is_valid_github_repo_slug(update_repo_cli)) {
            std::fprintf(stderr, "[valinor-launcher] Invalid --update-repo value (expected GitHub owner/repo slug)\n");
            return 1;
        }
        valinor_set_allowed_update_repo_override(update_repo_cli);
    }

    // Preserve runtime headless/UI-bind flags across self-update & rollback relaunch (CAT4-09)
    {
        std::vector<std::string> relaunch_args;
        if (headless)     relaunch_args.push_back("--headless");
        if (open_browser) relaunch_args.push_back("--open-browser");
        if (has_ui_host) {
            relaunch_args.push_back("--ui-host");
            relaunch_args.push_back(ui_host);
        }
        if (has_ui_port && ui_port > 0) {
            relaunch_args.push_back("--ui-port");
            relaunch_args.push_back(std::to_string(ui_port));
        }
        valinor_set_relaunch_args(relaunch_args);
    }

    if (self_test_live) {
        return run_self_test_live(server_bin, test_model);
    }

    if (cli_version) {
        std::printf("valinor-launcher commit=%s built=%s platform=%s\n",
            valinor_build_git_sha().c_str(),
            valinor_build_date().c_str(),
            valinor_platform_asset_key().c_str());
        return 0;
    }

    if (cli_check_update || cli_update || cli_rollback) {
        ValinorLauncherCore core;
        core.init(simulate_no_rocm);
        if (!update_repo_cli.empty()) {
            core.set_update_repo_override(update_repo_cli);
        }
        if (cli_rollback) {
            auto r = core.trigger_rollback();
            std::printf("%s\n", r.dump(2).c_str());
            return r.value("ok", false) ? 0 : 1;
        }
        auto chk = core.check_for_updates_now();
        if (cli_check_update) {
            std::printf("%s\n", chk.dump(2).c_str());
            return 0;
        }
        if (!chk["info"].value("update_available", false)) {
            std::string err_msg = chk["info"].value("error", "");
            if (!err_msg.empty()) {
                std::fprintf(stderr, "[update] Check failed: %s\n", err_msg.c_str());
                return 1;
            }
            std::string tag = chk["info"].value("remote_tag", "");
            if (!tag.empty()) {
                std::printf("Already up to date (%s · %s).\n", tag.c_str(), valinor_build_git_short_sha().c_str());
            } else {
                std::printf("Already up to date (%s).\n", valinor_build_git_short_sha().c_str());
            }
            return 0;
        }
        bool should_exit = false;
        std::string err;
        ValinorUpdateInfo uinfo = valinor_check_for_update(
            chk["info"].value("repo", "chaples55/valinor-llm"));
        bool ok = valinor_download_and_apply_update(
            uinfo,
            [](const ValinorUpdateState & st) {
                std::fprintf(stderr, "[update] %s: %s\n", st.phase.c_str(), st.message.c_str());
            },
            nullptr,
            nullptr,
            should_exit,
            err);
        if (!ok) {
            std::fprintf(stderr, "[update] FAILED: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    // CAT4-06: Isolate --self-test inside a fresh temp directory BEFORE constructing LauncherCore
    // so live %APPDATA%\Valinor\launcher.json and api-keys.active.txt are NEVER read or modified.
    struct SelfTestDirGuard {
        std::filesystem::path root;
        bool active = false;
        ~SelfTestDirGuard() {
            if (active) {
                valinor_set_config_dir_override("");
                valinor_set_data_dir_override("");
                std::error_code dec;
                std::filesystem::remove_all(root, dec);
            }
        }
    } self_test_guard;

    if (self_test) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
#if defined(_WIN32)
        const uint32_t my_pid = (uint32_t) GetCurrentProcessId();
#else
        const uint32_t my_pid = (uint32_t) getpid();
#endif
        const fs::path tmp_root = fs::temp_directory_path(ec) /
            ("valinor_launcher_selftest_" + std::to_string(my_pid) + "_" + std::to_string(now_ms));
        const fs::path tmp_cfg  = tmp_root / "config";
        const fs::path tmp_data = tmp_root / "data";
        fs::create_directories(tmp_cfg / "profiles", ec);
        fs::create_directories(tmp_data, ec);
        {
            json init_j = {
                { "schema", 1 },
                { "config_schema_version", 2 },
                { "settings", {
                    { "auto_check_updates", false },
                    { "scan_dirs", json::array() },
                } },
            };
            std::ofstream ofs(tmp_cfg / "launcher.json", std::ios::trunc);
            ofs << init_j.dump(2);
        }
        valinor_set_config_dir_override(tmp_cfg.u8string());
        valinor_set_data_dir_override(tmp_data.u8string());
        self_test_guard.root   = tmp_root;
        self_test_guard.active = true;
    }

    if (autostart && !self_test) {
        std::error_code config_ec;
        const std::filesystem::path config_dir = std::filesystem::u8path(valinor_get_config_dir());
        const bool has_saved_config =
            std::filesystem::is_regular_file(config_dir / "launcher.json", config_ec) ||
            std::filesystem::is_regular_file(config_dir / "launcher.ini", config_ec);
        if (!has_saved_config) {
            std::fprintf(stderr, "[valinor-launcher] --autostart requires a previously saved configuration. Open the launcher normally and select a model first.\n");
            return 1;
        }
    }

    ValinorLauncherCore core;
    core.init(simulate_no_rocm);
    if (!update_repo_cli.empty()) {
        core.set_update_repo_override(update_repo_cli);
    }

    if (autostart) {
        json started = core.start_server();
        if (!started.value("ok", false)) {
            std::fprintf(stderr, "[valinor-launcher] Autostart failed: %s\n", started.value("error", "unknown error").c_str());
            core.shutdown();
            return 1;
        }
        std::fprintf(stderr, "[valinor-launcher] Autostarted llama-server with the last saved configuration.\n");
    }

    // Resolve UI session token: --ui-token > VALINOR_LAUNCHER_UI_TOKEN > cryptographically random 256-bit hex token
    bool ui_token_from_user = false;
    std::string ui_session_token = sanitize_user_ui_token(ui_token_cli);
    if (!ui_session_token.empty()) {
        ui_token_from_user = true;
    } else if (const char * env_tok = std::getenv("VALINOR_LAUNCHER_UI_TOKEN"); env_tok && env_tok[0]) {
        ui_session_token = sanitize_user_ui_token(env_tok);
        if (!ui_session_token.empty()) {
            ui_token_from_user = true;
        }
    }
    if (ui_session_token.empty()) {
        ui_session_token = generate_ui_session_token();
    }

    httplib::Server svr;

    int bound_port = ui_port;
    if (bound_port == 0) {
        bound_port = svr.bind_to_any_port(ui_host);
    } else {
        if (!svr.bind_to_port(ui_host, bound_port)) {
            bound_port = svr.bind_to_any_port(ui_host);
        }
    }
    if (bound_port <= 0) {
        std::fprintf(stderr, "[valinor-launcher] Failed to bind local UI HTTP server on %s\n", ui_host.c_str());
        return 1;
    }

    UiSecurityConfig sec_cfg;
    sec_cfg.token             = ui_session_token;
    sec_cfg.bound_to_loopback = is_loopback_bind_host(ui_host);
    sec_cfg.headless          = headless;
    sec_cfg.bound_port        = bound_port;
    register_routes(svr, core, sec_cfg);

    if (!sec_cfg.bound_to_loopback && !self_test) {
        if (ui_token_from_user) {
            std::printf("[valinor-launcher] UI listening on http://%s:%d/ (non-loopback; using configured UI access token)\n",
                ui_host.c_str(), bound_port);
        } else {
            std::printf("[valinor-launcher] UI listening on http://%s:%d/ (non-loopback)\n"
                        "[valinor-launcher] UI access token (X-Valinor-Ui-Token / Bearer): %s\n",
                ui_host.c_str(), bound_port, sec_cfg.token.c_str());
        }
        std::fflush(stdout);
    }

    std::thread http_thread([&svr]() {
        svr.listen_after_bind();
    });

    std::string url_host = (ui_host == "0.0.0.0" || ui_host == "::") ? "127.0.0.1" : ui_host;
    std::string ui_url = "http://" + url_host + ":" + std::to_string(bound_port) + "/";

    if (self_test) {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        if (!test_model.empty()) {
            core.update_config({ { "model_path", test_model } }, true, true);
        }
        httplib::Client cli(url_host, bound_port);
        cli.set_default_headers({ { "X-Valinor-Ui-Token", sec_cfg.token } });
        auto r_html  = cli.Get("/");
        auto r_state = cli.Get("/api/state");
        auto r_telem = cli.Get("/api/telemetry");
        auto r_vram  = cli.Get("/api/vram-estimate");
        auto r_cli   = cli.Get("/api/cli");
        auto r_keys  = cli.Get("/api/api-keys");
        auto r_sets  = cli.Get("/api/settings");
        auto r_upd   = cli.Get("/api/update");
        auto r_tips  = cli.Get("/tooltips.js");
        auto r_js    = cli.Get("/app.js");
        auto r_css   = cli.Get("/style.css");
        bool isolation_pass = false;
        bool tooltip_pass   = false;
        if (r_sets && r_sets->status == 200 && r_state && r_state->status == 200) {
            try {
                json sj = json::parse(r_sets->body);
                json stj = json::parse(r_state->body);
                const std::string cfg_d  = sj.value("config_dir", "");
                const std::string data_d = sj.value("data_dir", "");
                const std::string root_s = self_test_guard.root.u8string();
                isolation_pass = !root_s.empty() &&
                                 cfg_d.find(root_s) != std::string::npos &&
                                 data_d.find(root_s) != std::string::npos &&
                                 stj.value("active_profile", "NONEMPTY").empty();
            } catch (...) {}
        }
        if (r_tips && r_tips->status == 200) {
            const std::string & tb = r_tips->body;
            tooltip_pass = tb.find("Muse-Glimmer") != std::string::npos &&
                           tb.find("Cascade-3") != std::string::npos &&
                           tb.find("Llama") != std::string::npos &&
                           tb.find("Qwen2") != std::string::npos &&
                           tb.find("Qwen3") != std::string::npos &&
                           tb.find("Mistral") != std::string::npos &&
                           tb.find("loras:") != std::string::npos &&
                           tb.find("lora_default_on:") != std::string::npos &&
                           tb.find("lora_scale:") != std::string::npos &&
                           tb.find("lora_id:") != std::string::npos;
        }
        bool upd_schema_pass = false;
        if (r_sets && r_sets->status == 200 && r_upd && r_upd->status == 200) {
            try {
                json sj = json::parse(r_sets->body);
                json uj = json::parse(r_upd->body);
                upd_schema_pass = !sj.contains("update_channel") &&
                                  uj.contains("info") && uj["info"].is_object() &&
                                  !uj["info"].contains("channel") &&
                                  uj["info"].contains("can_rollback") && uj["info"]["can_rollback"].is_boolean() &&
                                  uj["info"]["can_rollback"].get<bool>() == valinor_can_rollback() &&
                                  uj["info"].contains("current_commit") && uj["info"]["current_commit"].is_string() &&
                                  uj["info"].contains("current_date") && uj["info"]["current_date"].is_string();
            } catch (...) {}
        }
        std::string ak_report;
        bool ak_pass = ValinorLauncherCore::run_api_keys_self_test(ak_report);
        // Verify vision-request detection in ValinorLogState (live + completed + text-only)
        bool vis_pass = false;
        {
            ValinorLogState ls;
            ls.reset_for_start();
            ls.feed_line("slot launch_slot_: id  0 | task 10 | processing task, is_child = 0, vision_images = 2", "12:00:01");
            const bool live_ok = ls.is_live_vision && ls.live_vision_images == 2 &&
                                 ls.active_requests.size() == 1 &&
                                 ls.active_requests[0].task_id == 10 &&
                                 ls.active_requests[0].phase == "prefill" &&
                                 ls.active_requests[0].has_vision &&
                                 ls.active_requests[0].vision_images == 2;
            ls.feed_line("slot print_timing: id  0 | task 10 | prompt processing, n_tokens =    128, progress = 0.50, t =   0.10 s / 1280.00 tokens per second", "12:00:01");
            const bool prefill_hb_ok = ls.active_requests.size() == 1 &&
                                       ls.active_requests[0].phase == "prefill" &&
                                       ls.active_requests[0].prompt_tokens == 128 &&
                                       ls.active_requests[0].pp_tps > 1200.0;
            ls.feed_line("slot print_timing: id  0 | task 10 | n_gen =     25, tg =  98.50 t/s, tg_3s = 101.20 t/s", "12:00:02");
            const bool decode_hb_ok = ls.active_requests.size() == 1 &&
                                      ls.active_requests[0].phase == "decode" &&
                                      ls.active_requests[0].gen_tokens == 25 &&
                                      ls.active_requests[0].tg_tps > 100.0;
            ls.feed_line("slot print_timing: id  0 | task 10 | prompt eval time =     120.00 ms /   256 tokens (    0.47 ms per token,  2133.33 tokens per second)", "12:00:02");
            ls.feed_line("slot print_timing: id  0 | task 10 |        eval time =     500.00 ms /    50 tokens (   10.00 ms per token,   100.00 tokens per second)", "12:00:02");
            ls.feed_line("slot print_timing: id  0 | task 10 |       total time =     620.00 ms /   306 tokens", "12:00:02");
            ls.feed_line("slot print_timing: id  0 | task 10 |    vision images =          2", "12:00:02");
            ls.feed_line("slot      release: id  0 | task 10 | stop processing: n_past = 306, truncated = 0", "12:00:02");
            const bool cleared_ok = !ls.is_live_vision && ls.live_vision_images == 0 && ls.active_requests.empty();
            ls.feed_line("slot launch_slot_: id  0 | task 11 | processing task, is_child = 0", "12:00:05");
            const bool text_live_ok = !ls.is_live_vision && ls.live_vision_images == 0 &&
                                      ls.active_requests.size() == 1 &&
                                      ls.active_requests[0].task_id == 11;
            ls.feed_line("slot print_timing: id  0 | task 11 | prompt eval time =      40.00 ms /    64 tokens (    0.62 ms per token,  1600.00 tokens per second)", "12:00:06");
            ls.feed_line("slot print_timing: id  0 | task 11 |        eval time =     200.00 ms /    20 tokens (   10.00 ms per token,   100.00 tokens per second)", "12:00:06");
            ls.feed_line("slot print_timing: id  0 | task 11 |       total time =     240.00 ms /    84 tokens", "12:00:06");
            ls.feed_line("slot      release: id  0 | task 11 | stop processing: n_past = 84, truncated = 0", "12:00:06");
            vis_pass = live_ok && prefill_hb_ok && decode_hb_ok && cleared_ok && text_live_ok &&
                       ls.active_requests.empty() &&
                       ls.recent_requests.size() == 2 &&
                       !ls.recent_requests[0].has_vision && ls.recent_requests[0].vision_images == 0 &&
                       ls.recent_requests[1].has_vision && ls.recent_requests[1].vision_images == 2;
            // Verify allocated arena log parsing (Windows Direct I/O + Linux formats)
            ls.feed_line("[moe-cache] CUDA0 arena (Win Direct I/O): 512 slots (24576 MiB committed, 16384 MiB pinned of 24576 asked, 64000 MiB hold every expert) in 1.20 s: 512 x 48 KiB", "12:00:07");
            const bool win_arena_ok = ls.has_arena_info && ls.arena_alloc_mib == 24576 && ls.arena_pinned_mib == 16384 && ls.arena_slots == 512;
            ls.feed_line("[moe-cache] CUDA0 arena: 600 slots (18000 MiB of 18000 asked, 64000 MiB hold every expert) registered in 0.90 s: 600 x 30 KiB", "12:00:08");
            const bool lin_arena_ok = ls.has_arena_info && ls.arena_alloc_mib == 18000 && ls.arena_pinned_mib == 18000 && ls.arena_slots == 600;
            ls.feed_line("0.10.422.954 I [mem] gpu ROCm0: free 1186 MiB, kv 776 MiB, pool 2321/5869 experts (11687 MiB), arena 9000/18000 MiB, hit 28.0% of 25576 probes", "12:00:09");
            const bool mem_arena_ok = ls.arena_used_mib == 9000 && ls.arena_alloc_mib == 18000;
            ls.feed_line("[valinor-auto] plan: single-GPU (ROCm0), host=WIN_PAGE_CACHE (margin 3584 MiB), ple=disk [user]", "12:00:10");
            const bool mode_ok = ls.host_moe_mode == "WIN_PAGE_CACHE";
            vis_pass = vis_pass && win_arena_ok && lin_arena_ok && mem_arena_ok && mode_ok;
        }
        // Verify updater UTC timestamp parsing & anti-downgrade version comparison (Issue #4)
        bool upd_cmp_pass = false;
        {
            int64_t t_z = 0, t_plus = 0, t_space = 0, t_tz = 0, t_frac = 0, t_date = 0, t_leap = 0, t_bad = 0, t_self = 0;
            const bool parse_ok =
                valinor_parse_utc_timestamp("2026-12-29T17:10:00Z", t_z) && (t_z == 1798564200LL) &&
                valinor_parse_utc_timestamp("2026-12-29T17:10:00+00:00", t_plus) && (t_plus == t_z) &&
                valinor_parse_utc_timestamp("2026-12-29 17:10:00", t_space) && (t_space == t_z) &&
                valinor_parse_utc_timestamp("2026-12-29T12:10:00-05:00", t_tz) && (t_tz == t_z) &&
                valinor_parse_utc_timestamp("2026-12-29T17:10:00.987Z", t_frac) && (t_frac == t_z) &&
                valinor_parse_utc_timestamp("2026-12-29", t_date) && (t_date == 1798502400LL) &&
                valinor_parse_utc_timestamp("2024-02-29T00:00:00Z", t_leap) &&
                !valinor_parse_utc_timestamp("2026-02-29T00:00:00Z", t_bad) &&
                !valinor_parse_utc_timestamp("", t_bad) &&
                !valinor_parse_utc_timestamp("unknown", t_bad) &&
                !valinor_parse_utc_timestamp("2026-13-01T00:00:00Z", t_bad) &&
                !valinor_parse_utc_timestamp("2026-12-29T25:00:00Z", t_bad) &&
                valinor_parse_utc_timestamp(valinor_build_date(), t_self) && (t_self > 1700000000LL);

            const bool cmp_ok =
                // Older remote release with different SHA -> NEVER offer downgrade
                !valinor_is_remote_release_newer("0bc5bc2cb1111111", "2026-12-29T19:00:00Z", "deadbeef00000000", "2026-12-28T12:00:00Z") &&
                // Equal timestamp with different SHA -> false
                !valinor_is_remote_release_newer("0bc5bc2cb1111111", "2026-12-29T19:00:00Z", "deadbeef00000000", "2026-12-29T19:00:00+00:00") &&
                // Newer remote release with different SHA -> true
                valinor_is_remote_release_newer("0bc5bc2cb1111111", "2026-12-29T19:00:00Z", "feedface99999999", "2026-12-30T01:00:00Z") &&
                // Same commit SHA (exact, short prefix either way, case-insensitive) -> false
                !valinor_is_remote_release_newer("0bc5bc2cb1111111", "2026-12-28T00:00:00Z", "0BC5BC2CB1111111", "2026-12-30T00:00:00Z") &&
                !valinor_is_remote_release_newer("0bc5bc2cb", "2026-12-28T00:00:00Z", "0bc5bc2cb1111111", "2026-12-30T00:00:00Z") &&
                !valinor_is_remote_release_newer("0bc5bc2cb1111111", "2026-12-28T00:00:00Z", "0bc5bc2cb", "2026-12-30T00:00:00Z") &&
                // Empty remote commit -> false
                !valinor_is_remote_release_newer("0bc5bc2cb", "2026-12-28T00:00:00Z", "", "2026-12-30T00:00:00Z") &&
                // Unparseable/empty timestamp fallback with different SHA -> true
                valinor_is_remote_release_newer("0bc5bc2cb", "unknown", "deadbeef0", "2026-12-28T12:00:00Z") &&
                valinor_is_remote_release_newer("0bc5bc2cb", "2026-12-29T19:00:00Z", "deadbeef0", "") &&
                // Unknown local commit still respects newer local build timestamp
                !valinor_is_remote_release_newer("unknown", "2026-12-29T19:00:00Z", "deadbeef0", "2026-12-28T12:00:00Z");

            upd_cmp_pass = parse_ok && cmp_ok;
        }

        // Verify CAT4-09: Updater fail-closed SHA-256 rejection + relaunch flag preservation
        bool upd_hardening_pass = false;
        {
            const bool hex_ok =
                valinor_is_valid_sha256_hex("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef") &&
                !valinor_is_valid_sha256_hex("") &&
                !valinor_is_valid_sha256_hex("deadbeef") &&
                !valinor_is_valid_sha256_hex("zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz");

            ValinorUpdateInfo empty_sha_info;
            empty_sha_info.asset_url    = "https://127.0.0.1:1/never-fetched.zip";
            empty_sha_info.asset_sha256 = "";
            bool should_exit = false;
            std::string err_empty;
            const bool reject_empty = !valinor_download_and_apply_update(
                empty_sha_info, nullptr, nullptr, nullptr, should_exit, err_empty) &&
                !should_exit &&
                err_empty.find("SHA-256") != std::string::npos;

            ValinorUpdateInfo bad_sha_info = empty_sha_info;
            bad_sha_info.asset_sha256 = "not_a_valid_sha256";
            std::string err_bad;
            const bool reject_bad = !valinor_download_and_apply_update(
                bad_sha_info, nullptr, nullptr, nullptr, should_exit, err_bad) &&
                !should_exit &&
                err_bad.find("SHA-256") != std::string::npos;

            const auto saved_rargs = valinor_get_relaunch_args();
            const std::vector<std::string> want_rargs = { "--headless", "--ui-host", "0.0.0.0", "--ui-port", "18488" };
            valinor_set_relaunch_args(want_rargs);
            const bool rargs_ok = (valinor_get_relaunch_args() == want_rargs);
            valinor_set_relaunch_args(saved_rargs);

            upd_hardening_pass = hex_ok && reject_empty && reject_bad && rargs_ok;
        }

        // Verify /health + /api/snapshot + log-parser LOADING -> READY transitions (Issue #2)
        bool readiness_pass = false;
        {
            const bool host_norm_ok =
                valinor_normalize_probe_host("") == "127.0.0.1" &&
                valinor_normalize_probe_host("0.0.0.0") == "127.0.0.1" &&
                valinor_normalize_probe_host("::") == "127.0.0.1" &&
                valinor_normalize_probe_host("[::]") == "127.0.0.1" &&
                valinor_normalize_probe_host("127.0.0.1") == "127.0.0.1" &&
                valinor_normalize_probe_host("192.168.1.42") == "192.168.1.42";

            // 1. Silent stdout -> /health HTTP 200 transitions LOADING -> READY and normalizes 0.0.0.0
            ValinorLogState h_ls;
            h_ls.reset_for_start();
            std::string h_eng;
            bool h_loaded = false;
            const bool h1_ok = valinor_apply_health_json(
                json { { "status", "ok" }, { "engine", "valinor-native" }, { "model_loaded", true } },
                "0.0.0.0", 18480, h_ls, h_eng, h_loaded) &&
                h_ls.phase == ValinorServerPhase::READY &&
                h_ls.listening_url == "http://127.0.0.1:18480" &&
                h_eng == "valinor-native" && h_loaded;

            // 2. Standby /health (model_loaded: false) stays LOADING
            ValinorLogState sb_ls;
            sb_ls.reset_for_start();
            std::string sb_eng;
            bool sb_loaded = false;
            const bool h2_ok = !valinor_apply_health_json(
                json { { "status", "ok" }, { "engine", "valinor-native" }, { "model_loaded", false } },
                "127.0.0.1", 18480, sb_ls, sb_eng, sb_loaded) &&
                sb_ls.phase == ValinorServerPhase::LOADING &&
                sb_eng == "valinor-native" && !sb_loaded;

            // 3. Classic /health {"status":"ok"} (no model_loaded field) transitions LOADING -> READY
            ValinorLogState cl_ls;
            cl_ls.reset_for_start();
            std::string cl_eng;
            bool cl_loaded = false;
            const bool h3_ok = valinor_apply_health_json(
                json { { "status", "ok" } },
                "::", 9931, cl_ls, cl_eng, cl_loaded) &&
                cl_ls.phase == ValinorServerPhase::READY &&
                cl_ls.listening_url == "http://127.0.0.1:9931" &&
                cl_eng == "classic" && cl_loaded;

            // 4. Ongoing DECODING is NOT clobbered back to READY by periodic /health probe
            h_ls.phase = ValinorServerPhase::DECODING;
            const bool h4_ok = valinor_apply_health_json(
                json { { "status", "ok" }, { "engine", "valinor-native" }, { "model_loaded", true } },
                "127.0.0.1", 18480, h_ls, h_eng, h_loaded) &&
                h_ls.phase == ValinorServerPhase::DECODING;

            // 5. Unified /api/snapshot with BOTH "slots" (Native) and "active_slots" (Classic) + model_loaded: true
            ValinorLogState sn_ls;
            sn_ls.reset_for_start();
            std::string sn_eng;
            int sn_loop = 1;
            bool sn_loaded = false;
            const json unified_idle = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "loop_count", 2 },
                { "slots", json::array({ { { "slot_id", 0 }, { "state", "idle" } } }) },
                { "active_slots", json::array() },
            };
            const bool s1_ok = valinor_apply_snapshot_json(unified_idle, "0.0.0.0", 18480, sn_ls, sn_eng, sn_loop, sn_loaded) &&
                sn_ls.phase == ValinorServerPhase::READY &&
                sn_ls.listening_url == "http://127.0.0.1:18480" &&
                sn_eng == "valinor-native" && sn_loop == 2 && sn_loaded;

            const json unified_pre = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ { { "slot_id", 0 }, { "state", "prefill" }, { "prompt_tok_per_s", 1500.0 }, { "prompt_processed", 512 }, { "prompt_progress", 0.5 } } }) },
                { "active_slots", json::array({ { { "slot", 0 }, { "phase", "prefill" } } }) },
            };
            const bool s2_ok = valinor_apply_snapshot_json(unified_pre, "127.0.0.1", 18480, sn_ls, sn_eng, sn_loop, sn_loaded) &&
                sn_ls.phase == ValinorServerPhase::PREFILLING && sn_ls.is_live_pp && sn_ls.live_prompt_tokens == 512;

            const json unified_dec = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ { { "slot_id", 0 }, { "state", "decode" }, { "decode_tok_per_s", 88.5 }, { "generated_tokens", 42 } } }) },
                { "active_slots", json::array({ { { "slot", 0 }, { "phase", "decode" } } }) },
            };
            const bool s3_ok = valinor_apply_snapshot_json(unified_dec, "127.0.0.1", 18480, sn_ls, sn_eng, sn_loop, sn_loaded) &&
                sn_ls.phase == ValinorServerPhase::DECODING && sn_ls.is_live_tg && sn_ls.live_gen_tokens == 42;

            const bool s4_ok = valinor_apply_snapshot_json(unified_idle, "127.0.0.1", 18480, sn_ls, sn_eng, sn_loop, sn_loaded) &&
                sn_ls.phase == ValinorServerPhase::READY && !sn_ls.is_live_tg && !sn_ls.is_live_pp;

            // 6. Log parser checks for valinor-server listening, model loaded, and error lines
            ValinorLogState lp1;
            lp1.reset_for_start();
            lp1.feed_line("[valinor-server] engine=valinor-native state=loaded listening=http://0.0.0.0:18480", "12:00:00");
            const bool lp1_ok = lp1.phase == ValinorServerPhase::READY &&
                                lp1.detected_engine == "valinor-native" &&
                                lp1.listening_url == "http://127.0.0.1:18480";

            ValinorLogState lp2;
            lp2.reset_for_start();
            lp2.feed_line("[valinor-server] model loaded in 1.42 s", "12:00:01");
            const bool lp2_ok = lp2.phase == ValinorServerPhase::READY;

            ValinorLogState lp3;
            lp3.reset_for_start();
            lp3.feed_line("[valinor-server] model load failed: OutOfMemory allocating KV cache", "12:00:02");
            const bool lp3_err1 = lp3.phase == ValinorServerPhase::LOADING && lp3.last_error.find("OutOfMemory") != std::string::npos;
            lp3.feed_line("[valinor-server] failed to bind 127.0.0.1:18480", "12:00:03");
            const bool lp3_err2 = lp3.last_error.find("failed to bind") != std::string::npos;

            readiness_pass = host_norm_ok && h1_ok && h2_ok && h3_ok && h4_ok &&
                             s1_ok && s2_ok && s3_ok && s4_ok &&
                             lp1_ok && lp2_ok && lp3_err1 && lp3_err2;
        }

        // Verify Issue #1 & #2A: mmproj_lazy_gpu default "auto" + cache_disk_mib default 16384 + Native CLI args
        bool native_cfg_pass = false;
        {
            LauncherConfig def_cfg;
            const bool def_ok = (def_cfg.mmproj_lazy_gpu == "auto") &&
                                (def_cfg.cache_disk_mib == 16384) &&
                                (def_cfg.kv_type_k == "q8_0") &&
                                (def_cfg.kv_type_v == "q4_0") &&
                                (def_cfg.kv_preset == "q8_0 / q4_0") &&
                                (ValinorLogState::MAX_RECENT_REQUESTS == 80);

            // JSON round-trip + missing key preserves 16384 default + invalid mmproj_lazy_gpu resets to auto
            json jdef = launcher_config_to_json(def_cfg);
            const bool ser_ok = jdef.value("cache_disk_mib", -1) == 16384 &&
                                jdef.value("mmproj_lazy_gpu", "") == "auto" &&
                                jdef.value("kv_type_k", "") == "q8_0" &&
                                jdef.value("kv_type_v", "") == "q4_0" &&
                                jdef.value("kv_preset", "") == "q8_0 / q4_0";
            LauncherConfig c_miss;
            launcher_config_apply_patch(c_miss, json { { "n_ctx", 32768 }, { "mmproj_lazy_gpu", "invalid_val" } });
            const bool miss_ok = (c_miss.cache_disk_mib == 16384) && (c_miss.mmproj_lazy_gpu == "auto");

            // Legacy kv_preset migration & individual kv_type_k / kv_type_v patching (incl. q6_0 and auto)
            LauncherConfig c_leg1, c_leg2, c_leg3, c_ind;
            launcher_config_apply_patch(c_leg1, json { { "kv_preset", "q8_0 / q8_0" } });
            launcher_config_apply_patch(c_leg2, json { { "kv_preset", "f16 / f16" } });
            launcher_config_apply_patch(c_leg3, json { { "kv_preset", "auto" } });
            launcher_config_apply_patch(c_ind,  json { { "kv_type_k", "q6_0" }, { "kv_type_v", "q4_0" } });
            const bool kv_mig_ok =
                c_leg1.kv_type_k == "q8_0" && c_leg1.kv_type_v == "q8_0" && c_leg1.kv_preset == "q8_0 / q8_0" &&
                c_leg2.kv_type_k == "f16"  && c_leg2.kv_type_v == "f16"  && c_leg2.kv_preset == "f16 / f16" &&
                c_leg3.kv_type_k == "auto" && c_leg3.kv_type_v == "auto" && c_leg3.kv_preset == "auto / auto" &&
                c_ind.kv_type_k  == "q6_0" && c_ind.kv_type_v  == "q4_0" && c_ind.kv_preset  == "q6_0 / q4_0";

            LauncherConfig c_8g;
            launcher_config_apply_patch(c_8g, json { { "cache_disk_mib", 8192 }, { "mmproj_lazy_gpu", "on" } });
            const bool rt_ok = (c_8g.cache_disk_mib == 8192) && (c_8g.mmproj_lazy_gpu == "on");

            // Free-entry arbitrary context & cache values + clamping + kv_host_sparse validation
            LauncherConfig c_free;
            launcher_config_apply_patch(c_free, json {
                { "n_ctx", 98304 },
                { "cache_disk_mib", 12288 },
                { "cache_ram", 6144 },
                { "kv_host_sparse", "on" },
            });
            json jfree = launcher_config_to_json(c_free);
            LauncherConfig c_clamp_lo, c_clamp_hi;
            launcher_config_apply_patch(c_clamp_lo, json {
                { "n_ctx", 128 },
                { "cache_disk_mib", -50 },
                { "cache_ram", -10 },
                { "kv_host_sparse", "bogus" },
            });
            launcher_config_apply_patch(c_clamp_hi, json {
                { "n_ctx", 9999999 },
                { "cache_disk_mib", 5000000 },
                { "cache_ram", 5000000 },
            });
            const bool free_entry_ok =
                c_free.n_ctx == 98304 && jfree.value("n_ctx", 0) == 98304 &&
                c_free.cache_disk_mib == 12288 && jfree.value("cache_disk_mib", 0) == 12288 &&
                c_free.cache_ram == 6144 && jfree.value("cache_ram", 0) == 6144 &&
                c_free.kv_host_sparse == "on" &&
                c_clamp_lo.n_ctx == 512 && c_clamp_lo.cache_disk_mib == 0 &&
                c_clamp_lo.cache_ram == 0 && c_clamp_lo.kv_host_sparse == "auto" &&
                c_clamp_hi.n_ctx == 2097152 && c_clamp_hi.cache_disk_mib == 1048576 &&
                c_clamp_hi.cache_ram == 1048576;

            auto has_arg = [](const std::vector<std::string> & v, const std::string & flag) {
                for (const auto & a : v) if (a == flag) return true;
                return false;
            };
            auto has_arg_pair = [](const std::vector<std::string> & v, const std::string & flag, const std::string & val) {
                for (size_t i = 0; i + 1 < v.size(); ++i) {
                    if (v[i] == flag && v[i + 1] == val) return true;
                }
                return false;
            };

            // Case A: default/auto mmproj_lazy_gpu + default 16384 cache_disk_mib + default 1024 cache_ram
            //         + default q8_0/q4_0 MUST emit -ctk q8 -ctv q4 even with Autopilot ON!
            LauncherConfig ca;
            ca.model_path  = "muse.gguf";
            ca.mmproj_path = "mmproj.gguf";
            std::vector<std::string> args_a;
            std::vector<std::pair<std::string, std::string>> env_a;
            valinor_append_native_launch_args(ca, true, "keys.txt", false, "", args_a, env_a);
            const bool cli_a_ok = has_arg_pair(args_a, "--mmproj", "mmproj.gguf") &&
                                  !has_arg(args_a, "--no-mmproj-lazy-gpu") &&
                                  !has_arg(args_a, "--kv-host-sparse") &&
                                  !has_arg(args_a, "--no-kv-host-sparse") &&
                                  has_arg_pair(args_a, "--cache-disk", "16384") &&
                                  !has_arg(args_a, "--no-cache-disk") &&
                                  has_arg_pair(args_a, "--cache-ram", "1024") &&
                                  !has_arg(args_a, "--no-cache-ram") &&
                                  has_arg_pair(args_a, "-ctk", "q8") &&
                                  has_arg_pair(args_a, "-ctv", "q4") &&
                                  !has_arg(args_a, "-b") &&
                                  !has_arg(args_a, "-ub");

            // Case A3: Native kv_host_sparse="on" / "off" + arbitrary n_ctx/cache_disk/cache_ram in BOTH launch & dry-run!
            LauncherConfig ca_sparse_on = ca;
            ca_sparse_on.n_ctx          = 98304;
            ca_sparse_on.cache_disk_mib = 12288;
            ca_sparse_on.cache_ram      = 6144;
            ca_sparse_on.kv_host_sparse = "on";
            std::vector<std::string> args_sp_on, args_sp_on_dry;
            std::vector<std::pair<std::string, std::string>> env_sp_on, env_sp_on_dry;
            valinor_append_native_launch_args(ca_sparse_on, false, "keys.txt", false, "", args_sp_on, env_sp_on, /*dry_run=*/false);
            valinor_append_native_launch_args(ca_sparse_on, false, "keys.txt", false, "", args_sp_on_dry, env_sp_on_dry, /*dry_run=*/true);

            LauncherConfig ca_sparse_off = ca;
            ca_sparse_off.kv_host_sparse = "off";
            std::vector<std::string> args_sp_off, args_sp_off_dry;
            std::vector<std::pair<std::string, std::string>> env_sp_off, env_sp_off_dry;
            valinor_append_native_launch_args(ca_sparse_off, false, "keys.txt", false, "", args_sp_off, env_sp_off, /*dry_run=*/false);
            valinor_append_native_launch_args(ca_sparse_off, false, "keys.txt", false, "", args_sp_off_dry, env_sp_off_dry, /*dry_run=*/true);

            const bool cli_sparse_ok =
                has_arg(args_sp_on, "--kv-host-sparse") && !has_arg(args_sp_on, "--no-kv-host-sparse") &&
                has_arg(args_sp_on_dry, "--kv-host-sparse") && !has_arg(args_sp_on_dry, "--no-kv-host-sparse") &&
                has_arg_pair(args_sp_on, "-c", "98304") && has_arg_pair(args_sp_on_dry, "-c", "98304") &&
                has_arg_pair(args_sp_on, "--cache-disk", "12288") && has_arg_pair(args_sp_on_dry, "--cache-disk", "12288") &&
                has_arg_pair(args_sp_on, "--cache-ram", "6144") && has_arg_pair(args_sp_on_dry, "--cache-ram", "6144") &&
                has_arg(args_sp_off, "--no-kv-host-sparse") && !has_arg(args_sp_off, "--kv-host-sparse") &&
                has_arg(args_sp_off_dry, "--no-kv-host-sparse") && !has_arg(args_sp_off_dry, "--kv-host-sparse");

            // Case A2: q6_0 / q4_0 emits -ctk q6 -ctv q4; auto / auto omits both; auto / q6_0 omits -ctk only!
            LauncherConfig ca_q6 = ca;
            ca_q6.kv_type_k = "q6_0";
            ca_q6.kv_type_v = "q4_0";
            std::vector<std::string> args_q6;
            std::vector<std::pair<std::string, std::string>> env_q6;
            valinor_append_native_launch_args(ca_q6, true, "keys.txt", false, "", args_q6, env_q6, /*dry_run=*/true);

            LauncherConfig ca_auto = ca;
            ca_auto.kv_type_k = "auto";
            ca_auto.kv_type_v = "auto";
            std::vector<std::string> args_auto;
            std::vector<std::pair<std::string, std::string>> env_auto;
            valinor_append_native_launch_args(ca_auto, true, "keys.txt", false, "", args_auto, env_auto, /*dry_run=*/true);

            LauncherConfig ca_mix = ca;
            ca_mix.kv_type_k = "auto";
            ca_mix.kv_type_v = "q6_0";
            std::vector<std::string> args_mix;
            std::vector<std::pair<std::string, std::string>> env_mix;
            valinor_append_native_launch_args(ca_mix, true, "keys.txt", false, "", args_mix, env_mix, /*dry_run=*/false);

            const bool cli_kv_ok = has_arg_pair(args_q6, "-ctk", "q6") &&
                                   has_arg_pair(args_q6, "-ctv", "q4") &&
                                   !has_arg(args_auto, "-ctk") &&
                                   !has_arg(args_auto, "-ctv") &&
                                   !has_arg(args_mix, "-ctk") &&
                                   has_arg_pair(args_mix, "-ctv", "q6");

            // Case B: mmproj_lazy_gpu="on" + cache_disk_mib=8192 + cache_ram=4096 + explicit -b/-ub + draft_nmax="0"
            LauncherConfig cb = ca;
            cb.mmproj_lazy_gpu = "on";
            cb.cache_disk_mib  = 8192;
            cb.cache_ram       = 4096;
            cb.n_batch         = 4096;
            cb.n_ubatch        = 1024;
            cb.draft_path      = "draft.gguf";
            cb.draft_nmax      = "0";
            std::vector<std::string> args_b;
            std::vector<std::pair<std::string, std::string>> env_b;
            valinor_append_native_launch_args(cb, false, "keys.txt", false, "", args_b, env_b);
            const bool cli_b_ok = has_arg(args_b, "--mmproj-lazy-gpu") &&
                                  !has_arg(args_b, "--no-mmproj-lazy-gpu") &&
                                  has_arg_pair(args_b, "--cache-disk", "8192") &&
                                  !has_arg(args_b, "--no-cache-disk") &&
                                  has_arg_pair(args_b, "--cache-ram", "4096") &&
                                  has_arg_pair(args_b, "-b", "4096") &&
                                  has_arg_pair(args_b, "-ub", "1024") &&
                                  has_arg_pair(args_b, "--spec-draft-n-max", "0");

            // Case C: mmproj_lazy_gpu="off" + cache_disk_mib=0 + cache_ram=0 + autopilot=false (emits -b 8192 -ub 8192)
            LauncherConfig cc = ca;
            cc.mmproj_lazy_gpu = "off";
            cc.cache_disk_mib  = 0;
            cc.cache_ram       = 0;
            cc.autopilot       = false;
            std::vector<std::string> args_c;
            std::vector<std::pair<std::string, std::string>> env_c;
            valinor_append_native_launch_args(cc, false, "keys.txt", false, "", args_c, env_c);
            const bool cli_c_ok = has_arg(args_c, "--no-mmproj-lazy-gpu") &&
                                  !has_arg(args_c, "--mmproj-lazy-gpu") &&
                                  has_arg(args_c, "--no-cache-disk") &&
                                  !has_arg(args_c, "--cache-disk") &&
                                  has_arg(args_c, "--no-cache-ram") &&
                                  !has_arg(args_c, "--cache-ram") &&
                                  has_arg_pair(args_c, "-b", "8192") &&
                                  has_arg_pair(args_c, "-ub", "8192");

            // Case D (CAT4-04 dry-run <-> launch parity): loop flags, cache-ram, -b/-ub, draft_nmax,
            // and VRAM-affecting extra_args forwarded identically in dry_run=true while Classic-only flags are skipped!
            LauncherConfig cd = cb;
            cd.loop_adapter_path = "loop.gguf";
            cd.loop_count        = 2;
            cd.loop_start        = 4;
            cd.loop_end          = 12;
            cd.loop_kv_mode      = "per_iter";
            cd.extra_args        = "--kv-k q8 --kv-host-sparse --no-mmproj-offload --gfx12-tiled-act off --tp-draft-shard off --mlock";
            std::vector<std::string> args_d_dry;
            std::vector<std::pair<std::string, std::string>> env_d_dry;
            valinor_append_native_launch_args(cd, true, "keys.txt", false, "", args_d_dry, env_d_dry, /*dry_run=*/true);
            const bool cli_d_ok = has_arg_pair(args_d_dry, "--cache-ram", "4096") &&
                                  has_arg_pair(args_d_dry, "-b", "4096") &&
                                  has_arg_pair(args_d_dry, "-ub", "1024") &&
                                  has_arg_pair(args_d_dry, "--spec-draft-n-max", "0") &&
                                  has_arg_pair(args_d_dry, "--loop-adapter", "loop.gguf") &&
                                  has_arg_pair(args_d_dry, "--loop-count", "2") &&
                                  has_arg_pair(args_d_dry, "--loop-start", "4") &&
                                  has_arg_pair(args_d_dry, "--loop-end", "12") &&
                                  has_arg_pair(args_d_dry, "--loop-kv-mode", "per_iter") &&
                                  has_arg_pair(args_d_dry, "--kv-k", "q8") &&
                                  has_arg(args_d_dry, "--kv-host-sparse") &&
                                  has_arg(args_d_dry, "--no-mmproj-offload") &&
                                  has_arg_pair(args_d_dry, "--gfx12-tiled-act", "off") &&
                                  has_arg_pair(args_d_dry, "--tp-draft-shard", "off") &&
                                  !has_arg(args_d_dry, "--mlock") &&
                                  !has_arg(args_d_dry, "--host") &&
                                  !has_arg(args_d_dry, "--port") &&
                                  !has_arg(args_d_dry, "--api-key-file");

            const bool arch_ok =
                valinor_is_native_supported_arch("muse-glimmer") &&
                valinor_is_native_supported_arch("muse_glimmer") &&
                valinor_is_native_supported_arch("nemotron_h_moe") &&
                valinor_is_native_supported_arch("llama") &&
                valinor_is_native_supported_arch("qwen2") &&
                valinor_is_native_supported_arch("qwen3") &&
                valinor_is_native_supported_arch("mistral") &&
                !valinor_is_native_supported_arch("qwen4exp") &&
                !valinor_is_native_supported_arch("nemochonk") &&
                !valinor_is_native_supported_arch("hy_v4_flash") &&
                !valinor_is_native_supported_arch("");

            // CAT4-R2-08: In Native + Autopilot mode, overwrite_safe / model switch MUST NOT
            // let Classic valinor_compute_plan overwrite n_ctx, n_batch, n_ubatch, cache_ram,
            // kv_type_k, or kv_type_v.
            bool cat4_r2_08_ok = false;
            {
                const json set_nat = { { "engine_mode", "native" } };
                auto r_s = cli.Post("/api/settings", set_nat.dump(), "application/json");
                const json set_cfg = {
                    { "patch", {
                        { "autopilot", true },
                        { "n_ctx", 98304 },
                        { "n_batch", 4096 },
                        { "n_ubatch", 2048 },
                        { "cache_ram", 6144 },
                        { "kv_type_k", "auto" },
                        { "kv_type_v", "q6_0" },
                    } },
                    { "recompute", true },
                    { "overwrite_safe", true },
                };
                auto r_c = cli.Post("/api/config", set_cfg.dump(), "application/json");
                if (r_s && r_s->status == 200 && r_c && r_c->status == 200) {
                    try {
                        json cj = json::parse(r_c->body);
                        const auto & cfg_j = cj["state"]["config"];
                        cat4_r2_08_ok = cfg_j.value("n_ctx", 0) == 98304 &&
                                        cfg_j.value("n_batch", 0) == 4096 &&
                                        cfg_j.value("n_ubatch", 0) == 2048 &&
                                        cfg_j.value("cache_ram", -1) == 6144 &&
                                        cfg_j.value("kv_type_k", "") == "auto" &&
                                        cfg_j.value("kv_type_v", "") == "q6_0";
                    } catch (...) {}
                }
                // Restore classic mode so later tests see baseline state
                const json set_cls = { { "engine_mode", "classic" } };
                (void) cli.Post("/api/settings", set_cls.dump(), "application/json");
            }

            // HTTP /api/config round-trip with arbitrary n_ctx=98304, cache_disk_mib=12288, cache_ram=6144, kv_host_sparse="on"
            bool http_free_ok = false;
            {
                const json patch_body = {
                    { "patch", {
                        { "n_ctx", 98304 },
                        { "cache_disk_mib", 12288 },
                        { "cache_ram", 6144 },
                        { "kv_host_sparse", "on" },
                    } },
                    { "recompute", false },
                };
                auto r_p   = cli.Post("/api/config", patch_body.dump(), "application/json");
                auto r_c2  = cli.Get("/api/cli");
                auto r_ve2 = cli.Get("/api/vram-estimate");
                if (r_p && r_p->status == 200 && r_c2 && r_c2->status == 200 && r_ve2 && r_ve2->status == 200) {
                    try {
                        json pj = json::parse(r_p->body);
                        json cj = json::parse(r_c2->body);
                        json vj = json::parse(r_ve2->body);
                        const std::string cli_s = cj.value("cli", "");
                        http_free_ok = pj.contains("state") &&
                                       pj["state"]["config"].value("n_ctx", 0) == 98304 &&
                                       pj["state"]["config"].value("cache_disk_mib", 0) == 12288 &&
                                       pj["state"]["config"].value("cache_ram", 0) == 6144 &&
                                       pj["state"]["config"].value("kv_host_sparse", "") == "on" &&
                                       cli_s.find("-c 98304") != std::string::npos &&
                                       cli_s.find("--cache-ram 6144") != std::string::npos &&
                                       cli_s.find("--kv-host-sparse") != std::string::npos &&
                                       vj.contains("kv_host_sparse");
                    } catch (...) {}
                }
            }

            native_cfg_pass = def_ok && ser_ok && miss_ok && kv_mig_ok && rt_ok && free_entry_ok &&
                              cli_a_ok && cli_sparse_ok && cli_kv_ok && cli_b_ok && cli_c_ok && cli_d_ok &&
                              arch_ok && cat4_r2_08_ok && http_free_ok;
        }

        // Verify Issue #29: LoRA GGUF scanner detection, JSON persistence, CLI emission & dedup
        bool lora_ui_pass = false;
        std::string lora_report;
        {
            namespace fs = std::filesystem;
            std::error_code lec;
            const fs::path lora_dir = self_test_guard.root / "loras_scan";
            fs::create_directories(lora_dir, lec);

            auto write_lora_gguf = [&](const fs::path & dst,
                                       const std::string & gen_type,
                                       const std::string & adp_type,
                                       const std::string & arch,
                                       const std::string & name,
                                       bool has_alpha,
                                       float alpha_val,
                                       const std::vector<std::string> & tensor_names) {
                ToyGgufBinWriter kv;
                if (!gen_type.empty()) kv.write_kv_string("general.type", gen_type);
                if (!adp_type.empty()) kv.write_kv_string("adapter.type", adp_type);
                if (!arch.empty())     kv.write_kv_string("general.architecture", arch);
                if (!name.empty())     kv.write_kv_string("general.name", name);
                if (has_alpha)         kv.write_kv_f32("adapter.lora.alpha", alpha_val);

                ToyGgufBinWriter f;
                f.write_le<uint32_t>(0x46554747u); // "GGUF"
                f.write_le<uint32_t>(3u);
                f.write_le<uint64_t>((uint64_t) tensor_names.size());
                f.write_le<uint64_t>(kv.kv_n);
                f.buf.insert(f.buf.end(), kv.buf.begin(), kv.buf.end());

                uint64_t off = 0;
                for (const auto & tn : tensor_names) {
                    f.write_str(tn);
                    f.write_le<uint32_t>(2u);
                    f.write_le<uint64_t>(16u);
                    f.write_le<uint64_t>(64u);
                    f.write_le<uint32_t>(1u); // F16
                    f.write_le<uint64_t>(off);
                    off += 16u * 64u * 2u;
                }
                f.pad_to(32u);
                const size_t total = f.buf.size() + (size_t) off;
                f.buf.resize(total, 0u);
                std::ofstream ofs(dst, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char *>(f.buf.data()), (std::streamsize) f.buf.size());
            };

            const fs::path lora_full_p = lora_dir / "Muse Coding_v1.gguf";
            const fs::path lora_meta_p = lora_dir / "Minimal-Meta-LoRA.gguf";
            write_lora_gguf(lora_full_p, "adapter", "lora", "muse-glimmer", "Muse Coding Adapter", true, 16.0f,
                { "blk.0.attn_q.weight.lora_a", "blk.0.attn_q.weight.lora_b" });
            write_lora_gguf(lora_meta_p, "adapter", "lora", "llama", "Minimal Meta LoRA", true, 16.0f, {});

            const ValinorModelCaps lc1 = valinor_inspect_gguf_file(lora_full_p.u8string());
            const ValinorModelCaps lc2 = valinor_inspect_gguf_file(lora_meta_p.u8string());
            const bool inspect_ok =
                lc1.probed && lc1.kind == "lora" && lc1.arch == "muse-glimmer" &&
                lc1.has_lora_alpha && std::fabs(lc1.lora_alpha - 16.0f) < 1e-4f &&
                lc1.tensor_count == 2 && lc1.lora_tensor_count == 2 &&
                lc2.probed && lc2.kind == "lora" && lc2.arch == "llama" &&
                lc2.has_lora_alpha && std::fabs(lc2.lora_alpha - 16.0f) < 1e-4f;

            // Verify scanner puts LoRAs ONLY in loras (never misclassified into models/drafters/mmprojs/vocabs)
            const auto scanned = valinor_scan_local_models({ lora_dir.u8string() }, "");
            size_t scan_loras = 0, scan_other = 0;
            for (const auto & e : scanned) {
                if (e.kind == "lora") ++scan_loras;
                else ++scan_other;
            }
            const bool scan_ok = (scan_loras == 2) && (scan_other == 0);

            // Verify compatibility helper (matching vs mismatched arch)
            ValinorModelCaps muse_caps;
            muse_caps.probed = true;
            muse_caps.arch   = "muse-glimmer";
            const bool compat_ok =
                valinor_is_lora_compatible(muse_caps, "muse.gguf", lc1, lora_full_p.u8string()) &&
                !valinor_is_lora_compatible(muse_caps, "muse.gguf", lc2, lora_meta_p.u8string());

            // Verify HTTP /api/models exposes loras[] with rich metadata and does not leak into models[]/drafters[]
            bool http_scan_ok = false;
            {
                auto r_sd = cli.Post("/api/settings", json({ { "scan_dirs", json::array({ lora_dir.u8string() }) } }).dump(), "application/json");
                auto r_md = cli.Get("/api/models");
                if (r_sd && r_sd->status == 200 && r_md && r_md->status == 200) {
                    try {
                        json mj = json::parse(r_md->body);
                        bool leaked_into_other = !mj["models"].empty() || !mj["drafters"].empty() || !mj["mmprojs"].empty();
                        if (mj.contains("vocabs") && mj["vocabs"].is_array()) {
                            for (const auto & vi : mj["vocabs"]) {
                                const std::string vp = vi.value("path", "");
                                if (vp.find("Muse Coding_v1.gguf") != std::string::npos ||
                                    vp.find("Minimal-Meta-LoRA.gguf") != std::string::npos) {
                                    leaked_into_other = true;
                                }
                            }
                        }
                        const bool empty_others = !leaked_into_other;
                        bool saw_full = false, saw_meta = false;
                        if (mj.contains("loras") && mj["loras"].is_array() && mj["loras"].size() == 2) {
                            for (const auto & li : mj["loras"]) {
                                if (li.value("id", "") == "muse-coding_v1" &&
                                    li.value("arch", "") == "muse-glimmer" &&
                                    li.value("name", "") == "Muse Coding Adapter" &&
                                    li.value("tensor_count", 0u) == 2u &&
                                    std::fabs(li.value("alpha", 0.0) - 16.0) < 1e-4 &&
                                    li.value("size_bytes", (uint64_t) 0) > 0) {
                                    saw_full = true;
                                }
                                if (li.value("id", "") == "minimal-meta-lora" &&
                                    li.value("arch", "") == "llama" &&
                                    std::fabs(li.value("alpha", 0.0) - 16.0) < 1e-4) {
                                    saw_meta = true;
                                }
                            }
                        }
                        http_scan_ok = empty_others && saw_full && saw_meta;
                    } catch (...) {}
                }
                (void) cli.Post("/api/settings", json({ { "scan_dirs", json::array() } }).dump(), "application/json");
            }

            // Verify LauncherConfig JSON round-trip + legacy config lacking "loras"
            LauncherConfig lcfg;
            lcfg.loras = {
                LoraEntry{ "coding", "C:\\loras\\coding.gguf", 0.8, true, true },
                LoraEntry{ "style",  "C:\\loras\\style.gguf",  1.0, true, false },
                LoraEntry{ "off1",   "C:\\loras\\off.gguf",    1.25, false, true },
            };
            const json jl = launcher_config_to_json(lcfg);
            LauncherConfig lcfg_rt;
            launcher_config_apply_patch(lcfg_rt, jl);
            LauncherConfig lcfg_legacy;
            launcher_config_apply_patch(lcfg_legacy, json { { "n_ctx", 32768 } });
            const bool json_rt_ok =
                lcfg_rt.loras.size() == 3 &&
                lcfg_rt.loras[0] == lcfg.loras[0] &&
                lcfg_rt.loras[1] == lcfg.loras[1] &&
                lcfg_rt.loras[2] == lcfg.loras[2] &&
                lcfg_legacy.loras.empty();

            // Verify Native CLI emission (--lora <id>=<path>[:<scale>], --lora-default <id>, dedup, disabled skipped)
            // Includes C7 regression: Windows drive-letter path C:\Models\lora_win.gguf with scale=0.65 (always-on)
            LauncherConfig lcli;
            lcli.model_path = "muse.gguf";
            lcli.loras = {
                LoraEntry{ "style",   "C:\\loras\\a.gguf",        1.0,  true,  true  },
                LoraEntry{ "style",   "C:\\loras\\b.gguf",        0.8,  true,  true  },
                LoraEntry{ "",        "C:\\loras\\Style.gguf",    1.25, true,  false },
                LoraEntry{ "winlora", "C:\\Models\\lora_win.gguf", 0.65, true,  true  },
                LoraEntry{ "skip",    "C:\\loras\\off.gguf",      0.5,  false, true  },
            };
            std::vector<std::string> largs, largs_dry;
            std::vector<std::pair<std::string, std::string>> lenv, lenv_dry;
            valinor_append_native_launch_args(lcli, false, "", false, "", largs, lenv, /*dry_run=*/false);
            valinor_append_native_launch_args(lcli, false, "", false, "", largs_dry, lenv_dry, /*dry_run=*/true);

            auto has_pair_fn = [](const std::vector<std::string> & v, const std::string & f, const std::string & val) {
                for (size_t i = 0; i + 1 < v.size(); ++i) {
                    if (v[i] == f && v[i + 1] == val) return true;
                }
                return false;
            };
            auto any_contains_fn = [](const std::vector<std::string> & v, const std::string & sub) {
                for (const auto & s : v) if (s.find(sub) != std::string::npos) return true;
                return false;
            };
            const bool native_cli_ok =
                has_pair_fn(largs, "--lora", "style=C:\\loras\\a.gguf") &&
                has_pair_fn(largs, "--lora-default", "style") &&
                has_pair_fn(largs, "--lora", "style-2=C:\\loras\\b.gguf:0.8") &&
                has_pair_fn(largs, "--lora-default", "style-2") &&
                has_pair_fn(largs, "--lora", "style-3=C:\\loras\\Style.gguf:1.25") &&
                !has_pair_fn(largs, "--lora-default", "style-3") &&
                has_pair_fn(largs, "--lora", "winlora=C:\\Models\\lora_win.gguf:0.65") &&
                has_pair_fn(largs, "--lora-default", "winlora") &&
                !any_contains_fn(largs, "skip=") &&
                !any_contains_fn(largs, "off.gguf") &&
                has_pair_fn(largs_dry, "--lora", "style=C:\\loras\\a.gguf") &&
                has_pair_fn(largs_dry, "--lora-default", "style") &&
                has_pair_fn(largs_dry, "--lora", "style-2=C:\\loras\\b.gguf:0.8") &&
                has_pair_fn(largs_dry, "--lora", "winlora=C:\\Models\\lora_win.gguf:0.65") &&
                has_pair_fn(largs_dry, "--lora-default", "winlora");

            // Verify HTTP /api/config + /api/cli round-trip (Classic CLI uses --lora / --lora-scaled for default_on only)
            bool http_cfg_cli_ok = false;
            {
                json pbody = {
                    { "patch", {
                        { "loras", json::array({
                            { { "id", "def1" }, { "path", "/models/lora1.gguf" }, { "scale", 1.0 },  { "enabled", true }, { "default_on", true } },
                            { { "id", "def2" }, { "path", "/models/lora2.gguf" }, { "scale", 0.75 }, { "enabled", true }, { "default_on", true } },
                            { { "id", "ond" },  { "path", "/models/lora3.gguf" }, { "scale", 0.5 },  { "enabled", true }, { "default_on", false } },
                        }) },
                    } },
                    { "recompute", false },
                };
                auto r_lp = cli.Post("/api/config", pbody.dump(), "application/json");
                auto r_lc = cli.Get("/api/cli");
                if (r_lp && r_lp->status == 200 && r_lc && r_lc->status == 200) {
                    try {
                        json lpj = json::parse(r_lp->body);
                        json lcj = json::parse(r_lc->body);
                        const std::string cs = lcj.value("cli", "");
                        http_cfg_cli_ok =
                            lpj["state"]["config"]["loras"].is_array() &&
                            lpj["state"]["config"]["loras"].size() == 3 &&
                            cs.find("--lora /models/lora1.gguf") != std::string::npos &&
                            cs.find("--lora-scaled /models/lora2.gguf:0.75") != std::string::npos &&
                            cs.find("lora3.gguf") == std::string::npos;
                        // Verify per-profile LoRA persistence (save -> clear -> load -> verify -> delete)
                        auto r_ps = cli.Post("/api/profiles/save", json({ { "name", "LoRA Profile Test" } }).dump(), "application/json");
                        auto r_cl = cli.Post("/api/config", json({ { "patch", { { "loras", json::array() } } }, { "recompute", false } }).dump(), "application/json");
                        auto r_pl = cli.Post("/api/profiles/load", json({ { "name", "LoRA Profile Test" } }).dump(), "application/json");
                        if (r_ps && r_ps->status == 200 && r_cl && r_cl->status == 200 && r_pl && r_pl->status == 200) {
                            json plj = json::parse(r_pl->body);
                            const auto & ploras = plj["state"]["config"]["loras"];
                            http_cfg_cli_ok = http_cfg_cli_ok &&
                                plj.value("ok", false) &&
                                ploras.is_array() && ploras.size() == 3 &&
                                ploras[0].value("id", "") == "def1" &&
                                ploras[1].value("id", "") == "def2" &&
                                std::fabs(ploras[1].value("scale", 0.0) - 0.75) < 1e-4 &&
                                ploras[2].value("default_on", true) == false;
                        } else {
                            http_cfg_cli_ok = false;
                        }
                        (void) cli.Post("/api/profiles/delete", json({ { "name", "LoRA Profile Test" } }).dump(), "application/json");
                    } catch (...) {}
                }
                (void) cli.Post("/api/config", json({ { "patch", { { "loras", json::array() } } }, { "recompute", false } }).dump(), "application/json");
            }

            // C7 regression: Classic Windows drive-letter scaled LoRA (C:\Models\lora_win.gguf, scale=0.65, always-on)
            // Verify exact CLI arg emission, CSV batching/escaping for multi-LoRA + comma paths, and real Classic parser round-trip.
            bool win_classic_lora_ok = false;
            {
                auto extract_args_vec = [](const json & j) -> std::vector<std::string> {
                    std::vector<std::string> out;
                    if (j.contains("args") && j["args"].is_array()) {
                        for (const auto & item : j["args"]) {
                            if (item.is_string()) out.push_back(item.get<std::string>());
                        }
                    }
                    return out;
                };
                auto count_flag_fn = [](const std::vector<std::string> & v, const std::string & f) -> size_t {
                    size_t n = 0;
                    for (const auto & s : v) if (s == f) ++n;
                    return n;
                };

                bool single_win_ok = false;
                bool multi_win_ok  = false;
                bool classic_parse_ok = true;

#if defined(_WIN32)
                using VerifyScaledLoraFn = bool (*)(const char *, int, const char * const *, const float *);
                using VerifyScaledLoraNegFn = bool (*)(void);
                VerifyScaledLoraFn verify_scaled_fn = nullptr;
                VerifyScaledLoraNegFn verify_neg_fn = nullptr;
                const bool expect_classic_dll = !simulate_no_rocm && (GetModuleHandleW(L"llama-common.dll") != nullptr);
                if (expect_classic_dll) {
                    HMODULE h_common = GetModuleHandleW(L"llama-common.dll");
                    verify_scaled_fn = reinterpret_cast<VerifyScaledLoraFn>(
                        GetProcAddress(h_common, "valinor_classic_verify_scaled_lora_arg"));
                    verify_neg_fn = reinterpret_cast<VerifyScaledLoraNegFn>(
                        GetProcAddress(h_common, "valinor_classic_verify_scaled_lora_negative_cases"));
                    if (!verify_scaled_fn || !verify_neg_fn) {
                        classic_parse_ok = false;
                    }
                }
#endif

                // 1) Single Windows drive-letter scaled always-on LoRA
                {
                    json pwin = {
                        { "patch", {
                            { "loras", json::array({
                                { { "id", "winlora" }, { "path", "C:\\Models\\lora_win.gguf" }, { "scale", 0.65 }, { "enabled", true }, { "default_on", true } },
                            }) },
                        } },
                        { "recompute", false },
                    };
                    auto r_wp = cli.Post("/api/config", pwin.dump(), "application/json");
                    auto r_wc = cli.Get("/api/cli");
                    if (r_wp && r_wp->status == 200 && r_wc && r_wc->status == 200) {
                        try {
                            json wcj = json::parse(r_wc->body);
                            const std::string wcs = wcj.value("cli", "");
                            const auto wargs = extract_args_vec(wcj);
                            const std::string expected_arg = "C:\\Models\\lora_win.gguf:0.65";
                            single_win_ok =
                                count_flag_fn(wargs, "--lora-scaled") == 1 &&
                                has_pair_fn(wargs, "--lora-scaled", expected_arg) &&
                                wcs.find("--lora-scaled C:\\Models\\lora_win.gguf:0.65") != std::string::npos;
#if defined(_WIN32)
                            if (single_win_ok && verify_scaled_fn) {
                                const char * exp_paths[1] = { "C:\\Models\\lora_win.gguf" };
                                const float  exp_scales[1] = { 0.65f };
                                if (!verify_scaled_fn(expected_arg.c_str(), 1, exp_paths, exp_scales)) {
                                    classic_parse_ok = false;
                                }
                            }
#endif
                        } catch (...) {}
                    }
                }

                // 2) Multi-adapter + comma-in-path Windows scaled always-on LoRAs
                {
                    json pmulti = {
                        { "patch", {
                            { "loras", json::array({
                                { { "id", "winlora" },  { "path", "C:\\Models\\lora_win.gguf" },       { "scale", 0.65 }, { "enabled", true }, { "default_on", true } },
                                { { "id", "wincomma" }, { "path", "C:\\My,Models\\lora_comma.gguf" },  { "scale", 0.85 }, { "enabled", true }, { "default_on", true } },
                            }) },
                        } },
                        { "recompute", false },
                    };
                    auto r_mp = cli.Post("/api/config", pmulti.dump(), "application/json");
                    auto r_mc = cli.Get("/api/cli");
                    if (r_mp && r_mp->status == 200 && r_mc && r_mc->status == 200) {
                        try {
                            json mcj = json::parse(r_mc->body);
                            const auto margs = extract_args_vec(mcj);
                            const std::string expected_multi =
                                "C:\\Models\\lora_win.gguf:0.65,\"C:\\My,Models\\lora_comma.gguf:0.85\"";
                            multi_win_ok =
                                count_flag_fn(margs, "--lora-scaled") == 1 &&
                                has_pair_fn(margs, "--lora-scaled", expected_multi);
#if defined(_WIN32)
                            if (multi_win_ok && classic_parse_ok && verify_scaled_fn && verify_neg_fn) {
                                const char * exp_paths[2] = {
                                    "C:\\Models\\lora_win.gguf",
                                    "C:\\My,Models\\lora_comma.gguf",
                                };
                                const float exp_scales[2] = { 0.65f, 0.85f };
                                if (!verify_scaled_fn(expected_multi.c_str(), 2, exp_paths, exp_scales) ||
                                    !verify_neg_fn()) {
                                    classic_parse_ok = false;
                                }
                            }
#endif
                        } catch (...) {}
                    }
                }

                (void) cli.Post("/api/config", json({ { "patch", { { "loras", json::array() } } }, { "recompute", false } }).dump(), "application/json");
                win_classic_lora_ok = single_win_ok && multi_win_ok && classic_parse_ok;
            }

            lora_ui_pass = inspect_ok && scan_ok && compat_ok && http_scan_ok &&
                           json_rt_ok && native_cli_ok && http_cfg_cli_ok && win_classic_lora_ok;
            lora_report = lora_ui_pass ? "PASS"
                : ("FAIL(ins=" + std::string(inspect_ok ? "1" : "0") +
                   ",scan=" + (scan_ok ? "1" : "0") +
                   ",cmp=" + (compat_ok ? "1" : "0") +
                   ",hscan=" + (http_scan_ok ? "1" : "0") +
                   ",jrt=" + (json_rt_ok ? "1" : "0") +
                   ",ncli=" + (native_cli_ok ? "1" : "0") +
                   ",hcli=" + (http_cfg_cli_ok ? "1" : "0") +
                   ",wcls=" + (win_classic_lora_ok ? "1" : "0") + ")");
        }

        // Verify Issues #3, #4, #5: Native snapshot prefill/decode/last/active_slots/draft clamping & /api/requests
        bool native_telem_pass = false;
        {
            // 1. Prefill snapshot -> updates current_pp_tps + populates active_requests with vision
            ValinorLogState nt_ls;
            nt_ls.reset_for_start();
            std::string nt_eng;
            int nt_loop = 1;
            bool nt_loaded = false;
            const json snap_pre = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ {
                    { "slot_id", 0 }, { "state", "prefill" },
                    { "prompt_tok_per_s", 1840.5 }, { "prompt_processed", 256 },
                    { "prompt_progress", 0.5 }, { "vision", true }
                } }) },
                { "active_slots", json::array({ {
                    { "slot", 0 }, { "task", "req-7" }, { "phase", "prefill" },
                    { "t_start", 1798564200.0 }, { "elapsed_s", 0.25 },
                    { "cached", 0 }, { "new_total", 512 }, { "new_done", 256 }, { "new_done_est", 256 },
                    { "prefill_rate", 1840.5 }, { "prefill_rate_measured", true },
                    { "decoded", 0 }, { "decode_rate", nullptr },
                    { "has_vision", true }, { "vision_images", 2 },
                    { "client", "192.168.1.24" }, { "client_name", "desk-pc" }, { "api_key_name", "Cursor IDE" }
                } }) },
                { "last", nullptr },
            };
            const bool p1_ok = valinor_apply_snapshot_json(snap_pre, "127.0.0.1", 18480, nt_ls, nt_eng, nt_loop, nt_loaded) &&
                               nt_ls.current_pp_tps > 1800.0 &&
                               nt_ls.active_requests.size() == 1 &&
                               nt_ls.active_requests[0].phase == "prefill" &&
                               nt_ls.active_requests[0].prompt_tokens == 256 &&
                               nt_ls.active_requests[0].prompt_total == 512 &&
                               nt_ls.active_requests[0].has_vision &&
                               nt_ls.active_requests[0].vision_images == 2 &&
                               nt_ls.active_requests[0].client_ip == "192.168.1.24" &&
                               nt_ls.active_requests[0].client_name == "desk-pc" &&
                               nt_ls.active_requests[0].api_key_name == "Cursor IDE";

            // 2. Fresh state seeing ONLY decode snapshot -> still picks up prompt_tok_per_s!
            ValinorLogState dec_ls;
            dec_ls.reset_for_start();
            std::string dec_eng;
            int dec_loop = 1;
            bool dec_loaded = false;
            const json snap_dec = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ {
                    { "slot_id", 0 }, { "state", "decode" },
                    { "prompt_tok_per_s", 2150.0 }, { "decode_tok_per_s", 118.4 },
                    { "generated_tokens", 64 }
                } }) },
                { "active_slots", json::array({ {
                    { "slot", 0 }, { "task", 12 }, { "phase", "decode" },
                    { "t_start", 1798564201.0 }, { "elapsed_s", 0.8 },
                    { "new_total", 1024 }, { "new_done", 1024 },
                    { "prefill_rate", 2150.0 }, { "prefill_rate_measured", true },
                    { "decoded", 64 }, { "decode_rate", 118.4 },
                    { "has_vision", false }, { "vision_images", 0 }
                } }) },
            };
            const bool p2_ok = valinor_apply_snapshot_json(snap_dec, "127.0.0.1", 18480, dec_ls, dec_eng, dec_loop, dec_loaded) &&
                               dec_ls.phase == ValinorServerPhase::DECODING &&
                               dec_ls.current_pp_tps > 2100.0 &&
                               dec_ls.current_tg_tps > 118.0 &&
                               dec_ls.active_requests.size() == 1 &&
                               dec_ls.active_requests[0].phase == "decode" &&
                               dec_ls.active_requests[0].gen_tokens == 64;

            // 3. Idle snapshot with last.prefill_tps + draft stats (and clamping >1.0 to 100.0%)
            ValinorLogState idle_ls;
            idle_ls.reset_for_start();
            std::string idle_eng;
            int idle_loop = 1;
            bool idle_loaded = false;
            const json snap_idle_last = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ { { "slot_id", 0 }, { "state", "idle" } } }) },
                { "active_slots", json::array() },
                { "last", {
                    { "task", 15 },
                    { "prefill_tps", 1925.4 },
                    { "decode_tps", 104.2 },
                    { "draft_generated", 40 },
                    { "draft_accepted", 29 },
                    { "draft_acceptance", 0.725 },
                    { "draft_mean_len", 3.9 },
                } },
            };
            const bool p3_ok = valinor_apply_snapshot_json(snap_idle_last, "127.0.0.1", 18480, idle_ls, idle_eng, idle_loop, idle_loaded) &&
                               idle_ls.phase == ValinorServerPhase::READY &&
                               idle_ls.active_requests.empty() &&
                               idle_ls.current_pp_tps > 1925.0 &&
                               idle_ls.current_tg_tps > 104.0 &&
                               idle_ls.has_draft_stats &&
                               idle_ls.last_draft_acc_pct > 72.4 && idle_ls.last_draft_acc_pct < 72.6 &&
                               idle_ls.last_draft_mean_len > 3.85 && idle_ls.last_draft_mean_len < 3.95;

            // 4. Out-of-range draft_acceptance (> 1.0) with valid counts MUST clamp to 100.0%, and null fields MUST NOT throw
            ValinorLogState clamp_ls;
            clamp_ls.reset_for_start();
            std::string clamp_eng;
            int clamp_loop = 1;
            bool clamp_loaded = false;
            const json snap_clamp = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ { { "slot_id", 0 }, { "state", "idle" } } }) },
                { "active_slots", json::array() },
                { "last", {
                    { "prefill_tps", nullptr },
                    { "decode_tps", nullptr },
                    { "draft_generated", 10 },
                    { "draft_accepted", 10 },
                    { "draft_acceptance", 1.85 },
                    { "draft_mean_len", nullptr },
                } },
                { "metrics", {
                    { "spec", { { "acceptance", 1.85 }, { "mean_len", 2.8 } } },
                } },
            };
            const bool p4_ok = valinor_apply_snapshot_json(snap_clamp, "127.0.0.1", 18480, clamp_ls, clamp_eng, clamp_loop, clamp_loaded) &&
                               clamp_ls.has_draft_stats &&
                               clamp_ls.last_draft_acc_pct >= 99.9 && clamp_ls.last_draft_acc_pct <= 100.0 &&
                               clamp_ls.last_draft_mean_len > 2.75 && clamp_ls.last_draft_mean_len < 2.85;

            // 4B (CAT4-05 regression): Corrupt legacy JSONL row with draft_acceptance: null and draft_accepted > draft_generated
            //    MUST yield has_draft_stats == false & 0.0 (NEVER fabricate 100.0%!)
            ValinorLogState corrupt_ls;
            corrupt_ls.reset_for_start();
            corrupt_ls.has_draft_stats    = true;
            corrupt_ls.last_draft_acc_pct = 80.0;
            std::string corrupt_eng;
            int corrupt_loop = 1;
            bool corrupt_loaded = false;
            const json snap_corrupt_null = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ { { "slot_id", 0 }, { "state", "idle" } } }) },
                { "active_slots", json::array() },
                { "last", {
                    { "draft_acceptance", nullptr },
                    { "draft_accepted", 159 },
                    { "draft_generated", 39 },
                    { "draft_mean_len", nullptr },
                } },
                { "metrics", {
                    { "spec", { { "acceptance", 0.99 }, { "mean_len", 4.0 } } },
                } },
            };
            const bool p4b_null_ok = valinor_apply_snapshot_json(snap_corrupt_null, "127.0.0.1", 18480, corrupt_ls, corrupt_eng, corrupt_loop, corrupt_loaded) &&
                                     !corrupt_ls.has_draft_stats &&
                                     corrupt_ls.last_draft_acc_pct == 0.0;
            const json snap_corrupt_gt = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ { { "slot_id", 0 }, { "state", "idle" } } }) },
                { "active_slots", json::array() },
                { "last", {
                    { "draft_acceptance", 1.85 },
                    { "draft_accepted", 159 },
                    { "draft_generated", 39 },
                } },
            };
            const bool p4b_gt_ok = valinor_apply_snapshot_json(snap_corrupt_gt, "127.0.0.1", 18480, corrupt_ls, corrupt_eng, corrupt_loop, corrupt_loaded) &&
                                   !corrupt_ls.has_draft_stats &&
                                   corrupt_ls.last_draft_acc_pct == 0.0;

            // 5. valinor_apply_requests_json converts Native /api/requests JSON cleanly (incl. CAT4-05 corrupt legacy rows)
            ValinorLogState req_ls;
            req_ls.reset_for_start();
            const json reqs_arr = json::array({
                {
                    { "task", 22 },
                    { "t_start", 1798564210.0 },
                    { "t_end", 1798564211.25 },
                    { "prompt_total", 1024 },
                    { "prompt_n", 768 },
                    { "prompt_ms", 400.0 },
                    { "prefill_tps", 1920.0 },
                    { "gen_n", 85 },
                    { "gen_ms", 850.0 },
                    { "decode_tps", 100.0 },
                    { "draft_generated", 30 },
                    { "draft_accepted", 30 },
                    { "draft_acceptance", 1.4 },
                    { "draft_mean_len", 4.1 },
                    { "has_vision", true },
                    { "vision_images", 2 },
                    { "client", "192.168.1.31" },
                    { "client_name", nullptr },
                    { "api_key_name", "Home Assistant" },
                },
                {
                    { "task", 21 },
                    { "t_start", 1798564200.0 },
                    { "t_end", 1798564200.5 },
                    { "prompt_total", 512 },
                    { "prompt_n", 0 },
                    { "prompt_ms", nullptr },
                    { "prefill_tps", nullptr },
                    { "gen_n", 25 },
                    { "gen_ms", 250.0 },
                    { "decode_tps", 100.0 },
                    { "draft_generated", 0 },
                    { "draft_accepted", 0 },
                    { "draft_acceptance", nullptr },
                    { "has_vision", false },
                    { "vision_images", 0 },
                },
                {
                    { "task", 20 },
                    { "t_start", 1798564190.0 },
                    { "t_end", 1798564191.0 },
                    { "prompt_total", 256 },
                    { "prompt_n", 256 },
                    { "gen_n", 40 },
                    { "decode_tps", 80.0 },
                    { "draft_acceptance", nullptr },
                    { "draft_accepted", 159 },
                    { "draft_generated", 39 },
                },
                {
                    { "task", 19 },
                    { "t_start", 1798564180.0 },
                    { "t_end", 1798564181.0 },
                    { "prompt_total", 256 },
                    { "prompt_n", 256 },
                    { "gen_n", 40 },
                    { "decode_tps", 80.0 },
                    { "draft_accepted", 159 },
                    { "draft_generated", 39 },
                },
                {
                    { "task", 18 },
                    { "t_start", 1798564170.0 },
                    { "t_end", 1798564171.0 },
                    { "prompt_total", 256 },
                    { "prompt_n", 256 },
                    { "gen_n", 40 },
                    { "decode_tps", 80.0 },
                    { "draft_accepted", 15 },
                    { "draft_generated", 20 },
                },
            });
            const bool p5_ok = valinor_apply_requests_json(reqs_arr, req_ls) &&
                               req_ls.recent_requests.size() == 5 &&
                               req_ls.recent_requests[0].prompt_tokens == 768 &&
                               req_ls.recent_requests[0].pp_tps > 1919.0 &&
                               req_ls.recent_requests[0].gen_tokens == 85 &&
                               req_ls.recent_requests[0].tg_tps > 99.0 &&
                               req_ls.recent_requests[0].has_draft &&
                               req_ls.recent_requests[0].draft_acc_pct <= 100.0 &&
                               req_ls.recent_requests[0].draft_acc_pct >= 99.9 &&
                               req_ls.recent_requests[0].draft_mean_len > 4.05 &&
                               req_ls.recent_requests[0].has_vision &&
                               req_ls.recent_requests[0].vision_images == 2 &&
                               req_ls.recent_requests[0].total_ms > 1249.0 &&
                               req_ls.recent_requests[0].client_ip == "192.168.1.31" &&
                               req_ls.recent_requests[0].client_name.empty() &&
                               req_ls.recent_requests[0].api_key_name == "Home Assistant" &&
                               req_ls.recent_requests[1].api_key_name.empty() &&
                               req_ls.recent_requests[1].client_ip.empty() &&
                               req_ls.recent_requests[1].prompt_tokens == 512 &&
                               !req_ls.recent_requests[1].has_draft &&
                               req_ls.recent_requests[1].pp_tps == 0.0 &&
                               !req_ls.recent_requests[2].has_draft &&
                               req_ls.recent_requests[2].draft_acc_pct == 0.0 &&
                               !req_ls.recent_requests[3].has_draft &&
                               req_ls.recent_requests[3].draft_acc_pct == 0.0 &&
                               req_ls.recent_requests[4].has_draft &&
                               req_ls.recent_requests[4].draft_acc_pct > 74.9 &&
                               req_ls.recent_requests[4].draft_acc_pct < 75.1;

            // 6. Single-token (gen_n <= 1) requests MUST force tg_tps == 0.0 and NEVER overwrite current_tg_tps!
            ValinorLogState st_1tok;
            st_1tok.reset_for_start();
            st_1tok.current_tg_tps = 115.5;
            const json reqs_1tok = json::array({
                {
                    { "task", 99 },
                    { "t_start", 1798564300.0 },
                    { "t_end", 1798564300.5 },
                    { "prompt_total", 1024 },
                    { "prompt_n", 1024 },
                    { "prompt_ms", 400.0 },
                    { "prefill_tps", 2560.0 },
                    { "gen_n", 1 },
                    { "gen_ms", 0.01 },
                    { "decode_tps", 100000.0 },
                },
            });
            const bool p6_req_ok = valinor_apply_requests_json(reqs_1tok, st_1tok) &&
                                   st_1tok.recent_requests.size() == 1 &&
                                   st_1tok.recent_requests[0].gen_tokens == 1 &&
                                   st_1tok.recent_requests[0].tg_tps == 0.0 &&
                                   st_1tok.current_tg_tps > 115.0 && st_1tok.current_tg_tps < 116.0;
            std::string eng_1tok;
            int loop_1tok = 1;
            bool loaded_1tok = false;
            const json snap_1tok_last = {
                { "engine", "valinor-native" },
                { "model_loaded", true },
                { "slots", json::array({ { { "slot_id", 0 }, { "state", "idle" } } }) },
                { "active_slots", json::array() },
                { "last", { { "task", 99 }, { "gen_n", 1 }, { "decode_tps", 100000.0 }, { "prefill_tps", 2560.0 } } },
            };
            const bool p6_snap_ok = valinor_apply_snapshot_json(snap_1tok_last, "127.0.0.1", 18480, st_1tok, eng_1tok, loop_1tok, loaded_1tok) &&
                                    st_1tok.current_tg_tps > 115.0 && st_1tok.current_tg_tps < 116.0;

            ValinorLogState lp_1tok;
            lp_1tok.reset_for_start();
            lp_1tok.current_tg_tps = 92.4;
            lp_1tok.feed_line("slot print_timing: id  0 | task 30 | prompt eval time =     400.00 ms /  1024 tokens (    0.39 ms per token,  2560.00 tokens per second)", "12:01:00");
            lp_1tok.feed_line("slot print_timing: id  0 | task 30 |        eval time =       0.01 ms /     1 tokens (    0.01 ms per token, 100000.00 tokens per second)", "12:01:00");
            lp_1tok.feed_line("slot      release: id  0 | task 30 | stop processing: n_past = 1025, truncated = 0", "12:01:00");
            const bool p6_log_ok = lp_1tok.recent_requests.size() == 1 &&
                                   lp_1tok.recent_requests[0].gen_tokens == 1 &&
                                   lp_1tok.recent_requests[0].tg_tps == 0.0 &&
                                   lp_1tok.current_tg_tps > 92.0 && lp_1tok.current_tg_tps < 93.0;

            // 7. Classic: senders come from the monitor and are matched to log records of the same server process only
            ValinorLogState cl_who;
            const auto feed_classic = [&cl_who](const std::string & task) {
                cl_who.feed_line("slot print_timing: id  0 | task " + task + " | prompt eval time =     400.00 ms /  1024 tokens (    0.39 ms per token,  2560.00 tokens per second)", "12:02:00");
                cl_who.feed_line("slot print_timing: id  0 | task " + task + " |        eval time =     100.00 ms /    10 tokens (   10.00 ms per token,   100.00 tokens per second)", "12:02:00");
                cl_who.feed_line("slot      release: id  0 | task " + task + " | stop processing: n_past = 1034, truncated = 0", "12:02:00");
            };
            cl_who.reset_for_start();
            feed_classic("7");               // never got a sender in its own run
            cl_who.reset_for_start();
            feed_classic("7");
            feed_classic("14");
            const json who_rows = json::array({
                { { "pid", 42 }, { "task", 7 },  { "client", "192.168.1.24" }, { "client_name", nullptr }, { "api_key_name", "Cursor IDE" } },
                { { "pid", 41 }, { "task", 14 }, { "client", "10.0.0.9" },     { "client_name", nullptr }, { "api_key_name", "Someone else" } },
            });
            const bool p7_ok = cl_who.recent_requests.size() == 3 &&
                               valinor_apply_request_senders_json(who_rows, 42, cl_who) &&
                               cl_who.recent_requests[0].client_ip.empty() &&
                               cl_who.recent_requests[1].client_ip == "192.168.1.24" &&
                               cl_who.recent_requests[1].api_key_name == "Cursor IDE" &&
                               cl_who.recent_requests[2].client_ip.empty() &&
                               !valinor_apply_request_senders_json(who_rows, 42, cl_who) &&
                               !valinor_apply_request_senders_json(who_rows, 0, cl_who);

            // Verify the web UI has its page anchors, individual K/V selectors, one Host Sparse KV control that is also
            // on the Overview's KV cache row, and the network settings. Rows are built in app.js from its FIELDS table.
            bool html_ui_ok = false;
            if (r_html && r_html->status == 200 && r_js && r_js->status == 200 && r_css && r_css->status == 200) {
                const std::string & hb  = r_html->body;
                const std::string & js  = r_js->body;
                const std::string & css = r_css->body;
                const auto count = [](const std::string & s, const std::string & what) {
                    size_t n = 0;
                    for (size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + what.size())) ++n;
                    return n;
                };
                html_ui_ok = true;
                for (const char * id : { "btn-start", "btn-stop", "btn-chat", "btn-apply", "btn-discard", "setup-rows",
                                         "tune-sheet", "req-host", "log", "net-rows", "ak-list" }) {
                    html_ui_ok = html_ui_ok && count(hb, std::string("id=\"") + id + "\"") == 1;
                }
                for (const char * key : { "model_path", "n_ctx", "kv_type_k", "kv_type_v", "kv_host_sparse", "cache_ram",
                                          "cache_disk_mib", "host", "port", "loras" }) {
                    html_ui_ok = html_ui_ok && count(js, std::string("\n    ") + key + ": { l: ") == 1;
                }
                html_ui_ok = html_ui_ok && count(js, "keys: ['kv_type_k', 'kv_type_v', 'kv_host_sparse']") == 1;
                // WP 2.3C: Verify LoRA VRAM bar segment, CSS custom property, hover rule, and jump wiring
                html_ui_ok = html_ui_ok &&
                             css.find("--lora:") != std::string::npos &&
                             css.find(".towers[data-hot=\"lora\"] .lora") != std::string::npos &&
                             css.find(".lora { --c: var(--lora); }") != std::string::npos &&
                             js.find("{ id: 'lora', n: 'LoRA', m: est.lora_mib }") != std::string::npos &&
                             js.find("lora: 'loras'") != std::string::npos;
            }

            native_telem_pass = p1_ok && p2_ok && p3_ok && p4_ok && p4b_null_ok && p4b_gt_ok && p5_ok &&
                                p6_req_ok && p6_snap_ok && p6_log_ok && p7_ok && html_ui_ok;
        }

        // Verify Issue #2B: Native dry-run JSON parsing into ValinorVramEstimate (full + ranks[0] fallback + reject)
        bool vram_est_pass = false;
        {
            ValinorVramEstimate e1;
            const json dry_full = {
                { "supported", true },
                { "reject_reason", "" },
                { "world_size", 1 },
                { "host_arena_mode", "WIN_PAGE_CACHE" },
                { "host_embed", true },
                { "kv_host_sparse", true },
                { "host_stream_ffn_layers", 4 },
                { "mmproj_lazy_gpu", true },
                { "planned_static_weights_mib", 12300 },
                { "planned_state_kv_mib", 1 },
                { "planned_scratch_mib", 256 },
                { "planned_dynamic_pool_mib", 1100 },
                { "planned_vision_extra_mib", 0 },
                { "planned_lora_mib", 320 },
                { "planned_total_vram_mib", 13977 },
                { "planned_vram_budget_mib", 15400 },
                { "planned_vram_total_mib", 16304 },
                { "vram_fits", true },
            };
            const bool e1_ok = valinor_parse_native_dry_run_vram_estimate(dry_full, true, e1) &&
                               e1.available && e1.fits &&
                               e1.weights_mib == 12300 && e1.kv_mib == 1 && e1.kv_host_sparse &&
                               e1.summary.find("(host)") != std::string::npos &&
                               e1.summary.find("LoRA") != std::string::npos &&
                               e1.scratch_mib == 256 && e1.dynamic_mib == 1100 &&
                               e1.vision_mib == 0 && e1.lora_mib == 320 && e1.total_vram_mib == 13977 &&
                               e1.budget_vram_mib == 15400 && e1.gpu_total_mib == 16304 &&
                               e1.host_stream_ffn_layers == 4 && e1.host_embed &&
                               valinor_vram_estimate_to_json(e1).value("lora_mib", 0) == 320;

            ValinorVramEstimate e2;
            const json dry_fb = {
                { "supported", true },
                { "world_size", 2 },
                { "planned_static_weights_mib", 8000 },
                { "planned_state_kv_mib", 1500 },
                { "planned_scratch_mib", 300 },
                { "planned_dynamic_pool_mib", 900 },
                { "planned_lora_mib", 256 },
                { "ranks", json::array({ {
                    { "rank", 0 }, { "vram_total_mib", 20464 }, { "vram_free_mib", 19800 }, { "vram_budget_mib", 19500 }
                } }) },
            };
            const bool e2_ok = valinor_parse_native_dry_run_vram_estimate(dry_fb, false, e2) &&
                               e2.available && e2.fits && e2.world_size == 2 &&
                               e2.lora_mib == 256 &&
                               e2.total_vram_mib == 10956 && e2.budget_vram_mib == 19500 &&
                               e2.gpu_total_mib == 20464;

            ValinorVramEstimate e3;
            const json dry_over = {
                { "supported", false },
                { "reject_reason", "Model exceeds available VRAM budget" },
                { "planned_static_weights_mib", 18000 },
                { "planned_total_vram_mib", 19200 },
                { "planned_vram_budget_mib", 15400 },
                { "vram_fits", false },
            };
            const bool e3_ok = valinor_parse_native_dry_run_vram_estimate(dry_over, false, e3) &&
                               e3.available && !e3.fits &&
                               e3.summary == "Model exceeds available VRAM budget";

            bool vram_ep_ok = false;
            if (r_vram && r_vram->status == 200) {
                try {
                    json vj = json::parse(r_vram->body);
                    vram_ep_ok = vj.is_object() && vj.contains("available") && vj.contains("fits") &&
                                 vj.contains("total_vram_mib") && vj.contains("lora_mib");
                } catch (...) {}
            }

            // Classic KV estimate: measured sizes per architecture, KV types, TP=2 and host offload
            auto kv_est = [](const char * arch, uint32_t experts, int ctx, int world, const char * k = "q8_0", const char * v = "q4_0",
                             bool host_sparse = false, bool host_all = false, bool native = false) {
                ValinorKvQuery q;
                q.arch = arch; q.expert_count = experts; q.block_count = 36; q.embedding_length = 4096; q.n_ctx = ctx; q.world = world;
                q.kv_type_k = k; q.kv_type_v = v; q.host_sparse = host_sparse; q.host_all = host_all; q.native_engine = native;
                return valinor_estimate_kv(q);
            };
            const int k64 = 65536, k256 = 262144, m1 = 1048576;
            const bool kv_arch_ok =
                kv_est("muse-glimmer", 0, k64, 1).vram_mib == 418 && kv_est("muse-glimmer", 0, k256, 1).vram_mib == 1528 &&
                kv_est("muse-glimmer", 0, m1, 1).vram_mib == 5968 && kv_est("muse-glimmer", 0, m1, 2).vram_mib == 3096 &&
                kv_est("nemochonk", 512, k256, 1).vram_mib == 1134 && kv_est("nemochonk", 512, k256, 2).vram_mib == 1134 &&
                kv_est("nemotron_h_moe", 128, k256, 1).vram_mib == 362 && kv_est("hy_v4_flash", 512, k256, 2).vram_mib == 2860 &&
                kv_est("qwen4exp", 256, k256, 1).vram_mib == 2823 && kv_est("qwen4exp", 256, k256, 2).vram_mib == 1783 &&
                kv_est("qwen4exp", 512, k256, 2).vram_mib == 2138 && kv_est("qwen3", 0, k64, 1).vram_mib == 3744;
            const bool kv_type_ok =
                kv_est("muse-glimmer", 0, k256, 1, "f16", "f16").vram_mib == 3691 &&
                kv_est("muse-glimmer", 0, k256, 1, "auto", "auto").vram_mib == 1528 &&
                kv_est("muse-glimmer", 0, k256, 1, "q6_0", "q6_0").vram_mib == kv_est("muse-glimmer", 0, k256, 1, "q8_0", "q8_0").vram_mib &&
                kv_est("muse-glimmer", 0, k256, 1, "q6_0", "q6_0", false, false, true).vram_mib < kv_est("muse-glimmer", 0, k256, 1, "q8_0", "q8_0").vram_mib;
            const ValinorKvEstimate h_qwen = kv_est("qwen4exp", 256, m1, 2, "q8_0", "q4_0", true);
            const ValinorKvEstimate h_nemo = kv_est("nemochonk", 512, k256, 2, "q8_0", "q4_0", true);
            const ValinorKvEstimate h_muse = kv_est("muse-glimmer", 0, k256, 1, "q8_0", "q4_0", false, true);
            const bool kv_host_ok = h_qwen.vram_mib == 2972 && h_qwen.host_mib == 8320 && h_nemo.vram_mib == 302 && h_nemo.host_mib == 1664 &&
                                    h_muse.vram_mib == 1 && h_muse.host_mib == 1527;

            // The limit follows what other apps use, not the budget Windows happens to report
            bool other_ok = false;
            {
                const auto card = [](uint64_t budget) { valinor_gpu_info g{}; g.vram_total_mib = 16191; g.vram_used_mib = 14995; g.vram_budget_mib = budget; g.is_discrete = true; g.render_accessible = true; return g; };
                uint64_t seen = 0;
                auto idle = card(15419), low = card(3135), busy = card(15419), part = card(3135);
                valinor_apply_other_vram(idle, 3, seen);     // nothing else running, although the probe counted our own server
                valinor_apply_other_vram(low, 3, seen);      // the same moment, with one of Windows' low readings
                valinor_apply_other_vram(busy, 14995, seen);
                valinor_apply_other_vram(part, 4000, seen);
                other_ok = idle.vram_budget_mib == 15419 && idle.is_free && low.vram_budget_mib == 15419 && low.is_free &&
                           busy.vram_budget_mib == 1196 && busy.vram_free_mib == 1196 && !busy.is_free && part.vram_budget_mib == 12191;
            }

            // Name and quant come from the metadata and the tensors, never from the file name
            bool detect_ok = false;
            {
                namespace fs = std::filesystem;
                std::error_code dec;
                const fs::path dd = self_test_guard.root / "detect";
                fs::create_directories(dd, dec);
                using Meta = std::vector<std::pair<std::string, std::string>>;
                struct T { const char * name; uint32_t type; uint64_t rows; uint64_t row_bytes; }; // 256 values per row
                const auto make = [&dd](const std::string & file, const Meta & meta, int ftype, const std::vector<T> & ts) {
                    std::string b;
                    const auto u32 = [&b](uint32_t v) { b.append((const char *) &v, 4); };
                    const auto u64 = [&b](uint64_t v) { b.append((const char *) &v, 8); };
                    const auto str = [&](const std::string & s) { u64(s.size()); b += s; };
                    b = "GGUF"; u32(3); u64(ts.size()); u64(meta.size() + 1);
                    for (const auto & kv : meta) {
                        str(kv.first);
                        if (kv.first.rfind("split.", 0) == 0) { u32(4); u32((uint32_t) std::stoi(kv.second)); }
                        else { u32(8); str(kv.second); }
                    }
                    str("general.file_type"); u32(4); u32((uint32_t) ftype);
                    uint64_t at = 0;
                    for (const auto & t : ts) { str(t.name); u32(2); u64(256); u64(t.rows); u32(t.type); u64(at); at += t.rows * t.row_bytes; }
                    const uint64_t size = (b.size() + 31) / 32 * 32 + at;
                    { std::ofstream(dd / file, std::ios::binary) << b; }
                    std::error_code rec;
                    fs::resize_file(dd / file, size, rec);
                    return valinor_inspect_gguf_file((dd / file).u8string());
                };
                // A hash for a name and a wrong declared type: architecture, counted size, measured bits
                const auto a = make("Wrong-Name-Q8_0.gguf", { { "general.architecture", "muse-glimmer" }, { "general.name", "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa" } }, 15,
                    { { "blk.0.a.weight", 16, 40000, 66 }, { "blk.0.b.weight", 21, 40000, 110 }, { "blk.0.c.weight", 29, 40000, 56 } });
                // Identity fields, with the size only in the full name
                const auto b = make("x.gguf", { { "general.architecture", "llama" }, { "general.name", "Some Model 1.5 30B INT4 (Q4_K)" }, { "general.basename", "Some-Model-1.5" } }, 15,
                    { { "blk.0.a.weight", 12, 80000, 144 }, { "blk.0.b.weight", 14, 8000, 210 } });
                // A name that still carries the type it was converted from
                const auto c = make("y.gguf", { { "general.architecture", "llama" }, { "general.name", "Other-Model-30B-A3B-BF16" }, { "general.size_label", "128x2.4B" } }, 2, { { "blk.0.a.weight", 2, 8000, 144 } });
                // Split model: most weights are in the second part
                make("s-00002-of-00002.gguf", { { "split.no", "1" }, { "split.count", "2" } }, 0, { { "blk.1.a.weight", 8, 90000, 272 } });
                const auto d = make("s-00001-of-00002.gguf", { { "general.architecture", "llama" }, { "general.basename", "Tiny" }, { "general.size_label", "Mini" }, { "split.no", "0" }, { "split.count", "2" } }, 7, { { "blk.0.a.weight", 12, 8000, 144 } });
                // Declared type matches the most common one in a real mix
                const auto e = make("m.gguf", { { "general.architecture", "llama" }, { "general.name", "n/a" } }, 26,
                    { { "blk.0.a.weight", 21, 40000, 110 }, { "blk.0.b.weight", 18, 30000, 98 }, { "blk.0.c.weight", 11, 20000, 110 } });
                detect_ok = a.type_name == "Muse Glimmer 31M" && a.quant_label == "2.4 bpw" && a.quant_detail.find("2.4 bits per weight") != std::string::npos &&
                            b.type_name == "Some Model 1.5 30B" && b.quant_label == "Q4_K_M" &&
                            c.type_name == "Other Model 30B-A3B" && c.quant_label == "Q4_0" &&
                            d.type_name == "Tiny Mini" && d.quant_label == "Q8_0" &&
                            e.type_name == "Llama 23M" && e.quant_label == "IQ3_S mix";
                if (!detect_ok) {
                    for (const auto * x : { &a, &b, &c, &d, &e }) std::fprintf(stderr, "detect: '%s' | '%s' | %s\n", x->type_name.c_str(), x->quant_label.c_str(), x->quant_detail.c_str());
                }
            }

            // Missing files: the file itself, a later part of a split model, and nothing missing
            bool missing_ok = false;
            {
                namespace fs = std::filesystem;
                std::error_code mec;
                const fs::path md = self_test_guard.root / "missing";
                fs::create_directories(md, mec);
                const auto touch = [&md](const char * n) { std::ofstream(md / n, std::ios::binary) << "GGUF"; };
                const std::string one = (md / "one.gguf").u8string(), split = (md / "big-00001-of-00003.gguf").u8string();
                const bool none_yet = valinor_missing_model_part(one) == "one.gguf" && valinor_missing_model_part(split) == "big-00001-of-00003.gguf";
                touch("one.gguf"); touch("big-00001-of-00003.gguf"); touch("big-00003-of-00003.gguf");
                const bool part_gone = valinor_missing_model_part(one).empty() && valinor_missing_model_part(split) == "big-00002-of-00003.gguf";
                touch("big-00002-of-00003.gguf");
                missing_ok = none_yet && part_gone && valinor_missing_model_part(split).empty();
            }

            vram_est_pass = e1_ok && e2_ok && e3_ok && vram_ep_ok && kv_arch_ok && kv_type_ok && kv_host_ok && missing_ok && detect_ok && other_ok;
        }

        // Live loopback mock HTTP server test exercising real telemetry_loop() with ZERO stdout logs
        // AND real trigger_hot_reload() / compute_diff_locked() (CAT4-04) + legacy config migration (CAT4-08)
        std::string live_probe_report;
        bool live_probe_pass = false;
        std::string hot_reload_report;
        bool hot_reload_pass = false;
        std::string migration_report;
        bool migration_pass = ValinorLauncherCore::run_legacy_migration_self_test(migration_report);
        std::string native_routing_report;
        bool native_routing_pass = ValinorLauncherCore::run_native_routing_self_test(native_routing_report);
        {
            httplib::Server mock_srv;
            std::atomic<int> mock_stage{ 0 };
            std::atomic<int> mock_health_hits{ 0 };
            std::atomic<uint64_t> mock_reconf_gen{ 0 };
            std::mutex reconf_mu;
            std::vector<json> reconf_payloads;
            mock_srv.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
                mock_health_hits.fetch_add(1);
                if (mock_stage.load() == 0) {
                    send_json(res, { { "status", "loading" }, { "engine", "valinor-native" }, { "model_loaded", false } }, 503);
                } else {
                    send_json(res, { { "status", "ok" }, { "engine", "valinor-native" }, { "model_loaded", true } }, 200);
                }
            });
            mock_srv.Get("/api/snapshot", [&](const httplib::Request &, httplib::Response & res) {
                const int st = mock_stage.load();
                if (st == 2) {
                    send_json(res, {
                        { "engine", "valinor-native" },
                        { "model_loaded", true },
                        { "loop_count", 2 },
                        { "slots", json::array({ { { "slot_id", 0 }, { "state", "decode" }, { "prompt_tok_per_s", 1750.0 }, { "decode_tok_per_s", 111.5 }, { "generated_tokens", 37 } } }) },
                        { "active_slots", json::array({ { { "slot", 0 }, { "task", 7 }, { "phase", "decode" }, { "new_total", 256 }, { "new_done", 256 }, { "prefill_rate", 1750.0 }, { "decoded", 37 }, { "decode_rate", 111.5 } } }) },
                    }, 200);
                } else {
                    send_json(res, {
                        { "engine", "valinor-native" },
                        { "model_loaded", st >= 1 },
                        { "loop_count", 2 },
                        { "slots", json::array({ { { "slot_id", 0 }, { "state", "idle" } } }) },
                        { "active_slots", json::array() },
                        { "last", st >= 3 ? json { { "task", 7 }, { "t_end", 1798564222.0 }, { "prefill_tps", 1750.0 }, { "decode_tps", 111.5 }, { "draft_generated", 20 }, { "draft_accepted", 15 }, { "draft_acceptance", 0.75 }, { "draft_mean_len", 3.5 } } : json(nullptr) },
                    }, 200);
                }
            });
            mock_srv.Get("/api/requests", [&](const httplib::Request &, httplib::Response & res) {
                const int st = mock_stage.load();
                if (st >= 3) {
                    send_json(res, json::array({ {
                        { "task", 7 }, { "t_start", 1798564220.0 }, { "t_end", 1798564222.0 },
                        { "prompt_total", 256 }, { "prompt_n", 256 }, { "prompt_ms", 146.3 }, { "prefill_tps", 1750.0 },
                        { "gen_n", 37 }, { "gen_ms", 331.8 }, { "decode_tps", 111.5 },
                        { "draft_generated", 20 }, { "draft_accepted", 15 }, { "draft_acceptance", 0.75 }, { "draft_mean_len", 3.5 },
                        { "has_vision", false }, { "vision_images", 0 },
                    } }), 200);
                } else {
                    send_json(res, json::array(), 200);
                }
            });
            mock_srv.Post("/dev/reconfigure", [&](const httplib::Request & req, httplib::Response & res) {
                try {
                    json body = json::parse(req.body);
                    {
                        std::lock_guard<std::mutex> lk(reconf_mu);
                        reconf_payloads.push_back(std::move(body));
                    }
                    const uint64_t gen = mock_reconf_gen.fetch_add(1) + 1;
                    send_json(res, { { "status", "ok" }, { "generation", gen } }, 200);
                } catch (...) {
                    send_json(res, { { "status", "error" } }, 400);
                }
            });
            const int mock_port = mock_srv.bind_to_any_port("127.0.0.1");
            if (mock_port > 0) {
                std::thread mock_thread([&mock_srv]() { mock_srv.listen_after_bind(); });
                live_probe_pass = ValinorLauncherCore::run_health_probe_self_test(
                    mock_port, mock_stage, mock_health_hits, live_probe_report);
                hot_reload_pass = ValinorLauncherCore::run_hot_reload_self_test(
                    mock_port, reconf_payloads, reconf_mu, hot_reload_report);
                mock_srv.stop();
                if (mock_thread.joinable()) mock_thread.join();
            } else {
                live_probe_report = "FAIL(bind)";
                hot_reload_report = "FAIL(bind)";
            }
        }

        // Verify CAT4-R5-H2: HTTP control-plane auth, Origin/CSRF/Host/Content-Type hardening,
        // update_repo allowlist, asset_filename & gpu_family path traversal rejection, and PowerShell escaping.
        bool sec_pass = false;
        std::string sec_report;
        {
            httplib::Client unauth_cli(url_host, bound_port);
            const std::string valid_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

            // 1. Loopback GET / injects meta token & security headers; unauthenticated /api/* returns 401; Bearer works
            const bool html_meta_ok =
                r_html && r_html->status == 200 &&
                r_html->get_header_value("X-Content-Type-Options") == "nosniff" &&
                r_html->get_header_value("Cache-Control") == "no-store" &&
                r_html->get_header_value("Access-Control-Allow-Origin").empty() &&
                r_html->body.find("<meta name=\"valinor-ui-token\" content=\"" + sec_cfg.token + "\">") != std::string::npos;

            auto r_unauth_keys = unauth_cli.Get("/api/api-keys");
            auto r_unauth_set  = unauth_cli.Post("/api/settings", "{\"theme\":\"night\"}", "application/json");
            auto r_unauth_copy = unauth_cli.Post("/api/api-keys/copy", "{\"id\":\"k_0\"}", "application/json");
            auto r_bad_tok     = unauth_cli.Get("/api/api-keys", httplib::Headers{ { "X-Valinor-Ui-Token", "wrong-token" } });
            auto r_bearer_ok   = unauth_cli.Get("/api/api-keys", httplib::Headers{ { "Authorization", "Bearer " + sec_cfg.token } });
            const bool auth_ok =
                html_meta_ok &&
                r_unauth_keys && r_unauth_keys->status == 401 &&
                r_unauth_set  && r_unauth_set->status  == 401 &&
                r_unauth_copy && r_unauth_copy->status == 401 &&
                r_bad_tok     && r_bad_tok->status     == 401 &&
                r_bearer_ok   && r_bearer_ok->status   == 200;

            // 2. Cross-origin Origin -> 403 (even with valid token); same-origin Origin -> 200
            auto r_evil_orig_get = cli.Get("/api/api-keys", httplib::Headers{ { "Origin", "https://evil.example" } });
            auto r_evil_orig_post = cli.Post("/api/settings", httplib::Headers{ { "Origin", "https://evil.example" } }, "{\"theme\":\"day\"}", "application/json");
            auto r_null_orig = cli.Post("/api/settings", httplib::Headers{ { "Origin", "null" } }, "{\"theme\":\"day\"}", "application/json");
            auto r_port_orig = cli.Post("/api/settings", httplib::Headers{ { "Origin", "http://127.0.0.1:1" } }, "{\"theme\":\"day\"}", "application/json");
            auto r_sfs_cross = cli.Get("/api/api-keys", httplib::Headers{ { "Sec-Fetch-Site", "cross-site" } });
            auto r_same_orig = cli.Get("/api/api-keys", httplib::Headers{ { "Origin", "http://" + url_host + ":" + std::to_string(bound_port) } });
            const bool origin_ok =
                r_evil_orig_get  && r_evil_orig_get->status  == 403 &&
                r_evil_orig_post && r_evil_orig_post->status == 403 &&
                r_null_orig      && r_null_orig->status      == 403 &&
                r_port_orig      && r_port_orig->status      == 403 &&
                r_sfs_cross      && r_sfs_cross->status      == 403 &&
                r_same_orig      && r_same_orig->status      == 200;

            // 3. Wrong Content-Type on mutating routes -> 415; application/json; charset=utf-8 -> 200
            auto r_ct_plain = cli.Post("/api/settings", "{\"theme\":\"day\"}", "text/plain");
            auto r_ct_form  = cli.Post("/api/settings", "theme=day", "application/x-www-form-urlencoded");
            auto r_ct_json  = cli.Post("/api/settings", "{\"auto_check_updates\":false}", "application/json; charset=utf-8");
            const bool ct_ok =
                r_ct_plain && r_ct_plain->status == 415 &&
                r_ct_form  && r_ct_form->status  == 415 &&
                r_ct_json  && r_ct_json->status  == 200;

            // 4. Non-loopback Host (DNS rebinding) on loopback server -> 403
            auto r_host_root = unauth_cli.Get("/", httplib::Headers{ { "Host", "evil.example" } });
            auto r_host_api  = cli.Get("/api/state", httplib::Headers{ { "Host", "evil.example:" + std::to_string(bound_port) } });
            auto r_host_sub  = cli.Get("/api/state", httplib::Headers{ { "Host", "localhost.evil.example" } });
            const bool host_ok =
                r_host_root && r_host_root->status == 403 &&
                r_host_api  && r_host_api->status  == 403 &&
                r_host_sub  && r_host_sub->status  == 403;

            // 5. update_repo locked to allowlist via HTTP POST /api/settings AND updater.cpp defense-in-depth
            auto r_repo_evil = cli.Post("/api/settings", "{\"update_repo\":\"attacker/evil\"}", "application/json");
            auto r_repo_chk  = cli.Get("/api/settings");
            std::string persisted_repo;
            if (r_repo_chk && r_repo_chk->status == 200) {
                try { persisted_repo = json::parse(r_repo_chk->body).value("update_repo", ""); } catch (...) {}
            }
            const ValinorUpdateInfo evil_chk = valinor_check_for_update("attacker/evil");
            ValinorUpdateInfo evil_apply_info;
            evil_apply_info.repo           = "attacker/evil";
            evil_apply_info.asset_filename = "valinor-win.zip";
            evil_apply_info.asset_url      = "https://github.com/attacker/evil/releases/download/v1/valinor-win.zip";
            evil_apply_info.asset_sha256   = valid_sha;
            bool evil_should_exit = false;
            std::string evil_apply_err;
            const bool evil_apply_rejected = !valinor_download_and_apply_update(
                evil_apply_info, nullptr, nullptr, nullptr, evil_should_exit, evil_apply_err) && !evil_should_exit;
            const bool repo_ok =
                r_repo_evil && (r_repo_evil->status == 400 || r_repo_evil->status == 403) &&
                persisted_repo == "chaples55/valinor-llm" &&
                valinor_is_trusted_update_repo("chaples55/valinor-llm") &&
                !valinor_is_trusted_update_repo("attacker/evil") &&
                !valinor_is_trusted_update_repo("../evil") &&
                !valinor_is_trusted_update_repo("") &&
                !evil_chk.update_available && !evil_chk.error.empty() &&
                evil_apply_rejected;

            // 6. Updater asset_filename path traversal rejected
            ValinorUpdateInfo trav_info1;
            trav_info1.repo           = "chaples55/valinor-llm";
            trav_info1.asset_filename = "../evil.exe";
            trav_info1.asset_url      = "https://github.com/chaples55/valinor-llm/releases/download/v1/pkg.zip";
            trav_info1.asset_sha256   = valid_sha;
            ValinorUpdateInfo trav_info2 = trav_info1;
            trav_info2.asset_filename = "foo/bar.zip";
            bool trav_exit = false;
            std::string trav_err1, trav_err2;
            const bool fname_ok =
                valinor_is_safe_asset_filename("valinor-win-x64-hip-v2027.01.01.zip") &&
                !valinor_is_safe_asset_filename("") &&
                !valinor_is_safe_asset_filename("../evil.exe") &&
                !valinor_is_safe_asset_filename("foo/bar.zip") &&
                !valinor_is_safe_asset_filename("foo\\bar.zip") &&
                !valinor_is_safe_asset_filename("C:evil.zip") &&
                !valinor_is_safe_asset_filename("..") &&
                !valinor_download_and_apply_update(trav_info1, nullptr, nullptr, nullptr, trav_exit, trav_err1) && !trav_exit &&
                !valinor_download_and_apply_update(trav_info2, nullptr, nullptr, nullptr, trav_exit, trav_err2) && !trav_exit;

            // 7. ROCm downloader gpu_family traversal rejected (both C++ helper & HTTP API)
            std::string rocm_inst_dir, rocm_trav_err;
            const bool rocm_cpp_rej = !valinor_download_and_extract_therock(
                "../../evil", "", nullptr, nullptr, rocm_inst_dir, rocm_trav_err) && !rocm_trav_err.empty();
            auto r_rocm_http = cli.Post("/api/rocm/download", "{\"gpu_family\":\"../../evil\"}", "application/json");
            const bool rocm_ok =
                valinor_is_allowed_rocm_family("gfx103X") &&
                valinor_is_allowed_rocm_family("gfx110X") &&
                valinor_is_allowed_rocm_family("gfx120X") &&
                !valinor_is_allowed_rocm_family("../../evil") &&
                !valinor_is_allowed_rocm_family("gfx110X/../evil") &&
                rocm_cpp_rej &&
                r_rocm_http && r_rocm_http->status == 400;

            // 8. PowerShell single-quote escaping helper (O'Brien -> O''Brien; reject CR/LF/NUL)
            std::string ps_esc, ps_script, ps_bad;
            std::string with_nul = "C:\\Users\\a";
            with_nul.push_back('\0');
            with_nul += "b.zip";
            const bool ps_ok =
                valinor_escape_ps_single_quoted("C:\\Users\\O'Brien\\pkg.zip", ps_esc) &&
                ps_esc == "C:\\Users\\O''Brien\\pkg.zip" &&
                valinor_build_ps_expand_archive_script("C:\\Users\\O'Brien\\pkg.zip", "C:\\Users\\O'Brien\\app.new", ps_script) &&
                ps_script == "Expand-Archive -Force -LiteralPath 'C:\\Users\\O''Brien\\pkg.zip' -DestinationPath 'C:\\Users\\O''Brien\\app.new'" &&
                !valinor_escape_ps_single_quoted("C:\\bad\npath.zip", ps_bad) &&
                !valinor_escape_ps_single_quoted("C:\\bad\rpath.zip", ps_bad) &&
                !valinor_escape_ps_single_quoted(with_nul, ps_bad);

            // 9. Headless non-loopback mode MUST NOT embed UI token in unauthenticated GET /
            bool lan_no_leak_ok = false;
            {
                httplib::Server lan_svr;
                const int lan_port = lan_svr.bind_to_any_port("127.0.0.1");
                if (lan_port > 0) {
                    UiSecurityConfig lan_sec;
                    lan_sec.token             = generate_ui_session_token();
                    lan_sec.bound_to_loopback = false;
                    lan_sec.headless          = true;
                    lan_sec.bound_port        = lan_port;
                    register_routes(lan_svr, core, lan_sec);
                    std::thread lan_thr([&lan_svr]() { lan_svr.listen_after_bind(); });
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                    httplib::Client lan_cli("127.0.0.1", lan_port);
                    auto r_lan_html   = lan_cli.Get("/");
                    auto r_lan_unauth = lan_cli.Get("/api/api-keys");
                    auto r_lan_auth   = lan_cli.Get("/api/api-keys", httplib::Headers{ { "Authorization", "Bearer " + lan_sec.token } });
                    lan_no_leak_ok =
                        r_lan_html && r_lan_html->status == 200 &&
                        r_lan_html->body.find("valinor-ui-token") == std::string::npos &&
                        r_lan_html->body.find(lan_sec.token) == std::string::npos &&
                        r_lan_unauth && r_lan_unauth->status == 401 &&
                        r_lan_auth && r_lan_auth->status == 200;
                    lan_svr.stop();
                    if (lan_thr.joinable()) lan_thr.join();
                }
            }

            sec_pass = auth_ok && origin_ok && ct_ok && host_ok && repo_ok && fname_ok && rocm_ok && ps_ok && lan_no_leak_ok;
            sec_report = sec_pass ? "PASS"
                : ("FAIL(auth=" + std::string(auth_ok ? "1" : "0") +
                   ",orig=" + (origin_ok ? "1" : "0") +
                   ",ct=" + (ct_ok ? "1" : "0") +
                   ",host=" + (host_ok ? "1" : "0") +
                   ",repo=" + (repo_ok ? "1" : "0") +
                   ",fname=" + (fname_ok ? "1" : "0") +
                   ",rocm=" + (rocm_ok ? "1" : "0") +
                   ",ps=" + (ps_ok ? "1" : "0") +
                   ",lan=" + (lan_no_leak_ok ? "1" : "0") + ")");
        }

        bool pass = r_html && r_html->status == 200 &&
                    r_state && r_state->status == 200 &&
                    r_telem && r_telem->status == 200 &&
                    r_vram && r_vram->status == 200 &&
                    r_cli && r_cli->status == 200 &&
                    r_keys && r_keys->status == 200 &&
                    isolation_pass && tooltip_pass &&
                    upd_schema_pass && upd_cmp_pass && upd_hardening_pass &&
                    readiness_pass && live_probe_pass && hot_reload_pass && migration_pass && native_routing_pass &&
                    native_cfg_pass && lora_ui_pass && native_telem_pass && vram_est_pass &&
                    ak_pass && vis_pass && sec_pass;
        std::printf("SELF-TEST %s | url=%s | html=%d bytes | isolated=%s | api_keys=%s | vision_log=%s | updater_schema=%s | updater_cmp=%s | updater_hardening=%s | readiness=%s | live_health_probe=%s | hot_reload=%s | legacy_migration=%s | native_routing=%s | native_cfg=%s | lora_ui=%s | native_telem=%s | vram_est=%s | tooltips=%s | security=%s | state=%s\n",
            pass ? "PASS" : "FAIL",
            ui_url.c_str(),
            r_html ? (int) r_html->body.size() : -1,
            isolation_pass ? "PASS" : "FAIL",
            ak_report.c_str(),
            vis_pass ? "PASS" : "FAIL",
            upd_schema_pass ? "PASS" : "FAIL",
            upd_cmp_pass ? "PASS" : "FAIL",
            upd_hardening_pass ? "PASS" : "FAIL",
            readiness_pass ? "PASS" : "FAIL",
            live_probe_report.c_str(),
            hot_reload_report.c_str(),
            migration_report.c_str(),
            native_routing_report.c_str(),
            native_cfg_pass ? "PASS" : "FAIL",
            lora_report.c_str(),
            native_telem_pass ? "PASS" : "FAIL",
            vram_est_pass ? "PASS" : "FAIL",
            tooltip_pass ? "PASS" : "FAIL",
            sec_report.c_str(),
            r_state ? r_state->body.substr(0, 320).c_str() : "ERR");
        svr.stop();
        if (http_thread.joinable()) http_thread.join();
        core.shutdown();
        return pass ? 0 : 1;
    }

    std::atomic<bool> combined_exit{ false };
    std::thread watch_exit([&]() {
        while (!combined_exit.load()) {
            if (g_sig_exit.load() || core.should_exit()) {
                combined_exit.store(true);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });

    ValinorWindowOptions wopts;
    wopts.title                    = "Valinor Launcher";
    wopts.url                      = ui_url;
    wopts.width                    = 1048; // minimum logical CSS viewport width for 2-column layout (> 1040px)
    wopts.height                   = 880;
    wopts.min_width                = 980;
    wopts.min_height               = 640;
    wopts.headless                 = headless;
    wopts.open_browser_if_headless = open_browser;

    int rc = valinor_run_webview_window(wopts, combined_exit);
    combined_exit.store(true);
    if (watch_exit.joinable()) watch_exit.join();

    svr.stop();
    if (http_thread.joinable()) http_thread.join();
    core.shutdown();
    return rc;
}

} // namespace

#if defined(_WIN32)
static bool bind_redirected_std_stream(DWORD std_id, int target_fd, FILE * stream) {
    HANDLE h = GetStdHandle(std_id);
    if (!h || h == INVALID_HANDLE_VALUE) {
        return false;
    }
    const DWORD ft = GetFileType(h);
    if (ft != FILE_TYPE_PIPE && ft != FILE_TYPE_DISK) {
        return false;
    }
    HANDLE dup_h = nullptr;
    if (!DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &dup_h, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
        return false;
    }
    int os_fd = _open_osfhandle(reinterpret_cast<intptr_t>(dup_h), _O_TEXT);
    if (os_fd < 0) {
        CloseHandle(dup_h);
        return false;
    }
    FILE * fp = nullptr;
    if (freopen_s(&fp, "NUL", "w", stream) != 0) {
        _close(os_fd);
        return false;
    }
    if (_dup2(os_fd, target_fd) != 0) {
        _close(os_fd);
        return false;
    }
    _close(os_fd);
    std::setvbuf(stream, nullptr, _IONBF, 0);
    return true;
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    int argc = 0;
    LPWSTR * wargv = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::vector<std::string> args;
    if (wargv) {
        for (int i = 0; i < argc; ++i) {
            int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s(n > 1 ? (size_t) (n - 1) : 0, '\0');
            if (n > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), n, nullptr, nullptr);
            args.push_back(std::move(s));
        }
        LocalFree(wargv);
    }
    // Bind redirected pipes/files first, or attach parent console when invoked with CLI flags
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--self-test" || args[i] == "--self-test-live" || args[i] == "--version" || args[i] == "-v" ||
            args[i] == "--check-update" || args[i] == "--update" || args[i] == "--rollback" ||
            args[i] == "--headless" || args[i] == "--web" || args[i] == "--update-repo" ||
            args[i] == "--help" || args[i] == "-h") {
            const bool out_redir = bind_redirected_std_stream(STD_OUTPUT_HANDLE, 1, stdout);
            const bool err_redir = bind_redirected_std_stream(STD_ERROR_HANDLE, 2, stderr);
            if ((!out_redir || !err_redir) && AttachConsole(ATTACH_PARENT_PROCESS)) {
                FILE * fp = nullptr;
                if (!out_redir) freopen_s(&fp, "CONOUT$", "w", stdout);
                if (!err_redir) freopen_s(&fp, "CONOUT$", "w", stderr);
            }
            break;
        }
    }
    return run_launcher_main(args);
}
#else
int main(int argc, char ** argv) {
    std::vector<std::string> args;
    args.reserve((size_t) argc);
    for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
    return run_launcher_main(args);
}
#endif
