#include "updater.h"
#include "http-client.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shlobj.h>
#else
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

#if defined(__has_include)
#if __has_include("valinor-build-meta.h")
#include "valinor-build-meta.h"
#endif
#endif

#ifndef VALINOR_GIT_SHA
#define VALINOR_GIT_SHA "unknown"
#endif
#ifndef VALINOR_BUILD_DATE
#define VALINOR_BUILD_DATE "unknown"
#endif

namespace {

static std::string trim_ascii(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char) s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

static bool parse_digits(const std::string & s, size_t pos, size_t len, int & out) {
    if (pos + len > s.size()) return false;
    int v = 0;
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = (unsigned char) s[pos + i];
        if (c < '0' || c > '9') return false;
        v = v * 10 + (int) (c - '0');
    }
    out = v;
    return true;
}

static bool is_leap_year(int y) {
    return (y % 4 == 0) && (y % 100 != 0 || y % 400 == 0);
}

static int days_in_month(int y, int m) {
    static const int k_days[12] = { 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 };
    if (m < 1 || m > 12) return 0;
    if (m == 2 && is_leap_year(y)) return 29;
    return k_days[m - 1];
}

// Howard Hinnant's civil-to-days UTC formula: days since 1970-01-01 (no locale/TZ/mktime).
static int64_t utc_days_from_civil(int64_t y, unsigned m, unsigned d) {
    y -= (m <= 2u) ? 1 : 0;
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const uint64_t yoe = (uint64_t) (y - era * 400);
    const uint64_t doy = (153u * (m + (m > 2u ? (unsigned) -3 : 9u)) + 2u) / 5u + d - 1u;
    const uint64_t doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
    return era * 146097 + (int64_t) doe - 719468;
}

static std::string to_lower_hex(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

#if defined(_WIN32)
static std::wstring to_wide(const std::string & s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), nullptr, 0);
    if (n <= 0) return L"";
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), w.data(), n);
    return w;
}

static std::string to_utf8(const std::wstring & w) {
    if (w.empty()) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return "";
    std::string s((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

static std::wstring quote_win_arg(const std::wstring & s) {
    if (!s.empty() && s.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return s;
    }
    std::wstring out = L"\"";
    for (auto it = s.begin(); ; ++it) {
        size_t num_bs = 0;
        while (it != s.end() && *it == L'\\') { ++it; ++num_bs; }
        if (it == s.end()) {
            out.append(num_bs * 2, L'\\');
            break;
        } else if (*it == L'"') {
            out.append(num_bs * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(num_bs, L'\\');
            out.push_back(*it);
        }
    }
    out.push_back(L'"');
    return out;
}

static int run_hidden_command_win(const std::wstring & cmdline) {
    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi = {};
    std::wstring mutable_cmd = cmdline;
    if (!CreateProcessW(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        return -1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return (int) code;
}
#else
static std::string sh_quote(const std::string & s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}
#endif

} // namespace

std::string valinor_build_git_sha() {
    return VALINOR_GIT_SHA;
}

std::string valinor_build_git_short_sha() {
    std::string s = VALINOR_GIT_SHA;
    return s.size() > 9 ? s.substr(0, 9) : s;
}

std::string valinor_build_date() {
    return VALINOR_BUILD_DATE;
}

bool valinor_parse_utc_timestamp(const std::string & iso, int64_t & out_epoch_s) {
    const std::string s = trim_ascii(iso);
    if (s.size() < 10) return false;

    int year = 0, month = 0, day = 0;
    if (!parse_digits(s, 0, 4, year) || s[4] != '-' ||
        !parse_digits(s, 5, 2, month) || s[7] != '-' ||
        !parse_digits(s, 8, 2, day)) {
        return false;
    }
    if (year < 1970 || year > 9999 || month < 1 || month > 12) return false;
    const int dim = days_in_month(year, month);
    if (day < 1 || day > dim) return false;

    int hour = 0, minute = 0, second = 0;
    int64_t tz_offset_s = 0;

    if (s.size() > 10) {
        const char sep = s[10];
        if (sep != 'T' && sep != 't' && sep != ' ') return false;
        if (s.size() < 19) return false;
        if (!parse_digits(s, 11, 2, hour) || s[13] != ':' ||
            !parse_digits(s, 14, 2, minute) || s[16] != ':' ||
            !parse_digits(s, 17, 2, second)) {
            return false;
        }
        if (hour < 0 || hour > 23 || minute < 0 || minute > 59 || second < 0 || second > 59) {
            return false;
        }

        size_t pos = 19;
        // Optional fractional seconds (e.g. ".123456")
        if (pos < s.size() && s[pos] == '.') {
            ++pos;
            size_t frac_start = pos;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
                ++pos;
            }
            if (pos == frac_start) return false;
        }

        // Optional timezone suffix: 'Z'/'z' or '+HH:MM'/'-HH:MM'/'±HHMM'
        if (pos < s.size()) {
            const char tz = s[pos];
            if (tz == 'Z' || tz == 'z') {
                if (pos + 1 != s.size()) return false;
            } else if (tz == '+' || tz == '-') {
                const int sign = (tz == '+') ? 1 : -1;
                ++pos;
                int tz_h = 0, tz_m = 0;
                if (pos + 5 == s.size() && s[pos + 2] == ':') {
                    if (!parse_digits(s, pos, 2, tz_h) || !parse_digits(s, pos + 3, 2, tz_m)) {
                        return false;
                    }
                } else if (pos + 4 == s.size()) {
                    if (!parse_digits(s, pos, 2, tz_h) || !parse_digits(s, pos + 2, 2, tz_m)) {
                        return false;
                    }
                } else {
                    return false;
                }
                if (tz_h < 0 || tz_h > 23 || tz_m < 0 || tz_m > 59) return false;
                tz_offset_s = (int64_t) sign * ((int64_t) tz_h * 3600 + (int64_t) tz_m * 60);
            } else {
                return false;
            }
        }
    }

    const int64_t days = utc_days_from_civil((int64_t) year, (unsigned) month, (unsigned) day);
    out_epoch_s = days * 86400LL + (int64_t) hour * 3600LL + (int64_t) minute * 60LL + (int64_t) second - tz_offset_s;
    return true;
}

bool valinor_is_remote_release_newer(
    const std::string & current_commit,
    const std::string & current_date,
    const std::string & remote_commit,
    const std::string & remote_built_at) {
    const std::string rem = to_lower_hex(trim_ascii(remote_commit));
    if (rem.empty()) {
        return false;
    }
    const std::string cur = to_lower_hex(trim_ascii(current_commit));
    if (!cur.empty() && cur != "unknown" &&
        (cur == rem || rem.rfind(cur, 0) == 0 || cur.rfind(rem, 0) == 0)) {
        return false;
    }
    int64_t cur_epoch = 0;
    int64_t rem_epoch = 0;
    if (valinor_parse_utc_timestamp(current_date, cur_epoch) &&
        valinor_parse_utc_timestamp(remote_built_at, rem_epoch)) {
        if (rem_epoch <= cur_epoch) {
            return false;
        }
    }
    return true;
}

std::string valinor_platform_asset_key() {
#if defined(_WIN32)
    return "win-x64-hip";
#else
    return "linux-x64-hip";
#endif
}

std::string valinor_get_exe_path() {
#if defined(_WIN32)
    wchar_t buf[MAX_PATH * 4] = {};
    DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD) (sizeof(buf) / sizeof(buf[0])));
    if (n > 0) return to_utf8(std::wstring(buf, n));
    return "valinor-launcher.exe";
#else
    char buf[4096] = {};
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) return std::string(buf, (size_t) n);
    return "valinor-launcher";
#endif
}

std::string valinor_get_exe_dir() {
    return fs::u8path(valinor_get_exe_path()).parent_path().u8string();
}

namespace {
std::mutex               g_dir_override_mu;
std::string              g_data_dir_override;
std::string              g_config_dir_override;
std::vector<std::string> g_relaunch_args;
std::string              g_allowed_update_repo_override;
} // namespace

void valinor_set_data_dir_override(const std::string & dir) {
    std::lock_guard<std::mutex> lk(g_dir_override_mu);
    g_data_dir_override = dir;
}

void valinor_set_config_dir_override(const std::string & dir) {
    std::lock_guard<std::mutex> lk(g_dir_override_mu);
    g_config_dir_override = dir;
}

std::string valinor_get_data_dir_override() {
    std::lock_guard<std::mutex> lk(g_dir_override_mu);
    return g_data_dir_override;
}

std::string valinor_get_config_dir_override() {
    std::lock_guard<std::mutex> lk(g_dir_override_mu);
    return g_config_dir_override;
}

void valinor_set_relaunch_args(const std::vector<std::string> & args) {
    std::lock_guard<std::mutex> lk(g_dir_override_mu);
    g_relaunch_args = args;
}

std::vector<std::string> valinor_get_relaunch_args() {
    std::lock_guard<std::mutex> lk(g_dir_override_mu);
    return g_relaunch_args;
}

bool valinor_is_valid_sha256_hex(const std::string & sha) {
    const std::string s = trim_ascii(sha);
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!std::isxdigit((unsigned char) c)) return false;
    }
    return true;
}

bool valinor_is_valid_github_repo_slug(const std::string & repo) {
    const std::string s = trim_ascii(repo);
    const size_t slash = s.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 >= s.size()) return false;
    if (s.find('/', slash + 1) != std::string::npos) return false;
    const std::string owner = s.substr(0, slash);
    const std::string name  = s.substr(slash + 1);
    auto valid_part = [](const std::string & part) -> bool {
        if (part.empty() || part.size() > 100) return false;
        if (part == "." || part == "..") return false;
        for (char c : part) {
            const unsigned char uc = (unsigned char) c;
            if (!(std::isalnum(uc) || c == '.' || c == '_' || c == '-')) {
                return false;
            }
        }
        return true;
    };
    return valid_part(owner) && valid_part(name);
}

void valinor_set_allowed_update_repo_override(const std::string & repo) {
    const std::string trimmed = trim_ascii(repo);
    std::lock_guard<std::mutex> lk(g_dir_override_mu);
    if (trimmed.empty()) {
        g_allowed_update_repo_override.clear();
    } else if (valinor_is_valid_github_repo_slug(trimmed)) {
        g_allowed_update_repo_override = trimmed;
    }
}

std::string valinor_get_allowed_update_repo_override() {
    std::lock_guard<std::mutex> lk(g_dir_override_mu);
    return g_allowed_update_repo_override;
}

bool valinor_is_trusted_update_repo(const std::string & repo) {
    const std::string trimmed = trim_ascii(repo);
    if (!valinor_is_valid_github_repo_slug(trimmed)) return false;
    const std::string low = to_lower_hex(trimmed);
    if (low == "chaples55/valinor-llm") return true;
    std::lock_guard<std::mutex> lk(g_dir_override_mu);
    if (!g_allowed_update_repo_override.empty() &&
        low == to_lower_hex(g_allowed_update_repo_override)) {
        return true;
    }
    return false;
}

bool valinor_is_safe_asset_filename(const std::string & fname) {
    if (fname.empty() || fname.size() > 255) return false;
    if (fname == "." || fname == ".." || fname.find("..") != std::string::npos) return false;
    if (fname.front() == '.' || fname.back() == '.') return false;
    for (char c : fname) {
        const unsigned char uc = (unsigned char) c;
        if (!(std::isalnum(uc) || c == '.' || c == '_' || c == '-')) {
            return false;
        }
    }
    const fs::path p = fs::u8path(fname);
    if (p.has_parent_path() || p.has_root_name() || p.has_root_directory()) return false;
    return p.filename().u8string() == fname;
}

bool valinor_is_allowed_rocm_family(const std::string & gpu_family) {
    return gpu_family == "gfx103X" || gpu_family == "gfx110X" || gpu_family == "gfx120X";
}

bool valinor_escape_ps_single_quoted(const std::string & in, std::string & out) {
    out.clear();
    out.reserve(in.size() + 8);
    for (char c : in) {
        if (c == '\0' || c == '\r' || c == '\n') {
            out.clear();
            return false;
        }
        if (c == '\'') {
            out += "''";
        } else {
            out.push_back(c);
        }
    }
    return true;
}

bool valinor_build_ps_expand_archive_script(
    const std::string & archive_path,
    const std::string & dest_dir,
    std::string & script_out) {
    script_out.clear();
    if (archive_path.empty() || dest_dir.empty()) return false;
    std::string esc_arch, esc_dest;
    if (!valinor_escape_ps_single_quoted(archive_path, esc_arch) ||
        !valinor_escape_ps_single_quoted(dest_dir, esc_dest)) {
        return false;
    }
    script_out = "Expand-Archive -Force -LiteralPath '" + esc_arch + "' -DestinationPath '" + esc_dest + "'";
    return true;
}

std::string valinor_get_data_dir() {
    std::error_code ec;
    {
        std::lock_guard<std::mutex> lk(g_dir_override_mu);
        if (!g_data_dir_override.empty()) {
            fs::path d = fs::u8path(g_data_dir_override);
            fs::create_directories(d, ec);
            return d.u8string();
        }
    }
    if (const char * env_d = std::getenv("VALINOR_DATA_DIR"); env_d && env_d[0]) {
        fs::path d = fs::u8path(env_d);
        fs::create_directories(d, ec);
        return d.u8string();
    }
#if defined(_WIN32)
    wchar_t buf[MAX_PATH] = {};
    if (SUCCEEDED(SHGetFolderPathW(nullptr, CSIDL_LOCAL_APPDATA, nullptr, 0, buf))) {
        fs::path d = fs::path(buf) / L"Valinor";
        fs::create_directories(d, ec);
        return to_utf8(d.wstring());
    }
    return valinor_get_exe_dir();
#else
    if (const char * xdg = std::getenv("XDG_DATA_HOME"); xdg && xdg[0]) {
        fs::path d = fs::path(xdg) / "valinor";
        fs::create_directories(d, ec);
        return d.string();
    }
    if (const char * home = std::getenv("HOME"); home && home[0]) {
        fs::path d = fs::path(home) / ".local" / "share" / "valinor";
        fs::create_directories(d, ec);
        return d.string();
    }
    return valinor_get_exe_dir();
#endif
}

std::string valinor_get_config_dir() {
    std::error_code ec;
    {
        std::lock_guard<std::mutex> lk(g_dir_override_mu);
        if (!g_config_dir_override.empty()) {
            fs::path d = fs::u8path(g_config_dir_override);
            fs::create_directories(d, ec);
            return d.u8string();
        }
    }
    if (const char * env_c = std::getenv("VALINOR_CONFIG_DIR"); env_c && env_c[0]) {
        fs::path d = fs::u8path(env_c);
        fs::create_directories(d, ec);
        return d.u8string();
    }
#if defined(_WIN32)
    wchar_t buf[MAX_PATH] = {};
    if (SUCCEEDED(SHGetFolderPathW(nullptr, CSIDL_APPDATA, nullptr, 0, buf))) {
        fs::path d = fs::path(buf) / L"Valinor";
        fs::create_directories(d, ec);
        return to_utf8(d.wstring());
    }
    return valinor_get_exe_dir();
#else
    if (const char * xdg = std::getenv("XDG_CONFIG_HOME"); xdg && xdg[0]) {
        fs::path d = fs::path(xdg) / "valinor";
        fs::create_directories(d, ec);
        return d.string();
    }
    if (const char * home = std::getenv("HOME"); home && home[0]) {
        fs::path d = fs::path(home) / ".config" / "valinor";
        fs::create_directories(d, ec);
        return d.string();
    }
    return valinor_get_exe_dir();
#endif
}

bool valinor_can_rollback() {
    std::error_code ec;
#if defined(_WIN32)
    fs::path app_dir = fs::u8path(valinor_get_exe_dir());
    fs::path prev_dir = app_dir;
    prev_dir += L".prev";
    return fs::is_directory(prev_dir, ec) && fs::is_regular_file(prev_dir / L"valinor-launcher.exe", ec);
#else
    fs::path data = fs::path(valinor_get_data_dir());
    fs::path prev = data / "previous";
    return fs::exists(prev, ec) && fs::is_regular_file(prev / "valinor-launcher", ec);
#endif
}

ValinorUpdateInfo valinor_check_for_update(const std::string & repo) {
    ValinorUpdateInfo info;
    info.checked        = true;
    const std::string trimmed_repo = trim_ascii(repo);
    info.repo           = trimmed_repo.empty() ? "chaples55/valinor-llm" : trimmed_repo;
    info.current_commit = valinor_build_git_sha();
    info.current_date   = valinor_build_date();
    info.can_rollback   = valinor_can_rollback();

    // Defense-in-depth: refuse to fetch release metadata from untrusted repositories.
    if (!valinor_is_trusted_update_repo(info.repo)) {
        info.error = "Refusing update check: untrusted repository '" + info.repo + "' is not in the allowlist";
        return info;
    }

    // Fetch manifest.json from the latest non-prerelease versioned release.
    // Primary path uses GitHub's /releases/latest/download/ redirect (no GitHub REST API rate limit).
    // Fallback queries the GitHub Releases API if the direct redirect returned a non-manifest HTTP response.
    std::string fallback_tag;
    json m;
    bool have_manifest = false;
    std::string direct_err;
    int direct_status = 0;

    {
        std::string direct_url = "https://github.com/" + info.repo + "/releases/latest/download/manifest.json";
        auto res = valinor_http_get(direct_url, { { "Accept", "application/json" } }, 20);
        direct_status = res.status_code;
        direct_err    = res.error;
        if (res.ok) {
            try {
                json parsed = json::parse(res.body);
                if (parsed.is_object() && parsed.contains("assets")) {
                    m = std::move(parsed);
                    have_manifest = true;
                }
            } catch (...) {
                // Non-JSON response (e.g. HTML redirect when no versioned release exists yet); fall through to API check.
            }
        }
    }

    if (!have_manifest) {
        if (direct_status == 0) {
            info.error = "Update check failed: " + (direct_err.empty() ? "network error" : direct_err);
            return info;
        }
        std::string api_url = "https://api.github.com/repos/" + info.repo + "/releases/latest";
        auto api_res = valinor_http_get(api_url, { { "Accept", "application/vnd.github+json" } }, 20);
        if (!api_res.ok) {
            if (api_res.status_code == 404 || direct_status == 404) {
                info.error = "No published versioned release found yet at " + info.repo;
            } else {
                info.error = "Update check failed: " + (!direct_err.empty() ? direct_err : api_res.error);
            }
            return info;
        }
        try {
            json rel = json::parse(api_res.body);
            fallback_tag = rel.value("tag_name", "");
            if (fallback_tag.empty()) {
                info.error = "Latest release response missing tag_name";
                return info;
            }
        } catch (const std::exception & e) {
            info.error = std::string("Failed to parse GitHub release metadata: ") + e.what();
            return info;
        }

        std::string manifest_url = "https://github.com/" + info.repo + "/releases/download/" + fallback_tag + "/manifest.json";
        auto res = valinor_http_get(manifest_url, { { "Accept", "application/json" } }, 20);
        if (!res.ok) {
            if (res.status_code == 404) {
                info.error = "Release " + fallback_tag + " at " + info.repo + " does not include manifest.json";
            } else {
                info.error = "Update check failed: " + res.error;
            }
            return info;
        }
        try {
            m = json::parse(res.body);
            if (!m.is_object()) {
                info.error = "Invalid manifest.json: expected JSON object";
                return info;
            }
        } catch (const std::exception & e) {
            info.error = std::string("Invalid manifest.json: ") + e.what();
            return info;
        }
    }

    try {
        info.remote_tag          = m.value("tag", fallback_tag);
        info.remote_commit       = m.value("commit", "");
        info.remote_short_commit = m.value("short_commit", info.remote_commit.size() > 9 ? info.remote_commit.substr(0, 9) : info.remote_commit);
        info.remote_built_at     = m.value("built_at", "");
        info.notes               = m.value("notes", "");

        const std::string key = valinor_platform_asset_key();
        if (m.contains("assets") && m["assets"].is_object() && m["assets"].contains(key)) {
            const auto & a = m["assets"][key];
            info.asset_filename = a.value("filename", "");
            info.asset_url      = a.value("url", "");
            info.asset_sha256   = to_lower_hex(a.value("sha256", ""));
            info.asset_size     = a.value("size", (uint64_t) 0);
            if (!info.asset_filename.empty() && !valinor_is_safe_asset_filename(info.asset_filename)) {
                info.asset_filename.clear();
                info.asset_url.clear();
                info.error = "Invalid manifest.json: unsafe asset filename";
                return info;
            }
            if (!info.asset_url.empty() && info.asset_url.rfind("https://", 0) != 0) {
                info.asset_url.clear();
                info.error = "Invalid manifest.json: asset URL must use https://";
                return info;
            }
        } else {
            info.error = "Release manifest does not contain an asset for " + key;
            return info;
        }

        if (!info.asset_url.empty()) {
            info.update_available = valinor_is_remote_release_newer(
                info.current_commit, info.current_date,
                info.remote_commit, info.remote_built_at);
        }
    } catch (const std::exception & e) {
        info.error = std::string("Invalid manifest.json: ") + e.what();
    }
    return info;
}

bool valinor_download_and_apply_update(
    const ValinorUpdateInfo & info,
    std::function<void(const ValinorUpdateState &)> on_state,
    std::atomic<bool> * cancel_flag,
    std::function<void()> stop_server_fn,
    bool & should_exit_out,
    std::string & err_out) {

    should_exit_out = false;
    auto emit = [&](const std::string & phase, const std::string & msg, uint64_t dl = 0, uint64_t tot = 0, double spd = 0.0) {
        if (on_state) {
            on_state({ phase, msg, dl, tot, spd });
        }
    };

    if (info.asset_url.empty()) {
        err_out = "No update asset URL in manifest";
        emit("error", err_out);
        return false;
    }

    const std::string expected_sha256 = to_lower_hex(trim_ascii(info.asset_sha256));
    if (!valinor_is_valid_sha256_hex(expected_sha256)) {
        err_out = expected_sha256.empty()
            ? "Refusing update: release manifest is missing required SHA-256 checksum"
            : "Refusing update: release manifest has invalid SHA-256 checksum (expected 64 hex chars)";
        emit("error", err_out);
        return false;
    }

    const std::string eff_repo = trim_ascii(info.repo).empty() ? "chaples55/valinor-llm" : trim_ascii(info.repo);
    if (!valinor_is_trusted_update_repo(eff_repo)) {
        err_out = "Refusing update: untrusted update repository '" + eff_repo + "'";
        emit("error", err_out);
        return false;
    }

    if (info.asset_url.rfind("https://", 0) != 0) {
        err_out = "Refusing update: asset URL must use https://";
        emit("error", err_out);
        return false;
    }

    std::string fname;
    if (!info.asset_filename.empty()) {
        if (!valinor_is_safe_asset_filename(info.asset_filename)) {
            err_out = "Refusing update: unsafe asset_filename (path traversal or disallowed characters)";
            emit("error", err_out);
            return false;
        }
        fname = info.asset_filename;
    } else {
        auto sanitize_part = [](const std::string & s) {
            std::string out;
            for (char c : s) {
                const unsigned char uc = (unsigned char) c;
                if (std::isalnum(uc) || c == '_' || c == '-' || c == '.') out.push_back(c);
            }
            while (!out.empty() && out.front() == '.') out.erase(out.begin());
            while (!out.empty() && out.back() == '.') out.pop_back();
            return out;
        };
        const std::string raw_id = !info.remote_tag.empty() ? info.remote_tag : info.remote_short_commit;
        std::string safe_id = sanitize_part(raw_id);
        if (safe_id.empty()) safe_id = "latest";
        fname = valinor_platform_asset_key() + "-" + safe_id + ".archive";
        if (!valinor_is_safe_asset_filename(fname)) {
            err_out = "Refusing update: generated asset filename failed safety validation";
            emit("error", err_out);
            return false;
        }
    }

    std::error_code ec;
    fs::path updates_dir = fs::u8path(valinor_get_data_dir()) / "updates";
    fs::create_directories(updates_dir, ec);

    fs::path archive_path = updates_dir / fs::u8path(fname);
    if (archive_path.parent_path() != updates_dir) {
        err_out = "Refusing update: resolved archive path escapes updates directory";
        emit("error", err_out);
        return false;
    }

    emit("downloading", "Downloading " + fname + "...", 0, info.asset_size, 0.0);
    bool dl_ok = valinor_http_download(
        info.asset_url,
        archive_path.u8string(),
        {},
        [&](const ValinorDownloadProgress & p) {
            emit("downloading", "Downloading " + fname + "...", p.downloaded_bytes,
                 p.total_bytes > 0 ? p.total_bytes : info.asset_size, p.speed_bps);
        },
        cancel_flag,
        err_out);
    if (!dl_ok) {
        emit("error", err_out);
        return false;
    }

    // Verify SHA-256 checksum (fail-closed: never skip verification)
    emit("verifying", "Verifying SHA-256 checksum...");
    {
        std::string sha_err;
        std::string actual = valinor_sha256_file(archive_path.u8string(), sha_err);
        if (actual.empty()) {
            fs::remove(archive_path, ec);
            err_out = sha_err.empty() ? "Failed to compute SHA-256 checksum of downloaded archive" : sha_err;
            emit("error", err_out);
            return false;
        }
        if (to_lower_hex(actual) != expected_sha256) {
            fs::remove(archive_path, ec);
            err_out = "SHA-256 mismatch! Expected " + expected_sha256.substr(0, 12) + "..., got " + actual.substr(0, 12) + "...";
            emit("error", err_out);
            return false;
        }
    }

    emit("applying", "Stopping running server & applying update...");
    if (stop_server_fn) {
        stop_server_fn();
    }

#if defined(_WIN32)
    fs::path app_dir = fs::u8path(valinor_get_exe_dir());
    fs::path updater_src = app_dir / L"valinor-updater.exe";
    if (!fs::is_regular_file(updater_src, ec)) {
        err_out = "Missing valinor-updater.exe next to valinor-launcher.exe";
        emit("error", err_out);
        return false;
    }
    // Copy updater outside app_dir so app_dir can be cleanly renamed/swapped!
    fs::path updater_run = updates_dir / L"valinor-updater-run.exe";
    fs::copy_file(updater_src, updater_run, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        err_out = "Failed to stage valinor-updater.exe: " + ec.message();
        emit("error", err_out);
        return false;
    }

    DWORD pid = GetCurrentProcessId();
    std::wstring cmd = quote_win_arg(updater_run.wstring()) + L" --apply"
        + L" --wait-pid " + std::to_wstring(pid)
        + L" --app-dir " + quote_win_arg(app_dir.wstring())
        + L" --archive " + quote_win_arg(archive_path.wstring())
        + L" --relaunch " + quote_win_arg((app_dir / L"valinor-launcher.exe").wstring());
    for (const auto & ra : valinor_get_relaunch_args()) {
        cmd += L" --relaunch-arg " + quote_win_arg(to_wide(ra));
    }

    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE,
            DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP, nullptr, updates_dir.wstring().c_str(), &si, &pi)) {
        err_out = "Failed to launch valinor-updater helper (" + std::to_string(GetLastError()) + ")";
        emit("error", err_out);
        return false;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    emit("restarting", "Restarting Valinor Launcher with updated binaries...");
    should_exit_out = true;
    return true;
#else
    // Linux atomic versioned-directory + symlink swap under ~/.local/share/valinor/
    fs::path data_dir     = fs::path(valinor_get_data_dir());
    fs::path releases_dir = data_dir / "releases";
    auto sanitize_ver = [](const std::string & s) {
        std::string out;
        for (char c : s) {
            if (std::isalnum((unsigned char) c) || c == '.' || c == '_' || c == '-') out.push_back(c);
        }
        return out;
    };
    const std::string tag_part = sanitize_ver(info.remote_tag);
    const std::string sha_part = sanitize_ver(info.remote_short_commit);
    std::string ver_id;
    if (!tag_part.empty() && !sha_part.empty()) {
        ver_id = tag_part + "-" + sha_part;
    } else if (!tag_part.empty()) {
        ver_id = tag_part;
    } else if (!sha_part.empty()) {
        ver_id = sha_part;
    } else {
        ver_id = "release";
    }
    fs::path new_rel_dir  = releases_dir / ver_id;
    fs::path stage_dir    = releases_dir / (ver_id + ".staging");

    fs::remove_all(stage_dir, ec);
    fs::create_directories(stage_dir, ec);

    std::string tar_cmd = "tar -xzf " + sh_quote(archive_path.string()) + " -C " + sh_quote(stage_dir.string());
    if (std::system(tar_cmd.c_str()) != 0) {
        fs::remove_all(stage_dir, ec);
        err_out = "Failed to extract Linux release tarball";
        emit("error", err_out);
        return false;
    }

    // Handle archives with a single top-level directory or flat bin layout
    fs::path payload_root = stage_dir;
    if (!fs::is_regular_file(payload_root / "valinor-launcher", ec)) {
        for (const auto & e : fs::directory_iterator(stage_dir, ec)) {
            if (e.is_directory(ec) && fs::is_regular_file(e.path() / "valinor-launcher", ec)) {
                payload_root = e.path();
                break;
            }
        }
    }
    auto is_nonempty_bin = [](const fs::path & p) {
        std::error_code fec;
        return fs::is_regular_file(p, fec) && fs::file_size(p, fec) > 0;
    };
    const bool has_launcher      = is_nonempty_bin(payload_root / "valinor-launcher");
    const bool has_native_server = is_nonempty_bin(payload_root / "valinor-server");
    const bool has_classic_srv   = is_nonempty_bin(payload_root / "llama-server");
    const bool cur_had_native    = is_nonempty_bin(fs::path(valinor_get_exe_dir()) / "valinor-server");
    if (!has_launcher || (!has_native_server && !has_classic_srv) || (cur_had_native && !has_native_server)) {
        fs::remove_all(stage_dir, ec);
        err_out = !has_launcher
            ? "Extracted update archive is missing valinor-launcher"
            : ((!has_native_server && !has_classic_srv)
                ? "Extracted update archive is missing server binary (valinor-server / llama-server)"
                : "Extracted update archive is missing valinor-server required for Native bundle");
        emit("error", err_out);
        return false;
    }

    fs::remove_all(new_rel_dir, ec);
    if (payload_root != stage_dir) {
        fs::rename(payload_root, new_rel_dir, ec);
        fs::remove_all(stage_dir, ec);
    } else {
        fs::rename(stage_dir, new_rel_dir, ec);
    }
    if (ec) {
        err_out = "Failed to move release directory into place: " + ec.message();
        emit("error", err_out);
        return false;
    }

    // Ensure executable permissions
    chmod((new_rel_dir / "valinor-launcher").c_str(), 0755);
    if (fs::exists(new_rel_dir / "llama-server", ec)) {
        chmod((new_rel_dir / "llama-server").c_str(), 0755);
    }
    if (fs::exists(new_rel_dir / "valinor-server", ec)) {
        chmod((new_rel_dir / "valinor-server").c_str(), 0755);
    }
    if (fs::exists(new_rel_dir / "valinor-engine", ec)) {
        chmod((new_rel_dir / "valinor-engine").c_str(), 0755);
    }
    if (fs::exists(new_rel_dir / "valinor-memd", ec)) {
        chmod((new_rel_dir / "valinor-memd").c_str(), 0755);
    }

    // Record current -> previous before atomically flipping current
    fs::path cur_link  = data_dir / "current";
    fs::path prev_link = data_dir / "previous";
    if (fs::is_symlink(cur_link, ec)) {
        fs::path old_target = fs::read_symlink(cur_link, ec);
        if (!old_target.empty() && old_target != new_rel_dir) {
            fs::path prev_tmp = data_dir / ".previous.tmp";
            fs::remove(prev_tmp, ec);
            fs::create_directory_symlink(old_target, prev_tmp, ec);
            fs::rename(prev_tmp, prev_link, ec);
        }
    } else {
        // Running from a non-symlinked dir; record our current exe dir as previous
        fs::path prev_tmp = data_dir / ".previous.tmp";
        fs::remove(prev_tmp, ec);
        fs::create_directory_symlink(fs::path(valinor_get_exe_dir()), prev_tmp, ec);
        fs::rename(prev_tmp, prev_link, ec);
    }

    fs::path cur_tmp = data_dir / ".current.tmp";
    fs::remove(cur_tmp, ec);
    fs::create_directory_symlink(new_rel_dir, cur_tmp, ec);
    fs::rename(cur_tmp, cur_link, ec);
    if (ec) {
        err_out = "Failed to atomically swap current symlink: " + ec.message();
        emit("error", err_out);
        return false;
    }

    fs::remove(archive_path, ec);
    const std::string disp_ver = !info.remote_tag.empty() ? info.remote_tag : ver_id;
    emit("restarting", "Updated to " + disp_ver + ". Relaunching...");

    // Spawn new launcher detached (preserving headless / UI bind flags) and exit cleanly
    std::string new_exe = (cur_link / "valinor-launcher").string();
    const std::vector<std::string> rargs = valinor_get_relaunch_args();
    pid_t pid = fork();
    if (pid == 0) {
        setsid();
        usleep(350000);
        std::vector<char *> argv;
        argv.reserve(rargs.size() + 2);
        argv.push_back(const_cast<char *>(new_exe.c_str()));
        for (const auto & a : rargs) {
            argv.push_back(const_cast<char *>(a.c_str()));
        }
        argv.push_back(nullptr);
        execv(new_exe.c_str(), argv.data());
        _exit(127);
    }
    should_exit_out = true;
    return true;
#endif
}

bool valinor_trigger_rollback(
    std::function<void()> stop_server_fn,
    bool & should_exit_out,
    std::string & err_out) {

    should_exit_out = false;
    if (!valinor_can_rollback()) {
        err_out = "No previous Valinor version available to roll back to.";
        return false;
    }
    if (stop_server_fn) {
        stop_server_fn();
    }

    std::error_code ec;
#if defined(_WIN32)
    fs::path app_dir     = fs::u8path(valinor_get_exe_dir());
    fs::path updates_dir = fs::u8path(valinor_get_data_dir()) / "updates";
    fs::create_directories(updates_dir, ec);
    fs::path updater_src = app_dir / L"valinor-updater.exe";
    fs::path updater_run = updates_dir / L"valinor-updater-run.exe";
    fs::copy_file(updater_src, updater_run, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        err_out = "Failed to stage valinor-updater.exe for rollback: " + ec.message();
        return false;
    }
    DWORD pid = GetCurrentProcessId();
    std::wstring cmd = quote_win_arg(updater_run.wstring()) + L" --rollback"
        + L" --wait-pid " + std::to_wstring(pid)
        + L" --app-dir " + quote_win_arg(app_dir.wstring())
        + L" --relaunch " + quote_win_arg((app_dir / L"valinor-launcher.exe").wstring());
    for (const auto & ra : valinor_get_relaunch_args()) {
        cmd += L" --relaunch-arg " + quote_win_arg(to_wide(ra));
    }

    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE,
            DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP, nullptr, updates_dir.wstring().c_str(), &si, &pi)) {
        err_out = "Failed to launch rollback helper";
        return false;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    should_exit_out = true;
    return true;
#else
    fs::path data_dir  = fs::path(valinor_get_data_dir());
    fs::path cur_link  = data_dir / "current";
    fs::path prev_link = data_dir / "previous";
    fs::path prev_tgt  = fs::read_symlink(prev_link, ec);
    if (prev_tgt.empty() || !fs::is_regular_file(prev_tgt / "valinor-launcher", ec)) {
        err_out = "Previous release target is invalid";
        return false;
    }
    fs::path old_cur = fs::is_symlink(cur_link, ec) ? fs::read_symlink(cur_link, ec) : fs::path{};

    fs::path cur_tmp = data_dir / ".current.tmp";
    fs::remove(cur_tmp, ec);
    fs::create_directory_symlink(prev_tgt, cur_tmp, ec);
    fs::rename(cur_tmp, cur_link, ec);

    if (!old_cur.empty() && old_cur != prev_tgt) {
        fs::path prev_tmp = data_dir / ".previous.tmp";
        fs::remove(prev_tmp, ec);
        fs::create_directory_symlink(old_cur, prev_tmp, ec);
        fs::rename(prev_tmp, prev_link, ec);
    }

    std::string exe = (cur_link / "valinor-launcher").string();
    const std::vector<std::string> rargs = valinor_get_relaunch_args();
    pid_t pid = fork();
    if (pid == 0) {
        setsid();
        usleep(350000);
        std::vector<char *> argv;
        argv.reserve(rargs.size() + 2);
        argv.push_back(const_cast<char *>(exe.c_str()));
        for (const auto & a : rargs) {
            argv.push_back(const_cast<char *>(a.c_str()));
        }
        argv.push_back(nullptr);
        execv(exe.c_str(), argv.data());
        _exit(127);
    }
    should_exit_out = true;
    return true;
#endif
}

std::string valinor_therock_tarball_url(const std::string & gpu_family) {
    std::string fam = gpu_family;
    if (fam != "gfx103X" && fam != "gfx110X" && fam != "gfx120X") {
        fam = "gfx110X";
    }
#if defined(_WIN32)
    return "https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-" + fam + "-all-10.2.0.tar.gz";
#else
    return "https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-" + fam + "-all-10.2.0.tar.gz";
#endif
}

bool valinor_download_and_extract_therock(
    const std::string & gpu_family,
    const std::string & target_dir,
    std::function<void(const ValinorUpdateState &)> on_state,
    std::atomic<bool> * cancel_flag,
    std::string & installed_rocm_dir_out,
    std::string & err_out) {

    auto emit = [&](const std::string & phase, const std::string & msg, uint64_t dl = 0, uint64_t tot = 0, double spd = 0.0) {
        if (on_state) on_state({ phase, msg, dl, tot, spd });
    };

    if (!valinor_is_allowed_rocm_family(gpu_family)) {
        err_out = "Refusing ROCm download: invalid gpu_family (expected gfx103X, gfx110X, or gfx120X)";
        emit("error", err_out);
        return false;
    }
    // Always construct URL and local tarball filename strictly from the canonical allowlisted token.
    const std::string fam =
        (gpu_family == "gfx103X") ? "gfx103X" :
        (gpu_family == "gfx120X") ? "gfx120X" : "gfx110X";

    const std::string url = valinor_therock_tarball_url(fam);
    std::error_code ec;
    fs::path dst_root = target_dir.empty()
        ? (fs::u8path(valinor_get_data_dir()) / "rocm-10.2")
        : fs::u8path(target_dir);
    fs::path dl_dir = fs::u8path(valinor_get_data_dir()) / "updates";
    fs::create_directories(dl_dir, ec);
    fs::create_directories(dst_root, ec);

    fs::path tarball = dl_dir / ("therock-" + fam + "-10.2.0.tar.gz");
    emit("downloading", "Downloading AMD ROCm 10.2 (" + fam + ")...");
    bool ok = valinor_http_download(
        url,
        tarball.u8string(),
        {},
        [&](const ValinorDownloadProgress & p) {
            emit("downloading", "Downloading AMD ROCm 10.2 (" + fam + ")...", p.downloaded_bytes, p.total_bytes, p.speed_bps);
        },
        cancel_flag,
        err_out);
    if (!ok) {
        emit("error", err_out);
        return false;
    }

    emit("applying", "Extracting AMD ROCm 10.2 runtime (this may take 1-2 minutes)...");
#if defined(_WIN32)
    // Windows 10/11 includes bsdtar (tar.exe) natively
    std::wstring cmd = L"tar.exe -xzf " + quote_win_arg(tarball.wstring()) + L" -C " + quote_win_arg(dst_root.wstring());
    int rc = run_hidden_command_win(cmd);
    if (rc != 0) {
        err_out = "tar.exe extraction failed (exit code " + std::to_string(rc) + ")";
        emit("error", err_out);
        return false;
    }
#else
    std::string cmd = "tar -xzf " + sh_quote(tarball.string()) + " -C " + sh_quote(dst_root.string());
    int rc = std::system(cmd.c_str());
    if (rc != 0) {
        err_out = "tar extraction failed (exit code " + std::to_string(rc) + ")";
        emit("error", err_out);
        return false;
    }
#endif

    fs::remove(tarball, ec);
    installed_rocm_dir_out = dst_root.u8string();
    emit("done", "AMD ROCm 10.2 installed to " + installed_rocm_dir_out);
    return true;
}

json valinor_update_info_to_json(const ValinorUpdateInfo & info) {
    return json {
        { "checked",             info.checked },
        { "update_available",    info.update_available },
        { "repo",                info.repo },
        { "current_commit",      info.current_commit },
        { "current_short_commit", info.current_commit.size() > 9 ? info.current_commit.substr(0, 9) : info.current_commit },
        { "current_date",        info.current_date },
        { "remote_tag",          info.remote_tag },
        { "remote_commit",       info.remote_commit },
        { "remote_short_commit", info.remote_short_commit },
        { "remote_built_at",     info.remote_built_at },
        { "notes",               info.notes },
        { "asset_filename",      info.asset_filename },
        { "asset_url",           info.asset_url },
        { "asset_sha256",        info.asset_sha256 },
        { "asset_size",          info.asset_size },
        { "can_rollback",        info.can_rollback },
        { "error",               info.error },
    };
}

json valinor_update_state_to_json(const ValinorUpdateState & st) {
    return json {
        { "phase",            st.phase },
        { "message",          st.message },
        { "downloaded_bytes", st.downloaded_bytes },
        { "total_bytes",      st.total_bytes },
        { "speed_bps",        st.speed_bps },
    };
}
