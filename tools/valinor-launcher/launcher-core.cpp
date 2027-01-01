#include "launcher-core.h"
#include "http-client.h"
#include "valinor-kv-estimate.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#include <psapi.h>
#include <shlobj.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

static constexpr size_t MAX_LOG_LINES    = 2000;
static constexpr size_t MAX_HIST_SAMPLES = 90;

static std::string to_lower_copy(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

static std::string trim_copy(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

static std::string current_hhmmss() {
    std::time_t now = std::time(nullptr);
    std::tm tm_val = {};
#if defined(_WIN32)
    localtime_s(&tm_val, &now);
#else
    localtime_r(&now, &tm_val);
#endif
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tm_val.tm_hour, tm_val.tm_min, tm_val.tm_sec);
    return buf;
}

static std::string current_datetime_str() {
    std::time_t now = std::time(nullptr);
    std::tm tm_val = {};
#if defined(_WIN32)
    localtime_s(&tm_val, &now);
#else
    localtime_r(&now, &tm_val);
#endif
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d",
        tm_val.tm_year + 1900, tm_val.tm_mon + 1, tm_val.tm_mday, tm_val.tm_hour, tm_val.tm_min);
    return buf;
}

static std::string format_epoch_hhmmss(double epoch_s) {
    if (!std::isfinite(epoch_s) || epoch_s <= 0.0) {
        return current_hhmmss();
    }
    std::time_t tt = static_cast<std::time_t>(epoch_s);
    std::tm tm_val = {};
#if defined(_WIN32)
    if (localtime_s(&tm_val, &tt) != 0) return current_hhmmss();
#else
    if (!localtime_r(&tt, &tm_val)) return current_hhmmss();
#endif
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tm_val.tm_hour, tm_val.tm_min, tm_val.tm_sec);
    return buf;
}

static double json_num(const json & j, const char * k, double def = 0.0) {
    if (!j.is_object() || !j.contains(k) || !j[k].is_number()) return def;
    const double v = j[k].get<double>();
    return std::isfinite(v) ? v : def;
}

static int json_int(const json & j, const char * k, int def = 0) {
    if (!j.is_object() || !j.contains(k)) return def;
    if (j[k].is_number_integer()) return j[k].get<int>();
    if (j[k].is_number()) {
        const double v = j[k].get<double>();
        return std::isfinite(v) ? static_cast<int>(std::llround(v)) : def;
    }
    return def;
}

static uint64_t json_u64(const json & j, const char * k, uint64_t def = 0) {
    if (!j.is_object() || !j.contains(k)) return def;
    if (j[k].is_number_unsigned()) return j[k].get<uint64_t>();
    if (j[k].is_number_integer()) {
        const int64_t v = j[k].get<int64_t>();
        return v > 0 ? static_cast<uint64_t>(v) : def;
    }
    if (j[k].is_number()) {
        const double v = j[k].get<double>();
        return (std::isfinite(v) && v > 0.0) ? static_cast<uint64_t>(std::llround(v)) : def;
    }
    return def;
}

static bool json_bool(const json & j, const char * k, bool def = false) {
    if (!j.is_object() || !j.contains(k) || !j[k].is_boolean()) return def;
    return j[k].get<bool>();
}

static std::string json_str(const json & j, const char * k, const std::string & def = "") {
    if (!j.is_object() || !j.contains(k) || !j[k].is_string()) return def;
    return j[k].get<std::string>();
}

static int parse_task_id_json(const json & j, const char * k) {
    if (!j.is_object() || !j.contains(k)) return -1;
    if (j[k].is_number_integer()) return j[k].get<int>();
    if (j[k].is_string()) {
        const std::string s = j[k].get<std::string>();
        // Extract trailing digits if formatted like "req-12" or plain "12"
        size_t p = s.size();
        while (p > 0 && std::isdigit((unsigned char) s[p - 1])) --p;
        if (p < s.size()) {
            return std::atoi(s.c_str() + p);
        }
    }
    return -1;
}

static std::string format_gib_1(uint64_t mib) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f GiB", (double) mib / 1024.0);
    return buf;
}

static std::string format_vram_breakdown_summary(const ValinorVramEstimate & est) {
    std::ostringstream oss;
    oss << "Weights " << format_gib_1(est.weights_mib)
        << " · KV " << format_gib_1(est.kv_mib) << (est.kv_host_sparse ? " (host)" : "")
        << " · Scratch " << format_gib_1(est.scratch_mib);
    if (est.dynamic_mib > 0) {
        oss << " · Draft/Pool " << format_gib_1(est.dynamic_mib);
    }
    if (est.has_mmproj) {
        if (est.vision_mib == 0 && est.mmproj_lazy_gpu) {
            oss << " · Vision 0.0 GiB (lazy)";
        } else {
            oss << " · Vision " << format_gib_1(est.vision_mib);
        }
    }
    if (est.lora_mib > 0) {
        oss << " · LoRA " << format_gib_1(est.lora_mib);
    }
    if (est.host_stream_ffn_layers > 0) {
        oss << " · " << est.host_stream_ffn_layers
            << (est.host_stream_ffn_layers == 1 ? " layer host-streamed" : " layers host-streamed");
    } else if (est.host_embed) {
        oss << " · Host embed";
    }
    return oss.str();
}

static void fill_secure_random(unsigned char * buf, size_t len) {
    bool ok = false;
#if defined(_WIN32)
    ok = (BCryptGenRandom(nullptr, buf, (ULONG) len, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0);
#else
    std::ifstream urand("/dev/urandom", std::ios::binary);
    if (urand) {
        urand.read(reinterpret_cast<char *>(buf), (std::streamsize) len);
        ok = (urand.gcount() == (std::streamsize) len);
    }
#endif
    if (!ok) {
        std::random_device rd;
        for (size_t i = 0; i < len; ++i) {
            buf[i] = (unsigned char) (rd() & 0xFF);
        }
    }
}

static std::string generate_random_api_key() {
    static constexpr char kAlpha[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    static constexpr size_t kAlphaLen = sizeof(kAlpha) - 1; // 62
    static constexpr size_t kKeyChars = 36;

    std::string out = "val_";
    out.reserve(4 + kKeyChars);
    unsigned char buf[64];
    while (out.size() < 4 + kKeyChars) {
        fill_secure_random(buf, sizeof(buf));
        for (size_t i = 0; i < sizeof(buf) && out.size() < 4 + kKeyChars; ++i) {
            if (buf[i] < 248) { // 62 * 4 = 248 (unbiased)
                out.push_back(kAlpha[buf[i] % kAlphaLen]);
            }
        }
    }
    return out;
}

static std::string generate_api_key_id() {
    static constexpr char kHex[] = "0123456789abcdef";
    unsigned char raw[8];
    fill_secure_random(raw, sizeof(raw));
    std::string out = "k_";
    out.reserve(18);
    for (unsigned char b : raw) {
        out.push_back(kHex[(b >> 4) & 0xF]);
        out.push_back(kHex[b & 0xF]);
    }
    return out;
}

static std::string mask_api_key(const std::string & key) {
    if (key.size() >= 12) {
        return key.substr(0, 4) + "\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2" + key.substr(key.size() - 4);
    }
    if (key.size() >= 6) {
        return "\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2" + key.substr(key.size() - 2);
    }
    return "\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2";
}

static bool write_file_atomic_private(const fs::path & dst, const std::string & content) {
    std::error_code ec;
    if (!dst.parent_path().empty()) {
        fs::create_directories(dst.parent_path(), ec);
    }
    fs::path tmp = dst;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return false;
        ofs.write(content.data(), (std::streamsize) content.size());
        ofs.flush();
        if (!ofs.good()) return false;
    }
#if defined(_WIN32)
    if (!MoveFileExW(tmp.wstring().c_str(), dst.wstring().c_str(), MOVEFILE_REPLACE_EXISTING)) {
        fs::remove(tmp, ec);
        return false;
    }
#else
    ::chmod(tmp.c_str(), 0600);
    fs::rename(tmp, dst, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return false;
    }
    ::chmod(dst.c_str(), 0600);
#endif
    return true;
}

static bool validate_api_key_fields(
    const std::string & raw_name,
    const std::string & raw_key,
    const std::vector<ApiKeyEntry> & existing,
    const std::string & ignore_id,
    std::string & err_out) {
    const std::string name = trim_copy(raw_name);
    const std::string key  = trim_copy(raw_key);
    if (name.empty()) {
        err_out = "Please enter a friendly name (e.g., \"Alice - Laptop\" or \"Home Assistant\").";
        return false;
    }
    if (name.size() > 120) {
        err_out = "Friendly name must be 120 characters or fewer.";
        return false;
    }
    if (name.find('\r') != std::string::npos || name.find('\n') != std::string::npos) {
        err_out = "Friendly name cannot contain line breaks.";
        return false;
    }
    if (key.empty()) {
        err_out = "API key cannot be empty.";
        return false;
    }
    if (key.find('\r') != std::string::npos || key.find('\n') != std::string::npos) {
        err_out = "API key cannot contain line breaks.";
        return false;
    }
    if (key[0] == '#') {
        err_out = "API key cannot start with '#' (reserved for comments in --api-key-file).";
        return false;
    }
    for (const auto & e : existing) {
        if (!ignore_id.empty() && e.id == ignore_id) continue;
        if (e.key == key) {
            err_out = "That API key already exists (assigned to \"" + e.name + "\").";
            return false;
        }
    }
    return true;
}

static void load_api_keys_from_file(const fs::path & json_path, bool & require_auth, std::vector<ApiKeyEntry> & keys) {
    require_auth = false;
    keys.clear();
    std::ifstream ifs(json_path);
    if (!ifs.is_open()) return;
    try {
        json root = json::parse(ifs);
        if (!root.is_object()) return;
        require_auth = root.value("require_auth", false);
        if (root.contains("keys") && root["keys"].is_array()) {
            for (const auto & item : root["keys"]) {
                if (!item.is_object()) continue;
                ApiKeyEntry e;
                e.id         = trim_copy(item.value("id", ""));
                e.name       = trim_copy(item.value("name", ""));
                e.key        = trim_copy(item.value("key", ""));
                e.enabled    = item.value("enabled", true);
                e.created_at = trim_copy(item.value("created_at", ""));
                if (e.key.empty() || e.key[0] == '#') continue;
                if (e.id.empty()) e.id = generate_api_key_id();
                if (e.name.empty()) e.name = "Key " + std::to_string(keys.size() + 1);
                keys.push_back(std::move(e));
            }
        }
    } catch (...) {
    }
}

static bool save_api_keys_to_file(const fs::path & json_path, bool require_auth, const std::vector<ApiKeyEntry> & keys) {
    json arr = json::array();
    for (const auto & e : keys) {
        arr.push_back({
            { "id",         e.id },
            { "name",       e.name },
            { "key",        e.key },
            { "enabled",    e.enabled },
            { "created_at", e.created_at },
        });
    }
    json root = {
        { "schema",       1 },
        { "require_auth", require_auth },
        { "keys",         arr },
    };
    return write_file_atomic_private(json_path, root.dump(2) + "\n");
}

static bool sync_active_api_key_file_to_path(const fs::path & active_path, bool require_auth, const std::vector<ApiKeyEntry> & keys) {
    size_t active_cnt = 0;
    for (const auto & e : keys) {
        if (e.enabled && !e.key.empty() && e.key[0] != '#') ++active_cnt;
    }
    std::ostringstream oss;
    if (!require_auth || active_cnt == 0) {
        oss << "# Valinor Managed API Keys (open access - authentication disabled)\n";
        return write_file_atomic_private(active_path, oss.str());
    }
    oss << "# Valinor Managed API Keys (auto-generated by valinor-launcher)\n";
    for (const auto & e : keys) {
        if (!e.enabled || e.key.empty() || e.key[0] == '#') continue;
        std::string safe_name = e.name;
        for (char & ch : safe_name) {
            if (ch == '\r' || ch == '\n') ch = ' ';
        }
        oss << "# " << safe_name << "\n";
        oss << e.key << "\n";
    }
    return write_file_atomic_private(active_path, oss.str());
}

static fs::path get_api_keys_json_path() {
    return fs::u8path(valinor_get_config_dir()) / "api-keys.json";
}

static fs::path get_active_api_key_file_path() {
    return fs::u8path(valinor_get_config_dir()) / "api-keys.active.txt";
}

static std::string quote_cli_arg(const std::string & arg) {
    if (arg.empty()) return "\"\"";
    if (arg.find_first_of(" \t\"") == std::string::npos) return arg;
    std::string out = "\"";
    for (char c : arg) {
        if (c == '"') out += "\\\"";
        else out += c;
    }
    out += "\"";
    return out;
}

static void split_extra_args(const std::string & raw, std::vector<std::string> & out) {
    std::string cur;
    bool in_quote = false;
    for (size_t i = 0; i < raw.size(); ++i) {
        char c = raw[i];
        if (c == '"') {
            in_quote = !in_quote;
        } else if (!in_quote && (c == ' ' || c == '\t')) {
            if (!cur.empty()) {
                out.push_back(cur);
                cur.clear();
            }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(cur);
}

static std::string sanitize_profile_filename(const std::string & name) {
    std::string t = trim_copy(name);
    std::string out;
    out.reserve(t.size());
    for (unsigned char ch : t) {
        if (ch < 32 || ch == '<' || ch == '>' || ch == ':' || ch == '"' ||
            ch == '/' || ch == '\\' || ch == '|' || ch == '?' || ch == '*') {
            out.push_back('_');
        } else {
            out.push_back((char) ch);
        }
    }
    while (!out.empty() && (out.back() == ' ' || out.back() == '.')) out.pop_back();
    return out.empty() ? "profile" : out;
}

static std::string normalize_kv_type(const std::string & raw, const std::string & fallback) {
    const std::string low = to_lower_copy(trim_copy(raw));
    if (low == "auto") return "auto";
    if (low == "f16" || low == "fp16") return "f16";
    if (low == "q8" || low == "q8_0") return "q8_0";
    if (low == "q6" || low == "q6_0" || low == "q6_k") return "q6_0";
    if (low == "q4" || low == "q4_0") return "q4_0";
    return fallback;
}

static void parse_legacy_kv_preset(const std::string & preset, std::string & out_k, std::string & out_v) {
    const std::string trimmed = trim_copy(preset);
    const std::string low     = to_lower_copy(trimmed);
    if (low.empty()) return;
    if (low == "auto") {
        out_k = "auto";
        out_v = "auto";
        return;
    }
    const size_t slash = trimmed.find('/');
    if (slash != std::string::npos) {
        out_k = normalize_kv_type(trimmed.substr(0, slash), out_k);
        out_v = normalize_kv_type(trimmed.substr(slash + 1), out_v);
        return;
    }
    const std::string single = normalize_kv_type(trimmed, "");
    if (!single.empty()) {
        out_k = single;
        out_v = single;
    }
}

static void sync_kv_preset_from_types(LauncherConfig & c) {
    c.kv_type_k = normalize_kv_type(c.kv_type_k, "q8_0");
    c.kv_type_v = normalize_kv_type(c.kv_type_v, "q4_0");
    c.kv_preset = c.kv_type_k + " / " + c.kv_type_v;
}

static std::string kv_type_to_native_flag(const std::string & t) {
    const std::string n = normalize_kv_type(t, "auto");
    if (n == "f16")  return "f16";
    if (n == "q8_0") return "q8";
    if (n == "q6_0") return "q6";
    if (n == "q4_0") return "q4";
    return "";
}

static std::string kv_type_to_classic_flag(const std::string & t) {
    const std::string n = normalize_kv_type(t, "auto");
    if (n == "f16")  return "f16";
    if (n == "q8_0") return "q8_0";
    if (n == "q6_0") return "q8_0"; // Classic llama-server lacks q6_0 KV; fall back cleanly to q8_0
    if (n == "q4_0") return "q4_0";
    return "";
}

static double kv_type_bytes_per_elem(const std::string & t, bool auto_is_q8, bool native_engine) {
    const std::string n = normalize_kv_type(t, "auto");
    if (n == "f16")  return 2.0;
    if (n == "q8_0") return VALINOR_KV_BPE_Q8_0;
    if (n == "q6_0") return native_engine ? 0.875 : VALINOR_KV_BPE_Q8_0; // Classic falls back to q8_0 (kv_type_to_classic_flag)
    if (n == "q4_0") return VALINOR_KV_BPE_Q4_0;
    return auto_is_q8 ? VALINOR_KV_BPE_Q8_0 : VALINOR_KV_BPE_Q4_0;
}

static void apply_vram_ram_baseline_defaults(LauncherConfig & cfg, uint64_t vram_total_mib, uint64_t vram_free_mib, uint64_t ram_avail_mib) {
    cfg.n_gpu_layers = 99;
    cfg.kv_type_k    = "q8_0";
    cfg.kv_type_v    = "q4_0";
    sync_kv_preset_from_types(cfg);
    if (vram_total_mib >= 22000 && vram_free_mib >= 16000) {
        cfg.n_ctx = 131072; cfg.n_batch = 8192; cfg.n_ubatch = 8192;
    } else if (vram_total_mib >= 15000 && vram_free_mib >= 10000) {
        cfg.n_ctx = 65536; cfg.n_batch = 8192; cfg.n_ubatch = 8192;
    } else if (vram_total_mib >= 10000 && vram_free_mib >= 7000) {
        cfg.n_ctx = 32768; cfg.n_batch = 4096; cfg.n_ubatch = 4096;
    } else {
        cfg.n_ctx = 16384; cfg.n_batch = 2048; cfg.n_ubatch = 2048;
    }

    if (ram_avail_mib >= 80000)      cfg.cache_ram = 16384;
    else if (ram_avail_mib >= 48000) cfg.cache_ram = 8192;
    else if (ram_avail_mib >= 24000) cfg.cache_ram = 4096;
    else if (ram_avail_mib >= 12000) cfg.cache_ram = 1024;
    else                             cfg.cache_ram = 0;
}

static std::string discover_default_draft_vocab(
    const valinor_plan & plan,
    const std::string & model_path,
    const std::string & draft_path) {
    if (!plan.spec_vocab_path.empty()) return plan.spec_vocab_path;
    if (draft_path.empty()) return "";
    const bool is_dflash = (plan.model.draft_kind == VALINOR_DRAFT_DFLASH2 ||
                            plan.model.draft_kind == VALINOR_DRAFT_DSPINE);
    if (!is_dflash) return "";

    const char * fname = nullptr;
    if (plan.model.arch == "nemochonk")     fname = "nemochonk-en65k.bin";
    else if (plan.model.arch == "qwen4exp") fname = "en-fr.bin";
    else return "";

    std::error_code ec;
    std::vector<fs::path> search_dirs;
    search_dirs.push_back(fs::u8path(draft_path).parent_path());
    if (!model_path.empty()) search_dirs.push_back(fs::u8path(model_path).parent_path());
    fs::path p = fs::u8path(valinor_get_exe_dir());
    for (int depth = 0; depth < 4 && !p.empty(); ++depth) {
        search_dirs.push_back(p / "data" / "draft-vocab");
        search_dirs.push_back(p / "draft-vocab");
        p = p.parent_path();
    }
    for (const auto & dir : search_dirs) {
        fs::path cand = dir / fname;
        if (fs::is_regular_file(cand, ec)) return cand.u8string();
    }
    return "";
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

static std::wstring read_reg_env_str(HKEY root, const wchar_t * subkey, const wchar_t * name) {
    wchar_t buf[MAX_PATH * 4] = {};
    DWORD sz = sizeof(buf);
    DWORD type = 0;
    if (RegGetValueW(root, subkey, name, RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ, &type, buf, &sz) == ERROR_SUCCESS && buf[0]) {
        return buf;
    }
    return L"";
}

static std::vector<std::wstring> setup_win_rocm_paths(const std::string & custom_rocm_dir, bool include_auto) {
    std::vector<std::wstring> candidates;
    std::error_code ec;

    auto add_rocm_root = [&](const fs::path & root) {
        if (root.empty()) return;
        candidates.push_back((root / L"bin").wstring());
        candidates.push_back(root.wstring());
        const fs::path parent = root.parent_path();
        if (!parent.empty()) {
            candidates.push_back((parent / L"_rocm_sdk_core" / L"bin").wstring());
            candidates.push_back((parent / L"_rocm_sdk_devel" / L"bin").wstring());
            candidates.push_back((parent / L"_rocm_sdk_libraries" / L"bin").wstring());
            if (_wcsicmp(root.filename().c_str(), L"bin") == 0) {
                const fs::path grand = parent.parent_path();
                if (!grand.empty()) {
                    candidates.push_back((grand / L"_rocm_sdk_core" / L"bin").wstring());
                    candidates.push_back((grand / L"_rocm_sdk_devel" / L"bin").wstring());
                    candidates.push_back((grand / L"_rocm_sdk_libraries" / L"bin").wstring());
                }
            }
        }
    };

    if (!custom_rocm_dir.empty()) {
        add_rocm_root(fs::u8path(custom_rocm_dir));
    }

    candidates.push_back(fs::u8path(valinor_get_exe_dir()).wstring());

    if (include_auto) {
        // Managed TheRock 10.2 auto-install location
        add_rocm_root(fs::u8path(valinor_get_data_dir()) / L"rocm-10.2");
        add_rocm_root(fs::u8path(valinor_get_data_dir()) / L"rocm");
        // Read-only fallback to default user LocalAppData when data-dir is overridden (e.g. --self-test-live)
        if (!valinor_get_data_dir_override().empty()) {
            wchar_t local_buf[MAX_PATH] = {};
            if (SUCCEEDED(SHGetFolderPathW(nullptr, CSIDL_LOCAL_APPDATA, nullptr, 0, local_buf))) {
                add_rocm_root(fs::path(local_buf) / L"Valinor" / L"rocm-10.2");
                add_rocm_root(fs::path(local_buf) / L"Valinor" / L"rocm");
            }
        }

        for (const wchar_t * env_name : { L"ROCM_PATH", L"HIP_PATH" }) {
            wchar_t buf[MAX_PATH * 2] = {};
            DWORD n = GetEnvironmentVariableW(env_name, buf, (DWORD) (sizeof(buf) / sizeof(buf[0])));
            if (n > 0 && n < MAX_PATH * 2) add_rocm_root(fs::path(buf));
            auto sys_v = read_reg_env_str(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment", env_name);
            if (!sys_v.empty()) add_rocm_root(fs::path(sys_v));
            auto usr_v = read_reg_env_str(HKEY_CURRENT_USER, L"Environment", env_name);
            if (!usr_v.empty()) add_rocm_root(fs::path(usr_v));
        }

        fs::path amd_rocm(L"C:\\Program Files\\AMD\\ROCm");
        if (fs::is_directory(amd_rocm, ec)) {
            std::vector<fs::path> versions;
            for (const auto & e : fs::directory_iterator(amd_rocm, ec)) {
                if (e.is_directory(ec)) versions.push_back(e.path());
            }
            std::sort(versions.rbegin(), versions.rend());
            for (const auto & v : versions) add_rocm_root(v);
        }

#ifdef VALINOR_ROCM_HINT_ROOT
        if (VALINOR_ROCM_HINT_ROOT[0] != '\0') {
            add_rocm_root(fs::u8path(VALINOR_ROCM_HINT_ROOT));
        }
#endif
    }

    std::vector<std::wstring> added;
    for (const auto & c : candidates) {
        if (c.empty() || !fs::is_directory(c, ec)) continue;
        std::wstring norm = fs::weakly_canonical(c, ec).wstring();
        if (norm.empty()) norm = c;
        bool dup = false;
        for (const auto & a : added) {
            if (_wcsicmp(a.c_str(), norm.c_str()) == 0) { dup = true; break; }
        }
        if (!dup) added.push_back(norm);
    }

    if (!added.empty()) {
        std::wstring prefix;
        for (const auto & d : added) { prefix += d; prefix += L";"; }
        DWORD need = GetEnvironmentVariableW(L"PATH", nullptr, 0);
        std::wstring cur;
        if (need > 0) {
            cur.resize(need);
            DWORD got = GetEnvironmentVariableW(L"PATH", cur.data(), need);
            cur.resize(got);
        }
        std::wstring next = prefix + cur;
        SetEnvironmentVariableW(L"PATH", next.c_str());
    }
    return added;
}
#endif

static bool run_capture_process(
    const std::string & exe_path,
    const std::vector<std::string> & args,
    const std::vector<std::pair<std::string, std::string>> & env_overrides,
    const std::string & rocm_dir,
    int timeout_ms,
    std::string & stdout_out,
    int & exit_code_out) {
    stdout_out.clear();
    exit_code_out = -1;
    static constexpr size_t kMaxCaptureBytes = 1024 * 1024;
#if defined(_WIN32)
    (void) rocm_dir;
    SECURITY_ATTRIBUTES sa = {};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE h_read = nullptr, h_write = nullptr;
    if (!CreatePipe(&h_read, &h_write, &sa, 0)) {
        return false;
    }
    SetHandleInformation(h_read, HANDLE_FLAG_INHERIT, 0);

    HANDLE h_nul = CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);

    std::ostringstream cmd_oss;
    cmd_oss << quote_cli_arg(exe_path);
    for (const auto & a : args) cmd_oss << " " << quote_cli_arg(a);
    std::wstring wcmd = to_wide(cmd_oss.str());

    std::map<std::wstring, std::wstring> env_map;
    if (LPWCH env_block = GetEnvironmentStringsW()) {
        const wchar_t * p = env_block;
        while (*p) {
            std::wstring entry(p);
            size_t eq = entry.find(L'=', 1);
            if (eq != std::wstring::npos) {
                env_map[entry.substr(0, eq)] = entry.substr(eq + 1);
            }
            p += entry.size() + 1;
        }
        FreeEnvironmentStringsW(env_block);
    }
    for (const auto & kv : env_overrides) {
        env_map[to_wide(kv.first)] = to_wide(kv.second);
    }
    std::vector<wchar_t> env_buf;
    for (const auto & kv : env_map) {
        std::wstring line = kv.first + L"=" + kv.second;
        env_buf.insert(env_buf.end(), line.begin(), line.end());
        env_buf.push_back(L'\0');
    }
    env_buf.push_back(L'\0');

    STARTUPINFOW si = {};
    si.cb          = sizeof(si);
    si.dwFlags     = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.hStdOutput  = h_write;
    si.hStdError   = (h_nul != INVALID_HANDLE_VALUE) ? h_nul : h_write;
    si.hStdInput   = (h_nul != INVALID_HANDLE_VALUE) ? h_nul : GetStdHandle(STD_INPUT_HANDLE);
    si.wShowWindow = SW_HIDE;

    PROCESS_INFORMATION pi = {};
    BOOL ok = CreateProcessW(
        nullptr, wcmd.data(), nullptr, nullptr, TRUE,
        CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT,
        env_buf.data(), to_wide(valinor_get_exe_dir()).c_str(), &si, &pi);
    CloseHandle(h_write);
    if (h_nul != INVALID_HANDLE_VALUE) CloseHandle(h_nul);

    if (!ok) {
        CloseHandle(h_read);
        return false;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(500, timeout_ms));
    char buf[4096];
    bool timed_out = false;
    for (;;) {
        DWORD avail = 0;
        while (PeekNamedPipe(h_read, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
            DWORD to_read = std::min<DWORD>(avail, (DWORD) sizeof(buf));
            DWORD got = 0;
            if (!ReadFile(h_read, buf, to_read, &got, nullptr) || got == 0) break;
            if (stdout_out.size() < kMaxCaptureBytes) {
                stdout_out.append(buf, std::min<size_t>(got, kMaxCaptureBytes - stdout_out.size()));
            }
        }
        DWORD wait_rc = WaitForSingleObject(pi.hProcess, 15);
        if (wait_rc == WAIT_OBJECT_0) {
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            timed_out = true;
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 500);
            break;
        }
    }
    // Final drain after process exits
    for (;;) {
        DWORD avail = 0;
        if (!PeekNamedPipe(h_read, nullptr, 0, nullptr, &avail, nullptr) || avail == 0) break;
        DWORD got = 0;
        if (!ReadFile(h_read, buf, std::min<DWORD>(avail, (DWORD) sizeof(buf)), &got, nullptr) || got == 0) break;
        if (stdout_out.size() < kMaxCaptureBytes) {
            stdout_out.append(buf, std::min<size_t>(got, kMaxCaptureBytes - stdout_out.size()));
        }
    }
    DWORD ec = 1;
    if (!timed_out && GetExitCodeProcess(pi.hProcess, &ec)) {
        exit_code_out = (int) ec;
    }
    CloseHandle(h_read);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return !timed_out;
#else
    int pipefd[2] = { -1, -1 };
    if (pipe(pipefd) != 0) return false;
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return false;
    }
    if (pid == 0) {
        dup2(pipefd[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            dup2(devnull, STDIN_FILENO);
            close(devnull);
        }
        close(pipefd[0]);
        close(pipefd[1]);

        std::string ld_add = valinor_get_exe_dir();
        if (!rocm_dir.empty() && rocm_dir[0] == '/') {
            ld_add = rocm_dir + ":" + ld_add;
        }
        if (const char * cur_ld = std::getenv("LD_LIBRARY_PATH"); cur_ld && cur_ld[0]) {
            ld_add += ":";
            ld_add += cur_ld;
        }
        setenv("LD_LIBRARY_PATH", ld_add.c_str(), 1);
        for (const auto & kv : env_overrides) {
            setenv(kv.first.c_str(), kv.second.c_str(), 1);
        }
        std::vector<char *> argv;
        argv.push_back(const_cast<char *>(exe_path.c_str()));
        for (const auto & a : args) argv.push_back(const_cast<char *>(a.c_str()));
        argv.push_back(nullptr);
        execv(exe_path.c_str(), argv.data());
        _exit(127);
    }
    close(pipefd[1]);
    int flags = fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(500, timeout_ms));
    char buf[4096];
    bool timed_out = false;
    bool eof = false;
    while (!eof) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            timed_out = true;
            kill(pid, SIGKILL);
            break;
        }
        const int rem_ms = (int) std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        struct pollfd pfd = { pipefd[0], POLLIN, 0 };
        int pr = poll(&pfd, 1, std::min(50, std::max(1, rem_ms)));
        if (pr > 0) {
            for (;;) {
                ssize_t n = read(pipefd[0], buf, sizeof(buf));
                if (n > 0) {
                    if (stdout_out.size() < kMaxCaptureBytes) {
                        stdout_out.append(buf, std::min<size_t>((size_t) n, kMaxCaptureBytes - stdout_out.size()));
                    }
                } else if (n == 0) {
                    eof = true;
                    break;
                } else {
                    break;
                }
            }
        } else if (pr < 0) {
            break;
        }
    }
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!timed_out) {
        exit_code_out = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }
    return !timed_out;
#endif
}

static std::string clean_lora_user_id(const std::string & raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if (std::isalnum(c) || c == '-' || c == '_') {
            out.push_back((char) c);
        }
        if (out.size() >= 64) {
            break;
        }
    }
    return out;
}

static std::string format_lora_scale(double scale) {
    if (!std::isfinite(scale)) scale = 1.0;
    scale = std::clamp(scale, 0.0, 100.0);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.4f", scale);
    std::string s(buf);
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    if (s.empty() || s == "-0") s = "0";
    return s;
}

// Escape a Classic llama-server CSV argument item (parsed by common/arg.cpp parse_csv_row)
// only when it contains a comma or double-quote, leaving standard paths unmodified.
static std::string csv_escape_classic_arg(const std::string & item) {
    if (item.find_first_of(",\"") == std::string::npos) {
        return item;
    }
    std::string out;
    out.reserve(item.size() + 2);
    out.push_back('"');
    for (char ch : item) {
        if (ch == '"') out += "\"\"";
        else out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

struct ResolvedLoraCli {
    std::string id;
    std::string path;
    double      scale      = 1.0;
    bool        default_on = true;
};

static std::vector<ResolvedLoraCli> resolve_enabled_loras(const std::vector<LoraEntry> & loras) {
    std::vector<ResolvedLoraCli> out;
    std::set<std::string> used_ids;
    for (const auto & e : loras) {
        if (!e.enabled) continue;
        const std::string p = trim_copy(e.path);
        if (p.empty()) continue;

        std::string base_id = clean_lora_user_id(e.id);
        if (base_id.empty()) {
            base_id = valinor_sanitize_lora_id(fs::u8path(p).stem().u8string());
        }
        std::string unique_id = base_id;
        int suffix = 2;
        while (!used_ids.insert(unique_id).second) {
            unique_id = base_id + "-" + std::to_string(suffix++);
        }

        const double sc = std::isfinite(e.scale) ? std::clamp(e.scale, 0.0, 100.0) : 1.0;
        out.push_back({ unique_id, p, sc, e.default_on });
    }
    return out;
}

} // namespace

// ============================================================================
// JSON Serialization for LauncherConfig
// ============================================================================
json launcher_config_to_json(const LauncherConfig & c) {
    json loras_arr = json::array();
    for (const auto & l : c.loras) {
        if (trim_copy(l.path).empty()) continue;
        const double sc = std::isfinite(l.scale) ? std::clamp(l.scale, 0.0, 100.0) : 1.0;
        loras_arr.push_back({
            { "id",         l.id },
            { "path",       l.path },
            { "scale",      sc },
            { "enabled",    l.enabled },
            { "default_on", l.default_on },
        });
    }
    return json {
        { "model_path",           c.model_path },
        { "draft_path",           c.draft_path },
        { "vocab_path",           c.vocab_path },
        { "mmproj_path",          c.mmproj_path },
        { "loop_adapter_path",    c.loop_adapter_path },
        { "loras",                loras_arr },
        { "autopilot",            c.autopilot },
        { "ple_ram",              c.ple_ram },
        { "n_ctx",                c.n_ctx },
        { "cache_disk_mib",       c.cache_disk_mib },
        { "cache_ram",            c.cache_ram },
        { "kv_type_k",            c.kv_type_k },
        { "kv_type_v",            c.kv_type_v },
        { "kv_preset",            c.kv_type_k + " / " + c.kv_type_v },
        { "topology",             c.topology },
        { "draft_nmax",           c.draft_nmax },
        { "host",                 c.host },
        { "port",                 c.port },
        { "reasoning",            c.reasoning },
        { "reasoning_effort",     c.reasoning_effort },
        { "reasoning_budget",     c.reasoning_budget },
        { "reasoning_preserve",   c.reasoning_preserve },
        { "n_batch",              c.n_batch },
        { "n_ubatch",             c.n_ubatch },
        { "n_gpu_layers",         c.n_gpu_layers },
        { "extra_args",           c.extra_args },
        { "flash_attn",           c.flash_attn },
        { "parallel",             c.parallel },
        { "threads",              c.threads },
        { "kv_host_sparse",       c.kv_host_sparse },
        { "ubatch_fit_nkv",       c.ubatch_fit_nkv },
        { "spec_prefill_evict",   c.spec_prefill_evict },
        { "spec_skip_taps",       c.spec_skip_taps },
        { "mmproj_lazy_gpu",      c.mmproj_lazy_gpu },
        { "moe_cache",            c.moe_cache },
        { "moe_tail_skip",        c.moe_tail_skip },
        { "cpu_moe",              c.cpu_moe },
        { "decode_deadline_ms",   c.decode_deadline_ms },
        { "loop_count",           c.loop_count },
        { "loop_start",           c.loop_start },
        { "loop_end",             c.loop_end },
        { "loop_kv_mode",         c.loop_kv_mode },
        { "idle_unload_sec",      c.idle_unload_sec },
        { "mlock",                  c.mlock },
        { "no_mmap",                c.no_mmap },
        { "samp_temp",              c.samp_temp },
        { "samp_top_p",             c.samp_top_p },
        { "samp_top_k",             c.samp_top_k },
        { "samp_min_p",             c.samp_min_p },
        { "samp_repeat_penalty",    c.samp_repeat_penalty },
        { "samp_repeat_last_n",     c.samp_repeat_last_n },
        { "samp_presence_penalty",  c.samp_presence_penalty },
        { "samp_frequency_penalty", c.samp_frequency_penalty },
        { "samp_dry_multiplier",    c.samp_dry_multiplier },
        { "samp_xtc_probability",   c.samp_xtc_probability },
        { "samp_typical_p",         c.samp_typical_p },
        { "samp_seed",              c.samp_seed },
        { "env_disable_graphs",     c.env_disable_graphs },
        { "env_disable_fusion",   c.env_disable_fusion },
        { "env_dense_f16",        c.env_dense_f16 },
        { "env_wres_fuse",        c.env_wres_fuse },
        { "env_moe_shadow_patch", c.env_moe_shadow_patch },
    };
}

void launcher_config_apply_patch(LauncherConfig & c, const json & j) {
    if (!j.is_object()) return;
    auto gs = [&](const char * k, std::string & dst) { if (j.contains(k) && j[k].is_string()) dst = j[k].get<std::string>(); };
    auto gi = [&](const char * k, int & dst)         { if (j.contains(k) && j[k].is_number_integer()) dst = j[k].get<int>(); };
    auto gb = [&](const char * k, bool & dst)        { if (j.contains(k) && j[k].is_boolean()) dst = j[k].get<bool>(); };

    gs("model_path", c.model_path);
    gs("draft_path", c.draft_path);
    gs("vocab_path", c.vocab_path);
    gs("mmproj_path", c.mmproj_path);
    gs("loop_adapter_path", c.loop_adapter_path);
    if (j.contains("loras") && j["loras"].is_array()) {
        std::vector<LoraEntry> parsed;
        for (const auto & item : j["loras"]) {
            if (!item.is_object()) continue;
            LoraEntry e;
            if (item.contains("path") && item["path"].is_string()) {
                e.path = trim_copy(item["path"].get<std::string>());
            }
            if (e.path.empty()) continue;
            if (item.contains("id") && item["id"].is_string()) {
                e.id = clean_lora_user_id(item["id"].get<std::string>());
            }
            if (e.id.empty()) {
                e.id = valinor_sanitize_lora_id(fs::u8path(e.path).stem().u8string());
            }
            if (item.contains("scale") && item["scale"].is_number()) {
                const double v = item["scale"].get<double>();
                e.scale = std::isfinite(v) ? std::clamp(v, 0.0, 100.0) : 1.0;
            }
            if (item.contains("enabled") && item["enabled"].is_boolean()) {
                e.enabled = item["enabled"].get<bool>();
            }
            if (item.contains("default_on") && item["default_on"].is_boolean()) {
                e.default_on = item["default_on"].get<bool>();
            }
            parsed.push_back(std::move(e));
        }
        c.loras = std::move(parsed);
    }
    gb("autopilot", c.autopilot);
    gi("ple_ram", c.ple_ram);
    gi("n_ctx", c.n_ctx);
    gi("cache_disk_mib", c.cache_disk_mib);
    gi("cache_ram", c.cache_ram);
    {
        const bool has_k = j.contains("kv_type_k") && j["kv_type_k"].is_string();
        const bool has_v = j.contains("kv_type_v") && j["kv_type_v"].is_string();
        const bool has_p = j.contains("kv_preset") && j["kv_preset"].is_string();
        if (has_p) {
            parse_legacy_kv_preset(j["kv_preset"].get<std::string>(), c.kv_type_k, c.kv_type_v);
        }
        if (has_k) c.kv_type_k = normalize_kv_type(j["kv_type_k"].get<std::string>(), c.kv_type_k);
        if (has_v) c.kv_type_v = normalize_kv_type(j["kv_type_v"].get<std::string>(), c.kv_type_v);
        sync_kv_preset_from_types(c);
    }
    gi("topology", c.topology);
    gs("draft_nmax", c.draft_nmax);
    gs("host", c.host);
    gi("port", c.port);
    gs("reasoning", c.reasoning);
    gs("reasoning_effort", c.reasoning_effort);
    gi("reasoning_budget", c.reasoning_budget);
    gs("reasoning_preserve", c.reasoning_preserve);
    gi("n_batch", c.n_batch);
    gi("n_ubatch", c.n_ubatch);
    gi("n_gpu_layers", c.n_gpu_layers);
    gs("extra_args", c.extra_args);
    gs("flash_attn", c.flash_attn);
    gi("parallel", c.parallel);
    gi("threads", c.threads);
    gs("kv_host_sparse", c.kv_host_sparse);
    gs("ubatch_fit_nkv", c.ubatch_fit_nkv);
    gi("spec_prefill_evict", c.spec_prefill_evict);
    gs("spec_skip_taps", c.spec_skip_taps);
    gs("mmproj_lazy_gpu", c.mmproj_lazy_gpu);
    gs("moe_cache", c.moe_cache);
    gi("moe_tail_skip", c.moe_tail_skip);
    gs("cpu_moe", c.cpu_moe);
    gi("decode_deadline_ms", c.decode_deadline_ms);
    gi("loop_count", c.loop_count);
    gi("loop_start", c.loop_start);
    gi("loop_end", c.loop_end);
    gs("loop_kv_mode", c.loop_kv_mode);
    gi("idle_unload_sec", c.idle_unload_sec);
    gb("mlock", c.mlock);
    gb("no_mmap", c.no_mmap);
    gs("samp_temp", c.samp_temp);
    gs("samp_top_p", c.samp_top_p);
    gs("samp_top_k", c.samp_top_k);
    gs("samp_min_p", c.samp_min_p);
    gs("samp_repeat_penalty", c.samp_repeat_penalty);
    gs("samp_repeat_last_n", c.samp_repeat_last_n);
    gs("samp_presence_penalty", c.samp_presence_penalty);
    gs("samp_frequency_penalty", c.samp_frequency_penalty);
    gs("samp_dry_multiplier", c.samp_dry_multiplier);
    gs("samp_xtc_probability", c.samp_xtc_probability);
    gs("samp_typical_p", c.samp_typical_p);
    gs("samp_seed", c.samp_seed);
    gs("env_disable_graphs", c.env_disable_graphs);
    gs("env_disable_fusion", c.env_disable_fusion);
    gs("env_dense_f16", c.env_dense_f16);
    gs("env_wres_fuse", c.env_wres_fuse);
    gs("env_moe_shadow_patch", c.env_moe_shadow_patch);

    if (c.host.empty()) c.host = "127.0.0.1";
    if (c.port <= 0 || c.port > 65535) c.port = 18480;
    c.n_ctx          = std::clamp(c.n_ctx, 512, 2097152);
    c.cache_disk_mib = std::clamp(c.cache_disk_mib, 0, 1048576);
    c.cache_ram      = std::clamp(c.cache_ram, 0, 1048576);
    if (c.kv_host_sparse != "auto" && c.kv_host_sparse != "on" && c.kv_host_sparse != "off") {
        c.kv_host_sparse = "auto";
    }
    if (c.mmproj_lazy_gpu != "auto" && c.mmproj_lazy_gpu != "on" && c.mmproj_lazy_gpu != "off") {
        c.mmproj_lazy_gpu = "auto";
    }
    c.ple_ram  = std::clamp(c.ple_ram, 0, 2);
    c.topology = std::clamp(c.topology, 0, 3);
}

std::string valinor_normalize_probe_host(const std::string & host) {
    const std::string h = trim_copy(host);
    if (h.empty() || h == "0.0.0.0" || h == "::" || h == "[::]" || h == "*") {
        return "127.0.0.1";
    }
    return h;
}

static std::string format_probe_http_url(const std::string & host, int port) {
    const std::string h = valinor_normalize_probe_host(host);
    if (h.find(':') != std::string::npos && h.front() != '[') {
        return "http://[" + h + "]:" + std::to_string(port);
    }
    return "http://" + h + ":" + std::to_string(port);
}

bool valinor_apply_health_json(
    const nlohmann::json & hj,
    const std::string & probe_host,
    int probe_port,
    ValinorLogState & log_state,
    std::string & active_engine,
    bool & active_model_loaded) {
    if (!hj.is_object()) {
        return false;
    }

    const std::string eng = (hj.contains("engine") && hj["engine"].is_string())
        ? hj["engine"].get<std::string>() : "";
    if (!eng.empty()) {
        active_engine = eng;
    } else if (active_engine.empty()) {
        active_engine = (log_state.detected_engine == "valinor-native") ? "valinor-native" : "classic";
    }

    bool has_model_loaded = false;
    bool model_loaded_val = true;
    if (hj.contains("model_loaded") && hj["model_loaded"].is_boolean()) {
        has_model_loaded = true;
        model_loaded_val = hj["model_loaded"].get<bool>();
    } else if (hj.contains("loaded") && hj["loaded"].is_boolean()) {
        has_model_loaded = true;
        model_loaded_val = hj["loaded"].get<bool>();
    }

    const std::string st = (hj.contains("status") && hj["status"].is_string())
        ? hj["status"].get<std::string>() : "";

    if (st == "ok" && model_loaded_val) {
        active_model_loaded = true;
        if (log_state.listening_url.empty() && probe_port > 0) {
            log_state.listening_url = format_probe_http_url(probe_host, probe_port);
        }
        if (log_state.phase == ValinorServerPhase::LOADING ||
            log_state.phase == ValinorServerPhase::STOPPED) {
            log_state.phase = ValinorServerPhase::READY;
        }
        return true;
    }

    if (has_model_loaded && !model_loaded_val) {
        active_model_loaded = false;
    }
    return false;
}

bool valinor_apply_snapshot_json(
    const nlohmann::json & snap,
    const std::string & probe_host,
    int probe_port,
    ValinorLogState & log_state,
    std::string & active_engine,
    int & active_loop_count,
    bool & active_model_loaded) {
    if (!snap.is_object()) {
        return false;
    }

    if (snap.contains("engine") && snap["engine"].is_string()) {
        active_engine = snap["engine"].get<std::string>();
    }
    if (snap.contains("loop_count") && snap["loop_count"].is_number_integer()) {
        active_loop_count = std::max(1, snap["loop_count"].get<int>());
    }
    if (snap.contains("model_loaded") && snap["model_loaded"].is_boolean()) {
        active_model_loaded = snap["model_loaded"].get<bool>();
    } else if (snap.contains("loaded") && snap["loaded"].is_boolean()) {
        active_model_loaded = snap["loaded"].get<bool>();
    }

    auto ensure_listening_url = [&]() {
        if (log_state.listening_url.empty() && probe_port > 0) {
            log_state.listening_url = format_probe_http_url(probe_host, probe_port);
        }
    };

    const bool is_native_snap = (active_engine == "valinor-native") ||
                                (snap.contains("slots") && snap["slots"].is_array());

    if (snap.contains("slots") && snap["slots"].is_array()) {
        // Valinor Native (and Unified Native+Classic) /api/snapshot slot format
        bool any_dec = false, any_pre = false, any_vis = false;
        double best_pp = 0.0, best_tg = 0.0, best_prog = 0.0, best_tok_per_upd = 0.0;
        int best_gen = 0, best_ptok = 0, max_vis_images = 0;

        for (const auto & slot_j : snap["slots"]) {
            if (!slot_j.is_object()) continue;
            const std::string st = json_str(slot_j, "state", "idle");
            const double slot_pp = json_num(slot_j, "prompt_tok_per_s", 0.0);
            if (st == "decode") {
                any_dec  = true;
                const int sgen = json_int(slot_j, "generated_tokens", 0);
                best_gen = std::max(best_gen, sgen);
                if (sgen > 1) {
                    best_tg = std::max(best_tg, json_num(slot_j, "decode_tok_per_s", 0.0));
                }
                if (slot_pp > 0.0) best_pp = std::max(best_pp, slot_pp);
                best_tok_per_upd = std::max(best_tok_per_upd, json_num(slot_j, "tok_per_upd", 0.0));
                if (json_bool(slot_j, "vision", false)) any_vis = true;
            } else if (st == "prefill") {
                any_pre   = true;
                best_pp   = std::max(best_pp, slot_pp);
                best_ptok = std::max(best_ptok, json_int(slot_j, "prompt_processed", 0));
                best_prog = std::max(best_prog, json_num(slot_j, "prompt_progress", 0.0));
                if (json_bool(slot_j, "vision", false)) any_vis = true;
            }
        }

        // Populate log_state.active_requests directly from Native active_slots[]
        if (snap.contains("active_slots") && snap["active_slots"].is_array() && is_native_snap) {
            std::vector<ValinorActiveRequest> next_active;
            const auto now_steady = std::chrono::steady_clock::now();
            for (const auto & slot_j : snap["active_slots"]) {
                if (!slot_j.is_object()) continue;
                ValinorActiveRequest ar;
                ar.slot_id = json_int(slot_j, "slot", -1);
                ar.task_id = parse_task_id_json(slot_j, "task");
                const std::string ph = json_str(slot_j, "phase", "prefill");
                ar.phase = (ph == "decode") ? "decode" : "prefill";
                const double t_start = json_num(slot_j, "t_start", 0.0);
                ar.timestamp = format_epoch_hhmmss(t_start);
                const double el_s = json_num(slot_j, "elapsed_s", 0.0);
                ar.elapsed_ms = el_s > 0.0 ? el_s * 1000.0 : 0.0;
                ar.started_at = now_steady - std::chrono::milliseconds(static_cast<int64_t>(ar.elapsed_ms));

                const int new_total    = std::max(0, json_int(slot_j, "new_total", 0));
                const int cached       = std::max(0, json_int(slot_j, "cached", 0));
                const int new_done     = std::max(0, json_int(slot_j, "new_done", 0));
                const int new_done_est = std::max(0, json_int(slot_j, "new_done_est", 0));
                const int chunk_end    = std::max(0, json_int(slot_j, "chunk_end", 0));

                ar.prompt_total = new_total > 0 ? new_total : (chunk_end > 0 ? chunk_end : cached);
                if (ar.phase == "prefill") {
                    const int done = new_done_est > 0 ? new_done_est : new_done;
                    ar.prompt_tokens = done;
                    if (ar.prompt_total > 0) {
                        ar.prompt_progress = std::min(1.0, (double) ar.prompt_tokens / (double) ar.prompt_total);
                    }
                } else {
                    ar.prompt_tokens = new_total > 0 ? new_total : (new_done > 0 ? new_done : cached);
                    ar.prompt_progress = 1.0;
                }

                const double pr = json_num(slot_j, "prefill_rate", 0.0);
                if (pr > 0.0) {
                    ar.pp_tps     = pr;
                    ar.pp_tps_est = !json_bool(slot_j, "prefill_rate_measured", true);
                    best_pp       = std::max(best_pp, pr);
                }
                ar.gen_tokens = std::max(0, json_int(slot_j, "decoded", 0));
                const double dr = json_num(slot_j, "decode_rate", 0.0);
                if (ar.gen_tokens > 1 && dr > 0.0) {
                    ar.tg_tps = dr;
                    best_tg   = std::max(best_tg, dr);
                }
                const int vn = std::max(0, json_int(slot_j, "vision_images", 0));
                ar.has_vision    = json_bool(slot_j, "has_vision", false) || vn > 0;
                ar.vision_images = vn > 0 ? vn : (ar.has_vision ? 1 : 0);
                ar.client_ip     = json_str(slot_j, "client");
                ar.client_name   = json_str(slot_j, "client_name");
                ar.api_key_name  = json_str(slot_j, "api_key_name");
                if (ar.has_vision) {
                    any_vis = true;
                    max_vis_images = std::max(max_vis_images, ar.vision_images);
                }

                if (ar.phase == "decode") {
                    any_dec  = true;
                    best_gen = std::max(best_gen, ar.gen_tokens);
                } else {
                    any_pre   = true;
                    best_ptok = std::max(best_ptok, ar.prompt_tokens);
                    best_prog = std::max(best_prog, ar.prompt_progress);
                }
                next_active.push_back(std::move(ar));
            }
            log_state.active_requests = std::move(next_active);
        }

        if (any_dec) {
            ensure_listening_url();
            log_state.phase              = ValinorServerPhase::DECODING;
            log_state.is_live_tg         = true;
            log_state.is_live_pp         = false;
            if (best_tg > 0.0) log_state.current_tg_tps = best_tg;
            if (best_pp > 0.0) log_state.current_pp_tps = best_pp;
            if (best_gen > 0)  log_state.live_gen_tokens = best_gen;
            log_state.is_live_vision     = any_vis || (max_vis_images > 0);
            log_state.live_vision_images = max_vis_images > 0 ? max_vis_images : (any_vis ? 1 : 0);
        } else if (any_pre) {
            ensure_listening_url();
            log_state.phase              = ValinorServerPhase::PREFILLING;
            log_state.is_live_pp         = true;
            log_state.is_live_tg         = false;
            if (best_pp > 0.0)   log_state.current_pp_tps = best_pp;
            if (best_ptok > 0)   log_state.live_prompt_tokens = best_ptok;
            if (best_prog > 0.0) log_state.live_prompt_progress = best_prog;
            log_state.is_live_vision     = any_vis || (max_vis_images > 0);
            log_state.live_vision_images = max_vis_images > 0 ? max_vis_images : (any_vis ? 1 : 0);
        } else if (log_state.phase == ValinorServerPhase::DECODING ||
                   log_state.phase == ValinorServerPhase::PREFILLING ||
                   (active_model_loaded &&
                    (log_state.phase == ValinorServerPhase::LOADING ||
                     log_state.phase == ValinorServerPhase::STOPPED))) {
            ensure_listening_url();
            log_state.phase              = ValinorServerPhase::READY;
            log_state.is_live_pp         = false;
            log_state.is_live_tg         = false;
            log_state.is_live_vision     = false;
            log_state.live_vision_images = 0;
        }

        // Persist last completed request speeds & draft stats when idle (or if not yet populated live)
        bool last_draft_invalidated = false;
        if (snap.contains("last") && snap["last"].is_object()) {
            const auto & last = snap["last"];
            const double last_pp = json_num(last, "prefill_tps", 0.0);
            if (!any_pre && best_pp <= 0.0 && last_pp > 0.0) {
                log_state.current_pp_tps = last_pp;
            }
            const bool has_last_gen = last.contains("gen_n") && last["gen_n"].is_number();
            const int last_gen_n = has_last_gen ? std::max(0, json_int(last, "gen_n", 0)) : -1;
            const double last_tg = json_num(last, "decode_tps", 0.0);
            if (!any_dec && last_tg > 0.0 && (!has_last_gen || last_gen_n > 1)) {
                log_state.current_tg_tps = last_tg;
            }

            const uint64_t dg = json_u64(last, "draft_generated", 0);
            const uint64_t da = json_u64(last, "draft_accepted", 0);
            const bool corrupt_draft_counts = (dg > 0 && da > dg);
            const bool explicit_null_acc = last.contains("draft_acceptance") && last["draft_acceptance"].is_null();
            if (corrupt_draft_counts || explicit_null_acc) {
                last_draft_invalidated        = true;
                log_state.has_draft_stats     = false;
                log_state.last_draft_acc_pct  = 0.0;
                log_state.last_draft_mean_len = 0.0;
            } else if (last.contains("draft_acceptance") && last["draft_acceptance"].is_number()) {
                const double raw_acc = last["draft_acceptance"].get<double>();
                if (std::isfinite(raw_acc) && raw_acc >= 0.0) {
                    log_state.has_draft_stats    = true;
                    log_state.last_draft_acc_pct = std::clamp(raw_acc, 0.0, 1.0) * 100.0;
                }
            } else if (!last.contains("draft_acceptance") && dg > 0 && da <= dg) {
                log_state.has_draft_stats    = true;
                log_state.last_draft_acc_pct = std::clamp((double) da / (double) dg, 0.0, 1.0) * 100.0;
            }
            if (log_state.has_draft_stats) {
                const double ml = json_num(last, "draft_mean_len", -1.0);
                if (ml >= 0.0) {
                    log_state.last_draft_mean_len = ml;
                } else {
                    const double ds = json_num(last, "draft_steps", 0.0);
                    if (ds > 0.0) {
                        log_state.last_draft_mean_len = 1.0 + (double) da / ds;
                    }
                }
            }
        }

        // Fallback to snap["metrics"]["spec"] if draft stats or mean_len weren't in snap["last"]
        if (!last_draft_invalidated &&
            snap.contains("metrics") && snap["metrics"].is_object() &&
            snap["metrics"].contains("spec") && snap["metrics"]["spec"].is_object()) {
            const auto & sp = snap["metrics"]["spec"];
            if (!log_state.has_draft_stats && sp.contains("acceptance") && sp["acceptance"].is_number()) {
                const double raw_acc = sp["acceptance"].get<double>();
                if (std::isfinite(raw_acc) && raw_acc >= 0.0) {
                    log_state.has_draft_stats    = true;
                    log_state.last_draft_acc_pct = std::clamp(raw_acc, 0.0, 1.0) * 100.0;
                }
            }
            if (log_state.last_draft_mean_len <= 0.0) {
                double ml = json_num(sp, "mean_len", -1.0);
                if (ml < 0.0) ml = json_num(sp, "draft_mean_len", -1.0);
                if (ml > 0.0) log_state.last_draft_mean_len = ml;
            }
        }
        if (log_state.has_draft_stats && log_state.last_draft_mean_len <= 0.0 && best_tok_per_upd > 0.0) {
            log_state.last_draft_mean_len = best_tok_per_upd;
        }
    } else if (snap.contains("active_slots") && snap["active_slots"].is_array()) {
        if (!log_state.active_requests.empty()) {
            bool any_dec = false;
            double best_pp = 0.0, best_tg = 0.0;
            int best_gen = 0, best_ptok = 0;
            double best_prog = 0.0;
            for (const auto & slot_j : snap["active_slots"]) {
                if (!slot_j.is_object()) continue;
                const int tid = parse_task_id_json(slot_j, "task");
                const int sid = json_int(slot_j, "slot", -1);
                ValinorActiveRequest * target = nullptr;
                for (auto & ar : log_state.active_requests) {
                    if (tid >= 0 && ar.task_id == tid) { target = &ar; break; }
                }
                if (!target && sid >= 0) {
                    for (auto & ar : log_state.active_requests) {
                        if (ar.slot_id == sid) { target = &ar; break; }
                    }
                }
                if (!target && log_state.active_requests.size() == 1) {
                    target = &log_state.active_requests.front();
                }
                if (!target) continue; // never resurrect a request already released in logs

                const std::string ph = json_str(slot_j, "phase", "");
                if (ph == "prefill" || ph == "decode") {
                    target->phase = ph;
                }
                const bool is_pre = (target->phase == "prefill");
                const int new_total = (slot_j.contains("new_total") && slot_j["new_total"].is_number_integer())
                    ? slot_j["new_total"].get<int>() : 0;
                const int new_done_est = (slot_j.contains("new_done_est") && slot_j["new_done_est"].is_number_integer())
                    ? slot_j["new_done_est"].get<int>() : 0;
                const int new_done = (slot_j.contains("new_done") && slot_j["new_done"].is_number_integer())
                    ? slot_j["new_done"].get<int>() : 0;
                const int chunk_end = (slot_j.contains("chunk_end") && slot_j["chunk_end"].is_number_integer())
                    ? slot_j["chunk_end"].get<int>() : 0;
                if (new_total > 0) {
                    target->prompt_total = new_total;
                } else if (chunk_end > target->prompt_total) {
                    target->prompt_total = chunk_end;
                }
                if (is_pre) {
                    const int done = new_done_est > 0 ? new_done_est : new_done;
                    if (done > 0) target->prompt_tokens = done;
                    if (target->prompt_total > 0) {
                        target->prompt_progress = std::min(1.0, (double) target->prompt_tokens / (double) target->prompt_total);
                    }
                } else {
                    const int ptok = new_total > 0 ? new_total : (new_done > 0 ? new_done : target->prompt_tokens);
                    if (ptok > 0) target->prompt_tokens = ptok;
                    target->prompt_progress = 1.0;
                }
                if (slot_j.contains("prefill_rate") && slot_j["prefill_rate"].is_number()) {
                    const double pr = slot_j["prefill_rate"].get<double>();
                    if (pr > 0.0) {
                        target->pp_tps     = pr;
                        target->pp_tps_est = !json_bool(slot_j, "prefill_rate_measured", false);
                    }
                }
                if (slot_j.contains("decoded") && slot_j["decoded"].is_number_integer()) {
                    target->gen_tokens = std::max(0, slot_j["decoded"].get<int>());
                }
                if (slot_j.contains("decode_rate") && slot_j["decode_rate"].is_number()) {
                    const double dr = slot_j["decode_rate"].get<double>();
                    if (target->gen_tokens > 1 && dr > 0.0) target->tg_tps = dr;
                }
                if (slot_j.contains("elapsed_s") && slot_j["elapsed_s"].is_number()) {
                    const double el = slot_j["elapsed_s"].get<double>();
                    if (el > 0.0) target->elapsed_ms = el * 1000.0;
                }
                const int vis_n = json_int(slot_j, "vision_images", 0);
                if (vis_n > 0) {
                    target->has_vision    = true;
                    target->vision_images = vis_n;
                }
                target->client_ip    = json_str(slot_j, "client");
                target->client_name  = json_str(slot_j, "client_name");
                target->api_key_name = json_str(slot_j, "api_key_name");
                if (!is_pre) {
                    any_dec = true;
                    if (target->tg_tps > best_tg) best_tg = target->tg_tps;
                    if (target->gen_tokens > best_gen) best_gen = target->gen_tokens;
                    if (target->pp_tps > best_pp) best_pp = target->pp_tps;
                } else {
                    if (target->pp_tps > best_pp) best_pp = target->pp_tps;
                    if (target->prompt_tokens > best_ptok) best_ptok = target->prompt_tokens;
                    if (target->prompt_progress > best_prog) best_prog = target->prompt_progress;
                }
            }
            log_state.phase      = any_dec ? ValinorServerPhase::DECODING : ValinorServerPhase::PREFILLING;
            log_state.is_live_tg = any_dec;
            log_state.is_live_pp = !any_dec;
            if (any_dec) {
                if (best_tg > 0.0) log_state.current_tg_tps = best_tg;
                if (best_pp > 0.0) log_state.current_pp_tps = best_pp;
                if (best_gen > 0)  log_state.live_gen_tokens = best_gen;
            } else {
                if (best_pp > 0.0)   log_state.current_pp_tps = best_pp;
                if (best_ptok > 0)   log_state.live_prompt_tokens = best_ptok;
                if (best_prog > 0.0) log_state.live_prompt_progress = best_prog;
            }
        } else if (active_model_loaded && snap["active_slots"].empty() &&
                   (log_state.phase == ValinorServerPhase::LOADING ||
                    log_state.phase == ValinorServerPhase::STOPPED)) {
            ensure_listening_url();
            log_state.phase      = ValinorServerPhase::READY;
            log_state.is_live_pp = false;
            log_state.is_live_tg = false;
        }
    } else if (active_model_loaded &&
               (log_state.phase == ValinorServerPhase::LOADING ||
                log_state.phase == ValinorServerPhase::STOPPED)) {
        ensure_listening_url();
        log_state.phase      = ValinorServerPhase::READY;
        log_state.is_live_pp = false;
        log_state.is_live_tg = false;
    }
    return true;
}

bool valinor_apply_requests_json(
    const nlohmann::json & reqs_arr,
    ValinorLogState & log_state) {
    if (!reqs_arr.is_array()) {
        return false;
    }
    std::deque<ValinorRequestRecord> next;
    for (const auto & r : reqs_arr) {
        if (!r.is_object()) continue;
        if (next.size() >= ValinorLogState::MAX_RECENT_REQUESTS) break;

        ValinorRequestRecord rec;
        const double t_start = json_num(r, "t_start", 0.0);
        const double t_end   = json_num(r, "t_end", 0.0);
        rec.timestamp        = format_epoch_hhmmss(t_start > 0.0 ? t_start : t_end);
        rec.task_id          = parse_task_id_json(r, "task");

        const int prompt_n     = std::max(0, json_int(r, "prompt_n", 0));
        const int prompt_total = std::max(0, json_int(r, "prompt_total", 0));
        rec.prompt_tokens      = prompt_n > 0 ? prompt_n : prompt_total;
        rec.prompt_ms          = std::max(0.0, json_num(r, "prompt_ms", 0.0));
        rec.pp_tps             = std::max(0.0, json_num(r, "prefill_tps", 0.0));
        if (rec.pp_tps <= 0.0 && prompt_n > 0 && rec.prompt_ms > 0.0) {
            rec.pp_tps = (double) prompt_n * 1000.0 / rec.prompt_ms;
        }

        rec.gen_tokens = std::max(0, json_int(r, "gen_n", 0));
        rec.gen_ms     = std::max(0.0, json_num(r, "gen_ms", 0.0));
        if (rec.gen_tokens > 1) {
            rec.tg_tps = std::max(0.0, json_num(r, "decode_tps", 0.0));
            if (rec.tg_tps <= 0.0 && rec.gen_ms > 0.0) {
                rec.tg_tps = (double) rec.gen_tokens * 1000.0 / rec.gen_ms;
            }
        } else {
            rec.tg_tps = 0.0;
        }

        rec.total_ms = (t_end > t_start && t_start > 0.0)
            ? (t_end - t_start) * 1000.0
            : (rec.prompt_ms + rec.gen_ms);

        const uint64_t dg = json_u64(r, "draft_generated", 0);
        const uint64_t da = json_u64(r, "draft_accepted", 0);
        const bool corrupt_draft_counts = (dg > 0 && da > dg);
        const bool explicit_null_acc = r.contains("draft_acceptance") && r["draft_acceptance"].is_null();
        if (!corrupt_draft_counts && !explicit_null_acc) {
            if (r.contains("draft_acceptance") && r["draft_acceptance"].is_number()) {
                const double raw_acc = r["draft_acceptance"].get<double>();
                if (std::isfinite(raw_acc) && raw_acc >= 0.0) {
                    rec.has_draft     = true;
                    rec.draft_acc_pct = std::clamp(raw_acc, 0.0, 1.0) * 100.0;
                }
            } else if (!r.contains("draft_acceptance") && dg > 0 && da <= dg) {
                rec.has_draft     = true;
                rec.draft_acc_pct = std::clamp((double) da / (double) dg, 0.0, 1.0) * 100.0;
            }
            if (rec.has_draft) {
                const double ml = json_num(r, "draft_mean_len", -1.0);
                if (ml >= 0.0) {
                    rec.draft_mean_len = ml;
                } else {
                    const double ds = json_num(r, "draft_steps", 0.0);
                    if (ds > 0.0) {
                        rec.draft_mean_len = 1.0 + (double) da / ds;
                    }
                }
            }
        }

        const int vn      = std::max(0, json_int(r, "vision_images", 0));
        rec.has_vision    = json_bool(r, "has_vision", false) || vn > 0;
        rec.vision_images = vn > 0 ? vn : (rec.has_vision ? 1 : 0);
        rec.client_ip     = json_str(r, "client");
        rec.client_name   = json_str(r, "client_name");
        rec.api_key_name  = json_str(r, "api_key_name");

        next.push_back(std::move(rec));
    }
    log_state.recent_requests = std::move(next);

    // Keep top-level KPI readouts populated from newest completed request if not already set
    if (!log_state.recent_requests.empty()) {
        const auto & newest = log_state.recent_requests.front();
        if (!log_state.is_live_pp && log_state.current_pp_tps <= 0.0 && newest.pp_tps > 0.0) {
            log_state.current_pp_tps = newest.pp_tps;
        }
        if (!log_state.is_live_tg && log_state.current_tg_tps <= 0.0 && newest.gen_tokens > 1 && newest.tg_tps > 0.0) {
            log_state.current_tg_tps = newest.tg_tps;
        }
        if (!log_state.has_draft_stats && newest.has_draft) {
            log_state.has_draft_stats     = true;
            log_state.last_draft_acc_pct  = newest.draft_acc_pct;
            log_state.last_draft_mean_len = newest.draft_mean_len;
        }
    }
    return true;
}

bool valinor_apply_request_senders_json(
    const nlohmann::json & reqs_arr,
    uint32_t server_pid,
    ValinorLogState & log_state) {
    if (!reqs_arr.is_array() || server_pid == 0) {
        return false;
    }
    bool any = false;
    for (const auto & r : reqs_arr) {
        // The monitor also returns saved rows of earlier server processes, whose task ids overlap with this one's.
        if (!r.is_object() || json_u64(r, "pid", 0) != server_pid) continue;
        const int tid = parse_task_id_json(r, "task");
        const std::string ip = json_str(r, "client");
        if (tid < 0 || ip.empty()) continue;
        for (auto & rec : log_state.recent_requests) {
            if (rec.earlier_run) break; // newest first
            if (rec.task_id != tid || !rec.client_ip.empty()) continue;
            rec.client_ip    = ip;
            rec.client_name  = json_str(r, "client_name");
            rec.api_key_name = json_str(r, "api_key_name");
            any = true;
        }
    }
    return any;
}

bool valinor_parse_native_dry_run_vram_estimate(
    const nlohmann::json & dry_json,
    bool has_mmproj,
    ValinorVramEstimate & out) {
    if (!dry_json.is_object()) {
        return false;
    }

    ValinorVramEstimate est;
    est.available              = true;
    est.pending                = false;
    est.source                 = "native-dry-run";
    est.has_mmproj             = has_mmproj;
    est.world_size             = std::max(1, json_int(dry_json, "world_size", 1));
    est.arena_mode             = json_str(dry_json, "host_arena_mode", "");
    est.host_embed             = json_bool(dry_json, "host_embed", false);
    est.kv_host_sparse         = json_bool(dry_json, "kv_host_sparse", false);
    est.host_stream_ffn_layers = std::max(0, json_int(dry_json, "host_stream_ffn_layers", 0));
    est.mmproj_lazy_gpu        = json_bool(dry_json, "mmproj_lazy_gpu", true);

    est.weights_mib = json_u64(dry_json, "planned_static_weights_mib", 0);
    est.kv_mib      = json_u64(dry_json, "planned_state_kv_mib", 0);
    est.scratch_mib = json_u64(dry_json, "planned_scratch_mib", 0);
    est.dynamic_mib = json_u64(dry_json, "planned_dynamic_pool_mib", 0);
    est.vision_mib  = json_u64(dry_json, "planned_vision_extra_mib", 0);
    est.lora_mib    = json_u64(dry_json, "planned_lora_mib", 0);

    uint64_t r0_budget = 0, r0_total = 0, r0_free = 0;
    if (dry_json.contains("ranks") && dry_json["ranks"].is_array() &&
        !dry_json["ranks"].empty() && dry_json["ranks"][0].is_object()) {
        const auto & r0 = dry_json["ranks"][0];
        r0_budget = json_u64(r0, "vram_budget_mib", 0);
        r0_total  = json_u64(r0, "vram_total_mib", 0);
        r0_free   = json_u64(r0, "vram_free_mib", 0);
    }

    est.gpu_total_mib = json_u64(dry_json, "planned_vram_total_mib", 0);
    if (est.gpu_total_mib == 0) est.gpu_total_mib = r0_total;

    est.budget_vram_mib = json_u64(dry_json, "planned_vram_budget_mib", 0);
    if (est.budget_vram_mib == 0) {
        est.budget_vram_mib = (r0_budget > 0) ? r0_budget : ((r0_free > 0) ? r0_free : r0_total);
    }

    est.total_vram_mib = json_u64(dry_json, "planned_total_vram_mib", 0);
    if (est.total_vram_mib == 0) {
        est.total_vram_mib = est.weights_mib + est.kv_mib + est.scratch_mib + est.dynamic_mib + est.vision_mib + est.lora_mib;
    }

    const bool supported           = json_bool(dry_json, "supported", true);
    const std::string reject_reason = json_str(dry_json, "reject_reason", "");

    if (dry_json.contains("vram_fits") && dry_json["vram_fits"].is_boolean()) {
        est.fits = supported && dry_json["vram_fits"].get<bool>();
    } else {
        est.fits = supported && (est.budget_vram_mib == 0 || est.total_vram_mib <= est.budget_vram_mib);
    }

    if (!supported && !reject_reason.empty()) {
        est.summary = reject_reason;
    } else {
        est.summary = format_vram_breakdown_summary(est);
    }

    out = std::move(est);
    return true;
}

ValinorKvEstimate valinor_estimate_kv(const ValinorKvQuery & q) {
    const double mib   = 1024.0 * 1024.0;
    const int    world = std::max(1, q.world);
    const int    ctx   = std::max(512, q.n_ctx);
    const double k_bpe = kv_type_bytes_per_elem(q.kv_type_k, /*auto_is_q8=*/true, q.native_engine);
    const double v_bpe = kv_type_bytes_per_elem(q.kv_type_v, q.auto_v_is_q8, q.native_engine);

    std::string arch = to_lower_copy(q.arch);
    if (arch == "muse_glimmer") arch = "muse-glimmer";
    if (arch == "nemotron_h")   arch = "nemotron_h_moe";
    if (arch == "hy_v4")        arch = "hy_v4_flash";

    double full = 0.0, kept = 0.0; // MiB per GPU, without and with host offload
    if (valinor_kv_arch_is_measured(arch)) {
        full = valinor_kv_rank_mib(arch, q.expert_count, ctx, world > 1, /*host_sparse=*/false, k_bpe, v_bpe, q.parallel);
        kept = q.host_sparse ? valinor_kv_rank_mib(arch, q.expert_count, ctx, world > 1, /*host_sparse=*/true, k_bpe, v_bpe, q.parallel) : full;
    } else {
        // Any other model: every layer caches the whole context. The KV width is not probed, so assume 1/4 of the embedding.
        const double layers = q.block_count > 0 ? (double) q.block_count : 32.0;
        const double width  = (double) std::clamp<uint32_t>((q.embedding_length > 0 ? q.embedding_length : 4096u) / 4u, 256u, 1024u);
        full = kept = (double) ctx * layers * width * (k_bpe + v_bpe) / mib / (double) world;
    }
    if (q.host_all) {
        kept = std::min(kept, 1.0); // KV pools reside in pinned host RAM (~1 MiB tables in VRAM)
    }

    ValinorKvEstimate out;
    out.vram_mib = (uint64_t) std::llround(kept);
    out.host_mib = (uint64_t) std::llround(std::max(0.0, full - kept) * (double) world);
    return out;
}

nlohmann::json valinor_vram_estimate_to_json(const ValinorVramEstimate & est) {
    return json {
        { "available",              est.available },
        { "pending",                est.pending },
        { "fits",                   est.fits },
        { "source",                 est.source },
        { "total_vram_mib",         est.total_vram_mib },
        { "budget_vram_mib",        est.budget_vram_mib },
        { "gpu_total_mib",          est.gpu_total_mib },
        { "idle_budget_mib",        est.idle_budget_mib },
        { "other_vram_mib",         est.other_vram_mib },
        { "weights_mib",            est.weights_mib },
        { "kv_mib",                 est.kv_mib },
        { "kv_host_mib",            est.kv_host_mib },
        { "scratch_mib",            est.scratch_mib },
        { "dynamic_mib",            est.dynamic_mib },
        { "vision_mib",             est.vision_mib },
        { "lora_mib",               est.lora_mib },
        { "world_size",             est.world_size },
        { "host_stream_ffn_layers", est.host_stream_ffn_layers },
        { "host_embed",             est.host_embed },
        { "kv_host_sparse",         est.kv_host_sparse },
        { "mmproj_lazy_gpu",        est.mmproj_lazy_gpu },
        { "has_mmproj",             est.has_mmproj },
        { "arena_mode",             est.arena_mode },
        { "summary",                est.summary },
    };
}

// ============================================================================
// ValinorLauncherCore Lifecycle
// ============================================================================
ValinorLauncherCore::ValinorLauncherCore() {
    settings_.scan_dirs = valinor_default_scan_dirs();
}

ValinorLauncherCore::~ValinorLauncherCore() {
    shutdown();
}

void ValinorLauncherCore::init(bool simulate_no_rocm) {
    stop_bg_.store(false);
    vram_thread_ = std::thread([this]() { vram_estimate_loop(); });

    {
        std::lock_guard<std::mutex> lk(mu_);
        simulate_no_rocm_ = simulate_no_rocm;
        load_persisted_state();
        refresh_profile_list_locked();

        hw_mon_.init();
        hw_telem_ = hw_mon_.sample();
        track_other_vram_locked(hw_telem_);

        probe_rocm_locked(settings_.rocm_dir);

        if (!cfg_.model_path.empty()) {
            current_model_caps_ = valinor_inspect_gguf_file(cfg_.model_path);
        }
        recompute_plan_locked(/*overwrite_fields=*/false);
        schedule_vram_estimate_locked();
    }

    // Scan local GGUFs asynchronously so startup is instant
    std::thread([this]() {
        rescan_local_models();
    }).detach();

    // Optional startup update check (non-blocking)
    bool auto_chk = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto_chk = settings_.auto_check_updates;
    }
    if (auto_chk) {
        std::thread([this]() {
            check_for_updates_now();
        }).detach();
    }

    // 1 Hz hardware monitor background loop
    telem_thread_ = std::thread([this]() { telemetry_loop(); });
}

void ValinorLauncherCore::shutdown() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_bg_.store(true);
    }
    vram_cv_.notify_all();
    cancel_dl_.store(true);
    stop_server_internal();
    if (vram_thread_.joinable()) vram_thread_.join();
    if (telem_thread_.joinable()) telem_thread_.join();
    if (update_thread_.joinable()) update_thread_.join();
    if (rocm_dl_thread_.joinable()) rocm_dl_thread_.join();
}

void ValinorLauncherCore::telemetry_loop() {
    uint64_t    last_req_poll_gen = 0;
    std::string last_req_sig;
    auto        last_req_poll_at  = std::chrono::steady_clock::time_point{};
    uint64_t    sender_gen        = 0;  // Classic: newest finished request without a sender, and how often we asked
    int         sender_task       = -1;
    int         sender_tries      = 0;

    while (!stop_bg_.load()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            hw_mon_.set_server_pid(server_running_.load() ? last_server_pid_ : 0);
        }
        ValinorHwTelemetry sample = hw_mon_.sample();
        {
            std::lock_guard<std::mutex> lk(mu_);
            track_other_vram_locked(sample);
            hw_telem_ = sample;
            if (other_vram_moved_locked()) {
                recompute_plan_locked(/*overwrite_fields=*/false);
                plan_other_vram_ = prev_other_vram_;
                vram_estimate_.fingerprint.clear();
                schedule_vram_estimate_locked();
            }
            engine_ram_mib_ = 0;
            if (server_running_.load()) {
#if defined(_WIN32)
                if (h_proc_) {
                    PROCESS_MEMORY_COUNTERS_EX pmc{};
                    pmc.cb = sizeof(pmc);
                    if (K32GetProcessMemoryInfo((HANDLE) h_proc_, reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc), sizeof(pmc))) {
                        const uint64_t bytes = pmc.WorkingSetSize > 0 ? (uint64_t) pmc.WorkingSetSize : (uint64_t) pmc.PrivateUsage;
                        engine_ram_mib_ = bytes / (1024ULL * 1024ULL);
                    }
                }
#else
                if (child_pid_ > 0) {
                    std::ifstream sf("/proc/" + std::to_string(child_pid_) + "/status");
                    std::string sl;
                    while (std::getline(sf, sl)) {
                        if (sl.rfind("VmRSS:", 0) == 0) {
                            std::istringstream iss(sl.substr(6));
                            uint64_t kb = 0;
                            if (iss >> kb) engine_ram_mib_ = kb / 1024ULL;
                            break;
                        }
                    }
                }
#endif
            }
            auto push_hist = [](std::deque<double> & dq, double v) {
                dq.push_back(v);
                while (dq.size() > MAX_HIST_SAMPLES) dq.pop_front();
            };
            push_hist(hist_cpu_, sample.cpu_pct);
            push_hist(hist_ram_, sample.ram_pct);
            double arena_pct = 0.0;
            if (server_running_.load() && sample.ram_total_mib > 0) {
                const uint64_t shown_mib = log_state_.arena_alloc_mib > 0
                    ? log_state_.arena_alloc_mib
                    : engine_ram_mib_;
                arena_pct = std::min(100.0, 100.0 * (double) shown_mib / (double) sample.ram_total_mib);
            }
            push_hist(hist_arena_, arena_pct);
            push_hist(hist_vram_, sample.has_gpu ? sample.primary_gpu.vram_pct : 0.0);
            push_hist(hist_gpu_,  sample.has_gpu ? sample.primary_gpu.gpu_util_pct : 0.0);
            push_hist(hist_disk_r_, sample.has_disk ? sample.disk_read_bps / 1e6 : 0.0);
            push_hist(hist_disk_w_, sample.has_disk ? sample.disk_write_bps / 1e6 : 0.0);
        }

        // Always poll /health at 1 Hz while running (never gated on stdout logs, which
        // may be pipe-buffered on Windows) and /api/snapshot (+ /api/requests: always for Native, and for Classic
        // after a request finishes, to learn who sent it).
        std::string snap_host;
        int         snap_port = 0;
        std::string snap_key;
        uint64_t    probe_gen = 0;
        bool        want_health_probe = false;
        bool        want_snap_poll    = false;
        bool        is_native_server  = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (server_running_.load() && has_launched_cfg_) {
                snap_host         = valinor_normalize_probe_host(launched_cfg_.host);
                snap_port         = launched_cfg_.port;
                snap_key          = launched_internal_api_key_;
                probe_gen         = launch_generation_;
                want_health_probe = true;
                is_native_server  = (launched_engine_ == "valinor-native" || active_engine_ == "valinor-native");
                want_snap_poll    = !log_state_.active_requests.empty() || is_native_server;
            }
        }
        if (snap_port > 0 && !stop_bg_.load()) {
            std::map<std::string, std::string> hdrs;
            if (!snap_key.empty()) {
                hdrs["Authorization"] = "Bearer " + snap_key;
            }
            int health_status = 0;
            if (want_health_probe) {
                auto hres = valinor_local_http_request("GET", snap_host, snap_port, "/health", "", 1, hdrs);
                health_status = hres.status_code;
                if (hres.status_code == 200 && !hres.body.empty()) {
                    try {
                        json hj = json::parse(hres.body);
                        std::lock_guard<std::mutex> lk(mu_);
                        if (server_running_.load() && has_launched_cfg_ && launch_generation_ == probe_gen) {
                            valinor_apply_health_json(
                                hj, snap_host, snap_port, log_state_, active_engine_, active_model_loaded_);
                            if (active_engine_ == "valinor-native") {
                                is_native_server = true;
                                want_snap_poll   = true;
                            }
                        }
                    } catch (...) {}
                }
            }
            std::string cur_last_sig;
            if (want_snap_poll && !stop_bg_.load() && health_status > 0) {
                auto res = valinor_local_http_request("GET", snap_host, snap_port, "/api/snapshot", "", 1, hdrs);
                if (res.ok && !res.body.empty()) {
                    try {
                        json snap = json::parse(res.body);
                        if (snap.is_object() && snap.contains("last") && snap["last"].is_object()) {
                            const auto & lj = snap["last"];
                            cur_last_sig = std::to_string(parse_task_id_json(lj, "task")) + ":" +
                                           std::to_string(json_num(lj, "t_end", 0.0));
                        }
                        std::lock_guard<std::mutex> lk(mu_);
                        if (server_running_.load() && has_launched_cfg_ && launch_generation_ == probe_gen) {
                            valinor_apply_snapshot_json(
                                snap, snap_host, snap_port, log_state_,
                                active_engine_, active_loop_count_, active_model_loaded_);
                            if (active_engine_ == "valinor-native") {
                                is_native_server = true;
                            }
                        }
                    } catch (...) {}
                }
            }
            uint32_t sender_pid = 0;
            if (!is_native_server) {
                std::lock_guard<std::mutex> lk(mu_);
                for (const auto & rec : log_state_.recent_requests) {
                    if (rec.earlier_run) break;
                    if (rec.task_id < 0 || !rec.client_ip.empty()) continue;
                    if (sender_gen != probe_gen || sender_task != rec.task_id) {
                        sender_gen   = probe_gen;
                        sender_task  = rec.task_id;
                        sender_tries = 0;
                    }
                    // Not every request has a sender (warm-up, extra answers of one request), so give up after a few.
                    if (sender_tries < 4) sender_pid = last_server_pid_;
                    break;
                }
            }
            if (sender_pid != 0 && !stop_bg_.load() && health_status > 0) {
                ++sender_tries;
                auto rres = valinor_local_http_request("GET", snap_host, snap_port, "/api/requests?limit=80", "", 1, hdrs);
                if (rres.ok && !rres.body.empty()) {
                    try {
                        json rarr = json::parse(rres.body);
                        std::lock_guard<std::mutex> lk(mu_);
                        if (launch_generation_ == probe_gen) {
                            valinor_apply_request_senders_json(rarr, sender_pid, log_state_);
                        }
                    } catch (...) {}
                }
            }
            if (is_native_server && !stop_bg_.load() && health_status > 0) {
                const auto now_tp = std::chrono::steady_clock::now();
                const bool need_reqs =
                    (last_req_poll_gen != probe_gen) ||
                    (!cur_last_sig.empty() && cur_last_sig != last_req_sig) ||
                    (last_req_poll_at == std::chrono::steady_clock::time_point{}) ||
                    (now_tp - last_req_poll_at >= std::chrono::seconds(5));
                if (need_reqs) {
                    auto rres = valinor_local_http_request("GET", snap_host, snap_port, "/api/requests?limit=80", "", 1, hdrs);
                    if (rres.ok && !rres.body.empty()) {
                        try {
                            json rarr = json::parse(rres.body);
                            std::lock_guard<std::mutex> lk(mu_);
                            if (server_running_.load() && has_launched_cfg_ && launch_generation_ == probe_gen) {
                                valinor_apply_requests_json(rarr, log_state_);
                            }
                            last_req_poll_gen = probe_gen;
                            last_req_sig      = cur_last_sig;
                            last_req_poll_at  = now_tp;
                        } catch (...) {}
                    }
                }
            }
        }

        for (int i = 0; i < 10 && !stop_bg_.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}

// ============================================================================
// ROCm Discovery (Windows delay-load & Linux dlopen)
// ============================================================================
bool ValinorLauncherCore::probe_rocm_locked(const std::string & manual_dir) {
    if (simulate_no_rocm_) {
        rocm_available_ = false;
        rocm_detected_dir_.clear();
        rocm_error_kind_ = "rocm";
        rocm_error_ = "Simulated ROCm-not-found mode (--simulate-no-rocm).";
        return false;
    }

#if defined(_WIN32)
    auto paths = setup_win_rocm_paths(manual_dir.empty() ? settings_.rocm_dir : manual_dir, true);
    std::error_code ec;
    const fs::path exe_dir = fs::u8path(valinor_get_exe_dir());

    auto fail_probe = [&](const char * kind, const std::string & msg) -> bool {
        rocm_available_  = false;
        rocm_error_kind_ = kind;
        rocm_error_      = msg;
        rocm_detected_dir_.clear();
        return false;
    };

    // Helper: check a non-ROCm Valinor core DLL (ggml-base.dll / ggml-cpu.dll).
    // Neither depends on amdhip64/hipblas; failure means a bundled runtime DLL
    // (e.g. libomp.dll) or Visual C++ Redistributable (x64) is missing, NOT ROCm.
    auto check_core_dll = [&](const wchar_t * wname, const char * name, HMODULE & out_mod) -> bool {
        out_mod = LoadLibraryW(wname);
        if (out_mod) return true;
        DWORD e = GetLastError();
        char buf[512];
        if (!fs::is_regular_file(exe_dir / wname, ec)) {
            std::snprintf(buf, sizeof(buf),
                "Missing %s in the Valinor folder (Win32 error %lu). "
                "Reinstall Valinor to restore missing application files.",
                name, (unsigned long) e);
        } else if (!fs::is_regular_file(exe_dir / L"libomp.dll", ec)) {
            std::snprintf(buf, sizeof(buf),
                "Could not load %s (Win32 error %lu) - OpenMP runtime (libomp.dll) is missing from the Valinor folder. "
                "This is not a ROCm issue; reinstall Valinor or install the Microsoft Visual C++ Redistributable (x64).",
                name, (unsigned long) e);
        } else {
            std::snprintf(buf, sizeof(buf),
                "Could not load %s (Win32 error %lu) - a non-ROCm runtime dependency (such as OpenMP or Visual C++ Redistributable x64) "
                "could not be loaded. Reinstall Valinor or install the Microsoft Visual C++ Redistributable (x64).",
                name, (unsigned long) e);
        }
        return fail_probe("runtime", buf);
    };

    HMODULE h_base = nullptr;
    HMODULE h_cpu  = nullptr;
    HMODULE h_hip  = nullptr;
    auto free_probes = [&]() {
        if (h_hip)  { FreeLibrary(h_hip);  h_hip  = nullptr; }
        if (h_cpu)  { FreeLibrary(h_cpu);  h_cpu  = nullptr; }
        if (h_base) { FreeLibrary(h_base); h_base = nullptr; }
    };

    // Stage 1: Verify core non-ROCm DLLs first so missing OpenMP / VC++ CRT DLLs
    // are never misreported as "ROCm Missing".
    if (!check_core_dll(L"ggml-base.dll", "ggml-base.dll", h_base)) {
        free_probes();
        return false;
    }
    if (!check_core_dll(L"ggml-cpu.dll", "ggml-cpu.dll", h_cpu)) {
        free_probes();
        return false;
    }

    // Stage 2: Verify HIP / ROCm runtime (ggml-hip.dll -> amdhip64_7.dll + hipblas.dll).
    h_hip = LoadLibraryW(L"ggml-hip.dll");
    if (!h_hip) {
        DWORD hip_err = GetLastError();
        char buf[512];
        if (!fs::is_regular_file(exe_dir / L"ggml-hip.dll", ec)) {
            free_probes();
            std::snprintf(buf, sizeof(buf),
                "Missing ggml-hip.dll in the Valinor folder (Win32 error %lu). "
                "Reinstall Valinor to restore missing application files.",
                (unsigned long) hip_err);
            return fail_probe("runtime", buf);
        }

        // Pinpoint whether amdhip64 or hipblas failed to load
        HMODULE h_amdhip = nullptr;
        DWORD amdhip_err = 0;
        for (const wchar_t * dll : { L"amdhip64_7.dll", L"amdhip64_6.dll", L"amdhip64.dll" }) {
            h_amdhip = LoadLibraryW(dll);
            if (h_amdhip) break;
            if (amdhip_err == 0) amdhip_err = GetLastError();
        }
        if (!h_amdhip) {
            free_probes();
            std::snprintf(buf, sizeof(buf),
                "AMD ROCm runtime (amdhip64_7.dll) not found (Win32 error %lu). "
                "Auto-download AMD ROCm 10.2 (TheRock) or select your existing ROCm folder.",
                (unsigned long) amdhip_err);
            return fail_probe("rocm", buf);
        }

        HMODULE h_hipblas = LoadLibraryW(L"hipblas.dll");
        DWORD hipblas_err = h_hipblas ? 0 : GetLastError();
        if (h_hipblas) FreeLibrary(h_hipblas);
        FreeLibrary(h_amdhip);
        free_probes();

        if (!h_hipblas) {
            std::snprintf(buf, sizeof(buf),
                "Found AMD HIP runtime, but could not load hipblas.dll (Win32 error %lu). "
                "Auto-download AMD ROCm 10.2 (TheRock) or select a complete ROCm folder.",
                (unsigned long) hipblas_err);
            return fail_probe("rocm", buf);
        }

        std::snprintf(buf, sizeof(buf),
            "Could not load ggml-hip.dll (Win32 error %lu) even though AMD HIP and hipBLAS loaded. "
            "Verify your AMD ROCm 10.2 (TheRock) runtime version matches this Valinor build.",
            (unsigned long) hip_err);
        return fail_probe("rocm", buf);
    }

    // Stage 3: Load llama-common.dll (keeps it loaded for delay-loaded launcher calls).
    HMODULE hm = LoadLibraryW(L"llama-common.dll");
    free_probes();
    if (!hm) {
        DWORD e = GetLastError();
        char buf[384];
        std::snprintf(buf, sizeof(buf),
            "Could not load llama-common.dll (Win32 error %lu) - verify all Valinor DLLs "
            "(llama.dll, ggml.dll, llama-common.dll) are present in the application folder.",
            (unsigned long) e);
        return fail_probe("runtime", buf);
    }
    rocm_available_ = true;
    rocm_error_.clear();
    rocm_error_kind_.clear();
    // Locate which directory actually holds amdhip64*.dll
    rocm_detected_dir_.clear();
    for (const auto & p : paths) {
        fs::path dp(p);
        for (const wchar_t * dll : { L"amdhip64_7.dll", L"amdhip64_6.dll", L"amdhip64.dll" }) {
            if (fs::is_regular_file(dp / dll, ec)) {
                rocm_detected_dir_ = to_utf8(dp.wstring());
                break;
            }
        }
        if (!rocm_detected_dir_.empty()) break;
    }
    if (rocm_detected_dir_.empty() && !paths.empty()) {
        rocm_detected_dir_ = to_utf8(paths.front());
    }
    return true;
#else
    std::vector<fs::path> candidates;
    std::error_code ec;
    auto add_root = [&](const fs::path & r) {
        if (r.empty()) return;
        candidates.push_back(r / "lib");
        candidates.push_back(r / "lib64");
        candidates.push_back(r);
    };
    if (!manual_dir.empty()) add_root(fs::path(manual_dir));
    if (!settings_.rocm_dir.empty()) add_root(fs::path(settings_.rocm_dir));
    add_root(fs::path(valinor_get_data_dir()) / "rocm-10.2");
    add_root(fs::path(valinor_get_data_dir()) / "rocm");
    if (const char * ev = std::getenv("ROCM_PATH"); ev && ev[0]) add_root(fs::path(ev));
    if (const char * home = std::getenv("HOME"); home && home[0]) {
        add_root(fs::path(home) / "rocm-10.2");
        add_root(fs::path(home) / "rocm");
    }
    add_root("/opt/rocm-10.2");
    add_root("/opt/rocm");
    add_root("/usr/lib/x86_64-linux-gnu");
#ifdef VALINOR_ROCM_HINT_ROOT
    if (VALINOR_ROCM_HINT_ROOT[0] != '\0') add_root(fs::path(VALINOR_ROCM_HINT_ROOT));
#endif

    for (const auto & dir : candidates) {
        if (!fs::is_directory(dir, ec)) continue;
        for (const char * so : { "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so" }) {
            fs::path cand = dir / so;
            if (fs::exists(cand, ec)) {
                void * h = dlopen(cand.c_str(), RTLD_LAZY | RTLD_LOCAL);
                if (h) {
                    dlclose(h);
                    rocm_available_    = true;
                    rocm_error_.clear();
                    rocm_error_kind_.clear();
                    rocm_detected_dir_ = fs::weakly_canonical(dir, ec).string();
                    if (rocm_detected_dir_.empty()) rocm_detected_dir_ = dir.string();
                    return true;
                }
            }
        }
    }

    // Fallback: try system default dynamic linker path
    for (const char * so : { "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so" }) {
        void * h = dlopen(so, RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            dlclose(h);
            rocm_available_    = true;
            rocm_error_.clear();
            rocm_error_kind_.clear();
            rocm_detected_dir_ = "(system library path)";
            return true;
        }
    }

    rocm_available_ = false;
    rocm_detected_dir_.clear();
    rocm_error_kind_ = "rocm";
    rocm_error_ = "AMD ROCm runtime (libamdhip64.so.7) not found. Auto-download AMD ROCm 10.2 (TheRock) or select your ROCm folder.";
    return false;
#endif
}

std::string ValinorLauncherCore::detected_rocm_family() const {
    std::lock_guard<std::mutex> lk(mu_);
    // Prefer discrete AMD GPU (largest VRAM) over integrated iGPU (e.g. Ryzen 610M RDNA2 alongside RX 9070 XT RDNA4)
    const valinor_gpu_info * best = nullptr;
    for (const auto & g : hw_snap_.gpus) {
        if (g.arch == VALINOR_GPU_OTHER) continue;
        if (!best ||
            (g.is_discrete && !best->is_discrete) ||
            (g.is_discrete == best->is_discrete && g.vram_total_mib > best->vram_total_mib)) {
            best = &g;
        }
    }
    if (best) {
        if (best->arch == VALINOR_GPU_RDNA4) return "gfx120X";
        if (best->arch == VALINOR_GPU_RDNA3) return "gfx110X";
        if (best->arch == VALINOR_GPU_RDNA2) return "gfx103X";
    }
    // Fallback from telemetry device_id even if ROCm isn't loaded yet
    const ValinorGpuTelemetry * best_t = nullptr;
    for (const auto & g : hw_telem_.all_gpus) {
        if (!g.is_amd) continue;
        if (!best_t ||
            (g.is_discrete && !best_t->is_discrete) ||
            (g.is_discrete == best_t->is_discrete && g.vram_total_mib > best_t->vram_total_mib)) {
            best_t = &g;
        }
    }
    if (best_t) {
        uint32_t d = best_t->device_id;
        if (d == 0x7550 || d == 0x7590 || (d >= 0x7550 && d <= 0x75FF)) return "gfx120X";
        if (d == 0x744C || d == 0x7448 || d == 0x747E || d == 0x7480 || (d >= 0x7440 && d <= 0x74FF)) return "gfx110X";
        if (d == 0x73AF || d == 0x73BF || d == 0x73DF || d == 0x73EF || d == 0x73FF) return "gfx103X";
    }
    return "gfx110X";
}

// ============================================================================
// Persistence (JSON in config dir + legacy Windows .ini auto-migration)
// ============================================================================
void ValinorLauncherCore::maybe_import_legacy_win_ini() {
#if defined(_WIN32)
    std::error_code ec;
    fs::path cfg_dir  = fs::u8path(valinor_get_config_dir());
    fs::path json_p   = cfg_dir / L"launcher.json";
    fs::path ini_p    = cfg_dir / L"launcher.ini";
    if (fs::is_regular_file(json_p, ec) || !fs::is_regular_file(ini_p, ec)) {
        return;
    }

    auto read_ini_cfg = [](const std::wstring & path, LauncherConfig & out) {
        auto rs = [&](const wchar_t * k, const std::string & d) {
            wchar_t buf[MAX_PATH * 4] = {};
            GetPrivateProfileStringW(L"Config", k, to_wide(d).c_str(), buf, (DWORD) (sizeof(buf)/sizeof(buf[0])), path.c_str());
            return to_utf8(buf);
        };
        out.model_path   = rs(L"ModelPath", "");
        out.draft_path   = rs(L"DraftPath", "");
        out.vocab_path   = rs(L"VocabPath", "");
        out.mmproj_path  = rs(L"MmprojPath", "");
        out.host         = rs(L"Host", "127.0.0.1");
        out.port         = (int) GetPrivateProfileIntW(L"Config", L"Port", 18480, path.c_str());
        out.extra_args   = rs(L"ExtraArgs", "");
        out.autopilot    = GetPrivateProfileIntW(L"Config", L"Autopilot", 1, path.c_str()) != 0;
        if (GetPrivateProfileIntW(L"Config", L"HasTuning", 0, path.c_str()) != 0) {
            out.n_ctx        = (int) GetPrivateProfileIntW(L"Config", L"Context", out.n_ctx, path.c_str());
            out.n_gpu_layers = (int) GetPrivateProfileIntW(L"Config", L"GpuLayers", out.n_gpu_layers, path.c_str());
            out.n_batch      = (int) GetPrivateProfileIntW(L"Config", L"Batch", out.n_batch, path.c_str());
            out.n_ubatch     = (int) GetPrivateProfileIntW(L"Config", L"UBatch", out.n_ubatch, path.c_str());
            out.cache_ram    = (int) GetPrivateProfileIntW(L"Config", L"CacheRam", out.cache_ram, path.c_str());
            out.kv_preset    = rs(L"KvPreset", out.kv_preset);
            parse_legacy_kv_preset(out.kv_preset, out.kv_type_k, out.kv_type_v);
            sync_kv_preset_from_types(out);
            out.topology     = (int) GetPrivateProfileIntW(L"Config", L"Topology", out.topology, path.c_str());
            out.ple_ram      = (int) GetPrivateProfileIntW(L"Config", L"PleRam", out.ple_ram, path.c_str());
            out.draft_nmax   = rs(L"DraftNMax", out.draft_nmax);
        }
    };

    read_ini_cfg(ini_p.wstring(), cfg_);
    wchar_t rbuf[MAX_PATH * 2] = {};
    GetPrivateProfileStringW(L"Paths", L"RocmDir", L"", rbuf, (DWORD) (sizeof(rbuf)/sizeof(rbuf[0])), ini_p.wstring().c_str());
    if (rbuf[0]) settings_.rocm_dir = to_utf8(rbuf);

    // Migrate legacy profiles\*.ini -> profiles\*.json
    fs::path pdir = cfg_dir / L"profiles";
    if (fs::is_directory(pdir, ec)) {
        for (const auto & e : fs::directory_iterator(pdir, ec)) {
            if (!e.is_regular_file(ec)) continue;
            if (_wcsicmp(e.path().extension().c_str(), L".ini") != 0) continue;
            wchar_t nbuf[512] = {};
            GetPrivateProfileStringW(L"Profile", L"Name", L"", nbuf, 512, e.path().c_str());
            std::string pname = trim_copy(to_utf8(nbuf));
            if (pname.empty()) pname = to_utf8(e.path().stem().wstring());
            LauncherConfig pcfg;
            read_ini_cfg(e.path().wstring(), pcfg);
            fs::path out_p = pdir / (to_wide(sanitize_profile_filename(pname)) + L".json");
            if (!fs::exists(out_p, ec)) {
                std::ofstream ofs(out_p);
                if (ofs.is_open()) {
                    json pj = { { "name", pname }, { "config", launcher_config_to_json(pcfg) } };
                    ofs << pj.dump(2);
                }
            }
        }
    }
    save_persisted_state();
#endif
}

void ValinorLauncherCore::load_persisted_state() {
    maybe_import_legacy_win_ini();
    load_api_keys_locked();
    sync_active_api_key_file_locked();
    fs::path p = fs::u8path(valinor_get_config_dir()) / "launcher.json";
    std::ifstream ifs(p);
    if (!ifs.is_open()) return;
    bool migrated_legacy_cfg = false;
    try {
        json root = json::parse(ifs);
        const int cfg_schema_ver = (root.contains("config_schema_version") && root["config_schema_version"].is_number_integer())
            ? root["config_schema_version"].get<int>() : 1;
        if (root.contains("config")) {
            launcher_config_apply_patch(cfg_, root["config"]);
        }
        if (cfg_schema_ver < 2 && cfg_.autopilot && cfg_.mmproj_lazy_gpu == "off") {
            cfg_.mmproj_lazy_gpu = "auto";
            migrated_legacy_cfg  = true;
            append_log_locked("[launcher] Migrated legacy launcher.json (config_schema_version " +
                              std::to_string(cfg_schema_ver) + " -> 2): mmproj_lazy_gpu \"off\" -> \"auto\".");
        }
        if (root.contains("active_profile") && root["active_profile"].is_string()) {
            active_profile_ = root["active_profile"].get<std::string>();
        }
        if (root.contains("settings") && root["settings"].is_object()) {
            const auto & s = root["settings"];
            if (s.contains("theme") && s["theme"].is_string()) settings_.theme = s["theme"].get<std::string>();
            if (s.contains("engine_mode") && s["engine_mode"].is_string()) {
                const std::string em = to_lower_copy(s["engine_mode"].get<std::string>());
                settings_.engine_mode = (em == "native") ? "native" : "classic";
            }
            if (s.contains("rocm_dir") && s["rocm_dir"].is_string()) settings_.rocm_dir = s["rocm_dir"].get<std::string>();
            if (s.contains("update_repo") && s["update_repo"].is_string() && !s["update_repo"].get<std::string>().empty()) {
                const std::string loaded_repo = trim_copy(s["update_repo"].get<std::string>());
                if (valinor_is_trusted_update_repo(loaded_repo)) {
                    settings_.update_repo = loaded_repo;
                } else {
                    settings_.update_repo = "chaples55/valinor-llm";
                    append_log_locked("[launcher] Ignored untrusted persisted update_repo \"" + loaded_repo + "\"; locked to chaples55/valinor-llm (use --update-repo on CLI to override).");
                }
            }
            if (s.contains("auto_check_updates") && s["auto_check_updates"].is_boolean()) {
                settings_.auto_check_updates = s["auto_check_updates"].get<bool>();
            }
            if (s.contains("enable_hot_reload") && s["enable_hot_reload"].is_boolean()) {
                settings_.enable_hot_reload = s["enable_hot_reload"].get<bool>();
            }
            if (s.contains("log_collapsed") && s["log_collapsed"].is_boolean()) {
                settings_.log_collapsed = s["log_collapsed"].get<bool>();
            }
            if (s.contains("memd_socket") && s["memd_socket"].is_string()) {
                settings_.memd_socket = s["memd_socket"].get<std::string>();
            }
            if (s.contains("use_memd") && s["use_memd"].is_boolean()) {
                settings_.use_memd = s["use_memd"].get<bool>();
            }
            if (s.contains("scan_dirs") && s["scan_dirs"].is_array()) {
                settings_.scan_dirs.clear();
                for (const auto & item : s["scan_dirs"]) {
                    if (item.is_string() && !item.get<std::string>().empty()) {
                        settings_.scan_dirs.push_back(item.get<std::string>());
                    }
                }
            }
        }
    } catch (...) {
    }
    ifs.close();
    if (migrated_legacy_cfg) {
        save_persisted_state();
    }
}

void ValinorLauncherCore::save_persisted_state() {
    std::error_code ec;
    fs::path dir = fs::u8path(valinor_get_config_dir());
    fs::create_directories(dir, ec);
    fs::path p = dir / "launcher.json";

    json root = {
        { "schema", 1 },
        { "config_schema_version", 2 },
        { "active_profile", active_profile_ },
        { "config", launcher_config_to_json(cfg_) },
        { "settings", {
            { "theme",              settings_.theme },
            { "engine_mode",        settings_.engine_mode },
            { "rocm_dir",           settings_.rocm_dir },
            { "scan_dirs",          settings_.scan_dirs },
            { "update_repo",        settings_.update_repo },
            { "auto_check_updates", settings_.auto_check_updates },
            { "enable_hot_reload",  settings_.enable_hot_reload },
            { "log_collapsed",      settings_.log_collapsed },
            { "memd_socket",        settings_.memd_socket },
            { "use_memd",           settings_.use_memd },
        } },
    };
    std::ofstream ofs(p);
    if (ofs.is_open()) {
        ofs << root.dump(2);
    }
}

void ValinorLauncherCore::load_api_keys_locked() {
    load_api_keys_from_file(get_api_keys_json_path(), api_keys_require_auth_, api_keys_);
}

bool ValinorLauncherCore::save_api_keys_locked() const {
    return save_api_keys_to_file(get_api_keys_json_path(), api_keys_require_auth_, api_keys_);
}

bool ValinorLauncherCore::sync_active_api_key_file_locked() const {
    return sync_active_api_key_file_to_path(get_active_api_key_file_path(), api_keys_require_auth_, api_keys_);
}

size_t ValinorLauncherCore::count_active_api_keys_locked() const {
    size_t n = 0;
    for (const auto & e : api_keys_) {
        if (e.enabled && !e.key.empty() && e.key[0] != '#') ++n;
    }
    return n;
}

bool ValinorLauncherCore::is_api_auth_active_locked() const {
    return api_keys_require_auth_ && count_active_api_keys_locked() > 0;
}

std::string ValinorLauncherCore::api_keys_fingerprint_locked() const {
    if (!is_api_auth_active_locked()) {
        return "off";
    }
    std::vector<std::string> active;
    for (const auto & e : api_keys_) {
        if (e.enabled && !e.key.empty() && e.key[0] != '#') {
            active.push_back(e.key);
        }
    }
    std::sort(active.begin(), active.end());
    std::string joined = "on:";
    for (const auto & k : active) {
        joined += k;
        joined.push_back('\n');
    }
    return valinor_sha256_bytes(reinterpret_cast<const uint8_t *>(joined.data()), joined.size());
}

json ValinorLauncherCore::get_api_keys_json_unlocked() const {
    json arr = json::array();
    size_t active_cnt = 0;
    for (const auto & e : api_keys_) {
        if (e.enabled && !e.key.empty() && e.key[0] != '#') ++active_cnt;
        arr.push_back({
            { "id",         e.id },
            { "name",       e.name },
            { "key",        e.key },
            { "masked_key", mask_api_key(e.key) },
            { "enabled",    e.enabled },
            { "created_at", e.created_at },
        });
    }
    const bool auth_active = api_keys_require_auth_ && active_cnt > 0;
    return json {
        { "require_auth",     api_keys_require_auth_ },
        { "auth_active",      auth_active },
        { "active_count",     active_cnt },
        { "total_count",      api_keys_.size() },
        { "active_file_path", get_active_api_key_file_path().u8string() },
        { "keys",             arr },
    };
}

void ValinorLauncherCore::refresh_profile_list_locked() {
    profile_names_.clear();
    std::error_code ec;
    fs::path pdir = fs::u8path(valinor_get_config_dir()) / "profiles";
    if (!fs::is_directory(pdir, ec)) return;
    for (const auto & e : fs::directory_iterator(pdir, ec)) {
        if (!e.is_regular_file(ec)) continue;
        if (to_lower_copy(e.path().extension().u8string()) != ".json") continue;
        std::ifstream ifs(e.path());
        if (!ifs.is_open()) continue;
        try {
            json pj = json::parse(ifs);
            std::string name = pj.value("name", e.path().stem().u8string());
            if (!name.empty()) profile_names_.push_back(name);
        } catch (...) {
        }
    }
    std::sort(profile_names_.begin(), profile_names_.end(), [](const std::string & a, const std::string & b) {
        return to_lower_copy(a) < to_lower_copy(b);
    });
}

// ============================================================================
// Autopilot Plan Calculation
// ============================================================================
void valinor_apply_other_vram(valinor_gpu_info & g, uint64_t other_mib, uint64_t & budget_seen) {
    budget_seen     = std::max(budget_seen, g.vram_budget_mib);
    g.vram_used_mib = std::min(other_mib, g.vram_total_mib);
    g.vram_free_mib = g.vram_total_mib - g.vram_used_mib;
    if (budget_seen > 0) {
        g.vram_budget_mib = std::max<uint64_t>(1, std::min(budget_seen, g.vram_free_mib)); // 0 would mean "not reported"
    }
    g.is_free = valinor_gpu_is_free_for_plan(g);
}

// Splits what is in use into our own server and everything else.
void ValinorLauncherCore::track_other_vram_locked(ValinorHwTelemetry & sample) const {
    const bool running = server_running_.load();
    const bool loading = running && log_state_.phase == ValinorServerPhase::LOADING;
    for (size_t i = 0; i < sample.all_gpus.size(); ++i) {
        auto & g = sample.all_gpus[i];
        if (!running) {
            g.other_vram_mib = g.vram_used_mib;
        } else if (loading || g.server_vram_mib < 0) {
            // The two readings are not taken at the same instant, which matters while memory is being filled.
            const uint64_t last = i < hw_telem_.all_gpus.size() ? hw_telem_.all_gpus[i].other_vram_mib : g.vram_used_mib;
            g.other_vram_mib = std::min(last, g.vram_used_mib);
        } else {
            g.other_vram_mib = g.vram_used_mib - std::min(g.vram_used_mib, (uint64_t) g.server_vram_mib);
        }
    }
}

// The probe counts our own running server as used memory. Plan for what will be there once it has stopped.
void ValinorLauncherCore::apply_other_vram_locked() {
    std::vector<const ValinorGpuTelemetry *> amd;
    plan_other_vram_.clear();
    for (const auto & t : hw_telem_.all_gpus) {
        plan_other_vram_.push_back(t.other_vram_mib);
        if (t.is_amd) amd.push_back(&t);
    }
    const auto same_card = [](const ValinorGpuTelemetry * t, const valinor_gpu_info & g) {
        const uint64_t a = t->vram_total_mib, b = g.vram_total_mib;
        return (a > b ? a - b : b - a) <= 64;
    };
    for (auto & g : hw_snap_.gpus) {
        const ValinorGpuTelemetry * hit = nullptr;
        if (g.kfd_index >= 0 && g.kfd_index < (int) amd.size() && same_card(amd[(size_t) g.kfd_index], g)) {
            hit = amd[(size_t) g.kfd_index];
        } else {
            for (const auto * t : amd) {
                if (same_card(t, g)) { hit = t; break; }
            }
        }
        if (hit) valinor_apply_other_vram(g, hit->other_vram_mib, vram_budget_seen_[g.kfd_index]);
    }
}

// True when other apps took or freed enough VRAM that the plan and the estimate should be made again.
bool ValinorLauncherCore::other_vram_moved_locked() {
    std::vector<uint64_t> now;
    bool moved = false, settled = true;
    for (size_t i = 0; i < hw_telem_.all_gpus.size(); ++i) {
        const auto & g = hw_telem_.all_gpus[i];
        const uint64_t cur = g.other_vram_mib;
        now.push_back(cur);
        if (!g.is_amd || (!g.is_discrete && g.vram_total_mib < 16384)) continue; // small integrated GPUs are never planned for
        const auto away = [cur](const std::vector<uint64_t> & v, size_t k) { return k >= v.size() ? 0 : cur > v[k] ? cur - v[k] : v[k] - cur; };
        moved   = moved || away(plan_other_vram_, i) >= 192;
        settled = settled && away(prev_other_vram_, i) < 96;
    }
    prev_other_vram_ = std::move(now);
    if (cfg_.model_path.empty()) {
        return false;
    }
    const auto t = std::chrono::steady_clock::now();
    if (server_running_.load()) {
        // A loaded model stays as it is. Only settings waiting for a restart depend on what is free.
        if (!moved || log_state_.phase == ValinorServerPhase::LOADING || !compute_diff_locked().requires_restart) return false;
    } else if (!moved && !showing_launched_estimate_) {
        return false;
    }
    // While another app is still filling its memory, look every few seconds. The Native estimate starts a process.
    const bool slow = !settled || effective_engine_locked(cfg_) == "valinor-native";
    if (slow && last_vram_replan_ != std::chrono::steady_clock::time_point{} && t - last_vram_replan_ < std::chrono::seconds(4)) {
        return false;
    }
    last_vram_replan_ = t;
    return true;
}

void ValinorLauncherCore::recompute_plan_locked(bool overwrite_fields) {
    // On Windows, valinor_probe_hw/model/compute_plan live in delay-loaded llama-common.dll.
    // On Linux, valinor-autopilot.cpp is compiled directly into valinor-launcher (no ROCm needed!).
#if defined(_WIN32)
    if (!rocm_available_) {
        current_plan_ = valinor_plan{};
        current_plan_.active = false;
        current_plan_.skip_reason = "ROCm runtime not detected";
        return;
    }
#endif

    hw_snap_ = valinor_probe_hw();
    apply_other_vram_locked();

    valinor_model_snapshot msnap;
    const std::string eff_draft_path  = (cfg_.draft_path  == "__model_default__") ? "" : cfg_.draft_path;
    const std::string eff_mmproj_path = (cfg_.mmproj_path == "__model_default__") ? "" : cfg_.mmproj_path;
    if (!cfg_.model_path.empty()) {
        msnap = valinor_probe_model(cfg_.model_path, eff_draft_path);
        if (!eff_mmproj_path.empty()) {
            msnap.mmproj_path = eff_mmproj_path;
            std::error_code ec;
            if (fs::is_regular_file(fs::u8path(eff_mmproj_path), ec)) {
                msnap.mmproj_bytes = (uint64_t) fs::file_size(fs::u8path(eff_mmproj_path), ec);
            }
        }
    }

    valinor_user_overrides ov;
    ov.model_path  = cfg_.model_path;
    ov.draft_path  = eff_draft_path;
    ov.mmproj_path = eff_mmproj_path;
    if (!overwrite_fields && cfg_.n_ctx > 0) {
        ov.ctx_explicit = true;
        ov.ctx_value    = cfg_.n_ctx;
    }
    if (!overwrite_fields && cfg_.cache_ram >= 0) {
        ov.cache_ram_explicit = true;
        ov.cache_ram_value    = cfg_.cache_ram;
    }
    if (cfg_.ple_ram == 1) { ov.ple_ram_env_explicit = true; ov.ple_ram_env_value = true; }
    else if (cfg_.ple_ram == 2) { ov.ple_ram_env_explicit = true; ov.ple_ram_env_value = false; }

    if (cfg_.topology == 1) { ov.tp_explicit = true; ov.tp_value = false; }
    else if (cfg_.topology == 2) { ov.tp_explicit = true; ov.tp_value = true; }
    else if (cfg_.topology == 3) { ov.tp_explicit = true; ov.tp_value = true; ov.tp_same_gpu_explicit = true; }

    if (!overwrite_fields) {
        const std::string c_ctk = kv_type_to_classic_flag(cfg_.kv_type_k);
        const std::string c_ctv = kv_type_to_classic_flag(cfg_.kv_type_v);
        if (!c_ctk.empty()) { ov.ctk_explicit = true; ov.ctk_value = c_ctk; }
        if (!c_ctv.empty()) { ov.ctv_explicit = true; ov.ctv_value = c_ctv; }
    }
    if (cfg_.kv_host_sparse == "on")       { ov.kv_host_sparse_explicit = true; ov.kv_host_sparse_value = true; }
    else if (cfg_.kv_host_sparse == "off") { ov.kv_host_sparse_explicit = true; ov.kv_host_sparse_value = false; }

    if (cfg_.parallel > 0) { ov.parallel_explicit = true; ov.parallel_value = cfg_.parallel; }
    if (cfg_.mmproj_lazy_gpu == "on")       { ov.mmproj_lazy_gpu_explicit = true; ov.mmproj_lazy_gpu_value = true; }
    else if (cfg_.mmproj_lazy_gpu == "off") { ov.mmproj_lazy_gpu_explicit = true; ov.mmproj_lazy_gpu_value = false; }

    current_plan_ = valinor_compute_plan(hw_snap_, msnap, ov);

    if (overwrite_fields) {
        // CAT4-R2-08: When running Valinor Native with Autopilot enabled, do not let
        // Classic valinor_compute_plan(...) overwrite Native Autopilot sizing fields
        // (n_ctx, n_batch, n_ubatch, cache_ram, kv_type_k, kv_type_v).
        const bool native_autopilot = (settings_.engine_mode == "native" && cfg_.autopilot);
        if (!native_autopilot) {
            if (current_plan_.active) {
                cfg_.n_ctx        = current_plan_.n_ctx > 0 ? current_plan_.n_ctx : 65536;
                cfg_.n_batch      = current_plan_.n_batch > 0 ? current_plan_.n_batch : 8192;
                cfg_.n_ubatch     = current_plan_.n_ubatch > 0 ? current_plan_.n_ubatch : cfg_.n_batch;
                cfg_.cache_ram    = current_plan_.cache_ram_mib;
                cfg_.n_gpu_layers = current_plan_.n_gpu_layers >= 0 ? current_plan_.n_gpu_layers : 99;
                cfg_.kv_type_k    = "q8_0";
                cfg_.kv_type_v    = "q4_0";
                sync_kv_preset_from_types(cfg_);
                cfg_.draft_nmax   = current_plan_.spec_n_max > 0 ? std::to_string(current_plan_.spec_n_max) : "Auto";
                if (cfg_.vocab_path.empty() && !eff_draft_path.empty()) {
                    std::string dv = discover_default_draft_vocab(current_plan_, cfg_.model_path, eff_draft_path);
                    if (!dv.empty()) cfg_.vocab_path = "__model_default__";
                }
            } else {
                uint64_t best_free = 0, best_tot = 0;
                for (const auto & g : hw_snap_.gpus) {
                    if ((g.is_discrete || g.is_unified) && g.vram_free_mib > best_free) {
                        best_free = g.vram_free_mib;
                        best_tot  = g.vram_total_mib;
                    }
                }
                apply_vram_ram_baseline_defaults(cfg_, best_tot, best_free, hw_snap_.ram_avail_mib);
            }
        } else if (current_plan_.active && cfg_.vocab_path.empty() && !eff_draft_path.empty()) {
            std::string dv = discover_default_draft_vocab(current_plan_, cfg_.model_path, eff_draft_path);
            if (!dv.empty()) cfg_.vocab_path = "__model_default__";
        }
    }
}

std::string ValinorLauncherCore::format_plan_summary_locked() const {
    if (!rocm_available_) {
        return "ROCm runtime not detected — auto-download AMD ROCm 10.2 or select a ROCm folder to enable launch.";
    }
    const auto & p = current_plan_;
    if (p.active) {
        std::ostringstream oss;
        if (p.same_gpu_tp)   oss << "Safe Plan: Same-GPU TP=2 (diag)";
        else if (p.use_tp)   oss << "Safe Plan: Dual-GPU TP=2 (" << p.tp_expert_pct0 << "/" << (100 - p.tp_expert_pct0) << ")";
        else {
            oss << "Safe Plan: Single-GPU";
            if (p.set_hip_visible) oss << " (HIP=" << p.hip_visible_value << ")";
        }
        oss << " | " << p.model.arch
            << " (exp " << (int) ((double) p.model.expert_bytes / (1024.0*1024.0*1024.0) + 0.5) << "G";
        if (p.model.ple_bytes > 0) oss << ", ple " << (int) ((double) p.model.ple_bytes / (1024.0*1024.0*1024.0) + 0.5) << "G";
        oss << ", dense " << (int) ((double) p.model.dense_bytes / (1024.0*1024.0*1024.0) + 0.5) << "G)";
        oss << " | " << p.host_tier_desc;
        if (p.has_ple) oss << " | PLE=" << (p.ple_in_ram ? "RAM" : "disk");
        if (p.model.draft_kind != VALINOR_DRAFT_NONE) oss << " | draft=" << valinor_draft_kind_name(p.model.draft_kind);
        if (p.kv_host_sparse) oss << " | kv-host";
        if (p.spec_prefill_evict_tokens > 0) oss << " | spec-evict";
        if (p.mmproj_lazy_gpu) oss << " | mmproj=lazy";
        if (!p.warnings.empty()) oss << " | WARN: " << p.warnings[0];
        if (is_api_auth_active_locked()) {
            const size_t n = count_active_api_keys_locked();
            oss << " | API Auth: " << n << (n == 1 ? " key" : " keys");
        }
        return oss.str();
    }
    if (cfg_.model_path.empty()) {
        std::string msg = "Select a local GGUF model (from dropdown or Browse) to compute hardware-safe defaults.";
        if (is_api_auth_active_locked()) {
            const size_t n = count_active_api_keys_locked();
            msg += " | API Auth: " + std::to_string(n) + (n == 1 ? " key" : " keys");
        }
        return msg;
    }
    std::string gp = "Generic Plan: " + p.skip_reason;
    if (is_api_auth_active_locked()) {
        const size_t n = count_active_api_keys_locked();
        gp += " | API Auth: " + std::to_string(n) + (n == 1 ? " key" : " keys");
    }
    return gp;
}

std::string ValinorLauncherCore::format_hw_banner_locked() const {
    std::ostringstream oss;
    int amd_cnt = 0;
    for (const auto & g : hw_telem_.all_gpus) {
        if (g.is_amd && g.is_discrete) {
            if (amd_cnt > 0) oss << " + ";
            oss << g.name << " (" << (int) ((double) g.vram_total_mib / 1024.0 + 0.5) << " GiB)";
            ++amd_cnt;
        }
    }
    if (amd_cnt == 0 && hw_telem_.has_gpu) {
        oss << hw_telem_.primary_gpu.name << " (" << (int) ((double) hw_telem_.primary_gpu.vram_total_mib / 1024.0 + 0.5) << " GiB)";
    } else if (amd_cnt == 0) {
        oss << "No discrete AMD GPU detected";
    }
    if (hw_telem_.ram_total_mib > 0) {
        oss << " · " << (int) ((double) hw_telem_.ram_total_mib / 1024.0 + 0.5) << " GiB RAM";
    }
    return oss.str();
}

// ============================================================================
// Pre-Load Estimated VRAM (Native async dry-run + Classic plan fallback)
// ============================================================================
std::string ValinorLauncherCore::compute_vram_estimate_fingerprint_locked() const {
    const std::string eff = effective_engine_locked(cfg_);
    std::ostringstream oss;
    oss << eff
        << "|" << cfg_.model_path
        << "|" << cfg_.draft_path
        << "|" << cfg_.draft_nmax
        << "|" << cfg_.mmproj_path
        << "|" << cfg_.n_ctx
        << "|" << cfg_.kv_type_k
        << "|" << cfg_.kv_type_v
        << "|" << cfg_.topology
        << "|" << (cfg_.autopilot ? 1 : 0)
        << "|" << cfg_.mmproj_lazy_gpu
        << "|" << cfg_.parallel
        << "|" << cfg_.n_batch
        << "|" << cfg_.n_ubatch
        << "|" << cfg_.cache_ram
        << "|" << cfg_.cache_disk_mib
        << "|" << cfg_.kv_host_sparse
        << "|" << cfg_.ubatch_fit_nkv
        << "|" << cfg_.spec_skip_taps
        << "|" << cfg_.spec_prefill_evict
        << "|" << cfg_.loop_adapter_path
        << "|" << cfg_.loop_count
        << "|" << cfg_.loop_start
        << "|" << cfg_.loop_end
        << "|" << cfg_.loop_kv_mode
        << "|" << cfg_.extra_args;
    for (const auto & l : cfg_.loras) {
        if (!l.enabled || l.path.empty()) continue;
        oss << "|lora:" << l.id << "=" << l.path << ":" << format_lora_scale(l.scale) << ":" << (l.default_on ? 1 : 0);
    }
    return oss.str();
}

const valinor_gpu_info * ValinorLauncherCore::main_gpu_locked() const {
    const valinor_gpu_info * best = nullptr;
    for (const auto & g : hw_snap_.gpus) {
        if (!g.is_discrete && !g.is_unified) continue;
        if (!best ||
            (g.is_discrete && !best->is_discrete) ||
            (g.is_discrete == best->is_discrete && g.vram_total_mib > best->vram_total_mib)) {
            best = &g;
        }
    }
    return best;
}

// The limit is what other apps leave free, and what it would be without them tells the UI whom to blame.
void ValinorLauncherCore::apply_usable_limit_locked(ValinorVramEstimate & est) const {
    const valinor_gpu_info * g = main_gpu_locked();
    est.idle_budget_mib = est.budget_vram_mib;
    if (!g || g->vram_total_mib <= 1024) {
        return;
    }
    const auto seen = vram_budget_seen_.find(g->kfd_index);
    est.idle_budget_mib = seen != vram_budget_seen_.end() && seen->second > 0 ? seen->second : g->vram_total_mib - 768;
    est.other_vram_mib  = g->vram_used_mib;
    const uint64_t before = est.budget_vram_mib;
    est.budget_vram_mib = std::max<uint64_t>(1, std::min(est.idle_budget_mib, g->vram_free_mib));
    // "Does not fit" can also mean "not supported", which more memory does not change
    if (est.total_vram_mib > 0 && (est.fits || est.total_vram_mib > before)) {
        est.fits = est.total_vram_mib <= est.budget_vram_mib;
    }
}

ValinorVramEstimate ValinorLauncherCore::compute_classic_vram_estimate_locked() const {
    ValinorVramEstimate est;
    // Without the file nothing is known about the model, and a guess would read as "it fits".
    if (cfg_.model_path.empty() || missing_files_.count("model_path")) {
        return est;
    }

    est.available = true;
    est.pending   = false;
    est.source    = "classic-plan";
    est.has_mmproj = (!cfg_.mmproj_path.empty());

    // Resolve primary GPU physical VRAM and usable budget
    uint64_t gpu_total = 0;
    uint64_t gpu_budget = 0;
    const valinor_gpu_info * best_hw = main_gpu_locked();
    if (best_hw) {
        gpu_total = best_hw->vram_total_mib;
        if (best_hw->vram_budget_mib > 0) {
            gpu_budget = best_hw->vram_budget_mib;
        } else if (gpu_total > 1024) {
            gpu_budget = gpu_total - 768;
        } else {
            gpu_budget = gpu_total;
        }
    } else {
        const ValinorGpuTelemetry * best_t = nullptr;
        for (const auto & g : hw_telem_.all_gpus) {
            if (!g.is_amd) continue;
            if (!best_t ||
                (g.is_discrete && !best_t->is_discrete) ||
                (g.is_discrete == best_t->is_discrete && g.vram_total_mib > best_t->vram_total_mib)) {
                best_t = &g;
            }
        }
        if (best_t) {
            gpu_total  = best_t->vram_total_mib;
            gpu_budget = (gpu_total > 1024) ? (gpu_total - 768) : gpu_total;
        }
    }
    est.gpu_total_mib   = gpu_total;
    est.budget_vram_mib = gpu_budget;
    apply_usable_limit_locked(est);
    gpu_budget = est.budget_vram_mib;

    int world = 1;
    if (current_plan_.active && current_plan_.use_tp && !current_plan_.same_gpu_tp) {
        world = 2;
    } else if (cfg_.topology == 2) {
        int amd_disc = 0;
        for (const auto & g : hw_telem_.all_gpus) {
            if (g.is_amd && g.is_discrete) ++amd_disc;
        }
        if (amd_disc >= 2) world = 2;
    }
    est.world_size = world;

    // Resolve model byte sizes (prefer probed plan, fallback to local_files_ or file_size)
    uint64_t total_bytes  = current_plan_.model.total_bytes;
    uint64_t dense_bytes  = current_plan_.model.dense_bytes;
    uint64_t expert_bytes = current_plan_.model.expert_bytes;
    uint64_t draft_bytes  = current_plan_.model.draft_bytes;
    uint64_t mmproj_bytes = current_plan_.model.mmproj_bytes;

    if (total_bytes == 0) {
        for (const auto & f : local_files_) {
            if (f.path == cfg_.model_path && f.total_bytes > 0) {
                total_bytes = f.total_bytes;
                break;
            }
        }
    }
    std::error_code ec;
    if (total_bytes == 0 && fs::is_regular_file(fs::u8path(cfg_.model_path), ec)) {
        total_bytes = (uint64_t) fs::file_size(fs::u8path(cfg_.model_path), ec);
    }
    if (draft_bytes == 0 && !cfg_.draft_path.empty() && cfg_.draft_path != "__model_default__") {
        if (fs::is_regular_file(fs::u8path(cfg_.draft_path), ec)) {
            draft_bytes = (uint64_t) fs::file_size(fs::u8path(cfg_.draft_path), ec);
        }
    }
    if (mmproj_bytes == 0 && !cfg_.mmproj_path.empty() && cfg_.mmproj_path != "__model_default__") {
        if (fs::is_regular_file(fs::u8path(cfg_.mmproj_path), ec)) {
            mmproj_bytes = (uint64_t) fs::file_size(fs::u8path(cfg_.mmproj_path), ec);
        }
    }

    const uint64_t mib = 1024ULL * 1024ULL;
    const uint64_t total_mib  = (total_bytes + mib - 1) / mib;
    const uint64_t dense_mib  = (dense_bytes > 0) ? ((dense_bytes + mib - 1) / mib) : total_mib;
    const uint64_t expert_mib = (expert_bytes + mib - 1) / mib;
    const uint64_t draft_mib  = (draft_bytes + mib - 1) / mib;
    const uint64_t mmproj_mib = (mmproj_bytes + mib - 1) / mib;

    est.host_embed             = current_plan_.muse_host_embed;
    est.host_stream_ffn_layers = std::max(0, current_plan_.muse_host_ffn_layers);
    est.arena_mode             = current_plan_.host_tier_desc;

    // Static weights per rank
    uint64_t weights_per_rank = 0;
    if (expert_mib > 0 && (current_plan_.add_cpu_moe || expert_mib + dense_mib > (gpu_budget > 0 ? gpu_budget * (uint64_t) world : 0))) {
        weights_per_rank = (dense_mib + (uint64_t) world - 1) / (uint64_t) world;
    } else {
        weights_per_rank = (total_mib + (uint64_t) world - 1) / (uint64_t) world;
        if (est.host_embed && weights_per_rank > 512) {
            weights_per_rank -= std::min<uint64_t>(weights_per_rank / 10, 1200);
        }
        if (est.host_stream_ffn_layers > 0 && current_model_caps_.block_count > 0) {
            const double frac = std::min(0.75, (double) est.host_stream_ffn_layers / (double) current_model_caps_.block_count * 0.72);
            weights_per_rank = (uint64_t) std::llround((double) weights_per_rank * (1.0 - frac));
        }
    }
    est.weights_mib = weights_per_rank;

    // KV cache estimate per rank (same measured figures as Autopilot, see common/valinor-kv-estimate.h)
    ValinorKvQuery kq;
    kq.arch             = current_model_caps_.arch;
    kq.expert_count     = (uint32_t) current_model_caps_.expert_count;
    kq.block_count      = (uint32_t) current_model_caps_.block_count;
    kq.embedding_length = (uint32_t) current_model_caps_.embedding_length;
    kq.n_ctx            = cfg_.n_ctx;
    kq.world            = world;
    kq.parallel         = std::max(1, cfg_.parallel);
    kq.kv_type_k        = cfg_.kv_type_k;
    kq.kv_type_v        = cfg_.kv_type_v;
    kq.auto_v_is_q8     = current_plan_.active && current_plan_.set_kv_q8_q8;
    kq.native_engine    = effective_engine_locked(cfg_) == "valinor-native";
    kq.host_sparse      = current_plan_.kv_host_sparse && current_plan_.kv_host_sparse_mib > 0;
    kq.host_all         = !kq.host_sparse && cfg_.kv_host_sparse == "on" && expert_mib == 0;
    const ValinorKvEstimate kv = valinor_estimate_kv(kq);
    est.kv_mib         = kv.vram_mib;
    est.kv_host_mib    = kv.host_mib;
    est.kv_host_sparse = kq.host_sparse || kq.host_all;

    // Scratch / compute buffer estimate
    const int ub = std::max(512, cfg_.n_ubatch);
    est.scratch_mib = (uint64_t) std::clamp(ub / 16, 192, 768);

    // LoRA adapters VRAM (per rank): Native uploads all enabled adapters; Classic loads default_on adapters at startup.
    const bool native_mode = (effective_engine_locked(cfg_) == "valinor-native");
    uint64_t lora_bytes = 0;
    for (const auto & l : cfg_.loras) {
        if (!l.enabled || l.path.empty()) continue;
        if (!native_mode && !l.default_on) continue;
        uint64_t sz = 0;
        for (const auto & f : local_files_) {
            if (f.path == l.path && f.total_bytes > 0) {
                sz = f.total_bytes;
                break;
            }
        }
        if (sz == 0 && fs::is_regular_file(fs::u8path(l.path), ec)) {
            sz = (uint64_t) fs::file_size(fs::u8path(l.path), ec);
        }
        lora_bytes += sz;
    }
    est.lora_mib = (lora_bytes > 0) ? ((lora_bytes + mib - 1) / mib) : 0;

    // Dynamic pool (drafter + MoE cache pool / staging)
    uint64_t dyn_mib = draft_mib > 0 ? (draft_mib + 128) : 0;
    if (expert_mib > 0 && current_plan_.add_cpu_moe && gpu_budget > 0) {
        const uint64_t base_used = est.weights_mib + est.kv_mib + est.scratch_mib + est.lora_mib + dyn_mib;
        const uint64_t reserve   = (uint64_t) std::max(512, current_plan_.cache_reserve_mib);
        if (gpu_budget > base_used + reserve) {
            const uint64_t want_pool = std::min<uint64_t>((expert_mib + (uint64_t) world - 1) / (uint64_t) world,
                                                          gpu_budget - base_used - reserve);
            dyn_mib += want_pool;
        }
    }
    est.dynamic_mib = dyn_mib;

    // Vision projector VRAM
    bool lazy_vis = (cfg_.mmproj_lazy_gpu == "on") ||
                    (cfg_.mmproj_lazy_gpu == "auto" && current_plan_.mmproj_lazy_gpu);
    est.mmproj_lazy_gpu = lazy_vis;
    if (est.has_mmproj && !lazy_vis) {
        est.vision_mib = mmproj_mib > 0 ? (mmproj_mib + 128) : 512;
    } else {
        est.vision_mib = 0;
    }

    est.total_vram_mib = est.weights_mib + est.kv_mib + est.scratch_mib + est.dynamic_mib + est.vision_mib + est.lora_mib;
    est.fits           = (est.budget_vram_mib == 0) || (est.total_vram_mib <= est.budget_vram_mib);
    est.summary        = format_vram_breakdown_summary(est);
    return est;
}

bool ValinorLauncherCore::refresh_missing_files_locked() {
    std::map<std::string, std::string> next;
    const std::pair<const char *, const std::string *> files[] = {
        { "model_path",  &cfg_.model_path },
        { "draft_path",  &cfg_.draft_path },
        { "vocab_path",  &cfg_.vocab_path },
        { "mmproj_path", &cfg_.mmproj_path },
    };
    for (const auto & f : files) {
        if (f.second->empty() || *f.second == "__model_default__") continue;
        const std::string name = valinor_missing_model_part(*f.second);
        if (!name.empty()) next[f.first] = name;
    }
    for (const auto & l : cfg_.loras) {
        if (!l.enabled || l.path.empty()) continue;
        const std::string name = valinor_missing_model_part(l.path);
        if (!name.empty()) next["lora:" + l.path] = name;
    }
    const bool changed = next != missing_files_;
    missing_files_ = std::move(next);
    return changed;
}

void ValinorLauncherCore::schedule_vram_estimate_locked() {
    if (refresh_missing_files_locked()) {
        vram_estimate_.fingerprint.clear();
    }
    if (cfg_.model_path.empty()) {
        vram_estimate_ = ValinorVramEstimate{};
        vram_estimate_target_fp_.clear();
        ++vram_estimate_revision_;
        return;
    }

    const std::string fp = compute_vram_estimate_fingerprint_locked();
    if (fp == vram_estimate_.fingerprint && !vram_estimate_.pending) {
        return;
    }

    // While the running server has the current settings, show what it was started with, not what would happen now.
    showing_launched_estimate_ = server_running_.load() && launched_estimate_.available && !compute_diff_locked().requires_restart;
    if (showing_launched_estimate_) {
        vram_estimate_             = launched_estimate_;
        vram_estimate_.fingerprint = fp;
        vram_estimate_target_fp_   = fp;
        ++vram_estimate_revision_;
        return;
    }

    const std::string eff = effective_engine_locked(cfg_);
    if (eff != "valinor-native" || missing_files_.count("model_path")) {
        vram_estimate_             = compute_classic_vram_estimate_locked();
        vram_estimate_.fingerprint = fp;
        vram_estimate_.pending     = false;
        vram_estimate_target_fp_   = fp;
        ++vram_estimate_revision_;
        return;
    }

    // Native engine: seed immediately if empty so UI shows non-blank state, mark pending, wake worker thread
    if (!vram_estimate_.available) {
        vram_estimate_ = compute_classic_vram_estimate_locked();
    }
    vram_estimate_.pending   = true;
    vram_estimate_target_fp_ = fp;
    ++vram_estimate_request_seq_;
    ++vram_estimate_revision_;
    vram_cv_.notify_one();
}

void ValinorLauncherCore::vram_estimate_loop() {
    uint64_t last_handled_seq = 0;
    for (;;) {
        std::string my_fp;
        uint64_t    my_seq = 0;
        std::string exe_path;
        std::string rocm_dir;
        std::vector<std::string> base_args;
        std::vector<std::pair<std::string, std::string>> env_ov;
        bool has_mmproj = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            vram_cv_.wait(lk, [&]() {
                return stop_bg_.load() || vram_estimate_request_seq_ != last_handled_seq;
            });
            if (stop_bg_.load()) {
                return;
            }
            my_seq           = vram_estimate_request_seq_;
            last_handled_seq = my_seq;
            my_fp            = vram_estimate_target_fp_;

            const std::string eff = effective_engine_locked(cfg_);
            if (eff != "valinor-native" || cfg_.model_path.empty()) {
                continue;
            }
            auto el = evaluate_native_eligibility_locked(cfg_);
            if (!el.binary_present) {
                continue;
            }
            exe_path   = el.native_exe_path;
            rocm_dir   = rocm_detected_dir_;
            has_mmproj = (!cfg_.mmproj_path.empty() && cfg_.mmproj_path != "__model_default__");

            base_args.push_back("--valinor-auto-dry-run");
            base_args.push_back("--json");
            valinor_append_native_launch_args(
                cfg_,
                /*enable_hot_reload=*/false,
                /*api_key_file=*/"",
                /*use_memd=*/false,
                /*memd_socket=*/"",
                base_args,
                env_ov,
                /*dry_run=*/true);
            if (const std::string cfg_ov = valinor_get_config_dir_override(); !cfg_ov.empty()) {
                env_ov.push_back({ "VALINOR_CONFIG_DIR", cfg_ov });
            }
            if (const std::string data_ov = valinor_get_data_dir_override(); !data_ov.empty()) {
                env_ov.push_back({ "VALINOR_DATA_DIR", data_ov });
            }
        }

        // Execute dry-run outside mutex! Try with --ignore-busy first (supported by Track 1),
        // then retry without --ignore-busy for backwards compatibility with older valinor-server binaries.
        auto try_dry_run = [&](bool with_ignore_busy, ValinorVramEstimate & parsed_out) -> bool {
            std::vector<std::string> run_args = base_args;
            if (with_ignore_busy) {
                run_args.push_back("--ignore-busy");
            }
            std::string out_str;
            int rc = -1;
            if (!run_capture_process(exe_path, run_args, env_ov, rocm_dir, 6000, out_str, rc)) {
                return false;
            }
            if (rc != 0 || out_str.empty()) {
                return false;
            }
            const size_t lb = out_str.find('{');
            const size_t rb = out_str.rfind('}');
            if (lb == std::string::npos || rb == std::string::npos || rb < lb) {
                return false;
            }
            try {
                json dj = json::parse(out_str.substr(lb, rb - lb + 1));
                return valinor_parse_native_dry_run_vram_estimate(dj, has_mmproj, parsed_out);
            } catch (...) {
                return false;
            }
        };

        ValinorVramEstimate est;
        bool ok = try_dry_run(/*with_ignore_busy=*/true, est);
        if (!ok && !stop_bg_.load()) {
            ok = try_dry_run(/*with_ignore_busy=*/false, est);
        }

        std::lock_guard<std::mutex> lk(mu_);
        if (stop_bg_.load()) return;
        if (vram_estimate_request_seq_ != my_seq || vram_estimate_target_fp_ != my_fp) {
            continue; // newer config arrived while dry-run was running
        }
        if (ok) {
            est.fingerprint = my_fp;
            est.pending     = false;
            apply_usable_limit_locked(est);
            vram_estimate_  = std::move(est);
        } else {
            // Fallback cleanly to Classic math estimate so UI never sticks on "Updating…"
            ValinorVramEstimate fb = compute_classic_vram_estimate_locked();
            fb.fingerprint = my_fp;
            fb.pending     = false;
            vram_estimate_ = std::move(fb);
        }
        ++vram_estimate_revision_;
    }
}

// ============================================================================
// Valinor Native (Developer Preview) Eligibility & Launch Spec (ADR-0002 / ADR-0008)
// ============================================================================
bool valinor_is_native_supported_arch(const std::string & arch) {
    const std::string a = to_lower_copy(trim_copy(arch));
    return a == "muse-glimmer" || a == "muse_glimmer" ||
           a == "nemotron_h_moe" ||
           a == "llama" || a == "qwen2" || a == "qwen3" || a == "mistral";
}

bool valinor_is_pid_running(uint32_t pid) {
    if (pid == 0) return false;
#if defined(_WIN32)
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD) pid);
    if (!h) return false;
    DWORD code = 0;
    const bool alive = (GetExitCodeProcess(h, &code) != 0) && (code == STILL_ACTIVE);
    CloseHandle(h);
    return alive;
#else
    return kill((pid_t) pid, 0) == 0;
#endif
}

void ValinorLauncherCore::set_native_server_override(const std::string & path) {
    std::lock_guard<std::mutex> lk(mu_);
    native_server_override_ = path;
}

void ValinorLauncherCore::set_update_repo_override(const std::string & repo) {
    const std::string trimmed = trim_copy(repo);
    if (!valinor_is_valid_github_repo_slug(trimmed)) return;
    valinor_set_allowed_update_repo_override(trimmed);
    std::lock_guard<std::mutex> lk(mu_);
    settings_.update_repo = trimmed;
}

void ValinorLauncherCore::force_refresh_vram_estimate() {
    std::lock_guard<std::mutex> lk(mu_);
    vram_estimate_.fingerprint.clear();
    schedule_vram_estimate_locked();
}

uint32_t ValinorLauncherCore::last_server_pid() const {
    std::lock_guard<std::mutex> lk(mu_);
    return last_server_pid_;
}

NativeEngineEligibility ValinorLauncherCore::evaluate_native_eligibility_locked(const LauncherConfig & c) const {
    NativeEngineEligibility el;
    std::error_code ec;
    fs::path native_p;
    if (!native_server_override_.empty()) {
        native_p = fs::u8path(native_server_override_);
    } else if (const char * env_bin = std::getenv("VALINOR_NATIVE_SERVER_BIN"); env_bin && env_bin[0]) {
        native_p = fs::u8path(env_bin);
    } else {
#if defined(_WIN32)
        native_p = fs::u8path(valinor_get_exe_dir()) / "valinor-server.exe";
#else
        native_p = fs::path(valinor_get_exe_dir()) / "valinor-server";
#endif
    }
    el.native_exe_path = native_p.u8string();
    el.binary_present = fs::is_regular_file(native_p, ec);

    // Check GPU architecture: RDNA 3 (gfx11xx) & RDNA 4 (gfx12xx) supported in M1;
    // RDNA 2 (gfx103x) locks to Classic until Milestone 5 (ADR-0008).
    bool saw_rdna34 = false;
    bool saw_rdna2  = false;
    for (const auto & g : hw_snap_.gpus) {
        if (!g.is_discrete && !g.is_unified) continue;
        if (g.arch == VALINOR_GPU_RDNA3 || g.arch == VALINOR_GPU_RDNA4) saw_rdna34 = true;
        else if (g.arch == VALINOR_GPU_RDNA2) saw_rdna2 = true;
    }
    if (!saw_rdna34 && !saw_rdna2) {
        for (const auto & g : hw_telem_.all_gpus) {
            if (!g.is_amd || !g.is_discrete) continue;
            const uint32_t d = g.device_id;
            if ((d >= 0x7550 && d <= 0x75FF) || (d >= 0x7440 && d <= 0x74FF)) saw_rdna34 = true;
            else if (d >= 0x73A0 && d <= 0x73FF) saw_rdna2 = true;
        }
    }
    el.gpu_supported = saw_rdna34;

    // Check selected model architecture (Muse-Glimmer-1.5 + Standard Dense: llama, qwen2, qwen3, mistral)
    const std::string arch_low = to_lower_copy(current_model_caps_.arch);
    const bool has_model       = !c.model_path.empty() && current_model_caps_.probed;
    const bool is_muse_arch    = (arch_low == "muse-glimmer" || arch_low == "muse_glimmer");
    el.model_supported         = has_model && valinor_is_native_supported_arch(arch_low);

    // Check active 33-quant Tier-A matrix (zero dropped legacy/unsupported quants)
    el.quant_supported = el.model_supported &&
                         current_model_caps_.tensor_quants_checked &&
                         current_model_caps_.native_m1_quants_ok;

    // Check add-ons compatibility (Muse-Glimmer Vision --mmproj + optional non-causal DFlash2)
    el.addons_supported = true;
    std::string addon_reason;
    const bool has_mmproj = (!c.mmproj_path.empty() && c.mmproj_path != "__model_default__");
    if (has_mmproj) {
        if (!is_muse_arch) {
            el.addons_supported = false;
            addon_reason = "Vision projector (--mmproj) in Valinor Native is currently supported for Muse-Glimmer models only. Clear Vision or use Valinor Classic.";
        } else {
            ValinorModelCaps mc = valinor_inspect_gguf_file(c.mmproj_path);
            if (!mc.probed || !valinor_is_mmproj_compatible(current_model_caps_, c.model_path, mc, c.mmproj_path)) {
                el.addons_supported = false;
                addon_reason = "Selected Vision projector (--mmproj) is not compatible with Muse-Glimmer in Valinor Native. Clear Vision or use Valinor Classic.";
            } else if (!mc.tensor_quants_checked || !mc.native_m1_quants_ok) {
                el.addons_supported = false;
                std::string mqlist;
                for (size_t i = 0; i < mc.native_unsupported_quants.size(); ++i) {
                    if (i > 0) mqlist += ", ";
                    mqlist += mc.native_unsupported_quants[i];
                }
                addon_reason = "Selected Vision projector (--mmproj) uses unsupported quant(s)" +
                               (mqlist.empty() ? std::string("") : (" (" + mqlist + ")")) +
                               "; Valinor Native supports all 33 active GGUF quants (F16, BF16, FP8, Q2_0..Q8_0, Q4_1, Q5_1, Q2_K..Q6_K, IQ1_S/IQ1_M, IQ2_*, IQ3_*, IQ4_*, IQ5_K, IQ6_K, MXFP4, NVFP4). Using Valinor Classic.";
            }
        }
    }
    if (el.addons_supported && !c.draft_path.empty() && c.draft_path != "__model_default__") {
        ValinorModelCaps dc = valinor_inspect_gguf_file(c.draft_path);
        const std::string darch = to_lower_copy(dc.arch);
        const bool is_cascade3_arch = (arch_low == "nemotron_h_moe");
        const bool dflash_ok = dc.probed && darch == "dflash" && (!dc.dflash_causal || is_cascade3_arch);
        if (!dflash_ok) {
            el.addons_supported = false;
            addon_reason = dc.dflash_causal
                ? "Causal DFlash2 drafters in Valinor Native are currently supported for Nemotron-H / Cascade-3 (nemotron_h_moe). Using Valinor Classic."
                : "Valinor Native currently supports DFlash2 drafters only. Using Valinor Classic.";
        } else if (!dc.tensor_quants_checked || !dc.native_m1_quants_ok) {
            el.addons_supported = false;
            std::string dqlist;
            for (size_t i = 0; i < dc.native_unsupported_quants.size(); ++i) {
                if (i > 0) dqlist += ", ";
                dqlist += dc.native_unsupported_quants[i];
            }
            addon_reason = "Selected DFlash2 drafter uses unsupported quant(s)" +
                           (dqlist.empty() ? std::string("") : (" (" + dqlist + ")")) +
                           "; Valinor Native supports all 33 active GGUF quants (F16, BF16, FP8, Q2_0..Q8_0, Q4_1, Q5_1, Q2_K..Q6_K, IQ1_S/IQ1_M, IQ2_*, IQ3_*, IQ4_*, IQ5_K, IQ6_K, MXFP4, NVFP4). Using Valinor Classic.";
        }
    }

    el.eligible = el.binary_present && el.gpu_supported && el.model_supported &&
                  el.quant_supported && el.addons_supported;

    if (!el.eligible) {
        if (!el.binary_present) {
            el.lock_reason = "Valinor Native binary (valinor-server) was not found alongside valinor-launcher. Install a unified release bundle to try Valinor Native (Developer Preview).";
        } else if (!el.gpu_supported) {
            if (saw_rdna2) {
                el.lock_reason = "Valinor Native (Developer Preview) requires an AMD RDNA 3 (RX 7000) or RDNA 4 (RX 9000) GPU — RDNA 2 (gfx103x) support arrives in Milestone 5. Locked to Valinor Classic.";
            } else {
                el.lock_reason = "Valinor Native (Developer Preview) requires a compatible AMD RDNA 3/4 (gfx11/gfx12) GPU. Using Valinor Classic.";
            }
        } else if (!has_model) {
            el.lock_reason = "Select a supported GGUF model (Muse-Glimmer-1.5, Nemotron-H / Cascade-3, llama, qwen2, qwen3, or mistral; all 33 active GGUF quants supported) to unlock Valinor Native (Developer Preview).";
        } else if (!el.model_supported) {
            el.lock_reason = "Valinor Native (Developer Preview) currently supports Muse-Glimmer-1.5, Nemotron-H / Cascade-3 (nemotron_h_moe), and Standard Dense (llama, qwen2, qwen3, mistral) on RDNA 3/4 GPUs (selected model is '" +
                             (current_model_caps_.arch.empty() ? "unknown" : current_model_caps_.arch) + "'). Using Valinor Classic.";
        } else if (!el.quant_supported) {
            std::string qlist;
            for (size_t i = 0; i < current_model_caps_.native_unsupported_quants.size(); ++i) {
                if (i > 0) qlist += ", ";
                qlist += current_model_caps_.native_unsupported_quants[i];
            }
            el.lock_reason = "Valinor Native (Developer Preview) supports all 33 active GGUF quants (F16, BF16, FP8, Q2_0..Q8_0, Q4_1, Q5_1, Q2_K..Q6_K, IQ1_S/IQ1_M, IQ2_*, IQ3_*, IQ4_*, IQ5_K, IQ6_K, MXFP4, NVFP4)" +
                             (qlist.empty() ? std::string(".") : (" (selected model contains unsupported " + qlist + ").")) +
                             " Using Valinor Classic.";
        } else if (!el.addons_supported) {
            el.lock_reason = addon_reason;
        }
    }
    return el;
}

std::string ValinorLauncherCore::effective_engine_locked(const LauncherConfig & c) const {
    if (settings_.engine_mode == "native") {
        auto el = evaluate_native_eligibility_locked(c);
        if (el.eligible) {
            return "valinor-native";
        }
    }
    return "classic";
}

// ============================================================================
// Launch Spec & Hot-Reload Diff Engine
// ============================================================================
void valinor_append_native_launch_args(
    const LauncherConfig & c,
    bool enable_hot_reload,
    const std::string & api_key_file,
    bool use_memd,
    const std::string & memd_socket,
    std::vector<std::string> & args,
    std::vector<std::pair<std::string, std::string>> & env_overrides,
    bool dry_run) {
    if (!c.model_path.empty()) {
        args.push_back("-m");
        args.push_back(c.model_path);
    }
    if (!c.draft_path.empty() && c.draft_path != "__model_default__") {
        args.push_back("-md");
        args.push_back(c.draft_path);
        if (!c.vocab_path.empty() && c.vocab_path != "__model_default__") {
            args.push_back("--spec-draft-vocab");
            args.push_back(c.vocab_path);
        }
        if (c.draft_nmax != "Auto" && !c.draft_nmax.empty()) {
            int dn = std::atoi(c.draft_nmax.c_str());
            if (dn >= 0) {
                args.push_back("--spec-draft-n-max");
                args.push_back(std::to_string(std::min(dn, 15)));
            }
        }
    }
    if (!c.mmproj_path.empty() && c.mmproj_path != "__model_default__") {
        args.push_back("--mmproj");
        args.push_back(c.mmproj_path);
        if (c.mmproj_lazy_gpu == "on") {
            args.push_back("--mmproj-lazy-gpu");
        } else if (c.mmproj_lazy_gpu == "off") {
            args.push_back("--no-mmproj-lazy-gpu");
        }
        // "auto": omit both flags so Valinor Native Autopilot picks lazy on tight VRAM
        // (and never forces eager --no-mmproj-lazy-gpu unless user explicitly selects "off").
    }
    if (!c.autopilot) {
        args.push_back("--valinor-auto");
        args.push_back("off");
    }
    if (c.n_ctx > 0) {
        args.push_back("-c");
        args.push_back(std::to_string(c.n_ctx));
    }
    // Emit -b / -ub when Autopilot is disabled or explicitly changed from the Classic 8192 baseline
    // so Advanced Config takes effect without clobbering Native Autopilot's tight-VRAM ubatch sizing.
    if (c.n_batch > 0 && (!c.autopilot || c.n_batch != 8192)) {
        args.push_back("-b");
        args.push_back(std::to_string(c.n_batch));
    }
    if (c.n_ubatch > 0 && (!c.autopilot || c.n_ubatch != 8192)) {
        args.push_back("-ub");
        args.push_back(std::to_string(c.n_ubatch));
    }
    if (c.cache_ram == 0) {
        args.push_back("--no-cache-ram");
    } else if (c.cache_ram > 0) {
        args.push_back("--cache-ram");
        args.push_back(std::to_string(c.cache_ram));
    }
    if (c.cache_disk_mib <= 0) {
        args.push_back("--no-cache-disk");
    } else {
        args.push_back("--cache-disk");
        args.push_back(std::to_string(c.cache_disk_mib));
    }
    // Pass explicit -ctk / -ctv whenever user selects a concrete KV precision (f16/q8/q6/q4);
    // ONLY omit -ctk or -ctv when that side is explicitly set to "auto" so Native Autopilot decides.
    const std::string ctk = kv_type_to_native_flag(c.kv_type_k);
    const std::string ctv = kv_type_to_native_flag(c.kv_type_v);
    if (!ctk.empty()) {
        args.push_back("-ctk");
        args.push_back(ctk);
    }
    if (!ctv.empty()) {
        args.push_back("-ctv");
        args.push_back(ctv);
    }

    if (c.parallel > 0) {
        args.push_back("-np");
        args.push_back(std::to_string(c.parallel));
    }
    if (!dry_run && c.env_disable_graphs == "1") {
        args.push_back("--no-graphs");
    }
    if (c.topology == 1) {
        args.push_back("--tp");
        args.push_back("1");
        env_overrides.push_back({ "VALINOR_TP", "0" });
    } else if (c.topology == 2) {
        args.push_back("--tp");
        args.push_back("2");
        env_overrides.push_back({ "VALINOR_TP", "1" });
    } else if (c.topology == 3) {
        args.push_back("--tp-same-gpu");
        args.push_back("2");
    }
    if (!c.loop_adapter_path.empty()) {
        args.push_back("--loop-adapter");
        args.push_back(c.loop_adapter_path);
    }
    for (const auto & lora : resolve_enabled_loras(c.loras)) {
        std::string spec = lora.id + "=" + lora.path;
        if (std::fabs(lora.scale - 1.0) >= 1e-6) {
            spec += ":" + format_lora_scale(lora.scale);
        }
        args.push_back("--lora");
        args.push_back(spec);
        if (lora.default_on) {
            args.push_back("--lora-default");
            args.push_back(lora.id);
        }
    }
    if (c.loop_count >= 1) {
        args.push_back("--loop-count");
        args.push_back(std::to_string(c.loop_count));
    }
    if (c.loop_start >= 0) {
        args.push_back("--loop-start");
        args.push_back(std::to_string(c.loop_start));
    }
    if (c.loop_end > 0) {
        args.push_back("--loop-end");
        args.push_back(std::to_string(c.loop_end));
    }
    if (c.loop_kv_mode == "shared" || c.loop_kv_mode == "per_iter") {
        args.push_back("--loop-kv-mode");
        args.push_back(c.loop_kv_mode);
    }
    if (c.kv_host_sparse == "on") {
        args.push_back("--kv-host-sparse");
    } else if (c.kv_host_sparse == "off") {
        args.push_back("--no-kv-host-sparse");
    }
    if (c.ubatch_fit_nkv == "on") {
        args.push_back("--ubatch-fit-nkv");
    } else if (c.ubatch_fit_nkv == "off") {
        args.push_back("--no-ubatch-fit-nkv");
    }
    if (c.spec_skip_taps == "on") {
        args.push_back("--spec-skip-prefill-taps");
    } else if (c.spec_skip_taps == "off") {
        args.push_back("--no-spec-skip-prefill-taps");
    }
    if (c.spec_prefill_evict >= 0) {
        args.push_back("--spec-prefill-evict");
        args.push_back(std::to_string(c.spec_prefill_evict));
    }

    if (!dry_run) {
        if (c.decode_deadline_ms >= 0) {
            args.push_back("--decode-deadline-ms");
            args.push_back(std::to_string(c.decode_deadline_ms));
        }
        if (c.idle_unload_sec > 0) {
            args.push_back("--idle-unload-sec");
            args.push_back(std::to_string(c.idle_unload_sec));
        }

        // Thinking / reasoning defaults (symmetric with live POST /dev/reconfigure)
        if (c.reasoning == "on" || c.reasoning == "off") {
            args.push_back("--reasoning");
            args.push_back(c.reasoning);
        }
        if (c.reasoning_preserve == "on" || c.reasoning_preserve == "off") {
            args.push_back("--reasoning-preserve");
            args.push_back(c.reasoning_preserve);
        }
        if (!c.reasoning_effort.empty() && c.reasoning_effort != "default" && c.reasoning_effort != "auto") {
            args.push_back("--reasoning-effort");
            args.push_back(c.reasoning_effort);
        }
        if (c.reasoning_budget >= -1) {
            args.push_back("--reasoning-budget");
            args.push_back(std::to_string(c.reasoning_budget));
        }

        // Sampling defaults (symmetric with live POST /dev/reconfigure)
        auto append_samp_opt = [&](const char * flag, const std::string & val) {
            const std::string t = trim_copy(val);
            if (!t.empty()) {
                args.push_back(flag);
                args.push_back(t);
            }
        };
        append_samp_opt("--temp",              c.samp_temp);
        append_samp_opt("--top-p",             c.samp_top_p);
        append_samp_opt("--top-k",             c.samp_top_k);
        append_samp_opt("--min-p",             c.samp_min_p);
        append_samp_opt("--repeat-penalty",    c.samp_repeat_penalty);
        append_samp_opt("--repeat-last-n",     c.samp_repeat_last_n);
        append_samp_opt("--presence-penalty",  c.samp_presence_penalty);
        append_samp_opt("--frequency-penalty", c.samp_frequency_penalty);
        append_samp_opt("--dry-multiplier",    c.samp_dry_multiplier);
        append_samp_opt("--xtc-probability",   c.samp_xtc_probability);
        append_samp_opt("--typical-p",         c.samp_typical_p);
        append_samp_opt("--seed",              c.samp_seed);

        // Live-toggleable kernel overrides (symmetric with live POST /dev/reconfigure)
        if (c.env_disable_fusion == "1")      args.push_back("--disable-fusion");
        else if (c.env_disable_fusion == "0") args.push_back("--no-disable-fusion");
        if (c.env_dense_f16 == "1")           args.push_back("--dense-f16");
        else if (c.env_dense_f16 == "0")      args.push_back("--no-dense-f16");
        if (c.env_wres_fuse == "1")           args.push_back("--wres-fuse");
        else if (c.env_wres_fuse == "0")      args.push_back("--no-wres-fuse");
        if (c.env_moe_shadow_patch == "1")      args.push_back("--moe-shadow-patch");
        else if (c.env_moe_shadow_patch == "0") args.push_back("--no-moe-shadow-patch");

        args.push_back("--host");
        args.push_back(c.host.empty() ? "127.0.0.1" : c.host);
        args.push_back("--port");
        args.push_back(std::to_string(c.port > 0 ? c.port : 18480));
        if (!api_key_file.empty()) {
            args.push_back("--api-key-file");
            args.push_back(api_key_file);
        }

        if (enable_hot_reload) {
            args.push_back("--enable-dev-reconfigure");
            env_overrides.push_back({ "VALINOR_DEV_RECONFIGURE", "1" });
        }
#if !defined(_WIN32)
        if (use_memd && !memd_socket.empty()) {
            env_overrides.push_back({ "VALINOR_MEMD_SOCK", memd_socket });
        }
#else
        (void) use_memd;
        (void) memd_socket;
#endif
        if (!c.extra_args.empty()) {
            split_extra_args(c.extra_args, args);
        }
    } else if (!c.extra_args.empty()) {
        // Forward all recognized dry-run-safe / VRAM-affecting Native CLI flags from extra_args
        // so dry-run stays 1:1 with launch while skipping Classic-only flags that would fail parsing.
        std::vector<std::string> extra;
        split_extra_args(c.extra_args, extra);
        for (size_t i = 0; i < extra.size(); ++i) {
            const std::string & tok = extra[i];
            if (tok == "--dense-host-stream" || tok == "--no-dense-host-stream" ||
                tok == "--host-embed" || tok == "--no-host-embed" ||
                tok == "--host-drafter-fc" || tok == "--no-host-drafter-fc" ||
                tok == "--kv-host-sparse" || tok == "--no-kv-host-sparse" ||
                tok == "--ubatch-fit-nkv" || tok == "--no-ubatch-fit-nkv" ||
                tok == "--spec-skip-prefill-taps" || tok == "--no-spec-skip-prefill-taps" ||
                tok == "--no-mmproj-offload" ||
                tok == "--mmproj-lazy-gpu" || tok == "--no-mmproj-lazy-gpu" ||
                tok == "--no-tp-draft-shard" ||
                tok == "--no-gfx12-tiled-act" ||
                tok == "--no-gfx12-native-wmma" ||
                tok == "--no-cache-ram" || tok == "--no-cache-disk" ||
                tok == "--no-valinor-auto" || tok == "--no-graphs" ||
                tok == "--suffix-draft" || tok == "--no-suffix-draft") {
                args.push_back(tok);
            } else if ((tok == "--overflow-ffn-layers" || tok == "--spec-prefill-evict" ||
                        tok == "--spec-draft-n-max" || tok == "--spec-draft-vocab" ||
                        tok == "--kv-k" || tok == "-ctk" || tok == "--cache-type-k" ||
                        tok == "--kv-v" || tok == "-ctv" || tok == "--cache-type-v" ||
                        tok == "--tp" || tok == "--tp-q8-prefill-threshold" || tok == "--tp-draft-shard" ||
                        tok == "--gfx12-tiled-act" || tok == "--gfx12-native-wmma" ||
                        tok == "-b" || tok == "--batch-size" || tok == "-ub" || tok == "--ubatch-size" ||
                        tok == "-c" || tok == "--ctx-size" || tok == "--ctx" ||
                        tok == "-np" || tok == "--parallel" ||
                        tok == "--cache-ram" || tok == "--cache-disk" ||
                        tok == "--mmproj-gpu-ttl" || tok == "--vision-cache-ram" ||
                        tok == "--dense-stream-decode" || tok == "--suffix-depth" ||
                        tok == "--valinor-auto" ||
                        tok == "--loop-adapter" || tok == "--loop-count" || tok == "--loop-max-count" ||
                        tok == "--loop-start" || tok == "--loop-end" || tok == "--loop-kv-mode" ||
                        tok == "--lora" || tok == "--lora-default" ||
                        tok == "--config-dir") && i + 1 < extra.size()) {
                args.push_back(tok);
                args.push_back(extra[++i]);
            } else if (tok == "--tp-same-gpu") {
                args.push_back(tok);
                if (i + 1 < extra.size() && !extra[i + 1].empty() && extra[i + 1][0] != '-') {
                    args.push_back(extra[++i]);
                }
            }
        }
    }
}

LaunchSpec ValinorLauncherCore::build_launch_spec_locked(const LauncherConfig & c) const {
    LaunchSpec spec;
    const std::string eff_engine = effective_engine_locked(c);
    if (eff_engine == "valinor-native") {
        auto el = evaluate_native_eligibility_locked(c);
        spec.server_exe = el.native_exe_path;
        valinor_append_native_launch_args(
            c,
            settings_.enable_hot_reload,
            get_active_api_key_file_path().u8string(),
            settings_.use_memd,
            settings_.memd_socket,
            spec.args,
            spec.env_overrides);
        if (const std::string cfg_ov = valinor_get_config_dir_override(); !cfg_ov.empty()) {
            spec.env_overrides.push_back({ "VALINOR_CONFIG_DIR", cfg_ov });
        }
        if (const std::string data_ov = valinor_get_data_dir_override(); !data_ov.empty()) {
            spec.env_overrides.push_back({ "VALINOR_DATA_DIR", data_ov });
        }
        return spec;
    }

#if defined(_WIN32)
    spec.server_exe = (fs::u8path(valinor_get_exe_dir()) / "llama-server.exe").u8string();
#else
    spec.server_exe = (fs::path(valinor_get_exe_dir()) / "llama-server").string();
#endif

    if (!c.model_path.empty()) {
        spec.args.push_back("-m");
        spec.args.push_back(c.model_path);
    }

    const bool use_builtin_draft = (c.draft_path == "__model_default__" && current_model_caps_.has_builtin_drafter);
    const bool use_external_draft = (!c.draft_path.empty() && c.draft_path != "__model_default__");
    const std::string resolved_default_vocab = use_external_draft
        ? discover_default_draft_vocab(current_plan_, c.model_path, c.draft_path) : "";

    if (use_builtin_draft) {
        spec.args.push_back("--spec-type");
        spec.args.push_back("draft-mtp");
        if (c.draft_nmax != "Auto" && !c.draft_nmax.empty()) {
            spec.args.push_back("--spec-draft-n-max");
            spec.args.push_back(c.draft_nmax);
        }
    } else if (use_external_draft) {
        spec.args.push_back("-md");
        spec.args.push_back(c.draft_path);
        const std::string eff_vocab = (c.vocab_path == "__model_default__") ? resolved_default_vocab : c.vocab_path;
        if (!eff_vocab.empty()) {
            spec.args.push_back("--spec-draft-vocab");
            spec.args.push_back(eff_vocab);
        }
        if (c.draft_nmax != "Auto" && !c.draft_nmax.empty()) {
            spec.args.push_back("--spec-draft-n-max");
            spec.args.push_back(c.draft_nmax);
        }
    }

    if (c.mmproj_path == "__model_default__" && current_model_caps_.has_builtin_vision && !c.model_path.empty()) {
        spec.args.push_back("--mmproj");
        spec.args.push_back(c.model_path);
    } else if (!c.mmproj_path.empty() && c.mmproj_path != "__model_default__") {
        spec.args.push_back("--mmproj");
        spec.args.push_back(c.mmproj_path);
    }

    std::string classic_loras_csv;
    std::string classic_loras_scaled_csv;
    for (const auto & lora : resolve_enabled_loras(c.loras)) {
        if (!lora.default_on) continue;
        if (std::fabs(lora.scale - 1.0) >= 1e-6) {
            if (!classic_loras_scaled_csv.empty()) classic_loras_scaled_csv.push_back(',');
            classic_loras_scaled_csv += csv_escape_classic_arg(lora.path + ":" + format_lora_scale(lora.scale));
        } else {
            if (!classic_loras_csv.empty()) classic_loras_csv.push_back(',');
            classic_loras_csv += csv_escape_classic_arg(lora.path);
        }
    }
    if (!classic_loras_csv.empty()) {
        spec.args.push_back("--lora");
        spec.args.push_back(std::move(classic_loras_csv));
    }
    if (!classic_loras_scaled_csv.empty()) {
        spec.args.push_back("--lora-scaled");
        spec.args.push_back(std::move(classic_loras_scaled_csv));
    }

    if (!c.autopilot) {
        spec.args.push_back("--valinor-auto");
        spec.args.push_back("off");
    }

    if (c.n_ctx > 0)    { spec.args.push_back("-c");  spec.args.push_back(std::to_string(c.n_ctx)); }
    if (c.n_batch > 0)  { spec.args.push_back("-b");  spec.args.push_back(std::to_string(c.n_batch)); }
    if (c.n_ubatch > 0) { spec.args.push_back("-ub"); spec.args.push_back(std::to_string(c.n_ubatch)); }
    if (c.cache_ram >= 0) { spec.args.push_back("--cache-ram"); spec.args.push_back(std::to_string(c.cache_ram)); }
    if (c.n_gpu_layers >= 0) { spec.args.push_back("-ngl"); spec.args.push_back(std::to_string(c.n_gpu_layers)); }

    // KV Cache quant & Flash Attention
    if (c.flash_attn == "on" || c.flash_attn == "off") {
        spec.args.push_back("-fa");
        spec.args.push_back(c.flash_attn);
    }
    const std::string ctk = kv_type_to_classic_flag(c.kv_type_k);
    const std::string ctv = kv_type_to_classic_flag(c.kv_type_v);
    if (!ctk.empty()) { spec.args.push_back("-ctk"); spec.args.push_back(ctk); }
    if (!ctv.empty()) { spec.args.push_back("-ctv"); spec.args.push_back(ctv); }

    // Thinking & Reasoning flags
    if (c.reasoning == "on" || c.reasoning == "off") {
        spec.args.push_back("--reasoning");
        spec.args.push_back(c.reasoning);
    }
    if (!c.reasoning_effort.empty() && c.reasoning_effort != "default") {
        spec.args.push_back("--reasoning-effort");
        spec.args.push_back(c.reasoning_effort);
    }
    if (c.reasoning_budget >= 0) {
        spec.args.push_back("--reasoning-budget");
        spec.args.push_back(std::to_string(c.reasoning_budget));
    }
    if (c.reasoning_preserve == "on")  spec.args.push_back("--reasoning-preserve");
    else if (c.reasoning_preserve == "off") spec.args.push_back("--no-reasoning-preserve");

    // Advanced Valinor flags
    if (c.parallel > 0) { spec.args.push_back("-np"); spec.args.push_back(std::to_string(c.parallel)); }
    if (c.threads > 0)  { spec.args.push_back("-t");  spec.args.push_back(std::to_string(c.threads)); }
    if (c.kv_host_sparse == "on")       spec.args.push_back("--kv-host-sparse");
    else if (c.kv_host_sparse == "off") spec.args.push_back("--no-kv-host-sparse");
    if (c.ubatch_fit_nkv == "on")       spec.args.push_back("--ubatch-fit-nkv");
    else if (c.ubatch_fit_nkv == "off") spec.args.push_back("--no-ubatch-fit-nkv");
    if (c.spec_prefill_evict >= 0) {
        spec.args.push_back("--spec-prefill-evict");
        spec.args.push_back(std::to_string(c.spec_prefill_evict));
    }
    if (c.spec_skip_taps == "on")       spec.args.push_back("--spec-skip-prefill-taps");
    else if (c.spec_skip_taps == "off") spec.args.push_back("--no-spec-skip-prefill-taps");
    if (c.mmproj_lazy_gpu == "on")      spec.args.push_back("--mmproj-lazy-gpu");
    else if (c.mmproj_lazy_gpu == "off")spec.args.push_back("--no-mmproj-lazy-gpu");
    if (c.moe_cache == "on" || c.moe_cache == "off") {
        spec.args.push_back("--moe-cache");
        spec.args.push_back(c.moe_cache);
    }
    if (c.moe_tail_skip >= 0) {
        spec.args.push_back("--moe-tail-skip");
        spec.args.push_back(std::to_string(c.moe_tail_skip));
    }
    if (c.cpu_moe == "on") spec.args.push_back("-cmoe");
    if (c.decode_deadline_ms >= 0) {
        spec.args.push_back("--decode-deadline-ms");
        spec.args.push_back(std::to_string(c.decode_deadline_ms));
    }
    if (c.mlock)   spec.args.push_back("--mlock");
    if (c.no_mmap) spec.args.push_back("--no-mmap");

    // Sampling defaults (only emitted when user explicitly overrides from engine default)
    auto maybe_opt = [&](const char * flag, const std::string & v) {
        std::string t = trim_copy(v);
        if (!t.empty()) { spec.args.push_back(flag); spec.args.push_back(t); }
    };
    maybe_opt("--temp",              c.samp_temp);
    maybe_opt("--top-p",             c.samp_top_p);
    maybe_opt("--top-k",             c.samp_top_k);
    maybe_opt("--min-p",             c.samp_min_p);
    maybe_opt("--repeat-penalty",    c.samp_repeat_penalty);
    maybe_opt("--repeat-last-n",     c.samp_repeat_last_n);
    maybe_opt("--presence-penalty",  c.samp_presence_penalty);
    maybe_opt("--frequency-penalty", c.samp_frequency_penalty);
    maybe_opt("--dry-multiplier",    c.samp_dry_multiplier);
    maybe_opt("--xtc-probability",   c.samp_xtc_probability);
    maybe_opt("--typical",           c.samp_typical_p);
    maybe_opt("--seed",              c.samp_seed);

    spec.args.push_back("--host");
    spec.args.push_back(c.host.empty() ? "127.0.0.1" : c.host);
    spec.args.push_back("--port");
    spec.args.push_back(std::to_string(c.port > 0 ? c.port : 18480));

    // Always pass --api-key-file so llama-server watches it and applies API key changes live without restart
    spec.args.push_back("--api-key-file");
    spec.args.push_back(get_active_api_key_file_path().u8string());

    if (!c.extra_args.empty()) {
        split_extra_args(c.extra_args, spec.args);
    }

    // Env overrides
    if (!current_plan_.active || current_plan_.has_ple || current_model_caps_.has_ple_hint) {
        if (c.ple_ram == 1)      spec.env_overrides.push_back({ "LLAMA_PLE_RAM", "1" });
        else if (c.ple_ram == 2) spec.env_overrides.push_back({ "LLAMA_PLE_RAM", "0" });
    }
    if (c.topology == 1) {
        spec.env_overrides.push_back({ "LLAMA_TP", "0" });
        spec.env_overrides.push_back({ "LLAMA_TP_SAME_GPU", "0" });
    } else if (c.topology == 2) {
        spec.env_overrides.push_back({ "LLAMA_TP", "1" });
        spec.env_overrides.push_back({ "LLAMA_TP_SAME_GPU", "0" });
    } else if (c.topology == 3) {
        spec.env_overrides.push_back({ "LLAMA_TP", "1" });
        spec.env_overrides.push_back({ "LLAMA_TP_SAME_GPU", "1" });
    }

    auto maybe_env = [&](const char * k, const std::string & v) {
        if (v == "0" || v == "1") spec.env_overrides.push_back({ k, v });
    };
    maybe_env("GGML_CUDA_DISABLE_GRAPHS",   c.env_disable_graphs);
    maybe_env("GGML_CUDA_DISABLE_FUSION",   c.env_disable_fusion);
    maybe_env("GGML_CUDA_DENSE_F16",        c.env_dense_f16);
    maybe_env("GGML_CUDA_WRES_FUSE",        c.env_wres_fuse);
    maybe_env("GGML_CUDA_MOE_SHADOW_PATCH", c.env_moe_shadow_patch);

    // Enable /dev/reconfigure when hot reload is enabled in settings
    if (settings_.enable_hot_reload) {
        spec.env_overrides.push_back({ "VALINOR_DEV_RECONFIGURE", "1" });
    }
#if !defined(_WIN32)
    if (settings_.use_memd && !settings_.memd_socket.empty()) {
        spec.env_overrides.push_back({ "VALINOR_MEMD_SOCK", settings_.memd_socket });
    }
#endif

    return spec;
}

ConfigDiffSummary ValinorLauncherCore::compute_diff_locked() const {
    ConfigDiffSummary diff;
    if (!server_running_.load() || !has_launched_cfg_) {
        return diff;
    }
    const auto & a = launched_cfg_;
    const auto & b = cfg_;

    auto chk_cold = [&](const char * name, bool changed) {
        if (changed) diff.cold_fields.push_back(name);
    };
    auto chk_hot = [&](const char * name, bool changed) {
        if (changed) diff.hot_fields.push_back(name);
    };

    // Cold-load fields (require server restart)
    chk_cold("Inference Engine",  launched_engine_ != effective_engine_locked(b));
    chk_cold("Model",             a.model_path != b.model_path);
    chk_cold("Drafter",           a.draft_path != b.draft_path);
    chk_cold("Draft Vocab",       a.vocab_path != b.vocab_path);
    chk_cold("Vision (mmproj)",   a.mmproj_path != b.mmproj_path);
    chk_cold("Loop Adapter",      a.loop_adapter_path != b.loop_adapter_path);
    chk_cold("LoRA Adapters",     a.loras != b.loras);
    chk_cold("Loop Start",        a.loop_start != b.loop_start);
    chk_cold("Loop End",          a.loop_end != b.loop_end);
    chk_cold("Loop KV Mode",      a.loop_kv_mode != b.loop_kv_mode);
    chk_cold("Autopilot",         a.autopilot != b.autopilot);
    chk_cold("PLE in RAM",        a.ple_ram != b.ple_ram);
    chk_cold("Context (-c)",      a.n_ctx != b.n_ctx);
    chk_cold("KV Disk Cache",     a.cache_disk_mib != b.cache_disk_mib);
    chk_cold("Cache RAM",         a.cache_ram != b.cache_ram);
    chk_cold("KV Cache K",        a.kv_type_k != b.kv_type_k);
    chk_cold("KV Cache V",        a.kv_type_v != b.kv_type_v);
    chk_cold("Topology",          a.topology != b.topology);
    chk_cold("Host",              a.host != b.host);
    chk_cold("Port",              a.port != b.port);
    chk_cold("Batch (-b)",        a.n_batch != b.n_batch);
    chk_cold("UBatch (-ub)",      a.n_ubatch != b.n_ubatch);
    chk_cold("GPU Layers",        a.n_gpu_layers != b.n_gpu_layers);
    chk_cold("Extra Args",        a.extra_args != b.extra_args);
    chk_cold("Flash Attention",   a.flash_attn != b.flash_attn);
    chk_cold("Parallel Slots",    a.parallel != b.parallel);
    chk_cold("CPU Threads",       a.threads != b.threads);
    chk_cold("Host Sparse KV",    a.kv_host_sparse != b.kv_host_sparse);
    chk_cold("Dynamic UBatch",    a.ubatch_fit_nkv != b.ubatch_fit_nkv);
    chk_cold("Spec Prefill Evict",a.spec_prefill_evict != b.spec_prefill_evict);
    chk_cold("Skip Prefill Taps", a.spec_skip_taps != b.spec_skip_taps);
    chk_cold("Lazy Vision GPU",   a.mmproj_lazy_gpu != b.mmproj_lazy_gpu);
    chk_cold("MoE Cache Mode",    a.moe_cache != b.moe_cache);
    chk_cold("MoE Tail Skip",     a.moe_tail_skip != b.moe_tail_skip);
    chk_cold("CPU MoE",           a.cpu_moe != b.cpu_moe);
    chk_cold("mlock",             a.mlock != b.mlock);
    chk_cold("no-mmap",           a.no_mmap != b.no_mmap);
    // API keys reload live from --api-key-file on every request; no server restart needed.

    // Draft n_max: hot-reloadable when lowering/clamping <= boot n_max (or restoring Auto), cold if raised above boot n_max
    if (a.draft_nmax != b.draft_nmax) {
        bool ok_hot = false;
        if (!a.draft_path.empty()) {
            if (b.draft_nmax == "Auto") {
                ok_hot = true;
            } else {
                int want = std::atoi(b.draft_nmax.c_str());
                if (launched_boot_draft_nmax_ > 0 && want >= 0 && want <= launched_boot_draft_nmax_) {
                    ok_hot = true;
                }
            }
        }
        if (ok_hot) diff.hot_fields.push_back("Draft n_max");
        else        diff.cold_fields.push_back("Draft n_max");
    }

    // Hot-reloadable fields (via POST /dev/reconfigure in ~10-40 ms on BOTH Classic & Valinor Native!)
    chk_hot("Thinking",          a.reasoning != b.reasoning);
    chk_hot("Reasoning Level",   a.reasoning_effort != b.reasoning_effort);
    chk_hot("Thinking Budget",   a.reasoning_budget != b.reasoning_budget);
    chk_hot("Preserve Thinking", a.reasoning_preserve != b.reasoning_preserve);
    chk_hot("Decode Deadline",   a.decode_deadline_ms != b.decode_deadline_ms);
    chk_hot("Loop Count",        a.loop_count != b.loop_count);
    chk_hot("Idle Unload TTL",   a.idle_unload_sec != b.idle_unload_sec);
    chk_hot("Temperature",       trim_copy(a.samp_temp) != trim_copy(b.samp_temp));
    chk_hot("Top-P",             trim_copy(a.samp_top_p) != trim_copy(b.samp_top_p));
    chk_hot("Top-K",             trim_copy(a.samp_top_k) != trim_copy(b.samp_top_k));
    chk_hot("Min-P",             trim_copy(a.samp_min_p) != trim_copy(b.samp_min_p));
    chk_hot("Repeat Penalty",    trim_copy(a.samp_repeat_penalty) != trim_copy(b.samp_repeat_penalty));
    chk_hot("Repeat Last N",     trim_copy(a.samp_repeat_last_n) != trim_copy(b.samp_repeat_last_n));
    chk_hot("Presence Penalty",  trim_copy(a.samp_presence_penalty) != trim_copy(b.samp_presence_penalty));
    chk_hot("Frequency Penalty", trim_copy(a.samp_frequency_penalty) != trim_copy(b.samp_frequency_penalty));
    chk_hot("DRY Multiplier",    trim_copy(a.samp_dry_multiplier) != trim_copy(b.samp_dry_multiplier));
    chk_hot("XTC Probability",   trim_copy(a.samp_xtc_probability) != trim_copy(b.samp_xtc_probability));
    chk_hot("Typical-P",         trim_copy(a.samp_typical_p) != trim_copy(b.samp_typical_p));
    chk_hot("Seed",              trim_copy(a.samp_seed) != trim_copy(b.samp_seed));
    chk_hot("HIP Graphs",        a.env_disable_graphs != b.env_disable_graphs);
    chk_hot("Kernel Fusion",     a.env_disable_fusion != b.env_disable_fusion);
    chk_hot("Dense FP16 WMMA",   a.env_dense_f16 != b.env_dense_f16);
    chk_hot("WRES Fusion",       a.env_wres_fuse != b.env_wres_fuse);
    chk_hot("MoE Shadow Patch",  a.env_moe_shadow_patch != b.env_moe_shadow_patch);

    diff.has_changes      = !diff.hot_fields.empty() || !diff.cold_fields.empty();
    diff.requires_restart = !diff.cold_fields.empty();
    diff.can_hot_reload   = settings_.enable_hot_reload && !diff.hot_fields.empty() && diff.cold_fields.empty();
    return diff;
}

// ============================================================================
// Server Process Lifecycle (Windows Job Object / Linux fork+exec+PDEATHSIG)
// ============================================================================
void ValinorLauncherCore::append_log_locked(const std::string & line) {
    log_lines_.push_back({ next_log_seq_++, line });
    while (log_lines_.size() > MAX_LOG_LINES) {
        log_lines_.pop_front();
    }
    log_state_.feed_line(line, current_hhmmss());
}

json ValinorLauncherCore::start_server() {
    LaunchSpec spec;
    std::string rocm_dir_copy;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (server_running_.load()) {
            return json { { "ok", false }, { "error", "Server is already running." } };
        }
        if (!rocm_available_) {
            return json { { "ok", false }, { "error", "ROCm runtime is not configured." } };
        }
        if (cfg_.model_path.empty()) {
            return json { { "ok", false }, { "error", "Select a GGUF model before starting the server." } };
        }
        schedule_vram_estimate_locked(); // looks for the files again, they may have come or gone since the last change
        std::error_code ec;
        if (const auto gone = missing_files_.find("model_path"); gone != missing_files_.end()) {
            return fs::is_regular_file(fs::u8path(cfg_.model_path), ec)
                ? json { { "ok", false }, { "error", "A part of this model is missing: " + gone->second } }
                : json { { "ok", false }, { "error", "Model file does not exist: " + cfg_.model_path } };
        }

        if (!sync_active_api_key_file_locked()) {
            return json { { "ok", false }, { "error", "Failed to write active API key file. Server start aborted to avoid running unauthenticated." } };
        }

        spec = build_launch_spec_locked(cfg_);
        if (!fs::is_regular_file(fs::u8path(spec.server_exe), ec)) {
            return json { { "ok", false }, { "error", "Server binary not found at: " + spec.server_exe } };
        }
        rocm_dir_copy = rocm_detected_dir_;

        log_state_.reset_for_start();
        launched_cfg_        = cfg_;
        has_launched_cfg_    = true;
        launched_engine_     = effective_engine_locked(cfg_);
        active_engine_.clear();
        active_model_loaded_ = false;
        active_loop_count_   = 1;
        ++launch_generation_;
        launched_estimate_ = vram_estimate_.pending ? ValinorVramEstimate{} : vram_estimate_;
        launched_api_keys_fingerprint_ = api_keys_fingerprint_locked();
        launched_internal_api_key_.clear();
        if (is_api_auth_active_locked()) {
            for (const auto & e : api_keys_) {
                if (e.enabled && !e.key.empty() && e.key[0] != '#') {
                    launched_internal_api_key_ = e.key;
                    break;
                }
            }
        }
        if (cfg_.draft_path.empty()) {
            launched_boot_draft_nmax_ = 0;
        } else if (cfg_.draft_nmax != "Auto" && !cfg_.draft_nmax.empty()) {
            launched_boot_draft_nmax_ = std::atoi(cfg_.draft_nmax.c_str());
        } else if (launched_engine_ == "valinor-native") {
            launched_boot_draft_nmax_ = 15;
        } else {
            launched_boot_draft_nmax_ = current_plan_.spec_n_max > 0 ? current_plan_.spec_n_max : 7;
        }

        if (is_api_auth_active_locked()) {
            const size_t n = count_active_api_keys_locked();
            append_log_locked("[launcher] API key authentication enabled (" + std::to_string(n) + (n == 1 ? " active key)." : " active keys)."));
        }
        append_log_locked("[launcher] Starting " + spec.server_exe);
        save_persisted_state();
    }

    // Join any previous reader thread before launching a new one
    if (proc_reader_thread_.joinable()) {
        proc_reader_thread_.join();
    }

#if defined(_WIN32)
    SECURITY_ATTRIBUTES sa = {};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE h_read = nullptr, h_write = nullptr;
    if (!CreatePipe(&h_read, &h_write, &sa, 0)) {
        return json { { "ok", false }, { "error", "CreatePipe failed" } };
    }
    SetHandleInformation(h_read, HANDLE_FLAG_INHERIT, 0);

    // Build command line
    std::ostringstream cmd_oss;
    cmd_oss << quote_cli_arg(spec.server_exe);
    for (const auto & a : spec.args) cmd_oss << " " << quote_cli_arg(a);
    std::wstring wcmd = to_wide(cmd_oss.str());

    // Build environment block inheriting parent env + overrides
    std::map<std::wstring, std::wstring> env_map;
    if (LPWCH env_block = GetEnvironmentStringsW()) {
        const wchar_t * p = env_block;
        while (*p) {
            std::wstring entry(p);
            size_t eq = entry.find(L'=', 1);
            if (eq != std::wstring::npos) {
                env_map[entry.substr(0, eq)] = entry.substr(eq + 1);
            }
            p += entry.size() + 1;
        }
        FreeEnvironmentStringsW(env_block);
    }
    for (const auto & kv : spec.env_overrides) {
        env_map[to_wide(kv.first)] = to_wide(kv.second);
    }
    std::vector<wchar_t> env_buf;
    for (const auto & kv : env_map) {
        std::wstring line = kv.first + L"=" + kv.second;
        env_buf.insert(env_buf.end(), line.begin(), line.end());
        env_buf.push_back(L'\0');
    }
    env_buf.push_back(L'\0');

    STARTUPINFOW si = {};
    si.cb         = sizeof(si);
    si.dwFlags    = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.hStdOutput = h_write;
    si.hStdError  = h_write;
    si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);
    si.wShowWindow = SW_HIDE;

    PROCESS_INFORMATION pi = {};
    HANDLE h_job = CreateJobObjectW(nullptr, nullptr);
    if (h_job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli = {};
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(h_job, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
    }

    BOOL ok = CreateProcessW(
        nullptr, wcmd.data(), nullptr, nullptr, TRUE,
        CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | CREATE_SUSPENDED,
        env_buf.data(), to_wide(valinor_get_exe_dir()).c_str(), &si, &pi);
    CloseHandle(h_write);

    if (!ok) {
        DWORD err = GetLastError();
        CloseHandle(h_read);
        if (h_job) CloseHandle(h_job);
        std::lock_guard<std::mutex> lk(mu_);
        log_state_.mark_stopped();
        return json { { "ok", false }, { "error", "CreateProcess failed (Win32 error " + std::to_string(err) + ")" } };
    }

    if (h_job) AssignProcessToJobObject(h_job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);

    {
        std::lock_guard<std::mutex> lk(mu_);
        h_job_           = h_job;
        h_proc_          = pi.hProcess;
        h_pipe_          = h_read;
        last_server_pid_ = (uint32_t) pi.dwProcessId;
        server_running_.store(true);
    }

    proc_reader_thread_ = std::thread([this, h_read, h_proc = pi.hProcess]() {
        char buf[4096];
        std::string partial;
        DWORD nread = 0;
        while (ReadFile(h_read, buf, sizeof(buf), &nread, nullptr) && nread > 0) {
            partial.append(buf, nread);
            size_t pos;
            while ((pos = partial.find('\n')) != std::string::npos) {
                std::string line = partial.substr(0, pos);
                partial.erase(0, pos + 1);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                std::lock_guard<std::mutex> lk(mu_);
                append_log_locked(line);
            }
        }
        if (!partial.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            append_log_locked(partial);
        }
        WaitForSingleObject(h_proc, 5000);
        DWORD exit_code = 0;
        GetExitCodeProcess(h_proc, &exit_code);
        std::lock_guard<std::mutex> lk(mu_);
        append_log_locked("[launcher] server exited (code " + std::to_string(exit_code) + ")");
        log_state_.mark_stopped();
        active_engine_.clear();
        active_model_loaded_ = false;
        active_loop_count_   = 1;
        server_running_.store(false);
        has_launched_cfg_ = false;
        if (h_pipe_) { CloseHandle((HANDLE) h_pipe_); h_pipe_ = nullptr; }
        if (h_proc_) { CloseHandle((HANDLE) h_proc_); h_proc_ = nullptr; }
        if (h_job_)  { CloseHandle((HANDLE) h_job_);  h_job_  = nullptr; }
    });
#else
    int pipefd[2] = { -1, -1 };
    if (pipe(pipefd) != 0) {
        return json { { "ok", false }, { "error", "pipe() failed" } };
    }

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return json { { "ok", false }, { "error", "fork() failed" } };
    }

    if (pid == 0) {
        // Child process: tie lifetime to parent, redirect stdout/stderr to pipe
        setpgid(0, 0);
        prctl(PR_SET_PDEATHSIG, SIGTERM);
        dup2(pipefd[1], STDOUT_FILENO);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[0]);
        close(pipefd[1]);

        // Prepend ROCm & exe dir to LD_LIBRARY_PATH
        std::string ld_add = valinor_get_exe_dir();
        if (!rocm_dir_copy.empty() && rocm_dir_copy[0] == '/') {
            ld_add = rocm_dir_copy + ":" + ld_add;
        }
        if (const char * cur_ld = std::getenv("LD_LIBRARY_PATH"); cur_ld && cur_ld[0]) {
            ld_add += ":";
            ld_add += cur_ld;
        }
        setenv("LD_LIBRARY_PATH", ld_add.c_str(), 1);

        for (const auto & kv : spec.env_overrides) {
            setenv(kv.first.c_str(), kv.second.c_str(), 1);
        }

        std::vector<char *> argv;
        argv.push_back(const_cast<char *>(spec.server_exe.c_str()));
        for (const auto & a : spec.args) argv.push_back(const_cast<char *>(a.c_str()));
        argv.push_back(nullptr);

        execv(spec.server_exe.c_str(), argv.data());
        _exit(127);
    }

    close(pipefd[1]);
    {
        std::lock_guard<std::mutex> lk(mu_);
        child_pid_       = (int) pid;
        last_server_pid_ = (uint32_t) pid;
        pipe_fd_         = pipefd[0];
        server_running_.store(true);
    }

    proc_reader_thread_ = std::thread([this, fd = pipefd[0], pid]() {
        char buf[4096];
        std::string partial;
        for (;;) {
            ssize_t n = read(fd, buf, sizeof(buf));
            if (n <= 0) break;
            partial.append(buf, (size_t) n);
            size_t pos;
            while ((pos = partial.find('\n')) != std::string::npos) {
                std::string line = partial.substr(0, pos);
                partial.erase(0, pos + 1);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                std::lock_guard<std::mutex> lk(mu_);
                append_log_locked(line);
            }
        }
        if (!partial.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            append_log_locked(partial);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        int code = WIFEXITED(status) ? WEXITSTATUS(status) : (WIFSIGNALED(status) ? (128 + WTERMSIG(status)) : -1);
        std::lock_guard<std::mutex> lk(mu_);
        append_log_locked("[launcher] server exited (code " + std::to_string(code) + ")");
        log_state_.mark_stopped();
        active_engine_.clear();
        active_model_loaded_ = false;
        active_loop_count_   = 1;
        server_running_.store(false);
        has_launched_cfg_ = false;
        if (pipe_fd_ >= 0) { close(pipe_fd_); pipe_fd_ = -1; }
        child_pid_ = -1;
    });
#endif

    return json { { "ok", true } };
}

void ValinorLauncherCore::stop_server_internal() {
#if defined(_WIN32)
    HANDLE job_to_kill = nullptr;
    HANDLE proc_to_kill = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        job_to_kill  = (HANDLE) h_job_;
        proc_to_kill = (HANDLE) h_proc_;
    }
    if (job_to_kill) {
        TerminateJobObject(job_to_kill, 0);
    } else if (proc_to_kill) {
        TerminateProcess(proc_to_kill, 0);
    }
#else
    int pid = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        pid = child_pid_;
    }
    if (pid > 0) {
        kill(-pid, SIGTERM);
        for (int i = 0; i < 30 && server_running_.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (server_running_.load()) {
            kill(-pid, SIGKILL);
        }
    }
#endif
    if (proc_reader_thread_.joinable()) {
        proc_reader_thread_.join();
    }
}

json ValinorLauncherCore::stop_server() {
    stop_server_internal();
    return json { { "ok", true } };
}

json ValinorLauncherCore::restart_server() {
    stop_server_internal();
    return start_server();
}

json ValinorLauncherCore::trigger_hot_reload(bool clear_kv, bool clear_prompt_cache) {
    std::string host;
    int port = 18480;
    std::string auth_key;
    json payload = json::object();
    LauncherConfig new_cfg;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!server_running_.load() || !has_launched_cfg_) {
            return json { { "ok", false }, { "error", "Server is not running." } };
        }
        auto diff = compute_diff_locked();
        if (diff.requires_restart) {
            return json { { "ok", false }, { "error", "Some modified settings require a full server restart." }, { "cold_fields", diff.cold_fields } };
        }
        host = launched_cfg_.host;
        port = launched_cfg_.port;
        auth_key = launched_internal_api_key_;
        new_cfg = cfg_;

        if (launched_engine_ == "valinor-native") {
            payload["clear_kv"]           = clear_kv;
            payload["clear_prompt_cache"] = clear_prompt_cache;
            payload["reset_metrics"]      = false;
            bool any_setting_sent         = false;
            bool need_graph_reset         = false;

            if (launched_cfg_.env_disable_graphs != cfg_.env_disable_graphs) {
                payload["no_graphs"] = (cfg_.env_disable_graphs == "1") ? json(true)
                    : ((cfg_.env_disable_graphs == "0") ? json(false) : json(nullptr));
                need_graph_reset     = true;
                any_setting_sent     = true;
            }
            if (launched_cfg_.env_disable_fusion != cfg_.env_disable_fusion) {
                payload["disable_fusion"] = (cfg_.env_disable_fusion == "1") ? json(true)
                    : ((cfg_.env_disable_fusion == "0") ? json(false) : json(nullptr));
                need_graph_reset          = true;
                any_setting_sent          = true;
            }
            if (launched_cfg_.env_dense_f16 != cfg_.env_dense_f16) {
                payload["dense_f16"] = (cfg_.env_dense_f16 == "1") ? json(true)
                    : ((cfg_.env_dense_f16 == "0") ? json(false) : json(nullptr));
                need_graph_reset     = true;
                any_setting_sent     = true;
            }
            if (launched_cfg_.env_wres_fuse != cfg_.env_wres_fuse) {
                payload["wres_fuse"] = (cfg_.env_wres_fuse == "1") ? json(true)
                    : ((cfg_.env_wres_fuse == "0") ? json(false) : json(nullptr));
                need_graph_reset     = true;
                any_setting_sent     = true;
            }
            if (launched_cfg_.env_moe_shadow_patch != cfg_.env_moe_shadow_patch) {
                payload["moe_shadow_patch"] = (cfg_.env_moe_shadow_patch == "1") ? json(true)
                    : ((cfg_.env_moe_shadow_patch == "0") ? json(false) : json(nullptr));
                need_graph_reset            = true;
                any_setting_sent            = true;
            }
            if (need_graph_reset) {
                payload["reset_graphs"] = true;
            }

            if (launched_cfg_.reasoning != cfg_.reasoning) {
                payload["reasoning"] = cfg_.reasoning;
                any_setting_sent     = true;
            }
            if (launched_cfg_.reasoning_preserve != cfg_.reasoning_preserve) {
                payload["reasoning_preserve"] = cfg_.reasoning_preserve;
                any_setting_sent              = true;
            }
            if (launched_cfg_.reasoning_effort != cfg_.reasoning_effort) {
                if (cfg_.reasoning_effort == "default" || cfg_.reasoning_effort == "auto") {
                    payload["reasoning_effort"] = "high";
                    any_setting_sent            = true;
                } else if (cfg_.reasoning_effort == "none" || cfg_.reasoning_effort == "minimal" ||
                           cfg_.reasoning_effort == "low"  || cfg_.reasoning_effort == "medium" ||
                           cfg_.reasoning_effort == "high" || cfg_.reasoning_effort == "xhigh") {
                    payload["reasoning_effort"] = cfg_.reasoning_effort;
                    any_setting_sent            = true;
                }
            }
            if (launched_cfg_.reasoning_budget != cfg_.reasoning_budget) {
                payload["reasoning_budget"] = std::max(-1, cfg_.reasoning_budget);
                any_setting_sent            = true;
            }
            if (launched_cfg_.decode_deadline_ms != cfg_.decode_deadline_ms) {
                const int eff_deadline = (cfg_.decode_deadline_ms < 0)
                    ? (cfg_.parallel > 1 ? 50 : 0)
                    : cfg_.decode_deadline_ms;
                payload["decode_deadline_ms"] = eff_deadline;
                any_setting_sent              = true;
            }
            if (launched_cfg_.loop_count != cfg_.loop_count) {
                payload["loop_count"] = std::max(1, cfg_.loop_count);
                any_setting_sent      = true;
            }
            if (launched_cfg_.idle_unload_sec != cfg_.idle_unload_sec) {
                payload["idle_unload_sec"] = std::max(0, cfg_.idle_unload_sec);
                any_setting_sent           = true;
            }
            if (launched_cfg_.draft_nmax != cfg_.draft_nmax) {
                int dn = (cfg_.draft_nmax == "Auto") ? 15 : std::clamp(std::atoi(cfg_.draft_nmax.c_str()), 0, 15);
                payload["draft_n_max"] = dn;
                any_setting_sent       = true;
            }
            auto set_f = [&](const char * k, const std::string & old_v, const std::string & new_v, double def_v) {
                std::string o = trim_copy(old_v), n = trim_copy(new_v);
                if (o != n) {
                    if (n.empty()) {
                        payload[k]       = def_v;
                        any_setting_sent = true;
                    } else {
                        char * endp = nullptr;
                        double dv = std::strtod(n.c_str(), &endp);
                        if (endp != n.c_str() && std::isfinite(dv)) {
                            payload[k]       = dv;
                            any_setting_sent = true;
                        }
                    }
                }
            };
            auto set_i64 = [&](const char * k, const std::string & old_v, const std::string & new_v, int64_t def_v, int64_t min_v) {
                std::string o = trim_copy(old_v), n = trim_copy(new_v);
                if (o != n) {
                    if (n.empty()) {
                        payload[k]       = def_v;
                        any_setting_sent = true;
                    } else {
                        char * endp = nullptr;
                        long long iv = std::strtoll(n.c_str(), &endp, 10);
                        if (endp != n.c_str()) {
                            payload[k]       = std::max<int64_t>(min_v, static_cast<int64_t>(iv));
                            any_setting_sent = true;
                        }
                    }
                }
            };
            set_f("default_temp",              launched_cfg_.samp_temp,              cfg_.samp_temp,              0.7);
            set_f("default_top_p",             launched_cfg_.samp_top_p,             cfg_.samp_top_p,             0.9);
            set_i64("default_top_k",           launched_cfg_.samp_top_k,             cfg_.samp_top_k,             40, 0);
            set_f("default_min_p",             launched_cfg_.samp_min_p,             cfg_.samp_min_p,             0.05);
            set_f("default_repeat_penalty",    launched_cfg_.samp_repeat_penalty,    cfg_.samp_repeat_penalty,    1.0);
            set_i64("default_repeat_last_n",   launched_cfg_.samp_repeat_last_n,     cfg_.samp_repeat_last_n,     64, -1);
            set_f("default_presence_penalty",  launched_cfg_.samp_presence_penalty,  cfg_.samp_presence_penalty,  0.0);
            set_f("default_frequency_penalty", launched_cfg_.samp_frequency_penalty, cfg_.samp_frequency_penalty, 0.0);
            set_f("default_dry_multiplier",    launched_cfg_.samp_dry_multiplier,    cfg_.samp_dry_multiplier,    0.0);
            set_f("default_xtc_probability",   launched_cfg_.samp_xtc_probability,   cfg_.samp_xtc_probability,   0.0);
            set_f("default_typical_p",         launched_cfg_.samp_typical_p,         cfg_.samp_typical_p,         1.0);
            set_i64("default_seed",            launched_cfg_.samp_seed,              cfg_.samp_seed,              -1, -1);

            if (!clear_kv && !clear_prompt_cache && !any_setting_sent) {
                return json { { "ok", false }, { "error", "No live-reconfigurable settings changed for Valinor Native." } };
            }
        } else {
        payload["wait"]               = true;
        payload["clear_kv"]           = clear_kv;
        payload["clear_prompt_cache"] = clear_prompt_cache;
        payload["reset_metrics"]      = false;

        json env_obj = json::object();
        bool need_graph_reset = false;
        auto add_env_diff = [&](const char * k, const std::string & old_v, const std::string & new_v) {
            if (old_v != new_v) {
                need_graph_reset = true;
                if (new_v == "0" || new_v == "1") env_obj[k] = new_v;
                else env_obj[k] = nullptr;
            }
        };
        add_env_diff("GGML_CUDA_DISABLE_GRAPHS",   launched_cfg_.env_disable_graphs,   cfg_.env_disable_graphs);
        add_env_diff("GGML_CUDA_DISABLE_FUSION",   launched_cfg_.env_disable_fusion,   cfg_.env_disable_fusion);
        add_env_diff("GGML_CUDA_DENSE_F16",        launched_cfg_.env_dense_f16,        cfg_.env_dense_f16);
        add_env_diff("GGML_CUDA_WRES_FUSE",        launched_cfg_.env_wres_fuse,        cfg_.env_wres_fuse);
        add_env_diff("GGML_CUDA_MOE_SHADOW_PATCH", launched_cfg_.env_moe_shadow_patch, cfg_.env_moe_shadow_patch);

        if (!env_obj.empty()) {
            payload["env"] = env_obj;
        }
        payload["reset_graphs"] = need_graph_reset;

        if (launched_cfg_.reasoning != cfg_.reasoning) payload["reasoning"] = cfg_.reasoning;
        if (launched_cfg_.reasoning_effort != cfg_.reasoning_effort) payload["reasoning_effort"] = cfg_.reasoning_effort;
        if (launched_cfg_.reasoning_budget != cfg_.reasoning_budget) payload["reasoning_budget"] = cfg_.reasoning_budget;
        if (launched_cfg_.reasoning_preserve != cfg_.reasoning_preserve) payload["reasoning_preserve"] = cfg_.reasoning_preserve;
        if (launched_cfg_.decode_deadline_ms != cfg_.decode_deadline_ms) {
            payload["decode_deadline_ms"] = std::max(0, cfg_.decode_deadline_ms);
        }
        if (launched_cfg_.draft_nmax != cfg_.draft_nmax) {
            if (cfg_.draft_nmax == "Auto") payload["draft_n_max"] = -1;
            else payload["draft_n_max"] = std::max(0, std::atoi(cfg_.draft_nmax.c_str()));
        }

        json samp_obj = json::object();
        auto add_samp_diff = [&](const char * k, const std::string & old_v, const std::string & new_v) {
            std::string o = trim_copy(old_v), n = trim_copy(new_v);
            if (o != n) {
                if (n.empty()) samp_obj[k] = nullptr;
                else {
                    char * endp = nullptr;
                    double dv = std::strtod(n.c_str(), &endp);
                    if (endp != n.c_str()) samp_obj[k] = dv;
                }
            }
        };
        add_samp_diff("temp",              launched_cfg_.samp_temp,              cfg_.samp_temp);
        add_samp_diff("top_p",             launched_cfg_.samp_top_p,             cfg_.samp_top_p);
        add_samp_diff("top_k",             launched_cfg_.samp_top_k,             cfg_.samp_top_k);
        add_samp_diff("min_p",             launched_cfg_.samp_min_p,             cfg_.samp_min_p);
        add_samp_diff("repeat_penalty",    launched_cfg_.samp_repeat_penalty,    cfg_.samp_repeat_penalty);
        add_samp_diff("repeat_last_n",     launched_cfg_.samp_repeat_last_n,     cfg_.samp_repeat_last_n);
        add_samp_diff("presence_penalty",  launched_cfg_.samp_presence_penalty,  cfg_.samp_presence_penalty);
        add_samp_diff("frequency_penalty", launched_cfg_.samp_frequency_penalty, cfg_.samp_frequency_penalty);
        add_samp_diff("dry_multiplier",    launched_cfg_.samp_dry_multiplier,    cfg_.samp_dry_multiplier);
        add_samp_diff("xtc_probability",   launched_cfg_.samp_xtc_probability,   cfg_.samp_xtc_probability);
        add_samp_diff("typical_p",         launched_cfg_.samp_typical_p,         cfg_.samp_typical_p);
        add_samp_diff("seed",              launched_cfg_.samp_seed,              cfg_.samp_seed);
        if (!samp_obj.empty()) {
            payload["sampling"] = samp_obj;
        }
        }
    }

    std::map<std::string, std::string> req_headers;
    if (!auth_key.empty()) {
        req_headers["Authorization"] = "Bearer " + auth_key;
    }
    const auto t_reconf_0 = std::chrono::steady_clock::now();
    auto res = valinor_local_http_request("POST", host, port, "/dev/reconfigure", payload.dump(), 15, req_headers);
    const double rtt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_reconf_0).count();
    if (!res.ok) {
        return json { { "ok", false }, { "error", res.error } };
    }
    try {
        json resp = json::parse(res.body);
        // Normalize Valinor Native response schema ({status:"ok", generation:N}) to match
        // Launcher UI contract ({ok:bool, epoch:N, elapsed_ms:ms}).
        if (resp.is_object()) {
            if (!resp.contains("ok")) {
                if (resp.contains("status") && resp["status"].is_string()) {
                    resp["ok"] = (resp["status"].get<std::string>() == "ok");
                } else {
                    resp["ok"] = (res.status_code >= 200 && res.status_code < 300);
                }
            }
            if (!resp.contains("epoch") && resp.contains("generation") && resp["generation"].is_number_unsigned()) {
                resp["epoch"] = resp["generation"];
            }
            if (!resp.contains("elapsed_ms")) {
                resp["elapsed_ms"] = rtt_ms;
            }
        }
        if (resp.value("ok", false)) {
            std::lock_guard<std::mutex> lk(mu_);
            launched_cfg_ = new_cfg;
            save_persisted_state();
            double ms = resp.value("elapsed_ms", rtt_ms);
            char buf[160];
            std::snprintf(buf, sizeof(buf), "[launcher] Hot-reloaded live settings via /dev/reconfigure in %.1f ms (epoch %llu)",
                ms, (unsigned long long) resp.value("epoch", (uint64_t) 0));
            append_log_locked(buf);
        }
        return resp;
    } catch (const std::exception & e) {
        return json { { "ok", false }, { "error", std::string("Invalid /dev/reconfigure response: ") + e.what() } };
    }
}

void ValinorLauncherCore::clear_logs() {
    std::lock_guard<std::mutex> lk(mu_);
    log_lines_.clear();
}

// ============================================================================
// Public Config, Profile, Model Scan, ROCm & Update Actions
// ============================================================================
json ValinorLauncherCore::update_config(const json & patch, bool recompute_plan, bool overwrite_safe) {
    std::lock_guard<std::mutex> lk(mu_);
    std::string prev_model = cfg_.model_path;
    std::string prev_draft = cfg_.draft_path;
    launcher_config_apply_patch(cfg_, patch);

    if (cfg_.model_path != prev_model) {
        current_model_caps_ = cfg_.model_path.empty() ? ValinorModelCaps{} : valinor_inspect_gguf_file(cfg_.model_path);
        // Reset thinking/effort cleanly to auto/default when switching models
        cfg_.reasoning        = "auto";
        cfg_.reasoning_effort = "default";
        cfg_.reasoning_budget = -1;

        if (cfg_.model_path.empty()) {
            // No model selected -> clear dependent drafter, vocab, and vision selections
            cfg_.draft_path.clear();
            cfg_.vocab_path.clear();
            cfg_.mmproj_path.clear();
        } else {
            // Drop previously selected external drafter/vocab/mmproj if incompatible with the newly selected model
            if (!cfg_.draft_path.empty() && cfg_.draft_path != "__model_default__") {
                ValinorModelCaps dc = valinor_inspect_gguf_file(cfg_.draft_path);
                if (!valinor_is_drafter_compatible(current_model_caps_, cfg_.model_path, dc, cfg_.draft_path)) {
                    cfg_.draft_path.clear();
                }
            }
            if (!cfg_.vocab_path.empty() && cfg_.vocab_path != "__model_default__") {
                ValinorModelCaps vc = valinor_inspect_gguf_file(cfg_.vocab_path);
                if (!valinor_is_vocab_compatible(current_model_caps_, cfg_.model_path, vc, cfg_.vocab_path)) {
                    cfg_.vocab_path.clear();
                }
            }
            if (!cfg_.mmproj_path.empty() && cfg_.mmproj_path != "__model_default__") {
                ValinorModelCaps mc = valinor_inspect_gguf_file(cfg_.mmproj_path);
                if (!valinor_is_mmproj_compatible(current_model_caps_, cfg_.model_path, mc, cfg_.mmproj_path)) {
                    cfg_.mmproj_path.clear();
                }
            }

            // Auto-select "Model Default" when the newly selected model has built-in drafter or vision
            if (current_model_caps_.has_builtin_drafter && (cfg_.draft_path.empty() || cfg_.draft_path == "__model_default__")) {
                cfg_.draft_path = "__model_default__";
            } else if (!current_model_caps_.has_builtin_drafter && cfg_.draft_path == "__model_default__") {
                cfg_.draft_path.clear();
            }
            if (current_model_caps_.has_builtin_vision && (cfg_.mmproj_path.empty() || cfg_.mmproj_path == "__model_default__")) {
                cfg_.mmproj_path = "__model_default__";
            } else if (!current_model_caps_.has_builtin_vision && cfg_.mmproj_path == "__model_default__") {
                cfg_.mmproj_path.clear();
            }
            if (cfg_.vocab_path == "__model_default__" && (cfg_.draft_path.empty() || cfg_.draft_path == "__model_default__")) {
                cfg_.vocab_path.clear();
            }
        }
    } else if (cfg_.draft_path != prev_draft) {
        if (cfg_.vocab_path == "__model_default__" && (cfg_.draft_path.empty() || cfg_.draft_path == "__model_default__")) {
            cfg_.vocab_path.clear();
        }
    }
    bool auto_overwrite = overwrite_safe || (cfg_.autopilot && (cfg_.model_path != prev_model || cfg_.draft_path != prev_draft));
    if (recompute_plan) {
        recompute_plan_locked(auto_overwrite);
    }
    schedule_vram_estimate_locked();
    save_persisted_state();
    return get_full_state_json_unlocked();
}

json ValinorLauncherCore::reset_safe_defaults() {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_.autopilot            = true;
    cfg_.ple_ram              = 0;
    cfg_.cache_disk_mib       = 16384;
    cfg_.topology             = 0;
    cfg_.kv_type_k            = "q8_0";
    cfg_.kv_type_v            = "q4_0";
    sync_kv_preset_from_types(cfg_);
    cfg_.draft_nmax           = "Auto";
    cfg_.reasoning            = "auto";
    cfg_.reasoning_effort     = "default";
    cfg_.reasoning_budget     = -1;
    cfg_.reasoning_preserve   = "auto";
    cfg_.flash_attn           = "on";
    cfg_.parallel             = 0;
    cfg_.threads              = 0;
    cfg_.kv_host_sparse       = "auto";
    cfg_.ubatch_fit_nkv       = "auto";
    cfg_.spec_prefill_evict   = -1;
    cfg_.spec_skip_taps       = "auto";
    cfg_.mmproj_lazy_gpu      = "auto";
    cfg_.moe_cache            = "auto";
    cfg_.moe_tail_skip        = -1;
    cfg_.cpu_moe              = "auto";
    cfg_.decode_deadline_ms   = -1;
    cfg_.mlock                = false;
    cfg_.no_mmap              = false;
    cfg_.samp_temp.clear();
    cfg_.samp_top_p.clear();
    cfg_.samp_top_k.clear();
    cfg_.samp_min_p.clear();
    cfg_.samp_repeat_penalty.clear();
    cfg_.samp_repeat_last_n.clear();
    cfg_.samp_presence_penalty.clear();
    cfg_.samp_frequency_penalty.clear();
    cfg_.samp_dry_multiplier.clear();
    cfg_.samp_xtc_probability.clear();
    cfg_.samp_typical_p.clear();
    cfg_.samp_seed.clear();
    cfg_.env_disable_graphs   = "auto";
    cfg_.env_disable_fusion   = "auto";
    cfg_.env_dense_f16        = "auto";
    cfg_.env_wres_fuse        = "auto";
    cfg_.env_moe_shadow_patch = "auto";
    recompute_plan_locked(true);
    schedule_vram_estimate_locked();
    save_persisted_state();
    return get_full_state_json_unlocked();
}

json ValinorLauncherCore::update_settings(const json & patch) {
    bool need_rescan = false;
    bool need_rocm   = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (patch.contains("theme") && patch["theme"].is_string()) settings_.theme = patch["theme"].get<std::string>();
        if (patch.contains("engine_mode") && patch["engine_mode"].is_string()) {
            const std::string em = to_lower_copy(patch["engine_mode"].get<std::string>());
            settings_.engine_mode = (em == "native") ? "native" : "classic";
        }
        if (patch.contains("rocm_dir") && patch["rocm_dir"].is_string()) {
            settings_.rocm_dir = patch["rocm_dir"].get<std::string>();
            need_rocm = true;
        }
        if (patch.contains("update_repo") && patch["update_repo"].is_string()) {
            const std::string cand = trim_copy(patch["update_repo"].get<std::string>());
            if (valinor_is_trusted_update_repo(cand)) {
                settings_.update_repo = cand;
            }
        }
        if (patch.contains("auto_check_updates") && patch["auto_check_updates"].is_boolean()) settings_.auto_check_updates = patch["auto_check_updates"].get<bool>();
        if (patch.contains("enable_hot_reload") && patch["enable_hot_reload"].is_boolean()) settings_.enable_hot_reload = patch["enable_hot_reload"].get<bool>();
        if (patch.contains("log_collapsed") && patch["log_collapsed"].is_boolean()) settings_.log_collapsed = patch["log_collapsed"].get<bool>();
        if (patch.contains("memd_socket") && patch["memd_socket"].is_string()) settings_.memd_socket = patch["memd_socket"].get<std::string>();
        if (patch.contains("use_memd") && patch["use_memd"].is_boolean()) settings_.use_memd = patch["use_memd"].get<bool>();
        if (patch.contains("scan_dirs") && patch["scan_dirs"].is_array()) {
            settings_.scan_dirs.clear();
            for (const auto & item : patch["scan_dirs"]) {
                if (item.is_string() && !trim_copy(item.get<std::string>()).empty()) {
                    settings_.scan_dirs.push_back(trim_copy(item.get<std::string>()));
                }
            }
            need_rescan = true;
        }
        if (need_rocm) {
            probe_rocm_locked(settings_.rocm_dir);
            recompute_plan_locked(false);
        }
        schedule_vram_estimate_locked();
        save_persisted_state();
    }
    if (need_rescan) {
        rescan_local_models();
    }
    return get_settings_json();
}

json ValinorLauncherCore::save_profile(const std::string & raw_name) {
    std::lock_guard<std::mutex> lk(mu_);
    std::string name = trim_copy(raw_name);
    if (name.empty()) return json { { "ok", false }, { "error", "Profile name is required" } };
    std::error_code ec;
    fs::path pdir = fs::u8path(valinor_get_config_dir()) / "profiles";
    fs::create_directories(pdir, ec);
    fs::path dst = pdir / (sanitize_profile_filename(name) + ".json");
    std::ofstream ofs(dst);
    if (!ofs.is_open()) return json { { "ok", false }, { "error", "Could not save profile file" } };
    json pj = {
        { "name", name },
        { "config_schema_version", 2 },
        { "config", launcher_config_to_json(cfg_) },
    };
    ofs << pj.dump(2);
    ofs.close();
    active_profile_ = name;
    refresh_profile_list_locked();
    save_persisted_state();
    return json { { "ok", true }, { "active_profile", active_profile_ }, { "profiles", profile_names_ } };
}

json ValinorLauncherCore::load_profile(const std::string & raw_name) {
    std::lock_guard<std::mutex> lk(mu_);
    std::string name = trim_copy(raw_name);
    fs::path pdir = fs::u8path(valinor_get_config_dir()) / "profiles";
    std::error_code ec;
    if (!fs::is_directory(pdir, ec)) return json { { "ok", false }, { "error", "Profile not found" } };

    for (const auto & e : fs::directory_iterator(pdir, ec)) {
        if (!e.is_regular_file(ec) || to_lower_copy(e.path().extension().u8string()) != ".json") continue;
        std::ifstream ifs(e.path());
        if (!ifs.is_open()) continue;
        try {
            json pj = json::parse(ifs);
            std::string pn = pj.value("name", e.path().stem().u8string());
            if (to_lower_copy(pn) == to_lower_copy(name)) {
                LauncherConfig next;
                const int prof_ver = (pj.contains("config_schema_version") && pj["config_schema_version"].is_number_integer())
                    ? pj["config_schema_version"].get<int>() : 1;
                if (pj.contains("config")) launcher_config_apply_patch(next, pj["config"]);
                if (prof_ver < 2 && next.autopilot && next.mmproj_lazy_gpu == "off") {
                    next.mmproj_lazy_gpu = "auto";
                    append_log_locked("[launcher] Migrated legacy profile \"" + pn + "\" (v1 -> v2): mmproj_lazy_gpu \"off\" -> \"auto\".");
                }
                cfg_ = std::move(next);
                active_profile_ = pn;
                current_model_caps_ = cfg_.model_path.empty() ? ValinorModelCaps{} : valinor_inspect_gguf_file(cfg_.model_path);
                recompute_plan_locked(false);
                schedule_vram_estimate_locked();
                save_persisted_state();
                return json { { "ok", true }, { "state", get_full_state_json_unlocked() }, { "models", get_models_json_unlocked() } };
            }
        } catch (...) {
        }
    }
    return json { { "ok", false }, { "error", "Profile not found: " + name } };
}

json ValinorLauncherCore::delete_profile(const std::string & raw_name) {
    std::lock_guard<std::mutex> lk(mu_);
    std::string name = trim_copy(raw_name);
    fs::path pdir = fs::u8path(valinor_get_config_dir()) / "profiles";
    std::error_code ec;
    bool deleted = false;
    if (fs::is_directory(pdir, ec)) {
        for (const auto & e : fs::directory_iterator(pdir, ec)) {
            if (!e.is_regular_file(ec) || to_lower_copy(e.path().extension().u8string()) != ".json") continue;
            std::ifstream ifs(e.path());
            if (!ifs.is_open()) continue;
            try {
                json pj = json::parse(ifs);
                ifs.close();
                std::string pn = pj.value("name", e.path().stem().u8string());
                if (to_lower_copy(pn) == to_lower_copy(name)) {
                    fs::remove(e.path(), ec);
                    deleted = true;
                    break;
                }
            } catch (...) {
            }
        }
    }
    if (to_lower_copy(active_profile_) == to_lower_copy(name)) active_profile_.clear();
    refresh_profile_list_locked();
    save_persisted_state();
    return json { { "ok", deleted }, { "active_profile", active_profile_ }, { "profiles", profile_names_ } };
}

json ValinorLauncherCore::get_api_keys_json() {
    std::lock_guard<std::mutex> lk(mu_);
    return get_api_keys_json_unlocked();
}

json ValinorLauncherCore::generate_api_key_json() {
    return json { { "ok", true }, { "key", generate_random_api_key() } };
}

json ValinorLauncherCore::set_api_keys_require_auth(bool require_auth) {
    std::lock_guard<std::mutex> lk(mu_);
    api_keys_require_auth_ = require_auth;
    const bool saved  = save_api_keys_locked();
    const bool synced = sync_active_api_key_file_locked();
    if (server_running_.load()) {
        launched_api_keys_fingerprint_ = api_keys_fingerprint_locked();
        launched_internal_api_key_.clear();
        if (is_api_auth_active_locked()) {
            for (const auto & e : api_keys_) {
                if (e.enabled && !e.key.empty() && e.key[0] != '#') {
                    launched_internal_api_key_ = e.key;
                    break;
                }
            }
        }
    }
    const std::string suffix = server_running_.load() ? " (applied live)" : "";
    append_log_locked(std::string("[launcher] API key authentication ") + (require_auth ? "enabled" : "disabled") + suffix + ".");
    return json {
        { "ok",       saved && synced },
        { "error",    (saved && synced) ? "" : "Failed to save API key settings" },
        { "api_keys", get_api_keys_json_unlocked() },
        { "state",    get_full_state_json_unlocked() },
    };
}

json ValinorLauncherCore::add_api_key(const std::string & raw_name, const std::string & raw_key) {
    std::lock_guard<std::mutex> lk(mu_);
    const std::string name = trim_copy(raw_name);
    std::string key = trim_copy(raw_key);
    if (key.empty()) {
        key = generate_random_api_key();
    }
    std::string err;
    if (!validate_api_key_fields(name, key, api_keys_, "", err)) {
        return json { { "ok", false }, { "error", err } };
    }

    const bool was_empty = api_keys_.empty();
    ApiKeyEntry entry;
    entry.id         = generate_api_key_id();
    entry.name       = name;
    entry.key        = key;
    entry.enabled    = true;
    entry.created_at = current_datetime_str();
    api_keys_.push_back(entry);
    if (was_empty) {
        api_keys_require_auth_ = true;
    }

    const bool saved  = save_api_keys_locked();
    const bool synced = sync_active_api_key_file_locked();
    if (server_running_.load()) {
        launched_api_keys_fingerprint_ = api_keys_fingerprint_locked();
        launched_internal_api_key_.clear();
        if (is_api_auth_active_locked()) {
            for (const auto & e : api_keys_) {
                if (e.enabled && !e.key.empty() && e.key[0] != '#') {
                    launched_internal_api_key_ = e.key;
                    break;
                }
            }
        }
    }
    const std::string suffix = server_running_.load() ? " (applied live)" : "";
    append_log_locked("[launcher] Added API key \"" + entry.name + "\"" + suffix + ".");
    return json {
        { "ok", saved && synced },
        { "error", (saved && synced) ? "" : "Failed to persist API key file" },
        { "entry", {
            { "id",         entry.id },
            { "name",       entry.name },
            { "key",        entry.key },
            { "masked_key", mask_api_key(entry.key) },
            { "enabled",    entry.enabled },
            { "created_at", entry.created_at },
        } },
        { "api_keys", get_api_keys_json_unlocked() },
        { "state",    get_full_state_json_unlocked() },
    };
}

json ValinorLauncherCore::update_api_key(const std::string & id, const json & patch) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto & e : api_keys_) {
        if (e.id != id) continue;
        std::string next_name = e.name;
        bool next_enabled     = e.enabled;
        if (patch.contains("name") && patch["name"].is_string()) {
            next_name = trim_copy(patch["name"].get<std::string>());
        }
        if (patch.contains("enabled") && patch["enabled"].is_boolean()) {
            next_enabled = patch["enabled"].get<bool>();
        }
        std::string err;
        if (!validate_api_key_fields(next_name, e.key, api_keys_, e.id, err)) {
            return json { { "ok", false }, { "error", err } };
        }
        const std::string old_name = e.name;
        const bool old_enabled     = e.enabled;
        e.name    = next_name;
        e.enabled = next_enabled;

        const bool saved  = save_api_keys_locked();
        const bool synced = sync_active_api_key_file_locked();
        if (server_running_.load()) {
            launched_api_keys_fingerprint_ = api_keys_fingerprint_locked();
            launched_internal_api_key_.clear();
            if (is_api_auth_active_locked()) {
                for (const auto & k : api_keys_) {
                    if (k.enabled && !k.key.empty() && k.key[0] != '#') {
                        launched_internal_api_key_ = k.key;
                        break;
                    }
                }
            }
        }
        const std::string suffix = server_running_.load() ? " (applied live)" : "";
        if (old_name != e.name) {
            append_log_locked("[launcher] Renamed API key \"" + old_name + "\" -> \"" + e.name + "\".");
        }
        if (old_enabled != e.enabled) {
            append_log_locked(std::string("[launcher] ") + (e.enabled ? "Enabled" : "Disabled") + " API key \"" + e.name + "\"" + suffix + ".");
        }
        return json {
            { "ok",       saved && synced },
            { "error",    (saved && synced) ? "" : "Failed to save API keys" },
            { "api_keys", get_api_keys_json_unlocked() },
            { "state",    get_full_state_json_unlocked() },
        };
    }
    return json { { "ok", false }, { "error", "API key not found" } };
}

json ValinorLauncherCore::delete_api_key(const std::string & id) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = api_keys_.begin(); it != api_keys_.end(); ++it) {
        if (it->id != id) continue;
        const std::string del_name = it->name;
        api_keys_.erase(it);
        const bool saved  = save_api_keys_locked();
        const bool synced = sync_active_api_key_file_locked();
        if (server_running_.load()) {
            launched_api_keys_fingerprint_ = api_keys_fingerprint_locked();
            launched_internal_api_key_.clear();
            if (is_api_auth_active_locked()) {
                for (const auto & k : api_keys_) {
                    if (k.enabled && !k.key.empty() && k.key[0] != '#') {
                        launched_internal_api_key_ = k.key;
                        break;
                    }
                }
            }
        }
        const std::string suffix = server_running_.load() ? " (applied live)" : "";
        append_log_locked("[launcher] Deleted API key \"" + del_name + "\"" + suffix + ".");
        return json {
            { "ok",       saved && synced },
            { "error",    (saved && synced) ? "" : "Failed to save API keys" },
            { "api_keys", get_api_keys_json_unlocked() },
            { "state",    get_full_state_json_unlocked() },
        };
    }
    return json { { "ok", false }, { "error", "API key not found" } };
}

json ValinorLauncherCore::get_api_key_secret(const std::string & id) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & e : api_keys_) {
        if (e.id == id) {
            return json { { "ok", true }, { "id", e.id }, { "name", e.name }, { "key", e.key } };
        }
    }
    return json { { "ok", false }, { "error", "API key not found" } };
}

bool ValinorLauncherCore::run_api_keys_self_test(std::string & report_out) {
    std::error_code ec;
    fs::path tmp_dir = fs::temp_directory_path(ec) / "valinor-launcher-apikeys-selftest";
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const fs::path json_p   = tmp_dir / "api-keys.json";
    const fs::path active_p = tmp_dir / "api-keys.active.txt";

    const std::string k1 = generate_random_api_key();
    const std::string k2 = generate_random_api_key();
    bool ok = (k1.size() == 40 && k1.rfind("val_", 0) == 0)
           && (k2.size() == 40 && k2.rfind("val_", 0) == 0)
           && (k1 != k2);

    const std::string m1 = mask_api_key(k1);
    ok = ok && m1.rfind("val_", 0) == 0 && m1.size() < k1.size()
      && m1.find(k1.substr(k1.size() - 4)) != std::string::npos;

    std::vector<ApiKeyEntry> keys = {
        { generate_api_key_id(), "Alice (Laptop)", k1, true,  "2026-12-23 01:50" },
        { generate_api_key_id(), "Bob (Paused)",   k2, false, "2026-12-23 01:51" },
        { generate_api_key_id(), "Home Assistant", "custom_ha_secret_42", true, "2026-12-23 01:52" },
    };

    std::string verr;
    ok = ok && !validate_api_key_fields("", "valid_k", keys, "", verr);
    ok = ok && !validate_api_key_fields("Dup", k1, keys, "", verr);
    ok = ok && !validate_api_key_fields("Hash", "#bad_key", keys, "", verr);
    ok = ok &&  validate_api_key_fields("Alice Renamed", k1, keys, keys[0].id, verr);

    ok = ok && save_api_keys_to_file(json_p, true, keys);
    bool loaded_req = false;
    std::vector<ApiKeyEntry> loaded_keys;
    load_api_keys_from_file(json_p, loaded_req, loaded_keys);
    ok = ok && loaded_req && loaded_keys.size() == 3
      && loaded_keys[0].name == "Alice (Laptop)" && loaded_keys[0].key == k1 && loaded_keys[0].enabled
      && loaded_keys[1].name == "Bob (Paused)"   && loaded_keys[1].key == k2 && !loaded_keys[1].enabled
      && loaded_keys[2].name == "Home Assistant" && loaded_keys[2].key == "custom_ha_secret_42" && loaded_keys[2].enabled;

    ok = ok && sync_active_api_key_file_to_path(active_p, loaded_req, loaded_keys)
      && fs::is_regular_file(active_p, ec);
    if (ok) {
        std::ifstream ifs(active_p);
        std::vector<std::string> parsed;
        std::string line;
        bool saw_alice_comment = false;
        while (std::getline(ifs, line)) {
            if (line.find("Alice (Laptop)") != std::string::npos) saw_alice_comment = true;
            if (!line.empty() && line[0] != '#') parsed.push_back(line);
        }
        ok = saw_alice_comment && parsed.size() == 2 && parsed[0] == k1 && parsed[1] == "custom_ha_secret_42";
    }

    // Disabling writes an empty (comment-only) active file so llama-server reloads to open access live
    ok = ok && sync_active_api_key_file_to_path(active_p, false, loaded_keys) && fs::is_regular_file(active_p, ec);
    if (ok) {
        std::ifstream ifs(active_p);
        std::string line;
        size_t active_lines = 0;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty() && line[0] != '#') ++active_lines;
        }
        ok = (active_lines == 0);
    }

    fs::remove_all(tmp_dir, ec);
    report_out = ok ? "PASS" : "FAIL";
    return ok;
}

bool ValinorLauncherCore::run_health_probe_self_test(
    int mock_port,
    std::atomic<int> & stage,
    const std::atomic<int> & health_hits,
    std::string & report_out) {
    if (mock_port <= 0) {
        report_out = "FAIL(bad_port)";
        return false;
    }

    ValinorLauncherCore core;
    {
        std::lock_guard<std::mutex> lk(core.mu_);
        core.log_state_.reset_for_start(); // phase = LOADING, listening_url = "" (zero stdout!)
        core.launched_cfg_.host    = "0.0.0.0"; // test wildcard normalization over real loopback TCP
        core.launched_cfg_.port    = mock_port;
        core.has_launched_cfg_     = true;
        core.launched_engine_      = "valinor-native";
        core.active_engine_.clear();
        core.active_model_loaded_  = false;
        core.active_loop_count_    = 1;
        core.launch_generation_    = 1;
        core.server_running_.store(true);
    }

    core.stop_bg_.store(false);
    core.telem_thread_ = std::thread([&core]() { core.telemetry_loop(); });

    auto wait_until = [&](auto && pred, int max_ms) -> bool {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            if (pred()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        return pred();
    };

    const std::string expected_url = "http://127.0.0.1:" + std::to_string(mock_port);

    // Stage 0: mock /health returns 503 -> must remain "Loading Model..." with empty listening_url
    const bool hit_loading = wait_until([&]() { return health_hits.load() >= 1; }, 3000);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    const json t0 = core.get_telemetry_json();
    const bool stage0_ok = hit_loading &&
                           t0.value("phase", "") == "Loading Model..." &&
                           t0.value("listening_url", "").empty();

    // Stage 1: mock /health returns 200 OK (model_loaded: true) + unified /api/snapshot (all idle),
    // with ZERO stdout ever emitted -> must transition to "Ready (Idle)"!
    stage.store(1);
    const bool stage1_ok = wait_until([&]() {
        const json t = core.get_telemetry_json();
        const json s = core.get_full_state_json();
        return t.value("phase", "") == "Ready (Idle)" &&
               t.value("listening_url", "") == expected_url &&
               t.value("active_engine", "") == "valinor-native" &&
               s.value("active_model_loaded", false) &&
               s.value("active_loop_count", 0) == 2;
    }, 3500);

    // Stage 2: mock unified /api/snapshot reports slot 0 in "decode" -> must transition to "Decoding",
    // populate active_requests AND surface current_pp_tps from decode snapshot!
    stage.store(2);
    const bool stage2_ok = wait_until([&]() {
        const json t = core.get_telemetry_json();
        return t.value("phase", "") == "Decoding" &&
               t.contains("inference") &&
               t["inference"].value("live_gen_tokens", 0) == 37 &&
               t["inference"].value("current_pp_tps", 0.0) > 1700.0 &&
               t.contains("active_requests") && t["active_requests"].is_array() &&
               t["active_requests"].size() == 1;
    }, 3500);

    // Stage 3: mock unified /api/snapshot returns slot 0 to "idle" + /api/requests returns completed task ->
    // must return to "Ready (Idle)", clear active_requests, populate recent_requests and draft stats!
    stage.store(3);
    const bool stage3_ok = wait_until([&]() {
        const json t = core.get_telemetry_json();
        return t.value("phase", "") == "Ready (Idle)" &&
               t.contains("inference") &&
               !t["inference"].value("is_live_tg", true) &&
               t["inference"].value("has_draft_stats", false) &&
               t["inference"].value("last_draft_acc_pct", 0.0) > 74.9 &&
               t["inference"].value("last_draft_acc_pct", 0.0) <= 100.0 &&
               t["inference"].value("last_draft_mean_len", 0.0) > 3.4 &&
               t.contains("active_requests") && t["active_requests"].is_array() &&
               t["active_requests"].empty() &&
               t.contains("recent_requests") && t["recent_requests"].is_array() &&
               t["recent_requests"].size() == 1 &&
               t["recent_requests"][0].value("pp_tps", 0.0) > 1700.0;
    }, 3500);

    core.stop_bg_.store(true);
    {
        std::lock_guard<std::mutex> lk(core.mu_);
        core.server_running_.store(false);
        core.has_launched_cfg_ = false;
    }
    if (core.telem_thread_.joinable()) {
        core.telem_thread_.join();
    }

    const bool ok = stage0_ok && stage1_ok && stage2_ok && stage3_ok;
    if (ok) {
        report_out = "PASS";
    } else {
        report_out = "FAIL(s0=" + std::string(stage0_ok ? "1" : "0") +
                     ",s1=" + (stage1_ok ? "1" : "0") +
                     ",s2=" + (stage2_ok ? "1" : "0") +
                     ",s3=" + (stage3_ok ? "1" : "0") + ")";
    }
    return ok;
}

bool ValinorLauncherCore::run_hot_reload_self_test(
    int mock_port,
    std::vector<nlohmann::json> & received_payloads,
    std::mutex & payloads_mu,
    std::string & report_out) {
    if (mock_port <= 0) {
        report_out = "FAIL(bad_port)";
        return false;
    }

    std::error_code ec;
    const fs::path dummy_srv = fs::u8path(valinor_get_config_dir()) / "mock-valinor-server.bin";
    {
        std::ofstream ofs(dummy_srv, std::ios::binary | std::ios::trunc);
        ofs << "mock";
    }
    struct DummySrvGuard {
        fs::path p;
        ~DummySrvGuard() { std::error_code dec; fs::remove(p, dec); }
    } dummy_guard{ dummy_srv };

    ValinorLauncherCore core;
    auto reset_native_running = [&](const LauncherConfig & base_cfg) {
        std::lock_guard<std::mutex> lk(core.mu_);
        core.native_server_override_                   = dummy_srv.u8string();
        core.hw_snap_.gpus.clear();
        valinor_gpu_info g{};
        g.arch        = VALINOR_GPU_RDNA4;
        g.is_discrete = true;
        core.hw_snap_.gpus.push_back(g);
        core.current_model_caps_.probed                = true;
        core.current_model_caps_.arch                  = "muse-glimmer";
        core.current_model_caps_.tensor_quants_checked = true;
        core.current_model_caps_.native_m1_quants_ok   = true;
        core.settings_.engine_mode                     = "native";
        core.settings_.enable_hot_reload               = true;
        core.cfg_                                      = base_cfg;
        core.launched_cfg_                             = base_cfg;
        core.has_launched_cfg_                         = true;
        core.launched_engine_                          = "valinor-native";
        core.launched_boot_draft_nmax_                 = 15;
        core.server_running_.store(true);
    };

    LauncherConfig base;
    base.model_path       = "mock-muse.gguf";
    base.host             = "127.0.0.1";
    base.port             = mock_port;
    base.draft_path       = "__model_default__";
    base.draft_nmax       = "Auto";
    base.reasoning_budget = 4096;
    base.reasoning_effort = "high";
    base.samp_temp        = "0.7";
    base.loop_count       = 1;
    reset_native_running(base);

    // 0. Sanity: zero diff when unchanged (effective_engine == "valinor-native")
    bool zero_diff_ok = false;
    {
        std::lock_guard<std::mutex> lk(core.mu_);
        auto d = core.compute_diff_locked();
        zero_diff_ok = !d.has_changes && !d.requires_restart && !d.can_hot_reload &&
                       d.cold_fields.empty() && d.hot_fields.empty();
    }

    // 1. ALL 14+2 hot-reload fields MUST classify as live hot-reloadable in Valinor Native
    //    (ZERO false cold classification!) AND transmit their exact Native /dev/reconfigure keys!
    auto check_native_hot = [&](const char * expected_field, const char * expected_key, auto mutator, auto payload_check) -> bool {
        reset_native_running(base);
        {
            std::lock_guard<std::mutex> lk(core.mu_);
            mutator(core.cfg_);
            auto d = core.compute_diff_locked();
            if (!d.can_hot_reload || d.requires_restart || !d.cold_fields.empty() ||
                d.hot_fields.size() != 1 || d.hot_fields[0] != expected_field) {
                return false;
            }
        }
        size_t before_n = 0;
        {
            std::lock_guard<std::mutex> lk(payloads_mu);
            before_n = received_payloads.size();
        }
        const json res = core.trigger_hot_reload(false, false);
        std::lock_guard<std::mutex> lk(payloads_mu);
        if (!res.value("ok", false) || received_payloads.size() != before_n + 1) {
            return false;
        }
        const json & p = received_payloads.back();
        return p.contains(expected_key) && payload_check(p);
    };

    const bool native_parity_hot_ok =
        check_native_hot("Thinking",          "reasoning",                 [](LauncherConfig & c) { c.reasoning = "off"; },
                         [](const json & p) { return p.value("reasoning", "") == "off"; }) &&
        check_native_hot("Preserve Thinking", "reasoning_preserve",        [](LauncherConfig & c) { c.reasoning_preserve = "on"; },
                         [](const json & p) { return p.value("reasoning_preserve", "") == "on"; }) &&
        check_native_hot("Reasoning Level",   "reasoning_effort",          [](LauncherConfig & c) { c.reasoning_effort = "none"; },
                         [](const json & p) { return p.value("reasoning_effort", "") == "none"; }) &&
        check_native_hot("Reasoning Level",   "reasoning_effort",          [](LauncherConfig & c) { c.reasoning_effort = "minimal"; },
                         [](const json & p) { return p.value("reasoning_effort", "") == "minimal"; }) &&
        check_native_hot("Repeat Penalty",    "default_repeat_penalty",    [](LauncherConfig & c) { c.samp_repeat_penalty = "1.1"; },
                         [](const json & p) { return std::fabs(p.value("default_repeat_penalty", 0.0) - 1.1) < 1e-6; }) &&
        check_native_hot("Repeat Last N",     "default_repeat_last_n",     [](LauncherConfig & c) { c.samp_repeat_last_n = "128"; },
                         [](const json & p) { return p.value("default_repeat_last_n", 0) == 128; }) &&
        check_native_hot("Presence Penalty",  "default_presence_penalty",  [](LauncherConfig & c) { c.samp_presence_penalty = "0.2"; },
                         [](const json & p) { return std::fabs(p.value("default_presence_penalty", 0.0) - 0.2) < 1e-6; }) &&
        check_native_hot("Frequency Penalty", "default_frequency_penalty", [](LauncherConfig & c) { c.samp_frequency_penalty = "0.2"; },
                         [](const json & p) { return std::fabs(p.value("default_frequency_penalty", 0.0) - 0.2) < 1e-6; }) &&
        check_native_hot("DRY Multiplier",    "default_dry_multiplier",    [](LauncherConfig & c) { c.samp_dry_multiplier = "0.5"; },
                         [](const json & p) { return std::fabs(p.value("default_dry_multiplier", 0.0) - 0.5) < 1e-6; }) &&
        check_native_hot("XTC Probability",   "default_xtc_probability",   [](LauncherConfig & c) { c.samp_xtc_probability = "0.1"; },
                         [](const json & p) { return std::fabs(p.value("default_xtc_probability", 0.0) - 0.1) < 1e-6; }) &&
        check_native_hot("Typical-P",         "default_typical_p",         [](LauncherConfig & c) { c.samp_typical_p = "0.95"; },
                         [](const json & p) { return std::fabs(p.value("default_typical_p", 0.0) - 0.95) < 1e-6; }) &&
        check_native_hot("Seed",              "default_seed",              [](LauncherConfig & c) { c.samp_seed = "42"; },
                         [](const json & p) { return p.value("default_seed", -1) == 42; }) &&
        check_native_hot("Kernel Fusion",     "disable_fusion",            [](LauncherConfig & c) { c.env_disable_fusion = "1"; },
                         [](const json & p) { return p.value("disable_fusion", false) && p.value("reset_graphs", false); }) &&
        check_native_hot("Dense FP16 WMMA",   "dense_f16",                 [](LauncherConfig & c) { c.env_dense_f16 = "1"; },
                         [](const json & p) { return p.value("dense_f16", false) && p.value("reset_graphs", false); }) &&
        check_native_hot("WRES Fusion",       "wres_fuse",                 [](LauncherConfig & c) { c.env_wres_fuse = "0"; },
                         [](const json & p) { return !p.value("wres_fuse", true) && p.value("reset_graphs", false); }) &&
        check_native_hot("MoE Shadow Patch",  "moe_shadow_patch",          [](LauncherConfig & c) { c.env_moe_shadow_patch = "1"; },
                         [](const json & p) { return p.value("moe_shadow_patch", false) && p.value("reset_graphs", false); });

    // 1B. Truly cold fields (e.g. n_ctx) STILL require restart and refuse without sending POST!
    bool cold_guard_ok = false;
    {
        reset_native_running(base);
        {
            std::lock_guard<std::mutex> lk(core.mu_);
            core.cfg_.n_ctx = base.n_ctx + 4096;
            auto d = core.compute_diff_locked();
            cold_guard_ok = d.requires_restart && !d.can_hot_reload &&
                            d.cold_fields.size() == 1 && d.cold_fields[0] == "Context (-c)";
        }
        size_t before_n = 0;
        {
            std::lock_guard<std::mutex> lk(payloads_mu);
            before_n = received_payloads.size();
        }
        const json res = core.trigger_hot_reload(false, false);
        std::lock_guard<std::mutex> lk(payloads_mu);
        cold_guard_ok = cold_guard_ok && !res.value("ok", true) && (received_payloads.size() == before_n);
    }

    // 2. Classic mode STILL marks Classic-only fields as hot-reloadable (no regression!)
    bool classic_hot_ok = false;
    {
        std::lock_guard<std::mutex> lk(core.mu_);
        core.settings_.engine_mode       = "classic";
        core.settings_.enable_hot_reload = true;
        core.cfg_                        = base;
        core.launched_cfg_               = base;
        core.launched_engine_            = "classic";
        core.cfg_.samp_repeat_penalty    = "1.12";
        core.cfg_.env_disable_fusion     = "1";
        auto d = core.compute_diff_locked();
        classic_hot_ok = d.can_hot_reload && !d.requires_restart && d.cold_fields.empty() && d.hot_fields.size() == 2;
    }

    // 3. Native hot-reload end-to-end over loopback HTTP:
    //    Step A: reasoning_budget 4096 -> -1 (Unrestricted stays -1, NEVER collapsed to 0!),
    //            env_disable_graphs -> "1", samp_temp -> "0.35", loop_count -> 2
    reset_native_running(base);
    bool native_diff_ok = false;
    {
        std::lock_guard<std::mutex> lk(core.mu_);
        core.cfg_.reasoning_budget   = -1;
        core.cfg_.env_disable_graphs = "1";
        core.cfg_.samp_temp          = "0.35";
        core.cfg_.loop_count         = 2;
        auto d = core.compute_diff_locked();
        native_diff_ok = d.can_hot_reload && !d.requires_restart && d.cold_fields.empty() && d.hot_fields.size() == 4;
    }
    size_t idx_before = 0;
    {
        std::lock_guard<std::mutex> lk(payloads_mu);
        idx_before = received_payloads.size();
    }
    const json r1 = core.trigger_hot_reload(false, false);
    bool step_a_ok = false;
    {
        std::lock_guard<std::mutex> lk(payloads_mu);
        if (r1.value("ok", false) && received_payloads.size() == idx_before + 1) {
            const json & p = received_payloads.back();
            step_a_ok = p.contains("reasoning_budget") && p["reasoning_budget"].is_number_integer() &&
                        p["reasoning_budget"].get<int>() == -1 &&
                        p.value("no_graphs", false) &&
                        p.value("reset_graphs", false) &&
                        p.value("loop_count", 0) == 2 &&
                        std::fabs(p.value("default_temp", 0.0) - 0.35) < 1e-6;
        }
    }

    //    Step A2 (CAT4-R2-01 & CAT4-R2-04):
    //      - reasoning_budget -1 -> 0 sends 0 (Immediate End, distinct from -1!),
    //      - reasoning_budget 0 -> 64 sends 64 (capped),
    //      - resetting env_disable_graphs "1" -> "auto" sends JSON null,
    //      - CLI valinor_append_native_launch_args emits --reasoning-budget -1, 0, and 64 verbatim!
    bool step_rb_ok = false;
    {
        {
            std::lock_guard<std::mutex> lk(core.mu_);
            core.cfg_.reasoning_budget   = 0;
            core.cfg_.env_disable_graphs = "auto";
        }
        {
            std::lock_guard<std::mutex> lk(payloads_mu);
            idx_before = received_payloads.size();
        }
        const json r_zero = core.trigger_hot_reload(false, false);
        bool zero_ok = false;
        {
            std::lock_guard<std::mutex> lk(payloads_mu);
            if (r_zero.value("ok", false) && received_payloads.size() == idx_before + 1) {
                const json & p = received_payloads.back();
                zero_ok = p.contains("reasoning_budget") && p["reasoning_budget"].is_number_integer() &&
                          p["reasoning_budget"].get<int>() == 0 &&
                          p.contains("no_graphs") && p["no_graphs"].is_null();
            }
        }
        {
            std::lock_guard<std::mutex> lk(core.mu_);
            core.cfg_.reasoning_budget = 64;
        }
        {
            std::lock_guard<std::mutex> lk(payloads_mu);
            idx_before = received_payloads.size();
        }
        const json r_cap = core.trigger_hot_reload(false, false);
        bool cap_ok = false;
        {
            std::lock_guard<std::mutex> lk(payloads_mu);
            if (r_cap.value("ok", false) && received_payloads.size() == idx_before + 1) {
                const json & p = received_payloads.back();
                cap_ok = p.contains("reasoning_budget") && p["reasoning_budget"].is_number_integer() &&
                         p["reasoning_budget"].get<int>() == 64;
            }
        }
        auto check_cli_rb = [&](int val, const char * expected) -> bool {
            LauncherConfig tc = base;
            tc.reasoning_budget = val;
            std::vector<std::string> args;
            std::vector<std::pair<std::string, std::string>> envs;
            valinor_append_native_launch_args(tc, true, "", false, "", args, envs, /*dry_run=*/false);
            for (size_t i = 0; i + 1 < args.size(); ++i) {
                if (args[i] == "--reasoning-budget") {
                    return args[i + 1] == expected;
                }
            }
            return false;
        };
        step_rb_ok = zero_ok && cap_ok &&
                     check_cli_rb(-1, "-1") && check_cli_rb(0, "0") && check_cli_rb(64, "64");
    }

    //    Step B: Draft n_max = 0 (Pause Draft) emits draft_n_max: 0 (NEVER clamped to 1!)
    {
        std::lock_guard<std::mutex> lk(core.mu_);
        core.launched_cfg_.draft_nmax  = "7";
        core.cfg_.draft_nmax           = "0";
        core.launched_boot_draft_nmax_ = 15;
    }
    {
        std::lock_guard<std::mutex> lk(payloads_mu);
        idx_before = received_payloads.size();
    }
    const json r2 = core.trigger_hot_reload(false, false);
    bool step_b_ok = false;
    {
        std::lock_guard<std::mutex> lk(payloads_mu);
        if (r2.value("ok", false) && received_payloads.size() == idx_before + 1) {
            const json & p = received_payloads.back();
            step_b_ok = p.contains("draft_n_max") && p["draft_n_max"].is_number_integer() &&
                        p["draft_n_max"].get<int>() == 0;
        }
    }

    //    Step C: No-op call (no changes, clear_kv=false, clear_prompt_cache=false) refuses cleanly
    //            WITHOUT sending an HTTP POST!
    {
        std::lock_guard<std::mutex> lk(payloads_mu);
        idx_before = received_payloads.size();
    }
    const json r3 = core.trigger_hot_reload(false, false);
    bool step_c_ok = false;
    {
        std::lock_guard<std::mutex> lk(payloads_mu);
        step_c_ok = !r3.value("ok", true) && (received_payloads.size() == idx_before);
    }

    {
        std::lock_guard<std::mutex> lk(core.mu_);
        core.server_running_.store(false);
        core.has_launched_cfg_ = false;
    }

    const bool ok = zero_diff_ok && native_parity_hot_ok && cold_guard_ok && native_diff_ok && classic_hot_ok && step_a_ok && step_rb_ok && step_b_ok && step_c_ok;
    report_out = ok ? "PASS"
        : ("FAIL(z=" + std::string(zero_diff_ok ? "1" : "0") +
           ",nhot=" + (native_parity_hot_ok ? "1" : "0") +
           ",cguard=" + (cold_guard_ok ? "1" : "0") +
           ",ndiff=" + (native_diff_ok ? "1" : "0") +
           ",chot=" + (classic_hot_ok ? "1" : "0") +
           ",a=" + (step_a_ok ? "1" : "0") +
           ",rb=" + (step_rb_ok ? "1" : "0") +
           ",b=" + (step_b_ok ? "1" : "0") +
           ",c=" + (step_c_ok ? "1" : "0") + ")");
    return ok;
}

bool ValinorLauncherCore::run_legacy_migration_self_test(std::string & report_out) {
    const std::string prev_cfg  = valinor_get_config_dir_override();
    const std::string prev_data = valinor_get_data_dir_override();

    std::error_code ec;
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const fs::path tmp_root = fs::temp_directory_path(ec) / ("valinor_migration_selftest_" + std::to_string(now_ms));
    const fs::path tmp_cfg  = tmp_root / "cfg";
    const fs::path tmp_data = tmp_root / "data";
    fs::create_directories(tmp_cfg / "profiles", ec);
    fs::create_directories(tmp_data, ec);

    struct RestoreGuard {
        std::string pc, pd;
        fs::path    root;
        ~RestoreGuard() {
            valinor_set_config_dir_override(pc);
            valinor_set_data_dir_override(pd);
            std::error_code dec;
            fs::remove_all(root, dec);
        }
    } guard{ prev_cfg, prev_data, tmp_root };

    valinor_set_config_dir_override(tmp_cfg.u8string());
    valinor_set_data_dir_override(tmp_data.u8string());

    // Case 1: Legacy v1 launcher.json (missing config_schema_version) + autopilot:true + mmproj_lazy_gpu:"off"
    //         MUST auto-migrate to "auto", log migration note, and persist config_schema_version: 2.
    {
        json leg = {
            { "schema", 1 },
            { "config", { { "autopilot", true }, { "mmproj_lazy_gpu", "off" } } },
        };
        std::ofstream ofs(tmp_cfg / "launcher.json", std::ios::trunc);
        ofs << leg.dump(2);
    }
    bool c1_ok = false;
    {
        ValinorLauncherCore core;
        {
            std::lock_guard<std::mutex> lk(core.mu_);
            core.load_persisted_state();
            bool saw_log = false;
            for (const auto & l : core.log_lines_) {
                if (l.text.find("Migrated legacy launcher.json") != std::string::npos) saw_log = true;
            }
            c1_ok = (core.cfg_.mmproj_lazy_gpu == "auto") && saw_log;
        }
        std::ifstream ifs(tmp_cfg / "launcher.json");
        if (c1_ok && ifs.is_open()) {
            json saved = json::parse(ifs);
            c1_ok = saved.value("config_schema_version", 0) == 2 &&
                    saved["config"].value("mmproj_lazy_gpu", "") == "auto";
        } else {
            c1_ok = false;
        }
    }

    // Case 2: Post-migration v2 launcher.json with explicit autopilot:true + mmproj_lazy_gpu:"off"
    //         MUST preserve "off"!
    {
        json v2 = {
            { "schema", 1 },
            { "config_schema_version", 2 },
            { "config", { { "autopilot", true }, { "mmproj_lazy_gpu", "off" } } },
        };
        std::ofstream ofs(tmp_cfg / "launcher.json", std::ios::trunc);
        ofs << v2.dump(2);
    }
    bool c2_ok = false;
    {
        ValinorLauncherCore core;
        std::lock_guard<std::mutex> lk(core.mu_);
        core.load_persisted_state();
        c2_ok = (core.cfg_.mmproj_lazy_gpu == "off");
    }

    // Case 3: Legacy v1 launcher.json with autopilot:false + mmproj_lazy_gpu:"off"
    //         MUST preserve manual user's "off"!
    {
        json leg_man = {
            { "schema", 1 },
            { "config", { { "autopilot", false }, { "mmproj_lazy_gpu", "off" } } },
        };
        std::ofstream ofs(tmp_cfg / "launcher.json", std::ios::trunc);
        ofs << leg_man.dump(2);
    }
    bool c3_ok = false;
    {
        ValinorLauncherCore core;
        std::lock_guard<std::mutex> lk(core.mu_);
        core.load_persisted_state();
        c3_ok = (!core.cfg_.autopilot && core.cfg_.mmproj_lazy_gpu == "off");
    }

    const bool ok = c1_ok && c2_ok && c3_ok;
    report_out = ok ? "PASS"
        : ("FAIL(v1_auto=" + std::string(c1_ok ? "1" : "0") +
           ",v2_off=" + (c2_ok ? "1" : "0") +
           ",v1_manual=" + (c3_ok ? "1" : "0") + ")");
    return ok;
}

bool ValinorLauncherCore::run_native_routing_self_test(std::string & report_out) {
    std::error_code ec;
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const fs::path tmp_root = fs::temp_directory_path(ec) / ("valinor_routing_selftest_" + std::to_string(now_ms));
    fs::create_directories(tmp_root, ec);

    struct CleanupGuard {
        fs::path root;
        ~CleanupGuard() { std::error_code dec; fs::remove_all(root, dec); }
    } guard{ tmp_root };

    const fs::path dummy_srv = tmp_root / "valinor-server.exe";
    {
        std::ofstream ofs(dummy_srv, std::ios::binary | std::ios::trunc);
        ofs << "mock-native-server";
    }

    auto write_gguf = [&](const std::string & filename,
                          const std::string & arch,
                          const std::string & name,
                          uint32_t blocks,
                          uint32_t embd,
                          uint32_t experts,
                          bool causal_dflash,
                          const std::vector<uint32_t> & target_layers,
                          const std::vector<uint32_t> & qtypes) -> std::string {
        std::string b;
        auto u8  = [&](uint8_t v)  { b.push_back((char) v); };
        auto u32 = [&](uint32_t v) { b.append((const char *) &v, 4); };
        auto u64 = [&](uint64_t v) { b.append((const char *) &v, 8); };
        auto str = [&](const std::string & s) { u64(s.size()); b += s; };

        uint64_t n_kv = 4;
        if (experts > 0) ++n_kv;
        if (causal_dflash) ++n_kv;
        if (!target_layers.empty()) ++n_kv;

        b = "GGUF";
        u32(3);
        u64((uint64_t) qtypes.size());
        u64(n_kv);

        str("general.architecture"); u32(8); str(arch);
        str("general.name");         u32(8); str(name);
        str(arch + ".block_count");      u32(4); u32(blocks);
        str(arch + ".embedding_length"); u32(4); u32(embd);
        if (experts > 0) {
            str(arch + ".expert_count"); u32(4); u32(experts);
        }
        if (causal_dflash) {
            str("dflash.attention.causal"); u32(7); u8(1);
        }
        if (!target_layers.empty()) {
            str("dflash.target_layers"); u32(9); u32(4); u64(target_layers.size());
            for (uint32_t tl : target_layers) u32(tl);
        }

        uint64_t off = 0;
        for (size_t i = 0; i < qtypes.size(); ++i) {
            str("blk.0.w" + std::to_string(i) + ".weight");
            u32(2); u64(256); u64(64);
            u32(qtypes[i]);
            u64(off);
            off += 4096;
        }
        const uint64_t total_sz = ((b.size() + 31) / 32) * 32 + off;
        const fs::path dst = tmp_root / filename;
        { std::ofstream ofs(dst, std::ios::binary | std::ios::trunc); ofs.write(b.data(), (std::streamsize) b.size()); }
        fs::resize_file(dst, total_sz, ec);
        return dst.u8string();
    };

    // Synthesize exact Cascade-3 Q4_K_M quant mix (F32=0, Q5_0=6, Q5_1=7, IQ4_NL=20, BF16=30)
    // + causal DFlash2 Q4_0 drafter, Muse-Glimmer, and Classic-only Qwen4 MoE.
    const std::string cascade_m = write_gguf(
        "Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf", "nemotron_h_moe", "Nemotron-Labs-Cascade-3-30B-A3B",
        52, 2688, 128, false, {}, { 0, 6, 7, 20, 30 });
    const std::string cascade_d = write_gguf(
        "dflash2-Cascade-3-30B-A3B-Q4_0.gguf", "dflash", "cascade3-dflash2-hf",
        5, 2688, 0, true, { 21, 28, 35, 44, 50 }, { 0, 2 });
    const std::string muse_m = write_gguf(
        "Muse-Glimmer-1.5-30B-Q4_K.gguf", "muse-glimmer", "Muse-Glimmer-1.5-30B",
        52, 6656, 0, false, {}, { 0, 12, 14 });
    const std::string qwen4_m = write_gguf(
        "Qwen4-35B-A3B-IQ4K.gguf", "qwen4exp", "Qwen4-35B-A3B",
        41, 2048, 256, false, {}, { 0, 45 });

    const ValinorModelCaps c3_caps = valinor_inspect_gguf_file(cascade_m);
    const ValinorModelCaps d3_caps = valinor_inspect_gguf_file(cascade_d);
    const bool draft_compat_ok = valinor_is_drafter_compatible(c3_caps, cascade_m, d3_caps, cascade_d);

    ValinorLauncherCore core;
    std::lock_guard<std::mutex> lk(core.mu_);

    core.native_server_override_ = dummy_srv.u8string();
    core.hw_snap_.gpus.clear();
    valinor_gpu_info g{};
    g.arch        = VALINOR_GPU_RDNA4;
    g.is_discrete = true;
    core.hw_snap_.gpus.push_back(g);

    // 1. Cascade-3 (nemotron_h_moe) + causal DFlash2 MUST be Native-eligible and launch valinor-server in native mode
    core.cfg_.model_path     = cascade_m;
    core.cfg_.draft_path     = cascade_d;
    core.current_model_caps_ = c3_caps;
    core.settings_.engine_mode = "native";
    const auto el_c3         = core.evaluate_native_eligibility_locked(core.cfg_);
    const LaunchSpec sp_c3_n = core.build_launch_spec_locked(core.cfg_);
    const bool c3_native_ok  = el_c3.eligible && el_c3.binary_present && el_c3.gpu_supported &&
                               el_c3.model_supported && el_c3.quant_supported && el_c3.addons_supported &&
                               el_c3.lock_reason.empty() &&
                               core.effective_engine_locked(core.cfg_) == "valinor-native" &&
                               sp_c3_n.server_exe == dummy_srv.u8string();

    // 2. Explicit classic mode MUST still honor user choice and launch llama-server
    core.settings_.engine_mode = "classic";
    const LaunchSpec sp_c3_c   = core.build_launch_spec_locked(core.cfg_);
    const bool c3_classic_ok   = (core.effective_engine_locked(core.cfg_) == "classic") &&
                                 (sp_c3_c.server_exe.find("llama-server") != std::string::npos);

    // 3. Muse-Glimmer in native mode (including with configured LoRAs) -> valinor-server
    //    Also verify VRAM estimate fingerprint changes on LoRA toggle and fallback counts LoRA MiB!
    core.settings_.engine_mode = "native";
    core.cfg_.model_path       = muse_m;
    core.cfg_.draft_path.clear();
    const fs::path dummy_lora_file = tmp_root / "coding-lora.gguf";
    {
        std::ofstream lofs(dummy_lora_file, std::ios::binary | std::ios::trunc);
        lofs << "GGUF";
        lofs.close();
        fs::resize_file(dummy_lora_file, 64ULL * 1024ULL * 1024ULL, ec);
    }
    core.cfg_.loras.clear();
    const std::string fp_no_lora = core.compute_vram_estimate_fingerprint_locked();
    const ValinorVramEstimate est_no_lora = core.compute_classic_vram_estimate_locked();
    core.cfg_.loras            = { LoraEntry{ "coding", dummy_lora_file.u8string(), 0.75, true, true } };
    const std::string fp_with_lora = core.compute_vram_estimate_fingerprint_locked();
    const ValinorVramEstimate est_with_lora = core.compute_classic_vram_estimate_locked();
    core.cfg_.loras[0].enabled = false;
    const std::string fp_disabled_lora = core.compute_vram_estimate_fingerprint_locked();
    const ValinorVramEstimate est_disabled_lora = core.compute_classic_vram_estimate_locked();
    core.cfg_.loras[0].enabled = true;
    const bool lora_vram_fp_ok = (fp_no_lora != fp_with_lora) &&
                                 (fp_disabled_lora == fp_no_lora) &&
                                 (est_no_lora.lora_mib == 0) &&
                                 (est_with_lora.lora_mib == 64) &&
                                 (est_with_lora.total_vram_mib == est_no_lora.total_vram_mib + 64) &&
                                 (est_disabled_lora.lora_mib == 0);
    core.current_model_caps_   = valinor_inspect_gguf_file(muse_m);
    const auto el_muse         = core.evaluate_native_eligibility_locked(core.cfg_);
    const LaunchSpec sp_muse   = core.build_launch_spec_locked(core.cfg_);
    bool muse_has_lora = false, muse_has_lora_def = false;
    for (size_t i = 0; i + 1 < sp_muse.args.size(); ++i) {
        if (sp_muse.args[i] == "--lora" && sp_muse.args[i + 1].find("coding=") == 0 && sp_muse.args[i + 1].find(":0.75") != std::string::npos) {
            muse_has_lora = true;
        }
        if (sp_muse.args[i] == "--lora-default" && sp_muse.args[i + 1] == "coding") {
            muse_has_lora_def = true;
        }
    }
    const bool muse_native_ok  = el_muse.eligible && el_muse.addons_supported &&
                                 (core.effective_engine_locked(core.cfg_) == "valinor-native") &&
                                 muse_has_lora && muse_has_lora_def && lora_vram_fp_ok;
    core.cfg_.loras.clear();

    // 4. Classic-only Qwen4 MoE in native mode -> locks cleanly to Classic (llama-server)
    core.cfg_.model_path     = qwen4_m;
    core.current_model_caps_ = valinor_inspect_gguf_file(qwen4_m);
    const auto el_q4         = core.evaluate_native_eligibility_locked(core.cfg_);
    const LaunchSpec sp_q4   = core.build_launch_spec_locked(core.cfg_);
    const bool q4_lock_ok    = !el_q4.eligible && !el_q4.lock_reason.empty() &&
                               (core.effective_engine_locked(core.cfg_) == "classic") &&
                               (sp_q4.server_exe.find("llama-server") != std::string::npos);

    // 5. Missing valinor-server binary -> locks cleanly to Classic even for Cascade-3
    core.cfg_.model_path         = cascade_m;
    core.cfg_.draft_path         = cascade_d;
    core.current_model_caps_     = c3_caps;
    core.native_server_override_ = (tmp_root / "does-not-exist-valinor-server.exe").u8string();
    const bool missing_bin_ok    = (core.effective_engine_locked(core.cfg_) == "classic");

    const bool ok = draft_compat_ok && c3_native_ok && c3_classic_ok &&
                    muse_native_ok && q4_lock_ok && missing_bin_ok;
    report_out = ok ? "PASS"
        : ("FAIL(dc=" + std::string(draft_compat_ok ? "1" : "0") +
           ",c3_nat=" + (c3_native_ok ? "1" : "0") +
           ",c3_cls=" + (c3_classic_ok ? "1" : "0") +
           ",muse=" + (muse_native_ok ? "1" : "0") +
           ",q4_lock=" + (q4_lock_ok ? "1" : "0") +
           ",nobin=" + (missing_bin_ok ? "1" : "0") + ")");
    return ok;
}

json ValinorLauncherCore::rescan_local_models() {
    std::vector<std::string> dirs;
    {
        std::lock_guard<std::mutex> lk(mu_);
        models_scanning_ = true;
        dirs = settings_.scan_dirs;
        if (!cfg_.model_path.empty()) dirs.push_back(fs::u8path(cfg_.model_path).parent_path().u8string());
    }
    auto scanned = valinor_scan_local_models(dirs, valinor_get_exe_dir());
    {
        std::lock_guard<std::mutex> lk(mu_);
        local_files_ = std::move(scanned);
        models_scanning_ = false;
        models_revision_++;
        if (!cfg_.model_path.empty() && !current_model_caps_.probed) {
            current_model_caps_ = valinor_inspect_gguf_file(cfg_.model_path); // the file may be back
            if (current_model_caps_.probed) recompute_plan_locked(false);
        }
        if (!cfg_.model_path.empty() && !vram_estimate_.pending) {
            if (vram_estimate_.weights_mib == 0) vram_estimate_.fingerprint.clear();
            schedule_vram_estimate_locked();
        }
    }
    return get_models_json();
}

json ValinorLauncherCore::set_rocm_dir(const std::string & dir) {
    std::lock_guard<std::mutex> lk(mu_);
    settings_.rocm_dir = dir;
    bool ok = probe_rocm_locked(dir);
    recompute_plan_locked(false);
    schedule_vram_estimate_locked();
    save_persisted_state();
    return json {
        { "ok", ok },
        { "rocm_available", rocm_available_ },
        { "rocm_dir", rocm_detected_dir_ },
        { "rocm_error", rocm_error_ },
        { "rocm_error_kind", rocm_error_kind_ },
    };
}

json ValinorLauncherCore::recheck_rocm() {
    std::lock_guard<std::mutex> lk(mu_);
    bool ok = probe_rocm_locked(settings_.rocm_dir);
    recompute_plan_locked(false);
    schedule_vram_estimate_locked();
    return json {
        { "ok", ok },
        { "rocm_available", rocm_available_ },
        { "rocm_dir", rocm_detected_dir_ },
        { "rocm_error", rocm_error_ },
        { "rocm_error_kind", rocm_error_kind_ },
    };
}

json ValinorLauncherCore::start_therock_download(const std::string & gpu_family) {
    if (!gpu_family.empty() && !valinor_is_allowed_rocm_family(gpu_family)) {
        return json { { "ok", false }, { "error", "Invalid gpu_family (expected gfx103X, gfx110X, or gfx120X)." } };
    }
    const std::string fam = gpu_family.empty() ? detected_rocm_family() : gpu_family;
    if (!valinor_is_allowed_rocm_family(fam)) {
        return json { { "ok", false }, { "error", "Invalid detected gpu_family (expected gfx103X, gfx110X, or gfx120X)." } };
    }
    if (rocm_dl_busy_.exchange(true)) {
        return json { { "ok", false }, { "error", "ROCm download is already in progress." } };
    }
    if (rocm_dl_thread_.joinable()) rocm_dl_thread_.join();
    cancel_dl_.store(false);
    rocm_dl_thread_ = std::thread([this, fam]() {
        std::string installed_dir, err;
        bool ok = valinor_download_and_extract_therock(
            fam, "",
            [this](const ValinorUpdateState & st) {
                std::lock_guard<std::mutex> lk(mu_);
                rocm_dl_state_ = st;
            },
            &cancel_dl_, installed_dir, err);
        if (ok && !installed_dir.empty()) {
            set_rocm_dir(installed_dir);
        }
        rocm_dl_busy_.store(false);
    });
    return json { { "ok", true }, { "gpu_family", fam }, { "url", valinor_therock_tarball_url(fam) } };
}

json ValinorLauncherCore::check_for_updates_now() {
    std::string repo;
    {
        std::lock_guard<std::mutex> lk(mu_);
        repo = settings_.update_repo;
        update_state_ = { "checking", "Checking GitHub Releases...", 0, 0, 0.0 };
    }
    ValinorUpdateInfo info = valinor_check_for_update(repo);
    {
        std::lock_guard<std::mutex> lk(mu_);
        update_info_ = info;
        update_state_ = { "idle", info.error.empty() ? (info.update_available ? "Update available" : "Up to date") : info.error, 0, 0, 0.0 };
    }
    return get_update_json();
}

json ValinorLauncherCore::start_apply_update() {
    if (update_busy_.exchange(true)) {
        return json { { "ok", false }, { "error", "Update is already running." } };
    }
    ValinorUpdateInfo info_copy;
    {
        std::lock_guard<std::mutex> lk(mu_);
        info_copy = update_info_;
    }
    if (!info_copy.checked || info_copy.asset_url.empty()) {
        update_busy_.store(false);
        return json { { "ok", false }, { "error", "Check for updates first." } };
    }
    if (update_thread_.joinable()) update_thread_.join();
    cancel_dl_.store(false);
    update_thread_ = std::thread([this, info_copy]() {
        bool exit_now = false;
        std::string err;
        bool ok = valinor_download_and_apply_update(
            info_copy,
            [this](const ValinorUpdateState & st) {
                std::lock_guard<std::mutex> lk(mu_);
                update_state_ = st;
            },
            &cancel_dl_,
            [this]() { stop_server_internal(); },
            exit_now, err);
        update_busy_.store(false);
        if (ok && exit_now) {
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
            should_exit_.store(true);
        }
    });
    return json { { "ok", true } };
}

json ValinorLauncherCore::trigger_rollback() {
    bool exit_now = false;
    std::string err;
    bool ok = valinor_trigger_rollback([this]() { stop_server_internal(); }, exit_now, err);
    if (ok && exit_now) {
        std::thread([this]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            should_exit_.store(true);
        }).detach();
    }
    return json { { "ok", ok }, { "error", err } };
}

// ============================================================================
// JSON Snapshots for UI
// ============================================================================
namespace {

static json model_caps_to_json(const ValinorModelCaps & c) {
    return json {
        { "probed",                      c.probed },
        { "arch",                        c.arch },
        { "model_name",                  c.model_name },
        { "family_label",                c.family_label },
        { "type_name",                   c.type_name },
        { "quant_label",                 c.quant_label },
        { "quant_detail",                c.quant_detail },
        { "kind",                        c.kind },
        { "block_count",                 c.block_count },
        { "embedding_length",            c.embedding_length },
        { "expert_count",                c.expert_count },
        { "context_length",              c.context_length },
        { "vocab_size",                  c.vocab_size },
        { "vision_proj_dim",             c.vision_proj_dim },
        { "projector_type",              c.projector_type },
        { "has_ple_hint",                c.has_ple_hint },
        { "has_builtin_drafter",         c.has_builtin_drafter },
        { "builtin_drafter_label",       c.builtin_drafter_label },
        { "has_builtin_vision",          c.has_builtin_vision },
        { "builtin_vision_label",        c.builtin_vision_label },
        { "supports_thinking",           c.supports_thinking },
        { "supports_reasoning_effort",   c.supports_reasoning_effort },
        { "supports_reasoning_preserve", c.supports_reasoning_preserve },
        { "reasoning_effort_levels",     c.reasoning_effort_levels },
        { "tensor_quants_checked",       c.tensor_quants_checked },
        { "native_m1_quants_ok",         c.native_m1_quants_ok },
        { "native_unsupported_quants",   c.native_unsupported_quants },
        { "lora_alpha",                  c.lora_alpha },
        { "has_lora_alpha",              c.has_lora_alpha },
        { "tensor_count",                c.tensor_count },
        { "lora_tensor_count",           c.lora_tensor_count },
    };
}

} // namespace

json ValinorLauncherCore::get_full_state_json_unlocked() const {
    auto diff = compute_diff_locked();
    std::string gpu_fam = "gfx110X";
    const valinor_gpu_info * best = nullptr;
    for (const auto & g : hw_snap_.gpus) {
        if (g.arch == VALINOR_GPU_OTHER) continue;
        if (!best ||
            (g.is_discrete && !best->is_discrete) ||
            (g.is_discrete == best->is_discrete && g.vram_total_mib > best->vram_total_mib)) {
            best = &g;
        }
    }
    if (best) {
        if (best->arch == VALINOR_GPU_RDNA4) gpu_fam = "gfx120X";
        else if (best->arch == VALINOR_GPU_RDNA3) gpu_fam = "gfx110X";
        else if (best->arch == VALINOR_GPU_RDNA2) gpu_fam = "gfx103X";
    } else {
        const ValinorGpuTelemetry * best_t = nullptr;
        for (const auto & g : hw_telem_.all_gpus) {
            if (!g.is_amd) continue;
            if (!best_t ||
                (g.is_discrete && !best_t->is_discrete) ||
                (g.is_discrete == best_t->is_discrete && g.vram_total_mib > best_t->vram_total_mib)) {
                best_t = &g;
            }
        }
        if (best_t) {
            uint32_t d = best_t->device_id;
            if (d == 0x7550 || d == 0x7590 || (d >= 0x7550 && d <= 0x75FF)) gpu_fam = "gfx120X";
            else if (d == 0x744C || d == 0x7448 || d == 0x747E || d == 0x7480 || (d >= 0x7440 && d <= 0x74FF)) gpu_fam = "gfx110X";
            else if (d == 0x73AF || d == 0x73BF || d == 0x73DF || d == 0x73EF || d == 0x73FF) gpu_fam = "gfx103X";
        }
    }
    const auto native_elig = evaluate_native_eligibility_locked(cfg_);
    const std::string eff_engine = effective_engine_locked(cfg_);
    const std::string live_engine = server_running_.load()
        ? (!active_engine_.empty() ? active_engine_
           : (!log_state_.detected_engine.empty() ? log_state_.detected_engine : launched_engine_))
        : eff_engine;
    return json {
        { "platform",
#if defined(_WIN32)
            "windows"
#else
            "linux"
#endif
        },
        { "build", {
            { "commit",       valinor_build_git_sha() },
            { "short_commit", valinor_build_git_short_sha() },
            { "date",         valinor_build_date() },
            { "asset_key",    valinor_platform_asset_key() },
        } },
        { "rocm", {
            { "available",        rocm_available_ },
            { "detected_dir",     rocm_detected_dir_ },
            { "error",            rocm_error_ },
            { "error_kind",       rocm_error_kind_ },
            { "gpu_family",       gpu_fam },
            { "download_state",   valinor_update_state_to_json(rocm_dl_state_) },
        } },
        { "hw_banner",      format_hw_banner_locked() },
        { "plan_summary",   format_plan_summary_locked() },
        { "vram_estimate",  valinor_vram_estimate_to_json(vram_estimate_) },
        { "vram_estimate_revision", vram_estimate_revision_ },
        { "plan_has_ple",   current_plan_.has_ple || current_model_caps_.has_ple_hint },
        { "server_running", server_running_.load() },
        { "phase",          valinor_phase_label(log_state_.phase) },
        { "listening_url",  log_state_.listening_url },
        { "engine_mode",    settings_.engine_mode },
        { "effective_engine",    eff_engine },
        { "active_engine",       live_engine },
        { "active_loop_count",   active_loop_count_ },
        { "active_model_loaded", server_running_.load() ? active_model_loaded_ : false },
        { "native_eligibility", {
            { "eligible",         native_elig.eligible },
            { "binary_present",   native_elig.binary_present },
            { "gpu_supported",    native_elig.gpu_supported },
            { "model_supported",  native_elig.model_supported },
            { "quant_supported",  native_elig.quant_supported },
            { "addons_supported", native_elig.addons_supported },
            { "lock_reason",      native_elig.lock_reason },
        } },
        { "config",         launcher_config_to_json(cfg_) },
        { "model_caps",     model_caps_to_json(current_model_caps_) },
        { "missing_files",  json(missing_files_) },
        { "default_vocab_path", (!cfg_.draft_path.empty() && cfg_.draft_path != "__model_default__")
                                ? discover_default_draft_vocab(current_plan_, cfg_.model_path, cfg_.draft_path) : "" },
        { "active_profile", active_profile_ },
        { "profiles",       profile_names_ },
        { "api_keys", {
            { "require_auth",     api_keys_require_auth_ },
            { "auth_active",      is_api_auth_active_locked() },
            { "active_count",     count_active_api_keys_locked() },
            { "total_count",      api_keys_.size() },
            { "active_file_path", get_active_api_key_file_path().u8string() },
        } },
        { "diff", {
            { "has_changes",      diff.has_changes },
            { "can_hot_reload",   diff.can_hot_reload },
            { "requires_restart", diff.requires_restart },
            { "hot_fields",       diff.hot_fields },
            { "cold_fields",      diff.cold_fields },
        } },
    };
}

json ValinorLauncherCore::get_full_state_json() {
    std::lock_guard<std::mutex> lk(mu_);
    return get_full_state_json_unlocked();
}

json ValinorLauncherCore::get_telemetry_json() {
    std::lock_guard<std::mutex> lk(mu_);
    json gpus = json::array();
    for (const auto & g : hw_telem_.all_gpus) {
        gpus.push_back({
            { "name",           g.name },
            { "vram_used_mib",  g.vram_used_mib },
            { "vram_total_mib", g.vram_total_mib },
            { "other_vram_mib", g.other_vram_mib },
            { "vram_pct",       g.vram_pct },
            { "gpu_util_pct",   g.gpu_util_pct },
            { "is_discrete",    g.is_discrete },
            { "is_amd",         g.is_amd },
        });
    }

    const auto now_steady = std::chrono::steady_clock::now();
    json active_reqs = json::array();
    for (const auto & ar : log_state_.active_requests) {
        const double steady_ms = std::chrono::duration<double, std::milli>(now_steady - ar.started_at).count();
        const double elapsed_ms = std::max(ar.elapsed_ms, std::max(0.0, steady_ms));
        active_reqs.push_back({
            { "timestamp",       ar.timestamp },
            { "task_id",         ar.task_id },
            { "slot_id",         ar.slot_id },
            { "phase",           ar.phase },
            { "prompt_tokens",   ar.prompt_tokens },
            { "prompt_total",    ar.prompt_total },
            { "prompt_progress", ar.prompt_progress },
            { "pp_tps",          ar.pp_tps },
            { "pp_tps_est",      ar.pp_tps_est },
            { "gen_tokens",      ar.gen_tokens },
            { "tg_tps",          ar.tg_tps },
            { "elapsed_ms",      elapsed_ms },
            { "has_vision",      ar.has_vision },
            { "vision_images",   ar.vision_images },
            { "client_ip",       ar.client_ip },
            { "client_name",     ar.client_name },
            { "api_key_name",    ar.api_key_name },
        });
    }

    json reqs = json::array();
    for (const auto & r : log_state_.recent_requests) {
        reqs.push_back({
            { "timestamp",      r.timestamp },
            { "prompt_tokens",  r.prompt_tokens },
            { "pp_tps",         r.pp_tps },
            { "gen_tokens",     r.gen_tokens },
            { "tg_tps",         r.tg_tps },
            { "total_ms",       r.total_ms },
            { "has_draft",      r.has_draft },
            { "draft_acc_pct",  r.draft_acc_pct },
            { "draft_mean_len", r.draft_mean_len },
            { "has_vision",     r.has_vision },
            { "vision_images",  r.vision_images },
            { "client_ip",      r.client_ip },
            { "client_name",    r.client_name },
            { "api_key_name",   r.api_key_name },
        });
    }

    auto dq_to_json = [](const std::deque<double> & dq) {
        json a = json::array();
        for (double v : dq) a.push_back(v);
        return a;
    };

    const std::string live_engine = server_running_.load()
        ? (!active_engine_.empty() ? active_engine_
           : (!log_state_.detected_engine.empty() ? log_state_.detected_engine : launched_engine_))
        : effective_engine_locked(cfg_);
    return json {
        { "server_running",  server_running_.load() },
        { "phase",           valinor_phase_label(log_state_.phase) },
        { "listening_url",   log_state_.listening_url },
        { "active_engine",   live_engine },
        { "last_error",      log_state_.last_error },
        { "models_revision", models_revision_ },
        { "models_scanning", models_scanning_ },
        { "vram_estimate",   valinor_vram_estimate_to_json(vram_estimate_) },
        { "vram_estimate_revision", vram_estimate_revision_ },
        { "inference", {
            { "current_pp_tps",      log_state_.current_pp_tps },
            { "current_tg_tps",      log_state_.current_tg_tps },
            { "is_live_pp",          log_state_.is_live_pp },
            { "is_live_tg",          log_state_.is_live_tg },
            { "live_gen_tokens",     log_state_.live_gen_tokens },
            { "live_prompt_tokens",  log_state_.live_prompt_tokens },
            { "live_prompt_progress",log_state_.live_prompt_progress },
            { "is_live_vision",      log_state_.is_live_vision },
            { "live_vision_images",  log_state_.live_vision_images },
            { "has_draft_stats",     log_state_.has_draft_stats },
            { "last_draft_acc_pct",  log_state_.last_draft_acc_pct },
            { "last_draft_mean_len", log_state_.last_draft_mean_len },
            { "has_moe_stats",       log_state_.has_moe_stats },
            { "moe_hit_pct",         log_state_.moe_hit_pct },
            { "moe_pool_used",       log_state_.moe_pool_used },
            { "moe_pool_cap",        log_state_.moe_pool_cap },
            { "has_arena_info",      log_state_.has_arena_info },
            { "arena_alloc_mib",     log_state_.arena_alloc_mib },
            { "arena_used_mib",      log_state_.arena_used_mib },
            { "arena_pinned_mib",    log_state_.arena_pinned_mib },
            { "pinned_experts_mib",  log_state_.pinned_experts_mib },
            { "arena_slots",         log_state_.arena_slots },
            { "host_moe_mode",       log_state_.host_moe_mode },
        } },
        { "hw", {
            { "cpu_pct",            hw_telem_.cpu_pct },
            { "ram_used_mib",       hw_telem_.ram_used_mib },
            { "ram_total_mib",      hw_telem_.ram_total_mib },
            { "ram_avail_mib",      hw_telem_.ram_avail_mib },
            { "ram_pct",            hw_telem_.ram_pct },
            { "engine_ram_mib",     engine_ram_mib_ },
            { "has_disk",           hw_telem_.has_disk },
            { "disk_read_bps",      hw_telem_.disk_read_bps },
            { "disk_write_bps",     hw_telem_.disk_write_bps },
            { "disk_hot_write_dev", hw_telem_.disk_hot_write_dev },
            { "disk_hot_write_bps", hw_telem_.disk_hot_write_bps },
            { "has_gpu",            hw_telem_.has_gpu },
            { "gpus",               gpus },
            { "history", {
                { "cpu",    dq_to_json(hist_cpu_) },
                { "ram",    dq_to_json(hist_ram_) },
                { "arena",  dq_to_json(hist_arena_) },
                { "vram",   dq_to_json(hist_vram_) },
                { "gpu",    dq_to_json(hist_gpu_) },
                { "disk_r", dq_to_json(hist_disk_r_) },
                { "disk_w", dq_to_json(hist_disk_w_) },
            } },
        } },
        { "active_requests", active_reqs },
        { "recent_requests", reqs },
    };
}

json ValinorLauncherCore::get_logs_json(uint64_t since_seq) {
    std::lock_guard<std::mutex> lk(mu_);
    json arr = json::array();
    uint64_t last_seq = since_seq;
    for (const auto & l : log_lines_) {
        if (l.seq > since_seq) {
            arr.push_back({ { "seq", l.seq }, { "text", l.text } });
            last_seq = l.seq;
        }
    }
    return json {
        { "lines",      arr },
        { "last_seq",   last_seq },
        { "total_kept", log_lines_.size() },
    };
}

json ValinorLauncherCore::get_models_json_unlocked() const {
    json models   = json::array();
    json drafters = json::array();
    json mmprojs  = json::array();
    json vocabs   = json::array();
    json loras    = json::array();

    const bool has_model = !cfg_.model_path.empty() && current_model_caps_.probed;

    for (const auto & f : local_files_) {
        bool compat = true;
        if (f.kind == "drafter") {
            compat = has_model && valinor_is_drafter_compatible(current_model_caps_, cfg_.model_path, f.caps, f.path);
        } else if (f.kind == "mmproj") {
            compat = has_model && valinor_is_mmproj_compatible(current_model_caps_, cfg_.model_path, f.caps, f.path);
        } else if (f.kind == "vocab") {
            compat = has_model && valinor_is_vocab_compatible(current_model_caps_, cfg_.model_path, f.caps, f.path);
        } else if (f.kind == "lora") {
            compat = valinor_is_lora_compatible(current_model_caps_, cfg_.model_path, f.caps, f.path);
        }
        json item = {
            { "path",         f.path },
            { "display_name", f.display_name },
            { "folder",       f.folder },
            { "kind",         f.kind },
            { "total_bytes",  f.total_bytes },
            { "shard_count",  f.shard_count },
            { "compatible",   compat },
            { "caps",         model_caps_to_json(f.caps) },
        };
        if (f.kind == "lora") {
            const ScannedLora sl = valinor_extract_scanned_lora(f);
            item["filename"]          = sl.filename;
            item["id"]                = sl.id;
            item["name"]              = sl.name;
            item["arch"]              = sl.arch;
            item["size_bytes"]        = sl.size_bytes;
            item["alpha"]             = sl.alpha;
            item["has_alpha"]         = sl.has_alpha;
            item["tensor_count"]      = sl.tensor_count;
            item["lora_tensor_count"] = sl.lora_tensor_count;
            loras.push_back(std::move(item));
        } else if (f.kind == "drafter") {
            drafters.push_back(std::move(item));
        } else if (f.kind == "mmproj") {
            mmprojs.push_back(std::move(item));
        } else if (f.kind == "vocab") {
            vocabs.push_back(std::move(item));
        } else {
            models.push_back(std::move(item));
        }
    }
    return json {
        { "models",   models },
        { "drafters", drafters },
        { "mmprojs",  mmprojs },
        { "vocabs",   vocabs },
        { "loras",    loras },
    };
}

json ValinorLauncherCore::get_models_json() {
    std::lock_guard<std::mutex> lk(mu_);
    return get_models_json_unlocked();
}

json ValinorLauncherCore::get_profiles_json() {
    std::lock_guard<std::mutex> lk(mu_);
    return json { { "active_profile", active_profile_ }, { "profiles", profile_names_ } };
}

json ValinorLauncherCore::get_settings_json() {
    std::lock_guard<std::mutex> lk(mu_);
    const auto native_elig = evaluate_native_eligibility_locked(cfg_);
    return json {
        { "theme",              settings_.theme },
        { "engine_mode",        settings_.engine_mode },
        { "native_eligibility", {
            { "eligible",         native_elig.eligible },
            { "binary_present",   native_elig.binary_present },
            { "gpu_supported",    native_elig.gpu_supported },
            { "model_supported",  native_elig.model_supported },
            { "quant_supported",  native_elig.quant_supported },
            { "addons_supported", native_elig.addons_supported },
            { "lock_reason",      native_elig.lock_reason },
        } },
        { "rocm_dir",           settings_.rocm_dir },
        { "rocm_detected_dir",  rocm_detected_dir_ },
        { "rocm_available",     rocm_available_ },
        { "rocm_error",         rocm_error_ },
        { "rocm_error_kind",    rocm_error_kind_ },
        { "scan_dirs",          settings_.scan_dirs },
        { "update_repo",        settings_.update_repo },
        { "auto_check_updates", settings_.auto_check_updates },
        { "enable_hot_reload",  settings_.enable_hot_reload },
        { "log_collapsed",      settings_.log_collapsed },
        { "memd_socket",        settings_.memd_socket },
        { "use_memd",           settings_.use_memd },
        { "config_dir",         valinor_get_config_dir() },
        { "data_dir",           valinor_get_data_dir() },
        { "exe_dir",            valinor_get_exe_dir() },
    };
}

json ValinorLauncherCore::get_update_json() {
    std::lock_guard<std::mutex> lk(mu_);
    auto info_copy = update_info_;
    info_copy.can_rollback = valinor_can_rollback();
    if (info_copy.current_commit.empty()) {
        info_copy.current_commit = valinor_build_git_sha();
        info_copy.current_date   = valinor_build_date();
    }
    return json {
        { "info",       valinor_update_info_to_json(info_copy) },
        { "state",      valinor_update_state_to_json(update_state_) },
        { "rocm_state", valinor_update_state_to_json(rocm_dl_state_) },
    };
}

json ValinorLauncherCore::get_cli_preview_json() {
    std::lock_guard<std::mutex> lk(mu_);
    LaunchSpec spec = build_launch_spec_locked(cfg_);
    std::ostringstream oss;
#if defined(_WIN32)
    for (const auto & kv : spec.env_overrides) {
        oss << "$env:" << kv.first << "=\"" << kv.second << "\"; ";
    }
    oss << "& " << quote_cli_arg(spec.server_exe);
#else
    for (const auto & kv : spec.env_overrides) {
        oss << kv.first << "=" << quote_cli_arg(kv.second) << " ";
    }
    oss << quote_cli_arg(spec.server_exe);
#endif
    for (const auto & a : spec.args) {
        oss << " " << quote_cli_arg(a);
    }
    return json { { "cli", oss.str() }, { "server_exe", spec.server_exe }, { "args", spec.args } };
}

json ValinorLauncherCore::get_vram_estimate_json() {
    std::lock_guard<std::mutex> lk(mu_);
    json j = valinor_vram_estimate_to_json(vram_estimate_);
    j["revision"] = vram_estimate_revision_;
    return j;
}
