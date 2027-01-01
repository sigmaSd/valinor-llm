#include "valinor/server/monitor_store.hpp"

#include "valinor/engine/kernels/kv_layout.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <limits>
#include <set>
#include <tuple>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace valinor::server {

namespace {

constexpr int64_t kBigPromptTokens = 256;

double round_nd(double v, int digits) noexcept {
    const double scale = std::pow(10.0, static_cast<double>(digits));
    return std::round(v * scale) / scale;
}

std::string j_str(const nlohmann::json& j, const char* key, std::string def = {}) {
    const auto it = j.find(key);
    if (it == j.end()) {
        return def;
    }
    if (it->is_string()) {
        return it->get<std::string>();
    }
    if (it->is_number_unsigned()) {
        return std::to_string(it->get<uint64_t>());
    }
    if (it->is_number_integer()) {
        return std::to_string(it->get<int64_t>());
    }
    return def;
}

bool j_bool(const nlohmann::json& j, const char* key, bool def = false) noexcept {
    const auto it = j.find(key);
    if (it == j.end()) {
        return def;
    }
    if (it->is_boolean()) {
        return it->get<bool>();
    }
    if (it->is_number_integer()) {
        return it->get<int64_t>() != 0;
    }
    return def;
}

double j_double(const nlohmann::json& j, const char* key, double def = 0.0) noexcept {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_number()) {
        return def;
    }
    const double v = it->get<double>();
    return std::isfinite(v) ? v : def;
}

int64_t j_i64(const nlohmann::json& j, const char* key, int64_t def = 0) noexcept {
    const auto it = j.find(key);
    if (it == j.end()) {
        return def;
    }
    if (it->is_number_integer()) {
        return it->get<int64_t>();
    }
    if (it->is_number()) {
        const double v = it->get<double>();
        if (v >= -9223372036854775808.0 && v < 9223372036854775808.0) {
            return static_cast<int64_t>(v);
        }
    }
    return def;
}

uint64_t j_u64(const nlohmann::json& j, const char* key, uint64_t def = 0u) noexcept {
    const auto it = j.find(key);
    if (it == j.end()) {
        return def;
    }
    if (it->is_number_unsigned()) {
        return it->get<uint64_t>();
    }
    if (it->is_number_integer()) {
        return static_cast<uint64_t>(std::max<int64_t>(0, it->get<int64_t>()));
    }
    return def;
}

uint32_t j_u32(const nlohmann::json& j, const char* key, uint32_t def = 0u) noexcept {
    const uint64_t v = j_u64(j, key, static_cast<uint64_t>(def));
    return static_cast<uint32_t>(std::min<uint64_t>(v, std::numeric_limits<uint32_t>::max()));
}

int64_t current_process_id() noexcept {
#if defined(_WIN32)
    return static_cast<int64_t>(_getpid());
#else
    return static_cast<int64_t>(getpid());
#endif
}

std::string trim_ascii(std::string_view sv) {
    size_t b = 0u;
    while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b])) != 0) {
        ++b;
    }
    size_t e = sv.size();
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1u])) != 0) {
        --e;
    }
    return std::string(sv.substr(b, e - b));
}

std::string normalize_ip_str(std::string_view raw) {
    std::string s = trim_ascii(raw);
    if (s.size() >= 7u && s.compare(0u, 7u, "::ffff:") == 0) {
        s.erase(0u, 7u);
    }
    if (s.size() >= 2u && s.front() == '[' && s.back() == ']') {
        s = s.substr(1u, s.size() - 2u);
    }
    return s;
}

bool is_valid_ip_chars(std::string_view ip) noexcept {
    if (ip.empty() || ip.size() > 64u) {
        return false;
    }
    for (char c : ip) {
        const bool ok = (std::isxdigit(static_cast<unsigned char>(c)) != 0) || c == '.' || c == ':';
        if (!ok) {
            return false;
        }
    }
    return true;
}

std::tm to_local_tm(double unix_s) noexcept {
    const std::time_t tt = static_cast<std::time_t>(std::max(0.0, std::floor(unix_s)));
    std::tm tm_out{};
#if defined(_WIN32)
    (void)localtime_s(&tm_out, &tt);
#else
    (void)localtime_r(&tt, &tm_out);
#endif
    return tm_out;
}

std::string format_local_day(double unix_s) {
    const std::tm tm_v = to_local_tm(unix_s);
    char buf[16]{};
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d",
                  tm_v.tm_year + 1900, tm_v.tm_mon + 1, tm_v.tm_mday);
    return std::string(buf);
}

int local_hour_of(double unix_s) noexcept {
    return std::clamp(to_local_tm(unix_s).tm_hour, 0, 23);
}

int64_t day_bucket_unix(double unix_s) noexcept {
    std::tm tm_v   = to_local_tm(unix_s);
    tm_v.tm_hour   = 0;
    tm_v.tm_min    = 0;
    tm_v.tm_sec    = 0;
    tm_v.tm_isdst  = -1;
    return static_cast<int64_t>(std::mktime(&tm_v));
}

int64_t parse_day_key_unix(const std::string& day_key) noexcept {
    int y = 0, m = 0, d = 0;
    if (std::sscanf(day_key.c_str(), "%d-%d-%d", &y, &m, &d) != 3) {
        return 0;
    }
    std::tm tm_v{};
    tm_v.tm_year  = y - 1900;
    tm_v.tm_mon   = m - 1;
    tm_v.tm_mday  = d;
    tm_v.tm_isdst = -1;
    return static_cast<int64_t>(std::mktime(&tm_v));
}

double percentile_sorted(const std::vector<double>& sorted, double q) noexcept {
    if (sorted.size() == 1u) {
        return sorted[0];
    }
    const double idx = q * static_cast<double>(sorted.size() - 1u);
    const size_t lo  = static_cast<size_t>(std::floor(idx));
    const size_t hi  = std::min<size_t>(sorted.size() - 1u, lo + 1u);
    const double t   = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - t) + sorted[hi] * t;
}

nlohmann::json compute_dist_json(std::vector<double>& vals, int digits) {
    if (vals.empty()) {
        return nullptr;
    }
    std::sort(vals.begin(), vals.end());
    double sum = 0.0;
    for (double v : vals) {
        sum += v;
    }
    return nlohmann::json{
        {"n",    static_cast<int64_t>(vals.size())},
        {"mean", round_nd(sum / static_cast<double>(vals.size()), digits)},
        {"p10",  round_nd(percentile_sorted(vals, 0.10), digits)},
        {"p50",  round_nd(percentile_sorted(vals, 0.50), digits)},
        {"p90",  round_nd(percentile_sorted(vals, 0.90), digits)},
    };
}

nlohmann::json ratio_or_null(double num_v, double den_v, double scale, int digits) {
    if (num_v <= 0.0 || den_v <= 0.0) {
        return nullptr;
    }
    return round_nd((num_v / den_v) * scale, digits);
}

nlohmann::json describe_setting_groups() {
    return nlohmann::json::array({
        {{"key", "polling"},  {"label", "Live telemetry"}},
        {{"key", "view"},     {"label", "Live view"}},
        {{"key", "history"},  {"label", "Long-term history"}},
        {{"key", "hardware"}, {"label", "Hardware"}},
        {{"key", "clients"},  {"label", "Clients"}},
    });
}

nlohmann::json describe_setting_fields(const MonitorSettings& s) {
    auto mk = [](const char* key, const char* type, nlohmann::json def, nlohmann::json lo, nlohmann::json hi,
                 const char* group, const char* label, const char* help, nlohmann::json val) {
        return nlohmann::json{
            {"key", key}, {"type", type}, {"default", std::move(def)}, {"min", std::move(lo)},
            {"max", std::move(hi)}, {"restart", false}, {"group", group}, {"label", label},
            {"help", help}, {"value", std::move(val)}, {"locked", false},
        };
    };
    return nlohmann::json::array({
        mk("stream_busy_s", "float", 0.25, 0.1, 5.0, "polling", "Live update while busy (s)",
           "How often the live page refreshes during prefill and decode.", s.stream_busy_s),
        mk("stream_idle_s", "float", 1.0, 0.25, 10.0, "polling", "Live update while idle (s)",
           "Heartbeat rate when no requests are active.", s.stream_idle_s),
        mk("hardware_s", "float", 1.0, 0.5, 60.0, "polling", "Hardware sample (s)",
           "GPU, CPU, RAM and disk sampling interval.", s.hardware_s),
        mk("live_window_min", "int", 10, 1, 60, "view", "Live chart window (minutes)",
           "Length of the prefill and decode rate strips.", s.live_window_min),
        mk("log_rows", "int", 12, 5, 25, "view", "Request log rows per page",
           "Five pages are shown.", s.log_rows),
        mk("retention_days", "int", 90, 0, 3650, "history", "Keep request rows (days)",
           "Older rows are folded into daily totals so long-term counts and averages survive; 0 keeps every row.",
           s.retention_days),
        mk("hardware", "bool", true, nullptr, nullptr, "hardware", "Hardware panel",
           "Show GPU, CPU, and RAM telemetry.", s.hardware),
        mk("disk_path", "path", "", nullptr, nullptr, "hardware", "Disk path override",
           "Leave blank to auto-detect the volume hosting the loaded model.", s.disk_path),
        mk("resolve_dns", "bool", true, nullptr, nullptr, "clients", "Look up client names in DNS",
           "Reverse DNS for client addresses that have no custom name below.", s.resolve_dns),
        mk("client_names", "names", nlohmann::json::object(), nullptr, nullptr, "clients", "Client names",
           "Address to friendly name.", s.client_names),
        mk("proxies", "ips", nlohmann::json::array(), nullptr, nullptr, "clients", "Trusted proxies",
           "Addresses of reverse proxies whose forwarded client headers are trusted.", s.proxies),
    });
}

nlohmann::json draft_acceptance_or_null(uint64_t accepted, uint64_t generated) {
    if (generated == 0u || accepted > generated) {
        return nullptr;
    }
    const double ratio = std::clamp(
        static_cast<double>(accepted) / static_cast<double>(generated), 0.0, 1.0);
    return round_nd(ratio, 4);
}

bool has_valid_decode_timing(const CompletedRequestRecord& r) noexcept {
    return r.has_gen_timing && r.gen_n > 1u && r.gen_ms > 0.0;
}

} // namespace

// ---------------------------------------------------------------------------
// DailyRollup
// ---------------------------------------------------------------------------
void MonitorStore::DailyRollup::accumulate(const CompletedRequestRecord& r) noexcept {
    ++requests;
    if (r.cancelled) {
        ++cancelled;
    }
    if (r.truncated) {
        ++truncated;
    }
    prompt_total    += r.prompt_total;
    reused          += r.reused;
    if (r.has_prompt_timing) {
        prompt_n  += r.prompt_n;
        prompt_ms += r.prompt_ms;
        if (static_cast<int64_t>(r.prompt_n) >= kBigPromptTokens && r.prompt_ms > 0.0) {
            big_prompt_n  += r.prompt_n;
            big_prompt_ms += r.prompt_ms;
        }
    }
    if (r.has_gen_timing || r.gen_n > 0u) {
        gen_n += r.gen_n;
    }
    if (has_valid_decode_timing(r)) {
        gen_timed_n += r.gen_n;
        gen_ms      += r.gen_ms;
    }
    if (r.draft_generated > 0u && r.draft_accepted <= r.draft_generated) {
        draft_generated += static_cast<int64_t>(r.draft_generated);
        draft_accepted  += static_cast<int64_t>(r.draft_accepted);
    }
    expert_hits     += static_cast<int64_t>(r.expert_hits);
    expert_probes   += static_cast<int64_t>(r.expert_probes);
    if (r.t_end >= r.t_start) {
        busy_s += (r.t_end - r.t_start);
    }
    if (r.t_start > 0.0 && (t_first == 0.0 || r.t_start < t_first)) {
        t_first = r.t_start;
    }
    if (r.t_end > t_last) {
        t_last = r.t_end;
    }
}

void MonitorStore::DailyRollup::merge(const DailyRollup& o) noexcept {
    requests        += o.requests;
    cancelled       += o.cancelled;
    truncated       += o.truncated;
    prompt_total    += o.prompt_total;
    reused          += o.reused;
    prompt_n        += o.prompt_n;
    prompt_ms       += o.prompt_ms;
    big_prompt_n    += o.big_prompt_n;
    big_prompt_ms   += o.big_prompt_ms;
    gen_n           += o.gen_n;
    gen_timed_n     += o.gen_timed_n;
    gen_ms          += o.gen_ms;
    draft_generated += o.draft_generated;
    draft_accepted  += o.draft_accepted;
    expert_hits     += o.expert_hits;
    expert_probes   += o.expert_probes;
    busy_s          += o.busy_s;
    if (o.t_first > 0.0 && (t_first == 0.0 || o.t_first < t_first)) {
        t_first = o.t_first;
    }
    if (o.t_last > t_last) {
        t_last = o.t_last;
    }
}

nlohmann::json MonitorStore::DailyRollup::to_stats_json() const {
    const bool use_big = (big_prompt_n > 0 && big_prompt_ms > 0.0);
    const nlohmann::json pre_tps = use_big
        ? ratio_or_null(static_cast<double>(big_prompt_n), big_prompt_ms, 1000.0, 1)
        : ratio_or_null(static_cast<double>(prompt_n), prompt_ms, 1000.0, 1);
    return nlohmann::json{
        {"requests",         requests},
        {"cancelled",        cancelled},
        {"truncated",        truncated},
        {"busy_s",           round_nd(busy_s, 1)},
        {"tokens", {
            {"prompt",         prompt_total},
            {"reused",         reused},
            {"prefilled",      prompt_n},
            {"generated",      gen_n},
            {"drafted",        draft_generated},
            {"draft_accepted", draft_accepted},
        }},
        {"reuse_ratio",      ratio_or_null(static_cast<double>(reused), static_cast<double>(prompt_total), 1.0, 4)},
        {"decode_tps",       ratio_or_null(static_cast<double>(gen_timed_n), gen_ms, 1000.0, 2)},
        {"prefill_tps",      pre_tps},
        {"prefill_tps_big",  use_big},
        {"draft_acceptance", draft_acceptance_or_null(
                                 draft_accepted > 0 ? static_cast<uint64_t>(draft_accepted) : 0u,
                                 draft_generated > 0 ? static_cast<uint64_t>(draft_generated) : 0u)},
        {"expert_hit_ratio", ratio_or_null(static_cast<double>(expert_hits), static_cast<double>(expert_probes), 1.0, 4)},
        {"last",             t_last > 0.0 ? nlohmann::json(round_nd(t_last, 3)) : nlohmann::json(nullptr)},
    };
}

// ---------------------------------------------------------------------------
// MonitorStore Lifecycle & Disk Persistence
// ---------------------------------------------------------------------------
MonitorStore::MonitorStore(MonitorStoreConfig cfg)
    : cfg_(std::move(cfg)) {
    pid_          = (cfg_.pid > 0) ? cfg_.pid : current_process_id();
    server_since_ = now_unix_s();
    window_s_     = static_cast<uint32_t>(settings_.live_window_min * 60);
    hist_prefill_.assign(window_s_, 0.0);
    hist_decode_.assign(window_s_, 0.0);

    if (!cfg_.data_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cfg_.data_dir, ec);
        if (!ec) {
            disk_enabled_  = true;
            requests_file_ = cfg_.data_dir / "requests.jsonl";
            settings_file_ = cfg_.data_dir / "settings.json";
            std::lock_guard<std::mutex> lk(mu_);
            load_from_disk_locked();
        }
    }
}

double MonitorStore::now_unix_s() const noexcept {
    if (cfg_.clock != nullptr) {
        return static_cast<double>(cfg_.clock->system_epoch_ns()) / 1e9;
    }
    core::RealClock rc;
    return static_cast<double>(rc.system_epoch_ns()) / 1e9;
}

void MonitorStore::load_from_disk_locked() {
    if (std::ifstream sf(settings_file_); sf.is_open()) {
        const auto sj = nlohmann::json::parse(sf, nullptr, false);
        if (sj.is_object()) {
            settings_.stream_busy_s   = std::clamp(j_double(sj, "stream_busy_s", settings_.stream_busy_s), 0.1, 5.0);
            settings_.stream_idle_s   = std::clamp(j_double(sj, "stream_idle_s", settings_.stream_idle_s), 0.25, 10.0);
            settings_.hardware_s      = std::clamp(j_double(sj, "hardware_s", settings_.hardware_s), 0.5, 60.0);
            settings_.live_window_min = static_cast<int>(
                std::clamp<int64_t>(j_i64(sj, "live_window_min", settings_.live_window_min), 1, 60));
            settings_.log_rows = static_cast<int>(
                std::clamp<int64_t>(j_i64(sj, "log_rows", settings_.log_rows), 5, 25));
            settings_.retention_days = static_cast<int>(
                std::clamp<int64_t>(j_i64(sj, "retention_days", settings_.retention_days), 0, 3650));
            settings_.hardware    = j_bool(sj, "hardware", settings_.hardware);
            settings_.disk_path   = j_str(sj, "disk_path", settings_.disk_path);
            settings_.resolve_dns = j_bool(sj, "resolve_dns", settings_.resolve_dns);
            if (sj.contains("client_names") && sj["client_names"].is_object()) {
                for (auto it = sj["client_names"].begin(); it != sj["client_names"].end(); ++it) {
                    if (it.value().is_string()) {
                        settings_.client_names[normalize_ip_str(it.key())] = it.value().get<std::string>();
                    }
                }
            }
            if (sj.contains("proxies") && sj["proxies"].is_array()) {
                settings_.proxies.clear();
                for (const auto& p : sj["proxies"]) {
                    if (p.is_string()) {
                        settings_.proxies.push_back(normalize_ip_str(p.get<std::string>()));
                    }
                }
            }
            resize_window_locked(static_cast<uint32_t>(settings_.live_window_min * 60));
        }
    }

    if (std::ifstream rf(requests_file_); rf.is_open()) {
        std::string line;
        while (std::getline(rf, line)) {
            if (line.empty()) {
                continue;
            }
            const auto j = nlohmann::json::parse(line, nullptr, false);
            if (!j.is_object()) {
                continue;
            }
            CompletedRequestRecord r{};
            r.pid               = j_i64(j, "pid", 0);
            r.task_id           = j_str(j, "task", {});
            r.t_start           = j_double(j, "t_start", 0.0);
            r.t_end             = j_double(j, "t_end", 0.0);
            r.model             = j_str(j, "model", {});
            r.prompt_total      = j_u32(j, "prompt_total", 0u);
            r.reused            = j_u32(j, "reused", 0u);
            r.prompt_n          = j_u32(j, "prompt_n", 0u);
            r.prompt_ms         = j_double(j, "prompt_ms", 0.0);
            r.has_prompt_timing = j_bool(j, "has_prompt_timing", r.prompt_ms > 0.0);
            r.gen_n             = j_u32(j, "gen_n", 0u);
            r.gen_ms            = j_double(j, "gen_ms", 0.0);
            r.has_gen_timing    = j_bool(j, "has_gen_timing", r.gen_n > 1u && r.gen_ms > 0.0);
            r.draft_generated      = j_u64(j, "draft_generated", 0u);
            r.draft_accepted       = j_u64(j, "draft_accepted", 0u);
            r.draft_steps          = j_u64(j, "draft_steps", 0u);
            r.draft_emitted_tokens = j_u64(j, "draft_emitted_tokens", 0u);
            r.expert_hits       = j_u64(j, "expert_hits", 0u);
            r.expert_probes     = j_u64(j, "expert_probes", 0u);
            r.n_tokens          = j_u32(j, "n_tokens", 0u);
            r.vision_images     = j_u32(j, "vision_images", 0u);
            r.truncated         = j_bool(j, "truncated", false);
            r.cancelled         = j_bool(j, "cancelled", false);
            r.client.ip         = j_str(j, "client", {});
            r.client.via        = j_str(j, "via", {});
            r.client.site       = j_str(j, "site", {});
            r.client.country    = j_str(j, "country", {});
            r.api_key_name      = j_str(j, "api_key_name", {});
            requests_.push_back(std::move(r));
            if (requests_.size() > cfg_.max_in_memory_requests) {
                requests_.pop_front();
            }
        }
        prune_old_locked(now_unix_s());
    }
}

void MonitorStore::append_record_disk_locked(const CompletedRequestRecord& r) const {
    if (!disk_enabled_) {
        return;
    }
    std::ofstream f(requests_file_, std::ios::app);
    const nlohmann::json line{
        {"pid",               r.pid},
        {"task",              r.task_id},
        {"t_start",           round_nd(r.t_start, 3)},
        {"t_end",             round_nd(r.t_end, 3)},
        {"model",             r.model},
        {"prompt_total",      r.prompt_total},
        {"reused",            r.reused},
        {"prompt_n",          r.prompt_n},
        {"prompt_ms",         round_nd(r.prompt_ms, 2)},
        {"has_prompt_timing", r.has_prompt_timing},
        {"gen_n",             r.gen_n},
        {"gen_ms",            round_nd(r.gen_ms, 2)},
        {"has_gen_timing",    r.has_gen_timing},
        {"draft_generated",      r.draft_generated},
        {"draft_accepted",       r.draft_accepted},
        {"draft_steps",          r.draft_steps},
        {"draft_emitted_tokens", r.draft_emitted_tokens},
        {"expert_hits",       r.expert_hits},
        {"expert_probes",     r.expert_probes},
        {"n_tokens",          r.n_tokens},
        {"vision_images",     r.vision_images},
        {"truncated",         r.truncated},
        {"cancelled",         r.cancelled},
        {"client",            r.client.ip},
        {"via",               r.client.via},
        {"site",              r.client.site},
        {"country",           r.client.country},
        {"api_key_name",      r.api_key_name},
    };
    f << line.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << '\n';
}

void MonitorStore::save_settings_disk_locked() const {
    if (!disk_enabled_) {
        return;
    }
    std::ofstream f(settings_file_, std::ios::trunc);
    const nlohmann::json j{
        {"stream_busy_s",   settings_.stream_busy_s},
        {"stream_idle_s",   settings_.stream_idle_s},
        {"hardware_s",      settings_.hardware_s},
        {"live_window_min", settings_.live_window_min},
        {"log_rows",        settings_.log_rows},
        {"retention_days",  settings_.retention_days},
        {"hardware",        settings_.hardware},
        {"disk_path",       settings_.disk_path},
        {"resolve_dns",     settings_.resolve_dns},
        {"client_names",    settings_.client_names},
        {"proxies",         settings_.proxies},
    };
    f << j.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) << '\n';
}

void MonitorStore::resize_window_locked(uint32_t new_window_s) {
    new_window_s = std::clamp<uint32_t>(new_window_s, 60u, 3600u);
    std::deque<double> np(new_window_s, 0.0);
    std::deque<double> nd(new_window_s, 0.0);
    const size_t copy_n = std::min<size_t>(hist_prefill_.size(), new_window_s);
    for (size_t i = 0u; i < copy_n; ++i) {
        np[new_window_s - copy_n + i] = hist_prefill_[hist_prefill_.size() - copy_n + i];
        nd[new_window_s - copy_n + i] = hist_decode_[hist_decode_.size() - copy_n + i];
    }
    hist_prefill_.swap(np);
    hist_decode_.swap(nd);
    window_s_ = new_window_s;
}

void MonitorStore::prune_old_locked(double now_s) {
    if (settings_.retention_days <= 0) {
        return;
    }
    const double cutoff = now_s - static_cast<double>(settings_.retention_days) * 86400.0;
    while (!requests_.empty() && requests_.front().t_end > 0.0 && requests_.front().t_end < cutoff) {
        const auto& old = requests_.front();
        const std::string day_k = format_local_day(old.t_start > 0.0 ? old.t_start : old.t_end);
        const std::string rkey  = day_k + "|" + old.client.ip;
        auto& roll              = rollups_[rkey];
        roll.day_key            = day_k;
        roll.client_ip          = old.client.ip;
        roll.accumulate(old);
        requests_.pop_front();
    }
}

// ---------------------------------------------------------------------------
// Recording, Client Resolution & History/Hardware Sampling
// ---------------------------------------------------------------------------
void MonitorStore::record_request(CompletedRequestRecord rec) {
    std::lock_guard<std::mutex> lk(mu_);
    if (rec.pid == 0) {
        rec.pid = pid_;
    }
    if (rec.t_end <= 0.0) {
        rec.t_end = now_unix_s();
    }
    if (rec.t_start <= 0.0) {
        rec.t_start = std::max(0.0, rec.t_end - (rec.prompt_ms + rec.gen_ms) / 1000.0);
    }
    if (rec.prompt_total == 0u) {
        rec.prompt_total = rec.reused + rec.prompt_n;
    }
    rec.client.ip = normalize_ip_str(rec.client.ip);
    requests_.push_back(rec);
    if (requests_.size() > cfg_.max_in_memory_requests) {
        requests_.pop_front();
    }
    const double now_s = now_unix_s();
    if (rec.has_prompt_timing && rec.prompt_n > 0u && rec.prompt_ms > 0.0 &&
        !hist_prefill_.empty() &&
        std::abs(now_s - rec.t_end) <= static_cast<double>(window_s_)) {
        const double prefill_tps = round_nd(
            static_cast<double>(rec.prompt_n) * 1000.0 / rec.prompt_ms, 1);
        if (prefill_tps > 0.0) {
            const size_t k = std::min<size_t>(
                hist_prefill_.size(),
                std::clamp<size_t>(
                    static_cast<size_t>(std::ceil(rec.prompt_ms / 1000.0)), 1u, 5u));
            const size_t n = hist_prefill_.size();
            for (size_t i = 0u; i < k; ++i) {
                double& bucket = hist_prefill_[n - 1u - i];
                if (prefill_tps > bucket) {
                    bucket = prefill_tps;
                }
            }
            pending_prefill_pulse_ = std::max(pending_prefill_pulse_, prefill_tps);
            ++hist_rev_;
        }
    }
    append_record_disk_locked(rec);
}

MonitorClientInfo MonitorStore::resolve_client(
    std::string_view remote_addr,
    std::string_view cf_connecting_ip,
    std::string_view x_forwarded_for,
    std::string_view x_real_ip,
    std::string_view host_hdr,
    std::string_view country_hdr) const {
    MonitorClientInfo out{};
    const std::string peer = normalize_ip_str(remote_addr);
    out.ip = peer;

    bool is_trusted_proxy = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& p : settings_.proxies) {
            if (p == peer) {
                is_trusted_proxy = true;
                break;
            }
        }
    }

    if (is_trusted_proxy) {
        std::string fwd = normalize_ip_str(cf_connecting_ip);
        if (fwd.empty() && !x_forwarded_for.empty()) {
            const size_t comma = x_forwarded_for.find(',');
            fwd = normalize_ip_str(comma == std::string_view::npos ? x_forwarded_for : x_forwarded_for.substr(0u, comma));
        }
        if (fwd.empty()) {
            fwd = normalize_ip_str(x_real_ip);
        }
        if (is_valid_ip_chars(fwd)) {
            out.ip      = std::move(fwd);
            out.via     = peer;
            out.site    = trim_ascii(host_hdr);
            out.country = trim_ascii(country_hdr);
        }
    }
    return out;
}

void MonitorStore::advance_history_locked(double now_s, const ServerMetricsSnapshot& snap) {
    double sum_p = 0.0;
    double sum_d = 0.0;
    for (const auto& s : snap.slots) {
        if (s.phase == SlotPhase::Prefill && s.prompt_tok_per_s > 0.0) {
            sum_p += s.prompt_tok_per_s;
        } else if (s.phase == SlotPhase::Decode && s.decode_tok_per_s > 0.0) {
            sum_d += s.decode_tok_per_s;
        }
    }
    const int64_t sec = static_cast<int64_t>(std::floor(now_s));
    if (last_hist_sec_ == 0) {
        last_hist_sec_ = sec - 1;
    }
    if (sec <= last_hist_sec_) {
        return;
    }
    const int64_t steps = std::min<int64_t>(sec - last_hist_sec_, static_cast<int64_t>(window_s_));
    for (int64_t i = 0; i < steps; ++i) {
        hist_prefill_.pop_front();
        hist_decode_.pop_front();
        double p_val = round_nd(sum_p, 1);
        if (i == 0 && pending_prefill_pulse_ > p_val) {
            p_val = pending_prefill_pulse_;
        }
        hist_prefill_.push_back(p_val);
        hist_decode_.push_back(round_nd(sum_d, 2));
        ++hist_seq_;
    }
    pending_prefill_pulse_ = 0.0;
    last_hist_sec_ = sec;
}

void MonitorStore::refresh_hw_if_due(double now_s) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!settings_.hardware || hw_probe_in_flight_) {
            return;
        }
        if (last_hw_poll_s_ >= 0.0 && (now_s - last_hw_poll_s_) < settings_.hardware_s) {
            return;
        }
        hw_probe_in_flight_ = true;
        last_hw_poll_s_     = now_s;
    }

    // Run OS DXGI/D3DKMT/sysfs probe OUTSIDE mu_ so request recording and snapshots never block (F-MEM-02)!
    struct HwProbeInFlightGuard {
        std::mutex& mu;
        bool&       flag;
        bool        active = true;
        ~HwProbeInFlightGuard() noexcept {
            if (active) {
                std::lock_guard<std::mutex> lk(mu);
                flag = false;
            }
        }
    } guard{mu_, hw_probe_in_flight_, true};

    core::RealEnvProvider real_env;
    const core::IEnvProvider& env = (cfg_.env != nullptr) ? *cfg_.env : real_env;
    core::Result<core::HardwareSnapshot> probed =
        core::Status::Error(core::ErrorCode::InternalError, "probe uninitialized");
    if (cfg_.hw_probe != nullptr) {
        probed = cfg_.hw_probe->probe(env);
    } else {
        core::RealHwProbe real_probe;
        probed = real_probe.probe(env);
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (probed.ok()) {
        last_hw_ = std::move(probed.value());
    }
    hw_probe_in_flight_ = false;
    guard.active        = false;
}

void MonitorStore::tick_sample(const ServerMetricsSnapshot& snap) {
    const double now_s = now_unix_s();
    refresh_hw_if_due(now_s);
    std::lock_guard<std::mutex> lk(mu_);
    advance_history_locked(now_s, snap);
}

std::string MonitorStore::lookup_client_name_locked(const std::string& ip) const {
    if (ip.empty()) {
        return {};
    }
    if (const auto it = settings_.client_names.find(ip); it != settings_.client_names.end()) {
        return it->second;
    }
    return {};
}

nlohmann::json MonitorStore::record_to_json_locked(const CompletedRequestRecord& r) const {
    const std::string cname = lookup_client_name_locked(r.client.ip);
    return nlohmann::json{
        {"pid",              r.pid},
        {"task",             r.task_id},
        {"t_start",          round_nd(r.t_start, 3)},
        {"t_end",            round_nd(r.t_end, 3)},
        {"prompt_total",     r.prompt_total},
        {"reused",           r.reused},
        {"prompt_n",         r.has_prompt_timing ? nlohmann::json(r.prompt_n) : nlohmann::json(nullptr)},
        {"prompt_ms",        r.has_prompt_timing ? nlohmann::json(round_nd(r.prompt_ms, 2)) : nlohmann::json(nullptr)},
        {"gen_n",            (r.has_gen_timing || r.gen_n > 0u) ? nlohmann::json(r.gen_n) : nlohmann::json(nullptr)},
        {"gen_ms",           r.has_gen_timing ? nlohmann::json(round_nd(r.gen_ms, 2)) : nlohmann::json(nullptr)},
        {"draft_generated",      r.draft_generated},
        {"draft_accepted",       r.draft_accepted},
        {"draft_steps",          r.draft_steps},
        {"draft_mean_len",       ratio_or_null(static_cast<double>(r.draft_emitted_tokens),
                                               static_cast<double>(r.draft_steps), 1.0, 2)},
        {"expert_hits",      r.expert_hits},
        {"expert_probes",    r.expert_probes},
        {"n_tokens",         r.n_tokens},
        {"has_vision",       r.vision_images > 0u},
        {"vision_images",    r.vision_images},
        {"truncated",        r.truncated ? 1 : 0},
        {"client",           r.client.ip.empty() ? nlohmann::json(nullptr) : nlohmann::json(r.client.ip)},
        {"client_name",      cname.empty() ? nlohmann::json(nullptr) : nlohmann::json(cname)},
        {"via",              r.client.via.empty() ? nlohmann::json(nullptr) : nlohmann::json(r.client.via)},
        {"site",             r.client.site.empty() ? nlohmann::json(nullptr) : nlohmann::json(r.client.site)},
        {"country",          r.client.country.empty() ? nlohmann::json(nullptr) : nlohmann::json(r.client.country)},
        {"api_key_name",     api_key_name_json(r.api_key_name)},
        {"prefill_tps",      (r.has_prompt_timing && r.prompt_n > 0u && r.prompt_ms > 0.0)
                                 ? nlohmann::json(round_nd(static_cast<double>(r.prompt_n) * 1000.0 / r.prompt_ms, 1))
                                 : nlohmann::json(nullptr)},
        {"decode_tps",       has_valid_decode_timing(r)
                                 ? nlohmann::json(round_nd(static_cast<double>(r.gen_n) * 1000.0 / r.gen_ms, 2))
                                 : ((r.has_gen_timing && r.gen_n == 0u && !r.cancelled)
                                        ? nlohmann::json(0.0)
                                        : nlohmann::json(nullptr))},
        {"draft_acceptance", draft_acceptance_or_null(r.draft_accepted, r.draft_generated)},
        {"expert_hit_ratio", ratio_or_null(static_cast<double>(r.expert_hits), static_cast<double>(r.expert_probes), 1.0, 4)},
    };
}

nlohmann::json MonitorStore::build_hardware_json_locked(const ServerMetricsSnapshot& snap) const {
    if (!settings_.hardware) {
        return nullptr;
    }
    nlohmann::json gpus = nlohmann::json::array();
    if (!last_hw_.gpus.empty()) {
        size_t gpu_idx = 0u;
        for (size_t i = 0u; i < last_hw_.gpus.size(); ++i) {
            const auto& g = last_hw_.gpus[i];
            if (!g.is_discrete && !g.is_unified && last_hw_.gpus.size() > 1u) {
                continue;
            }
            const uint64_t total_b = g.vram_total_mib * 1024ull * 1024ull;
            const uint64_t used_b  = g.vram_used_mib * 1024ull * 1024ull;
            gpus.push_back(nlohmann::json{
                {"label",                "GPU" + std::to_string(gpu_idx++)},
                {"name",                 g.name.empty() ? std::string("AMD GPU") : g.name},
                {"pci",                  g.pci_bus_id},
                {"vram_used",            used_b},
                {"vram_total",           total_b},
                {"local_vram_used_mib",  g.vram_used_mib},
                {"local_vram_total_mib", g.vram_total_mib},
                {"temp_edge",            snap.temp_available ? nlohmann::json(round_nd(snap.max_temp_c, 1)) : nlohmann::json(nullptr)},
                {"busy_pct",             snap.active_slots > 0u ? nlohmann::json(100) : nlohmann::json(0)},
            });
        }
    } else if (snap.vram_total_bytes > 0u || snap.os_vram_total_bytes > 0u) {
        const uint64_t v_tot = (snap.os_vram_total_bytes > 0u) ? snap.os_vram_total_bytes : snap.vram_total_bytes;
        const uint64_t v_use = (snap.os_vram_used_bytes > 0u) ? snap.os_vram_used_bytes : snap.vram_used_bytes;
        gpus.push_back(nlohmann::json{
            {"label",                "GPU0"},
            {"name",                 "Valinor GPU"},
            {"vram_used",            v_use},
            {"vram_total",           v_tot},
            {"local_vram_used_mib",  v_use / (1024ull * 1024ull)},
            {"local_vram_total_mib", v_tot / (1024ull * 1024ull)},
            {"temp_edge",            snap.temp_available ? nlohmann::json(round_nd(snap.max_temp_c, 1)) : nlohmann::json(nullptr)},
            {"busy_pct",             snap.active_slots > 0u ? nlohmann::json(100) : nlohmann::json(0)},
        });
    }

    const uint64_t ram_total_b = last_hw_.ram_total_mib * 1024ull * 1024ull;
    const uint64_t ram_avail_b = last_hw_.ram_avail_mib * 1024ull * 1024ull;
    return nlohmann::json{
        {"gpus", gpus},
        {"cpu", {
            {"model",   "Host CPU"},
            {"threads", std::max<uint32_t>(1u, last_hw_.cpu_cores)},
        }},
        {"mem", {
            {"total",            ram_total_b > 0u ? nlohmann::json(ram_total_b) : nlohmann::json(nullptr)},
            {"available",        ram_avail_b > 0u ? nlohmann::json(ram_avail_b) : nlohmann::json(nullptr)},
            {"engine_ram_bytes", snap.cache_ram_used_bytes},
        }},
        {"energy", {
            {"gpu_kwh", 0.0},
            {"since",   round_nd(server_since_, 3)},
        }},
    };
}

nlohmann::json MonitorStore::build_snapshot(
    const ServerMetricsSnapshot& snap,
    bool include_history) {
    const double now_s = now_unix_s();
    refresh_hw_if_due(now_s);
    std::lock_guard<std::mutex> lk(mu_);
    advance_history_locked(now_s, snap);

    nlohmann::json out = format_snapshot_json(snap);

    // Resolve client names on active_slots & compute phase + current slot summary
    std::string phase = "idle";
    nlohmann::json current = nullptr;
    bool any_decode = false;
    double agg_pre  = 0.0;
    double agg_dec  = 0.0;

    auto& active_arr = out["active_slots"];
    for (auto& slot_j : active_arr) {
        if (slot_j.contains("client") && slot_j["client"].is_string()) {
            const std::string cname = lookup_client_name_locked(slot_j["client"].get<std::string>());
            if (!cname.empty()) {
                slot_j["client_name"] = cname;
            }
        }
        const bool is_dec = (j_str(slot_j, "phase") == "decode");
        if (is_dec) {
            any_decode = true;
            if (slot_j["decode_rate"].is_number()) {
                agg_dec += slot_j["decode_rate"].get<double>();
            }
        } else if (slot_j["prefill_rate"].is_number()) {
            agg_pre += slot_j["prefill_rate"].get<double>();
        }
        if (current.is_null()) {
            current = slot_j;
        }
    }
    if (!active_arr.empty()) {
        phase = any_decode ? "decode" : "prefill";
        if (active_arr.size() > 1u) {
            if (any_decode && agg_dec > 0.0) {
                current["decode_rate"] = round_nd(agg_dec, 2);
            } else if (!any_decode && agg_pre > 0.0) {
                current["prefill_rate"] = round_nd(agg_pre, 1);
            }
        }
    }

    const nlohmann::json last_j =
        requests_.empty() ? nlohmann::json(nullptr) : record_to_json_locked(requests_.back());

    const uint32_t kv_used_tokens = snap.kv_blocks_used * engine::kernels::kKvBlockSize;
    const uint32_t n_parallel     = std::max<uint32_t>(1u, static_cast<uint32_t>(snap.slots.size()));
    const std::string topo = !snap.topology.empty()
        ? snap.topology
        : (snap.world_size >= 2u ? ("TP=" + std::to_string(snap.world_size)) : std::string("1x GPU"));

    nlohmann::json mem_map = nlohmann::json::object();
    uint64_t max_gpu_local_vram_used_mib = 0u;
    if (settings_.hardware && !last_hw_.gpus.empty()) {
        size_t gpu_idx = 0u;
        for (size_t i = 0u; i < last_hw_.gpus.size(); ++i) {
            const auto& g = last_hw_.gpus[i];
            if (!g.is_discrete && !g.is_unified && last_hw_.gpus.size() > 1u) {
                continue;
            }
            const uint64_t tot_b  = g.vram_total_mib * 1024ull * 1024ull;
            const uint64_t used_b = g.vram_used_mib * 1024ull * 1024ull;
            max_gpu_local_vram_used_mib = std::max<uint64_t>(max_gpu_local_vram_used_mib, g.vram_used_mib);
            mem_map["GPU" + std::to_string(gpu_idx++)] = nlohmann::json{
                {"device_total",         tot_b},
                {"device_free",          tot_b > used_b ? (tot_b - used_b) : 0u},
                {"local_vram_used_mib",  g.vram_used_mib},
                {"local_vram_total_mib", g.vram_total_mib},
            };
        }
    }
    if (mem_map.empty() && (snap.vram_total_bytes > 0u || snap.os_vram_total_bytes > 0u)) {
        const uint64_t tot_b  = (snap.os_vram_total_bytes > 0u) ? snap.os_vram_total_bytes : snap.vram_total_bytes;
        const uint64_t used_b = (snap.os_vram_used_bytes > 0u) ? snap.os_vram_used_bytes : snap.vram_used_bytes;
        const uint64_t used_m = used_b / (1024ull * 1024ull);
        const uint64_t tot_m  = tot_b / (1024ull * 1024ull);
        max_gpu_local_vram_used_mib = used_m;
        mem_map["GPU0"] = nlohmann::json{
            {"device_total",         tot_b},
            {"device_free",          tot_b > used_b ? (tot_b - used_b) : 0u},
            {"local_vram_used_mib",  used_m},
            {"local_vram_total_mib", tot_m},
        };
    }

    const uint64_t total_prompt_seen = snap.prompt_tokens_total;
    const double   cache_hit_ratio   = (total_prompt_seen > 0u && snap.cached_tokens_total > 0u)
        ? std::min(1.0, static_cast<double>(snap.cached_tokens_total) / static_cast<double>(total_prompt_seen))
        : 0.0;

    nlohmann::json hw_j = build_hardware_json_locked(snap);
    const uint64_t host_avail_b = last_hw_.ram_avail_mib * 1024ull * 1024ull;

    out["t"]     = round_nd(now_s, 3);
    out["ts"]    = round_nd(now_s, 3);
    out["phase"] = phase;
    out["server"] = nlohmann::json{
        {"status",     snap.model_loaded ? "up" : "idle"},
        {"pid",        pid_},
        {"model",      snap.model_id.empty() ? nlohmann::json(nullptr) : nlohmann::json(snap.model_id)},
        {"model_id",   snap.model_id.empty() ? nlohmann::json(nullptr) : nlohmann::json(snap.model_id)},
        {"n_ctx",      snap.max_ctx > 0u ? nlohmann::json(snap.max_ctx) : nlohmann::json(nullptr)},
        {"n_parallel", n_parallel},
        {"drafter",    snap.drafter_name.empty() ? nlohmann::json(nullptr) : nlohmann::json(snap.drafter_name)},
        {"topology",   topo},
        {"has_vision", snap.vision_loaded},
        {"since",      round_nd(server_since_, 3)},
        {"uptime_s",   static_cast<int64_t>(std::max(0.0, std::floor(now_s - server_since_)))},
    };
    out["current"] = std::move(current);
    out["last"]    = last_j;
    out["context"] = nlohmann::json{
        {"n_ctx", snap.max_ctx > 0u ? nlohmann::json(snap.max_ctx) : nlohmann::json(nullptr)},
        {"used",  kv_used_tokens > 0u ? nlohmann::json(kv_used_tokens) : nlohmann::json(nullptr)},
    };
    out["metrics"] = nlohmann::json{
        {"moe", nlohmann::json::object()},
        {"arena", {
            {"allocated_bytes", 0},
            {"used_bytes",      0},
            {"has_moe",         false},
        }},
        {"memory",                      std::move(mem_map)},
        {"max_gpu_local_vram_used_mib", max_gpu_local_vram_used_mib},
        {"host_available_bytes",        host_avail_b > 0u ? nlohmann::json(host_avail_b) : nlohmann::json(nullptr)},
        {"cache", {
            {"ram_used_bytes",                       snap.cache_ram_used_bytes},
            {"disk_used_bytes",                      snap.cache_disk_used_bytes},
            {"ram_entries",                          snap.cache_ram_entries},
            {"disk_entries",                         snap.cache_disk_entries},
            {"cache_disk_writes_bytes_total",        snap.cache_disk_writes_bytes_total},
            {"cache_disk_pinned_writes_bytes_total", snap.cache_disk_pinned_writes_bytes_total},
            {"cache_disk_unpinned_writes_bytes_total", snap.cache_disk_unpinned_writes_bytes_total},
            {"cache_disk_corrupt_skipped_total",     snap.cache_disk_corrupt_skipped_total},
            {"cache_disk_incompatible_skipped_total", snap.cache_disk_incompatible_skipped_total},
        }},
        {"prompt_cache", {
            {"parked",    snap.cache_ram_entries + snap.cache_disk_entries},
            {"tokens",    snap.cached_tokens_total},
            {"bytes",     snap.cache_ram_used_bytes + snap.cache_disk_used_bytes},
            {"hit_ratio", cache_hit_ratio > 0.0 ? nlohmann::json(round_nd(cache_hit_ratio, 4)) : nlohmann::json(nullptr)},
            {"evictions", snap.cache_ram_evictions_total + snap.cache_disk_evictions_total},
        }},
        {"spec", {
            {"drafted",    snap.spec_drafted_tokens_total},
            {"accepted",   std::min(snap.spec_accepted_draft_tokens_total, snap.spec_drafted_tokens_total)},
            {"acceptance", draft_acceptance_or_null(
                               std::min(snap.spec_accepted_draft_tokens_total, snap.spec_drafted_tokens_total),
                               snap.spec_drafted_tokens_total)},
            {"steps",      snap.spec_steps_total},
            {"mean_len",   ratio_or_null(static_cast<double>(snap.spec_accepted_tokens_total),
                                         static_cast<double>(snap.spec_steps_total), 1.0, 2)},
        }},
        {"totals", {
            {"prompt_tokens",    snap.prompt_tokens_total},
            {"cached_tokens",    snap.cached_tokens_total},
            {"generated_tokens", snap.generated_tokens_total},
        }},
    };
    out["hardware"] = hw_j;
    out["gpus"]     = hw_j.is_object() ? hw_j["gpus"] : nlohmann::json::array();
    out["ram"]      = hw_j.is_object() ? hw_j["mem"] : nlohmann::json::object();
    out["system"]   = hw_j.is_object() ? hw_j["cpu"] : nlohmann::json::object();
    out["kv_cache"] = nlohmann::json{
        {"blocks_used",  snap.kv_blocks_used},
        {"blocks_total", snap.kv_blocks_total},
        {"tokens_used",  kv_used_tokens},
    };
    out["cache"] = nlohmann::json{
        {"ram_used_bytes",                       snap.cache_ram_used_bytes},
        {"disk_used_bytes",                      snap.cache_disk_used_bytes},
        {"ram_entries",                          snap.cache_ram_entries},
        {"disk_entries",                         snap.cache_disk_entries},
        {"disk_writes_bytes_total",              snap.cache_disk_writes_bytes_total},
        {"disk_pinned_writes_bytes_total",       snap.cache_disk_pinned_writes_bytes_total},
        {"disk_unpinned_writes_bytes_total",     snap.cache_disk_unpinned_writes_bytes_total},
        {"disk_corrupt_skipped_total",           snap.cache_disk_corrupt_skipped_total},
        {"disk_incompatible_skipped_total",      snap.cache_disk_incompatible_skipped_total},
    };
    out["max_gpu_local_vram_used_mib"] = max_gpu_local_vram_used_mib;
    out["summary"]  = compute_summary_locked(pid_);
    out["hist_seq"] = hist_seq_;
    out["hist_rev"] = hist_rev_;
    out["window"]   = window_s_;
    out["sample"]   = nlohmann::json{
        {"prefill", hist_prefill_.empty() ? 0.0 : hist_prefill_.back()},
        {"decode",  hist_decode_.empty() ? 0.0 : hist_decode_.back()},
    };
    pending_prefill_pulse_ = 0.0;
    out["ui"] = nlohmann::json{
        {"log_rows", settings_.log_rows},
    };
    if (include_history) {
        out["history"] = nlohmann::json{
            {"prefill", std::vector<double>(hist_prefill_.begin(), hist_prefill_.end())},
            {"decode",  std::vector<double>(hist_decode_.begin(), hist_decode_.end())},
            {"step_s",  1},
        };
    }
    return out;
}

// ---------------------------------------------------------------------------
// REST Query Endpoints: /api/requests, /api/summary, /api/stats, /api/settings
// ---------------------------------------------------------------------------
nlohmann::json MonitorStore::get_requests(int limit, double before) const {
    const int capped = std::clamp(limit, 1, 5000);
    std::lock_guard<std::mutex> lk(mu_);
    nlohmann::json out = nlohmann::json::array();
    for (auto it = requests_.rbegin(); it != requests_.rend() && static_cast<int>(out.size()) < capped; ++it) {
        if (before > 0.0 && it->t_end >= before) {
            continue;
        }
        out.push_back(record_to_json_locked(*it));
    }
    return out;
}

nlohmann::json MonitorStore::compute_summary_locked(int64_t filter_pid) const {
    int64_t n = 0, gen_n = 0, prompt_n = 0, reused = 0, da = 0, dg = 0, eh = 0, ep = 0;
    double  gen_ms = 0.0, prompt_ms = 0.0;
    for (const auto& r : requests_) {
        if (filter_pid >= 0 && r.pid != filter_pid) {
            continue;
        }
        ++n;
        if (has_valid_decode_timing(r)) {
            gen_n  += r.gen_n;
            gen_ms += r.gen_ms;
        }
        if (r.has_prompt_timing) {
            prompt_n  += r.prompt_n;
            prompt_ms += r.prompt_ms;
        }
        reused += r.reused;
        if (r.draft_generated > 0u && r.draft_accepted <= r.draft_generated) {
            da += static_cast<int64_t>(r.draft_accepted);
            dg += static_cast<int64_t>(r.draft_generated);
        }
        eh     += static_cast<int64_t>(r.expert_hits);
        ep     += static_cast<int64_t>(r.expert_probes);
    }
    return nlohmann::json{
        {"requests",         n},
        {"decode_tps",       ratio_or_null(static_cast<double>(gen_n), gen_ms, 1000.0, 2)},
        {"prefill_tps",      ratio_or_null(static_cast<double>(prompt_n), prompt_ms, 1000.0, 1)},
        {"reused_tokens",    reused},
        {"draft_acceptance", draft_acceptance_or_null(
                                 da > 0 ? static_cast<uint64_t>(da) : 0u,
                                 dg > 0 ? static_cast<uint64_t>(dg) : 0u)},
        {"expert_hit_ratio", ratio_or_null(static_cast<double>(eh), static_cast<double>(ep), 1.0, 4)},
    };
}

nlohmann::json MonitorStore::get_summary() const {
    std::lock_guard<std::mutex> lk(mu_);
    return nlohmann::json{
        {"since_restart", compute_summary_locked(pid_)},
        {"all",           compute_summary_locked(-1)},
    };
}

nlohmann::json MonitorStore::get_stats(std::string_view range_in) const {
    std::lock_guard<std::mutex> lk(mu_);
    const double now = now_unix_s();

    std::string rng = "7d";
    double span = 7.0 * 86400.0;
    if (range_in == "24h")      { rng = "24h"; span = 86400.0; }
    else if (range_in == "7d")  { rng = "7d";  span = 7.0 * 86400.0; }
    else if (range_in == "30d") { rng = "30d"; span = 30.0 * 86400.0; }
    else if (range_in == "90d") { rng = "90d"; span = 90.0 * 86400.0; }
    else if (range_in == "1y")  { rng = "1y";  span = 365.0 * 86400.0; }
    else if (range_in == "all") { rng = "all"; span = 0.0; }

    const double since = (span > 0.0) ? (now - span) : 0.0;
    const std::string since_day = (since > 0.0) ? format_local_day(since) : std::string{};

    std::vector<const CompletedRequestRecord*> raw;
    for (const auto& r : requests_) {
        if (since == 0.0 || r.t_start >= since) {
            raw.push_back(&r);
        }
    }

    std::vector<const DailyRollup*> rolls;
    std::set<std::string> roll_days;
    for (const auto& [k, rr] : rollups_) {
        (void)k;
        if (since == 0.0 || rr.day_key >= since_day) {
            rolls.push_back(&rr);
            roll_days.insert(rr.day_key);
        }
    }

    double first = raw.empty() ? 0.0 : raw.front()->t_start;
    for (const auto* rr : rolls) {
        if (rr->t_first > 0.0 && (first == 0.0 || rr->t_first < first)) {
            first = rr->t_first;
        }
    }
    const double start = (since > 0.0 && first > 0.0)
        ? std::max(since, first)
        : (since > 0.0 ? since : (first > 0.0 ? first : now));
    const bool hourly = (now - start) <= 2.0 * 86400.0;
    auto bucket_of = [hourly](double t) -> int64_t {
        return hourly ? ((static_cast<int64_t>(t) / 3600) * 3600) : day_bucket_unix(t);
    };

    DailyRollup total{};
    std::map<int64_t, DailyRollup>     series;
    std::map<std::string, DailyRollup> clients;
    struct HourBucket { int64_t requests = 0; int64_t generated = 0; double busy_s = 0.0; };
    HourBucket hours[24]{};

    std::vector<double> decode_v, prefill_v, ttft_v, ptot_v, pnew_v, out_v;
    std::map<std::string, std::vector<double>> ttft_by_client;
    std::map<std::string, MonitorClientInfo>   proxy_meta;

    for (const auto* rp : raw) {
        const auto& r = *rp;
        total.accumulate(r);
        series[bucket_of(r.t_start)].accumulate(r);
        clients[r.client.ip].accumulate(r);
        if (!r.client.via.empty()) {
            proxy_meta[r.client.ip] = r.client;
        }
        const int h = local_hour_of(r.t_start);
        ++hours[h].requests;
        if (r.has_gen_timing || r.gen_n > 0u) {
            hours[h].generated += r.gen_n;
        }
        if (r.t_end >= r.t_start) {
            hours[h].busy_s += (r.t_end - r.t_start);
        }
        if (r.cancelled) {
            continue;
        }
        if (has_valid_decode_timing(r)) {
            decode_v.push_back(static_cast<double>(r.gen_n) * 1000.0 / r.gen_ms);
        }
        if (r.has_prompt_timing && static_cast<int64_t>(r.prompt_n) >= kBigPromptTokens && r.prompt_ms > 0.0) {
            prefill_v.push_back(static_cast<double>(r.prompt_n) * 1000.0 / r.prompt_ms);
        }
        if (r.has_prompt_timing) {
            const double ts = r.prompt_ms / 1000.0;
            ttft_v.push_back(ts);
            ttft_by_client[r.client.ip].push_back(ts);
        }
        ptot_v.push_back(static_cast<double>(r.prompt_total));
        if (r.has_prompt_timing) pnew_v.push_back(static_cast<double>(r.prompt_n));
        if (r.has_gen_timing || r.gen_n > 0u) out_v.push_back(static_cast<double>(r.gen_n));
    }

    for (const auto* rr : rolls) {
        total.merge(*rr);
        const int64_t dm = parse_day_key_unix(rr->day_key);
        if (dm > 0) {
            series[bucket_of(static_cast<double>(dm))].merge(*rr);
        }
        clients[rr->client_ip].merge(*rr);
    }

    nlohmann::json pts = nlohmann::json::array();
    int64_t b          = bucket_of(start);
    const int64_t step = hourly ? 3600 : 86400;
    while (static_cast<double>(b) <= now && pts.size() < 400u) {
        const auto it = series.find(b);
        if (it != series.end()) {
            const nlohmann::json o = it->second.to_stats_json();
            pts.push_back(nlohmann::json{
                {"t",           b},
                {"requests",    o["requests"]},
                {"reused",      o["tokens"]["reused"]},
                {"prefilled",   o["tokens"]["prefilled"]},
                {"generated",   o["tokens"]["generated"]},
                {"decode_tps",  o["decode_tps"]},
                {"prefill_tps", o["prefill_tps"]},
                {"busy_s",      o["busy_s"]},
                {"wh",          0.0},
            });
        } else {
            pts.push_back(nlohmann::json{
                {"t",           b},
                {"requests",    0},
                {"reused",      0},
                {"prefilled",   0},
                {"generated",   0},
                {"decode_tps",  nullptr},
                {"prefill_tps", nullptr},
                {"busy_s",      0.0},
                {"wh",          0.0},
            });
        }
        b += step;
    }

    const nlohmann::json tot = total.to_stats_json();
    const int64_t total_work = tot["tokens"]["prompt"].get<int64_t>() + tot["tokens"]["generated"].get<int64_t>();

    std::vector<std::pair<int64_t, nlohmann::json>> cl_sorted;
    for (const auto& [ip, roll] : clients) {
        nlohmann::json o = roll.to_stats_json();
        const int64_t cwork = o["tokens"]["prompt"].get<int64_t>() + o["tokens"]["generated"].get<int64_t>();
        const std::string nm = lookup_client_name_locked(ip);
        o["client"] = ip.empty() ? nlohmann::json(nullptr) : nlohmann::json(ip);
        o["name"]   = nm.empty() ? nlohmann::json(nullptr) : nlohmann::json(nm);
        o["share"]  = (total_work > 0) ? nlohmann::json(round_nd(static_cast<double>(cwork) / static_cast<double>(total_work), 4))
                                       : nlohmann::json(nullptr);
        if (const auto pit = proxy_meta.find(ip); pit != proxy_meta.end()) {
            o["via"]     = pit->second.via;
            o["site"]    = pit->second.site.empty() ? nlohmann::json(nullptr) : nlohmann::json(pit->second.site);
            o["country"] = pit->second.country.empty() ? nlohmann::json(nullptr) : nlohmann::json(pit->second.country);
        } else {
            o["via"]     = nullptr;
            o["site"]    = nullptr;
            o["country"] = nullptr;
        }
        if (auto tit = ttft_by_client.find(ip); tit != ttft_by_client.end() && !tit->second.empty()) {
            auto v = tit->second;
            std::sort(v.begin(), v.end());
            o["ttft_p50"] = round_nd(percentile_sorted(v, 0.5), 2);
        } else {
            o["ttft_p50"] = nullptr;
        }
        cl_sorted.emplace_back(cwork, std::move(o));
    }
    std::sort(cl_sorted.begin(), cl_sorted.end(), [](const auto& a, const auto& b_item) {
        return a.first > b_item.first;
    });
    nlohmann::json cl_arr = nlohmann::json::array();
    for (auto& item : cl_sorted) {
        cl_arr.push_back(std::move(item.second));
    }

    nlohmann::json hours_arr = nlohmann::json::array();
    for (int h = 0; h < 24; ++h) {
        hours_arr.push_back(nlohmann::json{
            {"hour",      h},
            {"requests",  hours[h].requests},
            {"generated", hours[h].generated},
            {"busy_s",    round_nd(hours[h].busy_s, 1)},
        });
    }

    double tracked_since = 0.0;
    for (const auto& r : requests_) {
        if (!r.client.ip.empty()) {
            tracked_since = r.t_start;
            break;
        }
    }
    const double period = std::max(0.0, now - start);

    return nlohmann::json{
        {"range",       rng},
        {"since",       round_nd(start, 3)},
        {"now",         round_nd(now, 3)},
        {"bucket",      hourly ? "hour" : "day"},
        {"totals",      tot},
        {"utilisation", period > 0.0 ? nlohmann::json(round_nd(tot["busy_s"].get<double>() / period, 4)) : nlohmann::json(nullptr)},
        {"perf", {
            {"decode_tps",  compute_dist_json(decode_v, 1)},
            {"prefill_tps", compute_dist_json(prefill_v, 0)},
            {"ttft_s",      compute_dist_json(ttft_v, 2)},
            {"prompt",      compute_dist_json(ptot_v, 0)},
            {"prefilled",   compute_dist_json(pnew_v, 0)},
            {"output",      compute_dist_json(out_v, 0)},
        }},
        {"series",        std::move(pts)},
        {"clients",       std::move(cl_arr)},
        {"hours",         std::move(hours_arr)},
        {"energy", {
            {"wh",            0.0},
            {"since",         nullptr},
            {"tokens_per_wh", nullptr},
        }},
        {"kept", {
            {"raw_requests",   static_cast<int64_t>(raw.size())},
            {"rollup_days",    static_cast<int64_t>(roll_days.size())},
            {"retention_days", settings_.retention_days},
            {"big_prompt",     kBigPromptTokens},
        }},
        {"clients_since", tracked_since > 0.0 ? nlohmann::json(round_nd(tracked_since, 3)) : nlohmann::json(nullptr)},
    };
}

nlohmann::json MonitorStore::build_settings_payload_locked(const ServerMetricsSnapshot& snap) const {
    std::map<std::string, std::tuple<int64_t, double, std::string>> seen;
    for (const auto& r : requests_) {
        if (r.client.ip.empty()) {
            continue;
        }
        auto& e = seen[r.client.ip];
        ++std::get<0>(e);
        if (r.t_end > std::get<1>(e)) {
            std::get<1>(e) = r.t_end;
        }
        if (!r.client.via.empty()) {
            std::get<2>(e) = r.client.via;
        }
    }
    std::vector<std::tuple<int64_t, std::string, double, std::string>> sorted_seen;
    for (const auto& [ip, tup] : seen) {
        sorted_seen.emplace_back(std::get<0>(tup), ip, std::get<1>(tup), std::get<2>(tup));
    }
    std::sort(sorted_seen.begin(), sorted_seen.end(), [](const auto& a, const auto& b_item) {
        return std::get<0>(a) > std::get<0>(b_item);
    });
    nlohmann::json seen_arr = nlohmann::json::array();
    for (size_t i = 0u; i < sorted_seen.size() && i < 100u; ++i) {
        const std::string& ip = std::get<1>(sorted_seen[i]);
        const std::string  nm = lookup_client_name_locked(ip);
        seen_arr.push_back(nlohmann::json{
            {"ip",       ip},
            {"requests", std::get<0>(sorted_seen[i])},
            {"last",     round_nd(std::get<2>(sorted_seen[i]), 3)},
            {"via",      std::get<3>(sorted_seen[i]).empty() ? nlohmann::json(nullptr) : nlohmann::json(std::get<3>(sorted_seen[i]))},
            {"name",     nm.empty() ? nlohmann::json(nullptr) : nlohmann::json(nm)},
        });
    }

    uint64_t disk_bytes = 0u;
    if (disk_enabled_) {
        std::error_code ec;
        if (std::filesystem::exists(requests_file_, ec)) disk_bytes += std::filesystem::file_size(requests_file_, ec);
        if (std::filesystem::exists(settings_file_, ec)) disk_bytes += std::filesystem::file_size(settings_file_, ec);
    }

    std::set<std::string> rdays;
    double rfirst = 0.0;
    for (const auto& [k, rr] : rollups_) {
        (void)k;
        rdays.insert(rr.day_key);
        if (rr.t_first > 0.0 && (rfirst == 0.0 || rr.t_first < rfirst)) {
            rfirst = rr.t_first;
        }
    }

    const uint32_t n_parallel = std::max<uint32_t>(1u, static_cast<uint32_t>(snap.slots.size()));
    const std::string topo = !snap.topology.empty()
        ? snap.topology
        : (snap.world_size >= 2u ? ("TP=" + std::to_string(snap.world_size)) : std::string("1x GPU"));

    return nlohmann::json{
        {"groups",          describe_setting_groups()},
        {"fields",          describe_setting_fields(settings_)},
        {"pending_restart", nlohmann::json::array()},
        {"info", {
            {"model",         snap.model_id.empty() ? nlohmann::json(nullptr) : nlohmann::json(snap.model_id)},
            {"n_ctx",         snap.max_ctx > 0u ? nlohmann::json(snap.max_ctx) : nlohmann::json(nullptr)},
            {"n_parallel",    n_parallel},
            {"drafter",       snap.drafter_name.empty() ? std::string("None") : snap.drafter_name},
            {"topology",      topo},
            {"vision",        snap.vision_loaded ? "Enabled" : "Disabled"},
            {"cache_ram_mib", static_cast<int64_t>(snap.cache_ram_budget_bytes / (1024ull * 1024ull))},
            {"data_dir",      disk_enabled_ ? cfg_.data_dir.string() : std::string("In-memory only")},
            {"settings_file", disk_enabled_ ? settings_file_.string() : std::string("In-memory only")},
            {"pid",           pid_},
            {"build",         cfg_.build_info},
        }},
        {"file",  disk_enabled_ ? nlohmann::json(settings_file_.string()) : nlohmann::json(nullptr)},
        {"store", {
            {"rows",         static_cast<int64_t>(requests_.size())},
            {"first",        requests_.empty() ? nlohmann::json(nullptr) : nlohmann::json(round_nd(requests_.front().t_start, 3))},
            {"rollup_days",  static_cast<int64_t>(rdays.size())},
            {"rollup_first", rfirst > 0.0 ? nlohmann::json(round_nd(rfirst, 3)) : nlohmann::json(nullptr)},
            {"bytes",        disk_enabled_ ? nlohmann::json(disk_bytes) : nlohmann::json(nullptr)},
            {"mode",         disk_enabled_ ? "disk" : "memory"},
        }},
        {"seen_clients", std::move(seen_arr)},
    };
}

nlohmann::json MonitorStore::get_settings(const ServerMetricsSnapshot& snap) const {
    std::lock_guard<std::mutex> lk(mu_);
    return build_settings_payload_locked(snap);
}

core::Result<nlohmann::json> MonitorStore::update_settings(
    const nlohmann::json& changes,
    const ServerMetricsSnapshot& snap) {
    if (!changes.is_object()) {
        return core::Status::Error(core::ErrorCode::InvalidArgument, "expected a JSON object");
    }

    std::lock_guard<std::mutex> lk(mu_);
    MonitorSettings next   = settings_;
    nlohmann::json changed = nlohmann::json::array();

    for (auto it = changes.begin(); it != changes.end(); ++it) {
        const std::string& k = it.key();
        const auto&        v = it.value();

        if (k == "stream_busy_s" || k == "stream_idle_s" || k == "hardware_s") {
            const double lo = (k == "stream_busy_s") ? 0.1 : ((k == "stream_idle_s") ? 0.25 : 0.5);
            const double hi = (k == "stream_busy_s") ? 5.0 : ((k == "stream_idle_s") ? 10.0 : 60.0);
            if (!v.is_number()) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, k + ": invalid number");
            }
            const double x = v.get<double>();
            if (!(x >= lo && x <= hi)) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, k + ": out of range");
            }
            double& ref = (k == "stream_busy_s") ? next.stream_busy_s
                        : (k == "stream_idle_s") ? next.stream_idle_s : next.hardware_s;
            if (ref != x) {
                ref = x;
                changed.push_back(k);
            }
        } else if (k == "live_window_min" || k == "log_rows" || k == "retention_days") {
            const int lo = (k == "live_window_min") ? 1  : ((k == "log_rows") ? 5  : 0);
            const int hi = (k == "live_window_min") ? 60 : ((k == "log_rows") ? 25 : 3650);
            if (!v.is_number_integer()) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, k + ": invalid integer");
            }
            const int64_t x64 = v.get<int64_t>();
            if (x64 < lo || x64 > hi) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, k + ": out of range");
            }
            const int x = static_cast<int>(x64);
            int& ref = (k == "live_window_min") ? next.live_window_min
                     : (k == "log_rows") ? next.log_rows : next.retention_days;
            if (ref != x) {
                ref = x;
                changed.push_back(k);
            }
        } else if (k == "hardware" || k == "resolve_dns") {
            if (!v.is_boolean()) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, k + ": invalid boolean");
            }
            bool& ref = (k == "hardware") ? next.hardware : next.resolve_dns;
            const bool x = v.get<bool>();
            if (ref != x) {
                ref = x;
                changed.push_back(k);
            }
        } else if (k == "disk_path") {
            if (!v.is_string()) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, "disk_path: invalid string");
            }
            const std::string x = trim_ascii(v.get<std::string>());
            if (x.size() > 255u) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, "disk_path: too long");
            }
            if (next.disk_path != x) {
                next.disk_path = x;
                changed.push_back(k);
            }
        } else if (k == "client_names") {
            if (!v.is_object() || v.size() > 200u) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, "client_names: invalid map");
            }
            std::map<std::string, std::string> nm;
            for (auto cit = v.begin(); cit != v.end(); ++cit) {
                if (!cit.value().is_string()) {
                    return core::Status::Error(core::ErrorCode::InvalidArgument, "client_names: name must be string");
                }
                const std::string ip   = normalize_ip_str(cit.key());
                const std::string name = trim_ascii(cit.value().get<std::string>());
                if (!is_valid_ip_chars(ip) || name.empty() || name.size() > 40u) {
                    return core::Status::Error(core::ErrorCode::InvalidArgument, "client_names: invalid entry");
                }
                nm[ip] = name;
            }
            if (next.client_names != nm) {
                next.client_names = std::move(nm);
                changed.push_back(k);
            }
        } else if (k == "proxies") {
            if (!v.is_array() || v.size() > 20u) {
                return core::Status::Error(core::ErrorCode::InvalidArgument, "proxies: expected array of up to 20 IPs");
            }
            std::set<std::string> ps;
            for (const auto& item : v) {
                if (!item.is_string()) {
                    return core::Status::Error(core::ErrorCode::InvalidArgument, "proxies: expected string IP");
                }
                const std::string ip = normalize_ip_str(item.get<std::string>());
                if (!is_valid_ip_chars(ip)) {
                    return core::Status::Error(core::ErrorCode::InvalidArgument, "proxies: invalid IP address");
                }
                ps.insert(ip);
            }
            std::vector<std::string> vec(ps.begin(), ps.end());
            if (next.proxies != vec) {
                next.proxies = std::move(vec);
                changed.push_back(k);
            }
        } else {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "unknown setting: " + k);
        }
    }

    const bool window_changed    = (next.live_window_min != settings_.live_window_min);
    const bool retention_changed = (next.retention_days != settings_.retention_days);
    settings_ = std::move(next);
    if (window_changed) {
        resize_window_locked(static_cast<uint32_t>(settings_.live_window_min * 60));
    }
    if (retention_changed) {
        prune_old_locked(now_unix_s());
    }
    save_settings_disk_locked();

    nlohmann::json payload = build_settings_payload_locked(snap);
    payload["changed"]     = std::move(changed);
    return payload;
}

double MonitorStore::stream_interval_sec(bool busy) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return busy ? settings_.stream_busy_s : settings_.stream_idle_s;
}

uint32_t MonitorStore::live_window_seconds() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return window_s_;
}

} // namespace valinor::server
