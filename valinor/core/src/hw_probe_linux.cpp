#include "valinor/core/hw_probe.hpp"
#include "valinor/core/health_guard.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <unistd.h>
#endif

namespace valinor::core {

namespace {

#if defined(__linux__)

constexpr uint64_t kBytesPerMib        = 1024ULL * 1024ULL;
constexpr uint64_t kMinDiscreteVramMib = 7168;

class ScopedDir {
public:
    explicit ScopedDir(DIR* d = nullptr) noexcept : dir_(d) {}
    ~ScopedDir() {
        if (dir_) {
            closedir(dir_);
        }
    }
    ScopedDir(const ScopedDir&) = delete;
    ScopedDir& operator=(const ScopedDir&) = delete;

    [[nodiscard]] DIR* get() const noexcept { return dir_; }
    [[nodiscard]] explicit operator bool() const noexcept { return dir_ != nullptr; }

private:
    DIR* dir_ = nullptr;
};

bool parse_u64_file(const std::string& path, uint64_t& out) {
    std::ifstream f(path);
    if (!f) {
        return false;
    }
    std::string s;
    if (!std::getline(f, s) || s == "max") {
        return false;
    }
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str()) {
        return false;
    }
    out = static_cast<uint64_t>(v);
    return true;
}

bool read_key_u64_file(const std::string& path, const char* key, uint64_t& out) {
    std::ifstream f(path);
    if (!f) {
        return false;
    }
    const size_t klen = std::strlen(key);
    std::string line;
    while (std::getline(f, line)) {
        if (line.size() > klen && line.compare(0, klen, key) == 0) {
            const char* p = line.c_str() + klen;
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            if (std::strncmp(p, "max", 3) == 0) {
                return false;
            }
            char* end = nullptr;
            const unsigned long long v = std::strtoull(p, &end, 10);
            if (end != p) {
                out = static_cast<uint64_t>(v);
                return true;
            }
        }
    }
    return false;
}

std::string read_key_string_file(const std::string& path, const char* key) {
    std::ifstream f(path);
    if (!f) {
        return {};
    }
    const size_t klen = std::strlen(key);
    std::string line;
    while (std::getline(f, line)) {
        if (line.size() > klen && line.compare(0, klen, key) == 0) {
            return line.substr(klen);
        }
    }
    return {};
}

uint32_t parse_hex_u32_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        return 0;
    }
    std::string s;
    if (!std::getline(f, s)) {
        return 0;
    }
    return static_cast<uint32_t>(std::strtoul(s.c_str(), nullptr, 16));
}

#endif

} // namespace

Result<HardwareSnapshot> probe_os_hardware(const IEnvProvider& env) {
    HardwareSnapshot hw;
    hw.probed     = true;
    hw.is_windows = false;
    hw.cpu_cores  = std::max<uint32_t>(1u, std::thread::hardware_concurrency());

#if defined(__linux__)
    // 1. Host RAM (/proc/meminfo + cgroup v2 & v1 memory limits)
    uint64_t mem_total_kb = 0;
    uint64_t mem_avail_kb = 0;
    if (read_key_u64_file("/proc/meminfo", "MemTotal:", mem_total_kb)) {
        hw.ram_total_mib = mem_total_kb / 1024;
    }
    uint64_t room_bytes = std::numeric_limits<uint64_t>::max();
    if (read_key_u64_file("/proc/meminfo", "MemAvailable:", mem_avail_kb)) {
        room_bytes = mem_avail_kb * 1024ULL;
    }

    {
        std::ifstream cg("/proc/self/cgroup");
        std::string line;
        while (std::getline(cg, line)) {
            // cgroup v2 unified hierarchy: "0::/path"
            if (line.compare(0, 3, "0::") == 0) {
                std::string dir = "/sys/fs/cgroup" + line.substr(3);
                while (dir.size() > std::strlen("/sys/fs/cgroup")) {
                    uint64_t limit = 0;
                    if (parse_u64_file(dir + "/memory.max", limit)) {
                        uint64_t used = 0;
                        for (const char* key : {"anon ", "shmem ", "kernel "}) {
                            uint64_t b = 0;
                            if (read_key_u64_file(dir + "/memory.stat", key, b)) {
                                used += b;
                            }
                        }
                        const uint64_t cg_room = limit > used ? (limit - used) : 0;
                        room_bytes = std::min(room_bytes, cg_room);
                    }
                    const size_t slash = dir.rfind('/');
                    if (slash == std::string::npos) {
                        break;
                    }
                    dir.resize(slash);
                }
            } else {
                // cgroup v1 memory controller: "<id>:memory:/path"
                const size_t c1 = line.find(':');
                const size_t c2 = (c1 != std::string::npos) ? line.find(':', c1 + 1) : std::string::npos;
                if (c2 != std::string::npos && line.substr(c1 + 1, c2 - c1 - 1).find("memory") != std::string::npos) {
                    const std::string dir = "/sys/fs/cgroup/memory" + line.substr(c2 + 1);
                    uint64_t limit = 0;
                    if (parse_u64_file(dir + "/memory.limit_in_bytes", limit) && limit < (1ULL << 58)) {
                        uint64_t usage = 0;
                        if (parse_u64_file(dir + "/memory.usage_in_bytes", usage)) {
                            const uint64_t cg_room = limit > usage ? (limit - usage) : 0;
                            room_bytes = std::min(room_bytes, cg_room);
                        }
                    }
                }
            }
        }
    }

    if (room_bytes != std::numeric_limits<uint64_t>::max()) {
        hw.ram_avail_mib = room_bytes / kBytesPerMib;
    }

    // 2. Pre-HIP KFD topology + LXC-safe /dev/dri/renderD* access check + DRM sysfs VRAM
    struct RawKfdNode {
        int           node_id = 0;
        GpuDeviceInfo info;
    };
    std::vector<RawKfdNode> nodes;

    ScopedDir dir(opendir("/sys/class/kfd/kfd/topology/nodes"));
    if (dir) {
        struct dirent* ent = nullptr;
        while ((ent = readdir(dir.get())) != nullptr) {
            if (ent->d_name[0] < '0' || ent->d_name[0] > '9') {
                continue;
            }
            const int node_id = std::atoi(ent->d_name);
            const std::string props = std::string("/sys/class/kfd/kfd/topology/nodes/") + ent->d_name + "/properties";

            uint64_t simd_count = 0;
            uint64_t vendor_id  = 0;
            uint64_t gfx_ver    = 0;
            uint64_t render_min = 0;
            if (!read_key_u64_file(props, "simd_count ", simd_count) || simd_count == 0) {
                continue;
            }
            if (!read_key_u64_file(props, "vendor_id ", vendor_id) || vendor_id != 4098) {
                continue; // AMD vendor 0x1002
            }
            if (!read_key_u64_file(props, "gfx_target_version ", gfx_ver) || gfx_ver == 0) {
                continue;
            }
            if (!read_key_u64_file(props, "drm_render_minor ", render_min) || render_min < 128) {
                continue;
            }

            GpuDeviceInfo g;
            g.drm_render_minor   = static_cast<int>(render_min);
            g.pci_vendor_id      = 0x1002;
            g.gfx_target_version = static_cast<uint32_t>(gfx_ver);
            g.arch               = classify_gfx_version(g.gfx_target_version);

            // Container passthrough guard: check actual R/W access to /dev/dri/renderD*.
            // Keep inaccessible KFD nodes with render_accessible = false so Autopilot's
            // actionable LXC /dev/dri permission diagnostic fires when no render node is usable.
            const std::string dev_node = "/dev/dri/renderD" + std::to_string(g.drm_render_minor);
            g.render_accessible = (access(dev_node.c_str(), R_OK | W_OK) == 0);

            const std::string sys_dev = "/sys/class/drm/renderD" + std::to_string(g.drm_render_minor) + "/device";
            g.pci_device_id = parse_hex_u32_file(sys_dev + "/device");
            g.pci_bus_id    = read_key_string_file(sys_dev + "/uevent", "PCI_SLOT_NAME=");
            g.name          = "AMD GPU (gfx" + std::to_string(g.gfx_target_version) + ")";

            uint64_t vram_total = 0;
            uint64_t vram_used  = 0;
            if (parse_u64_file(sys_dev + "/mem_info_vram_total", vram_total)) {
                g.vram_total_mib = vram_total / kBytesPerMib;
            }
            if (parse_u64_file(sys_dev + "/mem_info_vram_used", vram_used)) {
                g.vram_used_mib = vram_used / kBytesPerMib;
            }
            g.vram_free_mib = g.vram_total_mib > g.vram_used_mib ? (g.vram_total_mib - g.vram_used_mib) : 0;
            g.is_unified    = is_unified_gfx_version(g.gfx_target_version);
            g.is_discrete   = !g.is_unified && g.vram_total_mib >= kMinDiscreteVramMib;
            g.is_free       = is_gpu_free_for_plan(g);

            nodes.push_back({node_id, std::move(g)});
        }
    }

    std::sort(nodes.begin(), nodes.end(), [](const RawKfdNode& a, const RawKfdNode& b) {
        if (a.info.render_accessible != b.info.render_accessible) {
            return a.info.render_accessible; // Accessible GPUs first to match ROCm/HIP ordinals
        }
        return a.node_id < b.node_id;
    });

    std::vector<GpuDeviceInfo> all_gpus;
    all_gpus.reserve(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        nodes[i].info.device_index = static_cast<int>(i);
        all_gpus.push_back(std::move(nodes[i].info));
    }

    hw.gpus = apply_visible_devices_filter(all_gpus, env, hw.hip_visible_explicit);
#else
    (void) env;
#endif

    return hw;
}

Result<HealthReading> probe_os_health() {
    HealthReading out{};
#if defined(__linux__)
    auto inspect_drm_device = [&](const std::string& sys_dev) {
        const uint32_t vendor = parse_hex_u32_file(sys_dev + "/vendor");
        if (vendor != 0x1002u) {
            return;
        }

        uint64_t vram_total = 0;
        uint64_t vram_used  = 0;
        if (parse_u64_file(sys_dev + "/mem_info_vram_total", vram_total) && vram_total > 0 &&
            parse_u64_file(sys_dev + "/mem_info_vram_used", vram_used)) {
            const double ratio = std::clamp(
                static_cast<double>(vram_used) / static_cast<double>(vram_total), 0.0, 1.0);
            if (!out.vram_available || ratio > out.vram_pressure_ratio) {
                out.vram_available      = true;
                out.vram_pressure_ratio = ratio;
                out.vram_used_mib       = vram_used / kBytesPerMib;
                out.vram_budget_mib     = vram_total / kBytesPerMib;
                out.vram_used_bytes     = vram_used;
                out.vram_total_bytes    = vram_total;
                out.is_wddm_budget      = false;
            }
        }

        const std::string hwmon_root = sys_dev + "/hwmon";
        ScopedDir hdir(opendir(hwmon_root.c_str()));
        if (!hdir) {
            return;
        }
        struct dirent* hent = nullptr;
        while ((hent = readdir(hdir.get())) != nullptr) {
            if (std::strncmp(hent->d_name, "hwmon", 5) != 0) {
                continue;
            }
            const std::string hpath = hwmon_root + "/" + hent->d_name;
            ScopedDir tdir(opendir(hpath.c_str()));
            if (!tdir) {
                continue;
            }
            struct dirent* tent = nullptr;
            while ((tent = readdir(tdir.get())) != nullptr) {
                const std::string fname(tent->d_name);
                if (fname.size() > 10 &&
                    fname.compare(0, 4, "temp") == 0 &&
                    fname.compare(fname.size() - 6, 6, "_input") == 0) {
                    uint64_t milli_c = 0;
                    if (parse_u64_file(hpath + "/" + fname, milli_c)) {
                        double temp_c = static_cast<double>(milli_c) / 1000.0;
                        if (temp_c > 0.0 && temp_c < 150.0) {
                            // Calibrate AMD RDNA hwmon sensors to edge-equivalent thermal margin
                            // (edge: 0 C [soft 92 C], junction/hotspot: -24 C [soft 116 C], mem: -20 C [soft 112 C]).
                            const std::string label_path =
                                hpath + "/" + fname.substr(0, fname.size() - 6) + "_label";
                            std::string label;
                            if (std::ifstream lf(label_path); lf && std::getline(lf, label)) {
                                while (!label.empty() &&
                                       (label.back() == '\r' || label.back() == '\n' ||
                                        label.back() == ' ' || label.back() == '\t')) {
                                    label.pop_back();
                                }
                            }
                            temp_c = normalize_amd_hwmon_temp_c(temp_c, label);
                            if (!out.temp_available || temp_c > out.max_temp_c) {
                                out.temp_available = true;
                                out.max_temp_c     = temp_c;
                            }
                        }
                    }
                }
            }
        }
    };

    bool found_render = false;
    ScopedDir drm_dir(opendir("/sys/class/drm"));
    if (drm_dir) {
        struct dirent* ent = nullptr;
        while ((ent = readdir(drm_dir.get())) != nullptr) {
            if (std::strncmp(ent->d_name, "renderD", 7) != 0) {
                continue;
            }
            const std::string dev_node = std::string("/dev/dri/") + ent->d_name;
            if (access(dev_node.c_str(), R_OK | W_OK) != 0) {
                continue;
            }
            found_render = true;
            inspect_drm_device(std::string("/sys/class/drm/") + ent->d_name + "/device");
        }
    }
    if (!found_render) {
        ScopedDir card_dir(opendir("/sys/class/drm"));
        if (card_dir) {
            struct dirent* ent = nullptr;
            while ((ent = readdir(card_dir.get())) != nullptr) {
                if (std::strncmp(ent->d_name, "card", 4) != 0 ||
                    std::strchr(ent->d_name, '-') != nullptr) {
                    continue;
                }
                inspect_drm_device(std::string("/sys/class/drm/") + ent->d_name + "/device");
            }
        }
    }
#endif
    return out;
}

} // namespace valinor::core
