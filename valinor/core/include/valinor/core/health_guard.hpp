#pragma once

#include "valinor/core/result.hpp"
#include "valinor/core/sys_interfaces.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string_view>

namespace valinor::core {

enum class ThrottleLevel : uint8_t {
    Normal   = 0,
    Warm     = 1,
    Critical = 2,
};

[[nodiscard]] std::string_view throttle_level_name(ThrottleLevel level) noexcept;

// Normalize AMD RDNA hwmon temperature readings to edge-equivalent Celsius margin:
//   edge:               0 C  (soft 92 C, hard 98 C)
//   junction / hotspot: -24 C (soft 116 C, hard 122 C, recover < 111 C)
//   mem (GDDR6):        -20 C (soft 112 C, hard 118 C)
[[nodiscard]] double normalize_amd_hwmon_temp_c(double raw_temp_c, std::string_view label) noexcept;

struct HealthReading {
    double   max_temp_c          = 0.0;
    bool     temp_available      = false;
    double   vram_pressure_ratio = 0.0; // Effective pressure used for throttling
    bool     vram_available      = false;
    uint64_t vram_used_mib       = 0;
    uint64_t vram_budget_mib     = 0;
    uint64_t vram_used_bytes     = 0;   // Raw OS VRAM used bytes (DXGI CurrentUsage or DRM mem_info_vram_used)
    uint64_t vram_total_bytes    = 0;   // Raw OS VRAM total/budget bytes (DXGI Budget or DRM mem_info_vram_total)
    bool     is_wddm_budget      = false;
};

struct HealthGuardConfig {
    bool     enabled                     = true;
    double   thermal_soft_c              = 92.0;
    double   thermal_hard_c              = 98.0;
    double   thermal_hysteresis_c        = 5.0;
    double   vram_soft_ratio             = 0.92;
    double   vram_hard_ratio             = 0.97;
    double   vram_recover_ratio          = 0.85;
    double   wddm_soft_ratio             = 1.01;
    double   wddm_hard_ratio             = 1.03;
    double   wddm_recover_ratio          = 1.00;
    uint64_t baseline_growth_slack_bytes = 128ULL * 1024ULL * 1024ULL;
    uint32_t critical_cooldown_ms        = 25u;
    uint32_t poll_interval_ms            = 500u;
};

struct HealthDecision {
    ThrottleLevel level            = ThrottleLevel::Normal;
    uint32_t      max_active_slots = 1u;
    uint32_t      draft_n_max_cap  = 0u;
    uint32_t      cooldown_ms      = 0u;
    HealthReading last_reading{};
    uint64_t      sensor_errors    = 0u;

    [[nodiscard]] bool throttled() const noexcept {
        return level != ThrottleLevel::Normal;
    }
};

// Injectable thermal/VRAM sensor for deterministic Zone 1 unit testing (ADR-0009, ADR-0010).
class IHealthSensor {
public:
    virtual ~IHealthSensor() = default;
    [[nodiscard]] virtual Result<HealthReading> read() = 0;
};

// OS-level thermal/VRAM probe implemented in hw_probe_linux.cpp / hw_probe_win.cpp.
[[nodiscard]] Result<HealthReading> probe_os_health();

class RealHealthSensor final : public IHealthSensor {
public:
    [[nodiscard]] Result<HealthReading> read() override;
};

// Hysteresis state machine protecting GPUs against thermal runaway and VRAM exhaustion.
class SystemHealthGuard {
public:
    explicit SystemHealthGuard(
        HealthGuardConfig cfg = {},
        std::shared_ptr<IHealthSensor> sensor = nullptr,
        std::shared_ptr<const IClock> clock = nullptr);

    [[nodiscard]] HealthDecision evaluate(
        uint32_t configured_slots,
        uint32_t base_draft_n_max,
        bool force_poll = false);

    [[nodiscard]] HealthDecision apply_reading(
        const HealthReading& reading,
        uint32_t configured_slots,
        uint32_t base_draft_n_max);

    [[nodiscard]] const HealthGuardConfig& config() const noexcept { return cfg_; }
    void update_config(const HealthGuardConfig& cfg) noexcept;

    // Record Valinor's settled static VramArena reservation after model load (0 when unloaded).
    void set_baseline_vram_bytes(uint64_t bytes) noexcept;
    [[nodiscard]] uint64_t baseline_vram_bytes() const noexcept;
    // Sample sensor (without mutating throttle state) and set baseline to max(min_baseline_bytes, os_used).
    uint64_t capture_baseline_vram_bytes(uint64_t min_baseline_bytes = 0u);

    [[nodiscard]] ThrottleLevel level() const noexcept { return level_; }
    [[nodiscard]] const HealthDecision& last_decision() const noexcept { return last_decision_; }

private:
    HealthDecision make_decision(uint32_t configured_slots, uint32_t base_draft_n_max) const noexcept;

    HealthGuardConfig              cfg_{};
    std::shared_ptr<IHealthSensor> sensor_;
    std::shared_ptr<const IClock>  clock_;
    ThrottleLevel                  level_            = ThrottleLevel::Normal;
    bool                           vram_warm_active_ = false;
    HealthReading                  last_reading_{};
    HealthDecision                 last_decision_{};
    uint64_t                       sensor_errors_ = 0u;
    int64_t                        last_poll_ns_  = 0;
    bool                           has_polled_    = false;
    std::atomic<uint64_t>          baseline_vram_bytes_{0u};
};

} // namespace valinor::core
