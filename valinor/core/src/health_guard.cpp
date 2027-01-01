#include "valinor/core/health_guard.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace valinor::core {

std::string_view throttle_level_name(ThrottleLevel level) noexcept {
    switch (level) {
        case ThrottleLevel::Normal:   return "normal";
        case ThrottleLevel::Warm:     return "warm";
        case ThrottleLevel::Critical: return "critical";
    }
    return "normal";
}

double normalize_amd_hwmon_temp_c(double raw_temp_c, std::string_view label) noexcept {
    if (!std::isfinite(raw_temp_c)) {
        return 0.0;
    }
    double offset_c = 0.0;
    if (label == "mem") {
        offset_c = 20.0; // GDDR6 Tjmax ~110 C -> soft 112 C / hard 118 C
    } else if (label == "junction" || label == "hotspot") {
        offset_c = 24.0; // RDNA3/4 dual-slot sustained boost reaches 108-113 C -> soft 116 C / hard 122 C
    }
    return std::max(0.0, raw_temp_c - offset_c);
}

Result<HealthReading> RealHealthSensor::read() {
    return probe_os_health();
}

SystemHealthGuard::SystemHealthGuard(
    HealthGuardConfig cfg,
    std::shared_ptr<IHealthSensor> sensor,
    std::shared_ptr<const IClock> clock)
    : cfg_(cfg),
      sensor_(sensor ? std::move(sensor) : std::make_shared<RealHealthSensor>()),
      clock_(clock ? std::move(clock) : std::make_shared<RealClock>()) {}

void SystemHealthGuard::update_config(const HealthGuardConfig& cfg) noexcept {
    cfg_ = cfg;
    if (!cfg_.enabled) {
        level_            = ThrottleLevel::Normal;
        vram_warm_active_ = false;
    }
}

void SystemHealthGuard::set_baseline_vram_bytes(uint64_t bytes) noexcept {
    baseline_vram_bytes_.store(bytes, std::memory_order_release);
}

uint64_t SystemHealthGuard::baseline_vram_bytes() const noexcept {
    return baseline_vram_bytes_.load(std::memory_order_acquire);
}

uint64_t SystemHealthGuard::capture_baseline_vram_bytes(uint64_t min_baseline_bytes) {
    uint64_t baseline = min_baseline_bytes;
    auto res = sensor_->read();
    if (res.ok() && res.value().vram_available) {
        constexpr uint64_t kBytesPerMib = 1024ULL * 1024ULL;
        const uint64_t reading_bytes =
            (res.value().vram_used_bytes > 0u)
                ? res.value().vram_used_bytes
                : (res.value().vram_used_mib * kBytesPerMib);
        baseline = std::max<uint64_t>(baseline, reading_bytes);
    }
    set_baseline_vram_bytes(baseline);
    return baseline;
}

HealthDecision SystemHealthGuard::make_decision(
    uint32_t configured_slots,
    uint32_t base_draft_n_max) const noexcept {
    const uint32_t slots = std::max<uint32_t>(1u, configured_slots);
    HealthDecision d;
    d.level         = cfg_.enabled ? level_ : ThrottleLevel::Normal;
    d.last_reading  = last_reading_;
    d.sensor_errors = sensor_errors_;

    if (!cfg_.enabled || d.level == ThrottleLevel::Normal) {
        d.max_active_slots = slots;
        d.draft_n_max_cap  = base_draft_n_max;
        d.cooldown_ms      = 0u;
    } else if (d.level == ThrottleLevel::Warm) {
        d.max_active_slots = std::max<uint32_t>(1u, slots / 2u);
        d.draft_n_max_cap  = (vram_warm_active_ && base_draft_n_max > 0u)
                                 ? std::max<uint32_t>(1u, base_draft_n_max / 2u)
                                 : base_draft_n_max;
        d.cooldown_ms      = 0u;
    } else {
        d.max_active_slots = 1u;
        d.draft_n_max_cap  = 0u;
        d.cooldown_ms      = cfg_.critical_cooldown_ms;
    }
    return d;
}

HealthDecision SystemHealthGuard::apply_reading(
    const HealthReading& reading,
    uint32_t configured_slots,
    uint32_t base_draft_n_max) {
    constexpr uint64_t kBytesPerMib = 1024ULL * 1024ULL;

    last_reading_ = reading;
    double raw_ratio = 0.0;
    if (last_reading_.vram_available) {
        if (last_reading_.vram_used_bytes == 0u && last_reading_.vram_used_mib > 0u) {
            last_reading_.vram_used_bytes = last_reading_.vram_used_mib * kBytesPerMib;
        } else if (last_reading_.vram_used_mib == 0u && last_reading_.vram_used_bytes > 0u) {
            last_reading_.vram_used_mib = last_reading_.vram_used_bytes / kBytesPerMib;
        }
        if (last_reading_.vram_total_bytes == 0u && last_reading_.vram_budget_mib > 0u) {
            last_reading_.vram_total_bytes = last_reading_.vram_budget_mib * kBytesPerMib;
        } else if (last_reading_.vram_budget_mib == 0u && last_reading_.vram_total_bytes > 0u) {
            last_reading_.vram_budget_mib = last_reading_.vram_total_bytes / kBytesPerMib;
        }

        if (reading.vram_total_bytes > 0u) {
            raw_ratio = static_cast<double>(last_reading_.vram_used_bytes) /
                        static_cast<double>(last_reading_.vram_total_bytes);
        } else if (std::isfinite(reading.vram_pressure_ratio) && reading.vram_pressure_ratio > 0.0) {
            raw_ratio = reading.vram_pressure_ratio;
        } else if (last_reading_.vram_total_bytes > 0u) {
            raw_ratio = static_cast<double>(last_reading_.vram_used_bytes) /
                        static_cast<double>(last_reading_.vram_total_bytes);
        }
    }
    if (last_reading_.temp_available && !std::isfinite(last_reading_.max_temp_c)) {
        last_reading_.temp_available = false;
        last_reading_.max_temp_c     = 0.0;
    }

    const double v_soft = std::clamp(cfg_.vram_soft_ratio, 0.0, 1.0);
    const double v_hard = std::clamp(cfg_.vram_hard_ratio, v_soft, 1.0);
    const double v_rec  = std::clamp(cfg_.vram_recover_ratio, 0.0, v_soft);

    const double w_rec  = std::max(0.0, cfg_.wddm_recover_ratio);
    const double w_soft = std::max(w_rec, cfg_.wddm_soft_ratio);
    const double w_hard = std::max(w_soft, cfg_.wddm_hard_ratio);

    const uint64_t baseline = baseline_vram_bytes_.load(std::memory_order_acquire);

    bool vram_crit       = false;
    bool vram_warm       = false;
    bool vram_below_soft = true;
    bool vram_cool       = true;

    if (last_reading_.vram_available) {
        if (last_reading_.is_wddm_budget) {
            // Case 1 (Windows DXGI Local Budget): <= Budget (ratio <= 1.00) is strictly zero-spill normal!
            // Throttle only on genuine WDDM budget oversubscription (> 1.01 Warm, > 1.03 Critical).
            if (raw_ratio <= w_rec) {
                last_reading_.vram_pressure_ratio = 0.0;
            } else {
                last_reading_.vram_pressure_ratio = raw_ratio;
                vram_crit       = (raw_ratio >= w_hard);
                vram_warm       = (raw_ratio >= w_soft);
                vram_below_soft = (raw_ratio < w_soft);
                vram_cool       = false;
            }
        } else if (baseline > 0u) {
            // Case 2 (Linux / non-WDDM with static VramArena baseline): static pre-allocation is normal;
            // throttle only when usage grows > slack (128 MiB) above baseline AND crosses ratio thresholds.
            const bool unexpected_growth =
                (last_reading_.vram_used_bytes > baseline) &&
                ((last_reading_.vram_used_bytes - baseline) > cfg_.baseline_growth_slack_bytes);
            if (!unexpected_growth) {
                last_reading_.vram_pressure_ratio = 0.0;
            } else {
                const double eff = std::clamp(raw_ratio, 0.0, 1.0);
                last_reading_.vram_pressure_ratio = eff;
                vram_crit       = (eff >= v_hard);
                vram_warm       = (eff >= v_soft);
                vram_below_soft = (eff < v_soft);
                vram_cool       = (eff < v_rec);
            }
        } else {
            // Case 3 (Standby / baseline == 0): standard raw ratio hysteresis thresholds.
            const double eff = std::clamp(raw_ratio, 0.0, 1.0);
            last_reading_.vram_pressure_ratio = eff;
            vram_crit       = (eff >= v_hard);
            vram_warm       = (eff >= v_soft);
            vram_below_soft = (eff < v_soft);
            vram_cool       = (eff < v_rec);
        }
    }

    if (!cfg_.enabled) {
        level_            = ThrottleLevel::Normal;
        vram_warm_active_ = false;
        last_decision_    = make_decision(configured_slots, base_draft_n_max);
        return last_decision_;
    }

    const double soft_c = std::max(1.0, cfg_.thermal_soft_c);
    const double hard_c = std::max(soft_c, cfg_.thermal_hard_c);
    const double hyst_c = std::clamp(cfg_.thermal_hysteresis_c, 0.0, soft_c);

    const bool temp_crit = last_reading_.temp_available && (last_reading_.max_temp_c >= hard_c);
    const bool temp_warm = last_reading_.temp_available && (last_reading_.max_temp_c >= soft_c);
    const bool temp_cool = !last_reading_.temp_available || (last_reading_.max_temp_c < (soft_c - hyst_c));

    if (vram_crit || vram_warm) {
        vram_warm_active_ = true;
    } else if (vram_cool) {
        vram_warm_active_ = false;
    }

    if (temp_crit || vram_crit) {
        level_ = ThrottleLevel::Critical;
    } else if (level_ == ThrottleLevel::Critical) {
        if (temp_cool && vram_cool) {
            level_ = ThrottleLevel::Normal;
        } else {
            const bool temp_below_crit = !last_reading_.temp_available ||
                                         (last_reading_.max_temp_c < (hard_c - hyst_c));
            if (temp_below_crit && vram_below_soft) {
                level_ = ThrottleLevel::Warm;
            }
        }
    } else if (temp_warm || vram_warm) {
        level_ = ThrottleLevel::Warm;
    } else if (level_ == ThrottleLevel::Warm) {
        if (temp_cool && vram_cool) {
            level_ = ThrottleLevel::Normal;
        }
    } else {
        level_ = ThrottleLevel::Normal;
    }

    last_decision_ = make_decision(configured_slots, base_draft_n_max);
    return last_decision_;
}

HealthDecision SystemHealthGuard::evaluate(
    uint32_t configured_slots,
    uint32_t base_draft_n_max,
    bool force_poll) {
    if (!cfg_.enabled) {
        level_            = ThrottleLevel::Normal;
        vram_warm_active_ = false;
        last_decision_    = make_decision(configured_slots, base_draft_n_max);
        return last_decision_;
    }

    const int64_t now_ns  = clock_->steady_ns();
    const int64_t poll_ns = static_cast<int64_t>(cfg_.poll_interval_ms) * 1'000'000LL;
    if (has_polled_ && !force_poll && poll_ns > 0 && (now_ns - last_poll_ns_) < poll_ns) {
        last_decision_ = make_decision(configured_slots, base_draft_n_max);
        return last_decision_;
    }

    last_poll_ns_ = now_ns;
    has_polled_   = true;

    auto res = sensor_->read();
    if (!res.ok()) {
        ++sensor_errors_;
        last_decision_ = make_decision(configured_slots, base_draft_n_max);
        return last_decision_;
    }
    return apply_reading(res.value(), configured_slots, base_draft_n_max);
}

} // namespace valinor::core
