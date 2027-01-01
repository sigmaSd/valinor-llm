#include <doctest.h>

#include "valinor/core/autopilot.hpp"
#include "valinor/core/fault_injector.hpp"
#include "valinor/core/health_guard.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/kernels/paged_attention.hpp"
#include "valinor/engine/kv/paged_kv_manager.hpp"
#include "valinor/engine/kv/radix_prefix_tree.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/runtime/step_params.hpp"
#include "valinor/server/api_keys.hpp"
#include "valinor/server/protocol.hpp"
#include "valinor/server/scheduler.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace valinor;
using namespace valinor::core;
using namespace valinor::engine;
using namespace valinor::engine::kernels;
using namespace valinor::engine::kv;
using namespace valinor::engine::runtime;
using namespace valinor::server;

class TestClock final : public IClock {
public:
    int64_t steady = 1'000'000'000LL;
    int64_t epoch  = 1'772'000'000'000'000'000LL;

    int64_t steady_ns() const override { return steady; }
    int64_t system_epoch_ns() const override { return epoch; }

    void advance_ms(int64_t ms) noexcept {
        steady += ms * 1'000'000LL;
        epoch  += ms * 1'000'000LL;
    }
    void advance_sec(int64_t sec) noexcept {
        advance_ms(sec * 1000LL);
    }
};

class FakeHealthSensor final : public IHealthSensor {
public:
    HealthReading reading{};
    bool          fail_next = false;
    uint64_t      read_calls = 0u;

    Result<HealthReading> read() override {
        ++read_calls;
        if (fail_next) {
            return Status::Error(ErrorCode::IoError, "sensor read error");
        }
        return reading;
    }
};

PagedKvConfig make_multi_slot_kv_cfg(uint32_t full_blocks = 96u, uint32_t swa_blocks = 96u) {
    PagedKvConfig cfg{};
    cfg.n_layers          = 4u;
    cfg.n_head_kv         = 2u;
    cfg.head_dim          = 64u;
    cfg.k_dtype           = valinor::engine::kernels::KvDtype::F16;
    cfg.v_dtype           = valinor::engine::kernels::KvDtype::F16;
    cfg.block_size        = kKvBlockSize;
    cfg.total_full_blocks = full_blocks;
    cfg.total_swa_blocks  = swa_blocks;
    cfg.swa_window        = 32u;
    cfg.layer_is_swa      = {true, true, true, false};
    return cfg;
}

class MinimalBaseRunner final : public IModelRunner {
public:
    MinimalBaseRunner() {
        spec_.architecture = "muse-glimmer";
        spec_.model_name   = "minimal";
        spec_.vocab_size   = 64u;
        spec_.max_ctx      = 256u;
    }

    Status load(const EngineLoadConfig&) override { return Status::Ok(); }
    Result<StepOutput> prefill(const ForwardRequest& req) override {
        if (fail_prefill) {
            return Status::Error(ErrorCode::InternalError, "prefill fail");
        }
        StepOutput out{};
        out.prefilled_tokens = static_cast<uint32_t>(req.tokens.size());
        out.next_token       = 7;
        return out;
    }
    Result<StepOutput> decode_step(const ForwardRequest& req) override {
        if (fail_decode) {
            return Status::Error(ErrorCode::InternalError, "decode fail");
        }
        StepOutput out{};
        out.next_token = static_cast<int32_t>(req.seq_id + 10u);
        return out;
    }
    Result<StepOutput> verify_tree(uint32_t, const DraftTree&, const SamplingConfig&, bool) override {
        return StepOutput{};
    }
    Result<std::vector<float>> get_last_logits_f32() const override {
        return std::vector<float>(64u, 0.0f);
    }
    void reset_graphs() noexcept override {}
    void clear_kv() noexcept override {}
    void clear_prefix_cache() noexcept override {}
    void free_seq(uint32_t) noexcept override {}
    void set_graphs_enabled(bool) noexcept override {}
    const ModelSpec& spec() const noexcept override { return spec_; }
    RunnerTelemetry telemetry() const noexcept override { return {}; }

    ModelSpec spec_{};
    bool      fail_prefill = false;
    bool      fail_decode  = false;
};

} // namespace

// ===========================================================================
// 1. SystemHealthGuard Hysteresis, Sanitization, Caching & Sensor Errors
// ===========================================================================
TEST_CASE("WP1B.3 Zone 1: SystemHealthGuard thermal & VRAM hysteresis, caching, NaN safety & errors") {
    CHECK(throttle_level_name(ThrottleLevel::Normal) == "normal");
    CHECK(throttle_level_name(ThrottleLevel::Warm) == "warm");
    CHECK(throttle_level_name(ThrottleLevel::Critical) == "critical");
    CHECK(throttle_level_name(static_cast<ThrottleLevel>(99)) == "normal");

    auto sensor = std::make_shared<FakeHealthSensor>();
    auto clock  = std::make_shared<TestClock>();

    HealthGuardConfig cfg{};
    cfg.enabled              = true;
    cfg.thermal_soft_c       = 88.0;
    cfg.thermal_hard_c       = 95.0;
    cfg.thermal_hysteresis_c = 5.0;
    cfg.vram_soft_ratio      = 0.92;
    cfg.vram_hard_ratio      = 0.97;
    cfg.vram_recover_ratio   = 0.85;
    cfg.critical_cooldown_ms = 25u;
    cfg.poll_interval_ms     = 500u;

    SystemHealthGuard guard(cfg, sensor, clock);
    CHECK(guard.config().thermal_soft_c == doctest::Approx(88.0));
    CHECK(guard.level() == ThrottleLevel::Normal);

    // 1. Normal state + poll_interval_ms caching
    sensor->reading = HealthReading{72.0, true, 0.50, true, 8000u, 16000u};
    auto d0 = guard.evaluate(8u, 15u);
    CHECK(d0.level == ThrottleLevel::Normal);
    CHECK_FALSE(d0.throttled());
    CHECK(d0.max_active_slots == 8u);
    CHECK(d0.draft_n_max_cap == 15u);
    CHECK(d0.cooldown_ms == 0u);
    CHECK(sensor->read_calls == 1u);

    // Within poll interval -> returns cached without re-polling sensor
    clock->advance_ms(200);
    sensor->reading.max_temp_c = 99.0;
    auto d_cached = guard.evaluate(8u, 15u, /*force_poll=*/false);
    CHECK(d_cached.level == ThrottleLevel::Normal);
    CHECK(sensor->read_calls == 1u);

    // force_poll overrides interval -> jumps straight to Critical!
    auto d_crit = guard.evaluate(8u, 15u, /*force_poll=*/true);
    CHECK(d_crit.level == ThrottleLevel::Critical);
    CHECK(d_crit.throttled());
    CHECK(d_crit.max_active_slots == 1u);
    CHECK(d_crit.draft_n_max_cap == 0u);
    CHECK(d_crit.cooldown_ms == 25u);
    CHECK(sensor->read_calls == 2u);

    // 2. Hysteresis cooling: Critical -> stays Critical at 91°C (>= 95-5), drops to Warm at 89°C,
    //    stays Warm at 84°C (>= 88-5), drops to Normal at 82°C!
    clock->advance_ms(600);
    sensor->reading.max_temp_c = 91.0;
    CHECK(guard.evaluate(8u, 15u).level == ThrottleLevel::Critical);

    clock->advance_ms(600);
    sensor->reading.max_temp_c = 89.0;
    auto d_warm = guard.evaluate(8u, 15u);
    CHECK(d_warm.level == ThrottleLevel::Warm);
    CHECK(d_warm.max_active_slots == 4u);
    CHECK(d_warm.draft_n_max_cap == 15u); // Thermal-only Warm preserves draft_n_max_cap
    CHECK(d_warm.cooldown_ms == 0u);

    // Warm with base_draft_n_max == 0 stays 0
    CHECK(guard.evaluate(8u, 0u).draft_n_max_cap == 0u);

    clock->advance_ms(600);
    sensor->reading.max_temp_c = 84.0;
    CHECK(guard.evaluate(8u, 15u).level == ThrottleLevel::Warm);

    clock->advance_ms(600);
    sensor->reading.max_temp_c = 82.0;
    CHECK(guard.evaluate(8u, 15u).level == ThrottleLevel::Normal);

    // 3. Direct Critical -> Normal drop when temperature plunges below soft - hysteresis
    (void)guard.apply_reading(HealthReading{96.0, true, 0.40, true, 6000u, 16000u}, 8u, 15u);
    CHECK(guard.level() == ThrottleLevel::Critical);
    (void)guard.apply_reading(HealthReading{70.0, true, 0.40, true, 6000u, 16000u}, 8u, 15u);
    CHECK(guard.level() == ThrottleLevel::Normal);

    // 4. VRAM pressure hysteresis (temp unavailable) — VRAM Warm STILL halves draft_n_max_cap!
    auto dv_warm = guard.apply_reading(HealthReading{0.0, false, 0.93, true, 15000u, 16000u}, 8u, 15u);
    CHECK(dv_warm.level == ThrottleLevel::Warm);
    CHECK(dv_warm.max_active_slots == 4u);
    CHECK(dv_warm.draft_n_max_cap == 7u);
    CHECK(guard.apply_reading(HealthReading{0.0, false, 0.93, true, 15000u, 16000u}, 8u, 0u).draft_n_max_cap == 0u);
    auto dv_crit = guard.apply_reading(HealthReading{0.0, false, 0.98, true, 15800u, 16000u}, 8u, 15u);
    CHECK(dv_crit.level == ThrottleLevel::Critical);
    // VRAM 0.94 still >= vram_soft (0.92) -> remains Critical
    CHECK(guard.apply_reading(HealthReading{0.0, false, 0.94, true, 15040u, 16000u}, 8u, 15u).level == ThrottleLevel::Critical);
    // VRAM 0.90 < vram_soft (0.92) -> steps down to Warm (VRAM Warm still halves draft_n_max_cap!)
    auto dv_step = guard.apply_reading(HealthReading{0.0, false, 0.90, true, 14400u, 16000u}, 8u, 15u);
    CHECK(dv_step.level == ThrottleLevel::Warm);
    CHECK(dv_step.draft_n_max_cap == 7u);
    // VRAM 0.87 >= vram_recover (0.85) -> remains Warm (still halved)
    auto dv_hyst = guard.apply_reading(HealthReading{0.0, false, 0.87, true, 13920u, 16000u}, 8u, 15u);
    CHECK(dv_hyst.level == ThrottleLevel::Warm);
    CHECK(dv_hyst.draft_n_max_cap == 7u);
    // VRAM 0.80 < vram_recover (0.85) -> recovers to Normal (restores full draft_n_max_cap)
    auto dv_norm = guard.apply_reading(HealthReading{0.0, false, 0.80, true, 12800u, 16000u}, 8u, 15u);
    CHECK(dv_norm.level == ThrottleLevel::Normal);
    CHECK(dv_norm.draft_n_max_cap == 15u);

    // 5. NaN / Inf / out-of-range sanitization
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf  = std::numeric_limits<double>::infinity();
    auto d_nan = guard.apply_reading(HealthReading{qnan, true, inf, true, 0u, 0u}, 0u, 15u);
    CHECK(d_nan.level == ThrottleLevel::Normal);
    CHECK(d_nan.max_active_slots == 1u); // Clamped >= 1
    CHECK_FALSE(d_nan.last_reading.temp_available);
    CHECK(d_nan.last_reading.vram_pressure_ratio == doctest::Approx(0.0));

    // 6. Sensor error increments sensor_errors and preserves state gracefully
    (void)guard.apply_reading(HealthReading{90.0, true, 0.50, true, 8000u, 16000u}, 8u, 15u);
    CHECK(guard.level() == ThrottleLevel::Warm);
    sensor->fail_next = true;
    clock->advance_ms(600);
    auto d_err = guard.evaluate(8u, 15u);
    CHECK(d_err.sensor_errors == 1u);
    CHECK(d_err.level == ThrottleLevel::Warm);
    CHECK(guard.last_decision().sensor_errors == 1u);
    sensor->fail_next = false;

    // 7. update_config(enabled = false) resets to Normal; apply_reading & evaluate stay Normal
    HealthGuardConfig dis = cfg;
    dis.enabled = false;
    guard.update_config(dis);
    CHECK(guard.level() == ThrottleLevel::Normal);
    CHECK(guard.apply_reading(HealthReading{105.0, true, 0.99, true, 16000u, 16000u}, 8u, 15u).level == ThrottleLevel::Normal);
    CHECK(guard.evaluate(8u, 15u, true).level == ThrottleLevel::Normal);

    // Re-enable via update_config
    guard.update_config(cfg);
    CHECK(guard.config().enabled);

    // 8. Default constructor (RealHealthSensor + RealClock) never crashes
    SystemHealthGuard real_guard;
    auto dr = real_guard.evaluate(4u, 15u, true);
    CHECK(dr.max_active_slots >= 1u);
}

TEST_CASE("M1B BUG-1A/1B Zone 1: WDDM Budget, Linux Static VramArena Baseline & AMD hwmon Thermal Offsets") {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;

    // -----------------------------------------------------------------------
    // 1. BUG-1B / M2 E4: AMD RDNA3/4 hwmon sensor offset calibration (edge=0, junction/hotspot=-24, mem=-20)
    //    Default thresholds: thermal_soft_c=92 C, thermal_hard_c=98 C (hysteresis=5 C)
    //    -> edge: soft 92 C / hard 98 C; junction/hotspot: soft 116 C / hard 122 C; mem: soft 112 C / hard 118 C.
    // -----------------------------------------------------------------------
    CHECK(normalize_amd_hwmon_temp_c(91.0, "edge") == doctest::Approx(91.0));
    CHECK(normalize_amd_hwmon_temp_c(92.0, "edge") == doctest::Approx(92.0));
    CHECK(normalize_amd_hwmon_temp_c(98.0, "edge") == doctest::Approx(98.0));
    CHECK(normalize_amd_hwmon_temp_c(109.0, "junction") == doctest::Approx(85.0));
    CHECK(normalize_amd_hwmon_temp_c(112.0, "junction") == doctest::Approx(88.0));
    CHECK(normalize_amd_hwmon_temp_c(116.0, "junction") == doctest::Approx(92.0));
    CHECK(normalize_amd_hwmon_temp_c(122.0, "hotspot") == doctest::Approx(98.0));
    CHECK(normalize_amd_hwmon_temp_c(108.0, "mem") == doctest::Approx(88.0));
    CHECK(normalize_amd_hwmon_temp_c(112.0, "mem") == doctest::Approx(92.0));
    CHECK(normalize_amd_hwmon_temp_c(118.0, "mem") == doctest::Approx(98.0));
    CHECK(normalize_amd_hwmon_temp_c(10.0, "mem") == doctest::Approx(0.0));
    CHECK(normalize_amd_hwmon_temp_c(std::numeric_limits<double>::quiet_NaN(), "mem") == doctest::Approx(0.0));

    // Verify calibrated AMD RDNA3/4 junction, mem & edge temperatures against default SystemHealthGuard thresholds
    {
        auto sensor = std::make_shared<FakeHealthSensor>();
        auto clock  = std::make_shared<TestClock>();
        HealthGuardConfig cfg{};
        CHECK(cfg.thermal_soft_c == doctest::Approx(92.0));
        CHECK(cfg.thermal_hard_c == doctest::Approx(98.0));
        cfg.poll_interval_ms = 0u;
        SystemHealthGuard guard(cfg, sensor, clock);

        // Healthy sustained RDNA3/4 boost: 113 C junction (89 C norm) & 108 C mem (88 C norm) stay Normal, full n_max=15!
        HealthReading r_ok{};
        r_ok.temp_available = true;
        r_ok.max_temp_c     = normalize_amd_hwmon_temp_c(113.0, "junction");
        auto d_junc_ok = guard.apply_reading(r_ok, 4u, 15u);
        CHECK(d_junc_ok.level == ThrottleLevel::Normal);
        CHECK(d_junc_ok.draft_n_max_cap == 15u);

        r_ok.max_temp_c = normalize_amd_hwmon_temp_c(108.0, "mem");
        auto d_mem_ok = guard.apply_reading(r_ok, 4u, 15u);
        CHECK(d_mem_ok.level == ThrottleLevel::Normal);
        CHECK(d_mem_ok.draft_n_max_cap == 15u);

        r_ok.max_temp_c = normalize_amd_hwmon_temp_c(91.0, "edge");
        CHECK(guard.apply_reading(r_ok, 4u, 15u).level == ThrottleLevel::Normal);

        // Genuine >= 112 C GDDR6 mem -> 92 C norm -> thermal-only Warm (halves slots, preserves draft_n_max=15!)
        HealthReading r_mem_warm{};
        r_mem_warm.temp_available = true;
        r_mem_warm.max_temp_c     = normalize_amd_hwmon_temp_c(112.0, "mem");
        auto d2 = guard.apply_reading(r_mem_warm, 4u, 15u);
        CHECK(d2.level == ThrottleLevel::Warm);
        CHECK(d2.max_active_slots == 2u);
        CHECK(d2.draft_n_max_cap == 15u);

        // Genuine >= 118 C GDDR6 mem -> 98 C norm -> Critical, draft_n_max=0!
        HealthReading r_mem_crit{};
        r_mem_crit.temp_available = true;
        r_mem_crit.max_temp_c     = normalize_amd_hwmon_temp_c(118.0, "mem");
        auto d3 = guard.apply_reading(r_mem_crit, 4u, 15u);
        CHECK(d3.level == ThrottleLevel::Critical);
        CHECK(d3.draft_n_max_cap == 0u);

        // Hysteresis recovery: 114 C mem (94 C >= 98-5) stays Critical; 112 C (92 C < 93) steps to Warm;
        // 108 C (88 C >= 92-5) stays Warm; 106 C (86 C < 87) recovers to Normal!
        r_mem_crit.max_temp_c = normalize_amd_hwmon_temp_c(114.0, "mem");
        CHECK(guard.apply_reading(r_mem_crit, 4u, 15u).level == ThrottleLevel::Critical);
        r_mem_crit.max_temp_c = normalize_amd_hwmon_temp_c(112.0, "mem");
        CHECK(guard.apply_reading(r_mem_crit, 4u, 15u).level == ThrottleLevel::Warm);
        r_mem_crit.max_temp_c = normalize_amd_hwmon_temp_c(108.0, "mem");
        CHECK(guard.apply_reading(r_mem_crit, 4u, 15u).level == ThrottleLevel::Warm);
        r_mem_crit.max_temp_c = normalize_amd_hwmon_temp_c(106.0, "mem");
        CHECK(guard.apply_reading(r_mem_crit, 4u, 15u).level == ThrottleLevel::Normal);

        // Junction/hotspot (-24 C offset) & edge thresholds with hysteresis
        HealthReading r_junc{};
        r_junc.temp_available = true;
        r_junc.max_temp_c     = normalize_amd_hwmon_temp_c(115.0, "junction");
        CHECK(guard.apply_reading(r_junc, 4u, 15u).level == ThrottleLevel::Normal);
        r_junc.max_temp_c = normalize_amd_hwmon_temp_c(116.0, "junction");
        auto dj_warm = guard.apply_reading(r_junc, 4u, 15u);
        CHECK(dj_warm.level == ThrottleLevel::Warm);
        CHECK(dj_warm.max_active_slots == 2u);
        CHECK(dj_warm.draft_n_max_cap == 15u);
        r_junc.max_temp_c = normalize_amd_hwmon_temp_c(122.0, "hotspot");
        auto dj_crit = guard.apply_reading(r_junc, 4u, 15u);
        CHECK(dj_crit.level == ThrottleLevel::Critical);
        CHECK(dj_crit.draft_n_max_cap == 0u);
        r_junc.max_temp_c = normalize_amd_hwmon_temp_c(110.0, "junction");
        CHECK(guard.apply_reading(r_junc, 4u, 15u).level == ThrottleLevel::Normal);

        // Edge >= 92 C -> Warm, >= 98 C -> Critical, < 87 C -> Normal
        r_junc.max_temp_c = normalize_amd_hwmon_temp_c(92.0, "edge");
        CHECK(guard.apply_reading(r_junc, 4u, 15u).level == ThrottleLevel::Warm);
        r_junc.max_temp_c = normalize_amd_hwmon_temp_c(98.0, "edge");
        CHECK(guard.apply_reading(r_junc, 4u, 15u).level == ThrottleLevel::Critical);
        r_junc.max_temp_c = normalize_amd_hwmon_temp_c(86.0, "edge");
        CHECK(guard.apply_reading(r_junc, 4u, 15u).level == ThrottleLevel::Normal);
    }

    // -----------------------------------------------------------------------
    // 2. BUG-1A Case 1: Windows DXGI WDDM Local Budget (is_wddm_budget = true)
    // -----------------------------------------------------------------------
    {
        auto sensor = std::make_shared<FakeHealthSensor>();
        auto clock  = std::make_shared<TestClock>();
        HealthGuardConfig cfg{};
        cfg.poll_interval_ms = 0u;
        SystemHealthGuard guard(cfg, sensor, clock);

        const uint64_t budget = 15419ULL * kMiB; // Exact RX 9070 XT DXGI Local Budget

        auto make_wddm = [&](double pct) {
            HealthReading r{};
            r.vram_available   = true;
            r.is_wddm_budget   = true;
            r.vram_total_bytes = budget;
            r.vram_used_bytes  = static_cast<uint64_t>(static_cast<double>(budget) * pct);
            return r;
        };

        // 98.5% DENSE_HOST_STREAM (0 MiB WDDM spill) -> strictly Normal, full n_max=15, 0 cooldown!
        auto d985 = guard.apply_reading(make_wddm(0.985), 4u, 15u);
        CHECK(d985.level == ThrottleLevel::Normal);
        CHECK(d985.draft_n_max_cap == 15u);
        CHECK(d985.cooldown_ms == 0u);
        CHECK(d985.last_reading.vram_pressure_ratio == doctest::Approx(0.0));
        CHECK(d985.last_reading.vram_used_bytes > 15100ULL * kMiB);
        CHECK(d985.last_reading.vram_total_bytes == budget);
        CHECK(d985.last_reading.vram_budget_mib == 15419u);

        // 100.0% exact budget boundary -> still Normal!
        auto d100 = guard.apply_reading(make_wddm(1.00), 4u, 15u);
        CHECK(d100.level == ThrottleLevel::Normal);
        CHECK(d100.last_reading.vram_pressure_ratio == doctest::Approx(0.0));

        // 101.5% oversubscription (> 1.01) -> Warm!
        auto d1015 = guard.apply_reading(make_wddm(1.015), 4u, 15u);
        CHECK(d1015.level == ThrottleLevel::Warm);
        CHECK(d1015.draft_n_max_cap == 7u);
        CHECK(d1015.last_reading.vram_pressure_ratio == doctest::Approx(1.015).epsilon(0.002));

        // 103.5% oversubscription (> 1.03) -> Critical!
        auto d1035 = guard.apply_reading(make_wddm(1.035), 4u, 15u);
        CHECK(d1035.level == ThrottleLevel::Critical);
        CHECK(d1035.draft_n_max_cap == 0u);
        CHECK(d1035.cooldown_ms == 25u);

        // Hysteresis: 101.5% stays Critical, 100.5% steps down to Warm (still halved!), <= 100.0% recovers to Normal!
        CHECK(guard.apply_reading(make_wddm(1.015), 4u, 15u).level == ThrottleLevel::Critical);
        auto d1005 = guard.apply_reading(make_wddm(1.005), 4u, 15u);
        CHECK(d1005.level == ThrottleLevel::Warm);
        CHECK(d1005.draft_n_max_cap == 7u);
        auto d_rec = guard.apply_reading(make_wddm(1.00), 4u, 15u);
        CHECK(d_rec.level == ThrottleLevel::Normal);
        CHECK(d_rec.draft_n_max_cap == 15u);
        CHECK(d_rec.last_reading.vram_pressure_ratio == doctest::Approx(0.0));
    }

    // -----------------------------------------------------------------------
    // 3. BUG-1A Case 2: Linux Static VramArena Baseline + External Growth Detection
    // -----------------------------------------------------------------------
    {
        auto sensor = std::make_shared<FakeHealthSensor>();
        auto clock  = std::make_shared<TestClock>();
        HealthGuardConfig cfg{};
        cfg.poll_interval_ms = 0u;
        SystemHealthGuard guard(cfg, sensor, clock);

        const uint64_t total_20g    = 20480ULL * kMiB;
        const uint64_t static_arena = 19948ULL * kMiB; // 97.4% pre-allocated RX 7900 XT

        // capture_baseline_vram_bytes reads sensor (bytes path & MiB fallback & error path)
        sensor->reading = HealthReading{};
        sensor->reading.vram_available   = true;
        sensor->reading.vram_used_bytes  = static_arena;
        sensor->reading.vram_total_bytes = total_20g;
        const uint64_t captured = guard.capture_baseline_vram_bytes(1024ULL * kMiB);
        CHECK(captured == static_arena);
        CHECK(guard.baseline_vram_bytes() == static_arena);

        // At 97.4% static reservation -> strictly Normal, full n_max=15, 0 pressure!
        auto d_base = guard.evaluate(4u, 15u, true);
        CHECK(d_base.level == ThrottleLevel::Normal);
        CHECK(d_base.draft_n_max_cap == 15u);
        CHECK(d_base.last_reading.vram_pressure_ratio == doctest::Approx(0.0));

        // Small +64 MiB runtime fluctuation (<= 128 MiB slack) -> still Normal!
        sensor->reading.vram_used_bytes = static_arena + 64ULL * kMiB;
        CHECK(guard.evaluate(4u, 15u, true).level == ThrottleLevel::Normal);

        // External +200 MiB growth (> 128 MiB slack, ratio ~98.4% >= 97%) -> Critical!
        sensor->reading.vram_used_bytes = static_arena + 200ULL * kMiB;
        auto d_ext = guard.evaluate(4u, 15u, true);
        CHECK(d_ext.level == ThrottleLevel::Critical);
        CHECK(d_ext.draft_n_max_cap == 0u);
        CHECK(d_ext.last_reading.vram_pressure_ratio > 0.98);

        // External process exits -> drops back to static baseline -> recovers cleanly to Normal!
        sensor->reading.vram_used_bytes = static_arena;
        auto d_back = guard.evaluate(4u, 15u, true);
        CHECK(d_back.level == ThrottleLevel::Normal);
        CHECK(d_back.draft_n_max_cap == 15u);

        // MiB-only capture fallback & zero-bytes-with-MiB ratio derivation
        sensor->reading = HealthReading{};
        sensor->reading.vram_available  = true;
        sensor->reading.vram_used_mib   = 18800u; // ~91.8%
        sensor->reading.vram_budget_mib = 20480u;
        CHECK(guard.capture_baseline_vram_bytes(0u) == 18800ULL * kMiB);
        sensor->reading.vram_used_mib   = 19200u; // +400 MiB > 128 MiB slack, 93.75% >= 92% -> VRAM Warm!
        auto d_vram_warm = guard.evaluate(4u, 15u, true);
        CHECK(d_vram_warm.level == ThrottleLevel::Warm);
        CHECK(d_vram_warm.draft_n_max_cap == 7u);

        // Sensor error during capture preserves min_baseline_bytes cleanly
        sensor->fail_next = true;
        CHECK(guard.capture_baseline_vram_bytes(512ULL * kMiB) == 512ULL * kMiB);
        sensor->fail_next = false;

        // Reset baseline to 0 (unload_model) -> reverts to Case 3 raw thresholds
        guard.set_baseline_vram_bytes(0u);
        CHECK(guard.baseline_vram_bytes() == 0u);
        sensor->reading = HealthReading{};
        sensor->reading.vram_available   = true;
        sensor->reading.vram_used_bytes  = static_arena;
        sensor->reading.vram_total_bytes = total_20g;
        CHECK(guard.evaluate(4u, 15u, true).level == ThrottleLevel::Critical);
    }

    // -----------------------------------------------------------------------
    // 4. BUG-3 Zone 1: RuntimeConfigStore enable_prompt_cache & Protocol cache_prompt parsing
    // -----------------------------------------------------------------------
    {
        RuntimeConfigStore store;
        store.set_dev_reconfigure_enabled(true);
        CHECK(store.snapshot().enable_prompt_cache == true);
        CHECK(store.to_json()["enable_prompt_cache"] == true);

        CHECK_FALSE(store.apply_json({{"enable_prompt_cache", "yes"}}).ok());
        REQUIRE(store.apply_json({{"enable_prompt_cache", false}}).ok());
        CHECK(store.snapshot().enable_prompt_cache == false);
        CHECK(store.to_json()["enable_prompt_cache"] == false);
        REQUIRE(store.apply_json({{"enable_prompt_cache", true}}).ok());
        CHECK(store.snapshot().enable_prompt_cache == true);

        const RuntimeConfigSnapshot defs = store.snapshot();
        auto r_cmpl = parse_openai_completions_request(
            {{"prompt", "hi"}, {"cache_prompt", false}}, defs, "m");
        REQUIRE(r_cmpl.ok());
        CHECK(r_cmpl.value().cache_prompt == false);

        auto r_chat = parse_openai_chat_request(
            {{"messages", {{{"role", "user"}, {"content", "hi"}}}}, {"cache_prompt", false}}, defs, "m");
        REQUIRE(r_chat.ok());
        CHECK(r_chat.value().cache_prompt == false);

        auto r_anth = parse_anthropic_messages_request(
            {{"messages", {{{"role", "user"}, {"content", "hi"}}}}, {"cache_prompt", false}}, defs, "m");
        REQUIRE(r_anth.ok());
        CHECK(r_anth.value().cache_prompt == false);

        auto r_resp = parse_openai_responses_request(
            {{"input", "hi"}, {"cache_prompt", false}}, defs, "m");
        REQUIRE(r_resp.ok());
        CHECK(r_resp.value().cache_prompt == false);

        auto r_null = parse_openai_completions_request(
            {{"prompt", "hi"}, {"cache_prompt", nullptr}}, defs, "m");
        REQUIRE(r_null.ok());
        CHECK(r_null.value().cache_prompt == true);

        CHECK_FALSE(parse_openai_completions_request(
            {{"prompt", "hi"}, {"cache_prompt", "nope"}}, defs, "m").ok());
    }
}

TEST_CASE("M2 Audit E4: Dual-slot RX 7900 XT junction -24 C offset, thermal-only Warm preserves draft_n_max & VRAM Warm isolation") {
    auto sensor = std::make_shared<FakeHealthSensor>();
    auto clock  = std::make_shared<TestClock>();
    HealthGuardConfig cfg{};
    cfg.poll_interval_ms = 0u;
    SystemHealthGuard guard(cfg, sensor, clock);

    auto make_junc_reading = [](double raw_junc_c, double vram_ratio) {
        HealthReading r{};
        r.temp_available      = true;
        r.max_temp_c          = normalize_amd_hwmon_temp_c(raw_junc_c, "junction");
        r.vram_available      = true;
        r.vram_pressure_ratio = vram_ratio;
        return r;
    };

    // 1. CT 121 dual-slot RX 7900 XT sustained boost (112-113 C raw junction -> 88-89 C norm):
    //    must stay strictly Normal with full draft_n_max_cap == 15!
    auto d112 = guard.apply_reading(make_junc_reading(112.0, 0.50), 4u, 15u);
    CHECK(d112.level == ThrottleLevel::Normal);
    CHECK(d112.max_active_slots == 4u);
    CHECK(d112.draft_n_max_cap == 15u);
    CHECK(d112.cooldown_ms == 0u);

    auto d113 = guard.apply_reading(make_junc_reading(113.0, 0.50), 4u, 15u);
    CHECK(d113.level == ThrottleLevel::Normal);
    CHECK(d113.max_active_slots == 4u);
    CHECK(d113.draft_n_max_cap == 15u);

    // 2. 116 C raw junction (92 C norm) -> thermal-only Warm: halves slots (4 -> 2), preserves draft_n_max_cap == 15!
    auto d116 = guard.apply_reading(make_junc_reading(116.0, 0.50), 4u, 15u);
    CHECK(d116.level == ThrottleLevel::Warm);
    CHECK(d116.max_active_slots == 2u);
    CHECK(d116.draft_n_max_cap == 15u);
    CHECK(d116.cooldown_ms == 0u);

    // Thermal-only Warm with non-cool VRAM below soft (0.87) still does NOT halve draft_n_max_cap!
    auto d116_mid_vram = guard.apply_reading(make_junc_reading(116.0, 0.87), 4u, 15u);
    CHECK(d116_mid_vram.level == ThrottleLevel::Warm);
    CHECK(d116_mid_vram.max_active_slots == 2u);
    CHECK(d116_mid_vram.draft_n_max_cap == 15u);

    // 3. 122 C raw junction (98 C norm) -> Critical: 1 slot, draft_n_max_cap == 0, cooldown_ms == 25!
    auto d122 = guard.apply_reading(make_junc_reading(122.0, 0.50), 4u, 15u);
    CHECK(d122.level == ThrottleLevel::Critical);
    CHECK(d122.max_active_slots == 1u);
    CHECK(d122.draft_n_max_cap == 0u);
    CHECK(d122.cooldown_ms == 25u);

    // 4. Step down from Critical to 116 C (92 C < 93 C) -> thermal-only Warm restores draft_n_max_cap == 15!
    auto d_step = guard.apply_reading(make_junc_reading(116.0, 0.50), 4u, 15u);
    CHECK(d_step.level == ThrottleLevel::Warm);
    CHECK(d_step.max_active_slots == 2u);
    CHECK(d_step.draft_n_max_cap == 15u);

    // 5. Cool below 111 C (110 C -> 86 C < 87 C) -> recovers to Normal!
    auto d110 = guard.apply_reading(make_junc_reading(110.0, 0.50), 4u, 15u);
    CHECK(d110.level == ThrottleLevel::Normal);
    CHECK(d110.max_active_slots == 4u);
    CHECK(d110.draft_n_max_cap == 15u);

    // 6. Combined VRAM + thermal Warm -> halves draft_n_max_cap to 7;
    //    when VRAM cools (< 0.85) while still thermal Warm (116 C), draft_n_max_cap restores to 15!
    auto d_both = guard.apply_reading(make_junc_reading(116.0, 0.93), 4u, 15u);
    CHECK(d_both.level == ThrottleLevel::Warm);
    CHECK(d_both.max_active_slots == 2u);
    CHECK(d_both.draft_n_max_cap == 7u);

    auto d_vram_cooled = guard.apply_reading(make_junc_reading(116.0, 0.80), 4u, 15u);
    CHECK(d_vram_cooled.level == ThrottleLevel::Warm);
    CHECK(d_vram_cooled.max_active_slots == 2u);
    CHECK(d_vram_cooled.draft_n_max_cap == 15u);

    // 7. Disabling guard while vram_warm_active_ is true clears it cleanly so subsequent thermal-only Warm keeps 15
    (void)guard.apply_reading(make_junc_reading(116.0, 0.93), 4u, 15u);
    HealthGuardConfig dis = cfg;
    dis.enabled = false;
    guard.update_config(dis);
    guard.update_config(cfg);
    auto d_after_reenable = guard.apply_reading(make_junc_reading(116.0, 0.87), 4u, 15u);
    CHECK(d_after_reenable.level == ThrottleLevel::Warm);
    CHECK(d_after_reenable.draft_n_max_cap == 15u);
}

// ===========================================================================
// 2. ApiKeyStore Priority Lanes, Metadata Parsing & Sliding-Window Quotas
// ===========================================================================
TEST_CASE("WP1B.3 Zone 1: ApiKeyStore priority parsing, backwards compatibility & sliding-window quotas") {
    CHECK(api_key_priority_name(ApiKeyPriority::Low) == "low");
    CHECK(api_key_priority_name(ApiKeyPriority::Normal) == "normal");
    CHECK(api_key_priority_name(ApiKeyPriority::High) == "high");
    CHECK(api_key_priority_name(static_cast<ApiKeyPriority>(99)) == "normal");

    CHECK(parse_api_key_priority("low") == ApiKeyPriority::Low);
    CHECK(parse_api_key_priority("0") == ApiKeyPriority::Low);
    CHECK(parse_api_key_priority("NORMAL") == ApiKeyPriority::Normal);
    CHECK(parse_api_key_priority("default") == ApiKeyPriority::Normal);
    CHECK(parse_api_key_priority("1") == ApiKeyPriority::Normal);
    CHECK(parse_api_key_priority("High") == ApiKeyPriority::High);
    CHECK(parse_api_key_priority("2") == ApiKeyPriority::High);
    CHECK_FALSE(parse_api_key_priority("urgent").has_value());

    // 1. Parse backwards-compatible lines + inline quota metadata + malformed metadata safety
    const std::string key_text =
        "# Valinor Managed API Keys\n"
        "# Launcher User priority=high max_concurrent=3\n"
        "sk-launcher-1\n"
        "sk-agent-1 # hermes priority=high max_concurrent=4 rpm=120 tpm=250000\n"
        "sk-batch-1 # batch job priority=low max_concurrent=2 rpm=30 tpm=50000\n"
        "legacy:sk-legacy-1 # priority=normal rpm=abc tpm=99999999999999999999999999 max_concurrent=2 priority=bogus unknown=1\n"
        "  # only comment\n"
        "\n"
        "sk-bare\n";

    const auto parsed = parse_api_key_file_text(key_text);
    REQUIRE(parsed.size() == 5u);

    CHECK(parsed[0].name == "Launcher User");
    CHECK(parsed[0].key == "sk-launcher-1");
    CHECK(parsed[0].quota.priority == ApiKeyPriority::High);
    CHECK(parsed[0].quota.max_concurrent == 3u);

    CHECK(parsed[1].name == "hermes");
    CHECK(parsed[1].key == "sk-agent-1");
    CHECK(parsed[1].quota.priority == ApiKeyPriority::High);
    CHECK(parsed[1].quota.max_concurrent == 4u);
    CHECK(parsed[1].quota.rpm == 120u);
    CHECK(parsed[1].quota.tpm == 250000u);

    CHECK(parsed[2].name == "batch job");
    CHECK(parsed[2].key == "sk-batch-1");
    CHECK(parsed[2].quota.priority == ApiKeyPriority::Low);
    CHECK(parsed[2].quota.max_concurrent == 2u);
    CHECK(parsed[2].quota.rpm == 30u);
    CHECK(parsed[2].quota.tpm == 50000u);

    CHECK(parsed[3].name == "legacy");
    CHECK(parsed[3].key == "sk-legacy-1");
    CHECK(parsed[3].quota.priority == ApiKeyPriority::Normal);
    CHECK(parsed[3].quota.max_concurrent == 2u);
    CHECK(parsed[3].quota.rpm == 0u); // "abc" ignored
    CHECK(parsed[3].quota.tpm == 0u); // u64 overflow ignored

    CHECK(parsed[4].name == "key_1");
    CHECK(parsed[4].key == "sk-bare");
    CHECK(parsed[4].quota.priority == ApiKeyPriority::Normal);

    // 2. Sliding-window quota enforcement via injectable TestClock
    TestClock clk;
    ApiKeyStore store(nullptr, &clk);

    // Unlimited quota -> immediate pass
    CHECK(store.try_acquire_request("open", ApiKeyQuota{}, 500u).allowed);

    // release_request on unknown key -> safe no-op
    store.release_request("never_acquired", 10u, 5u);

    ApiKeyQuota q{};
    q.priority       = ApiKeyPriority::High;
    q.max_concurrent = 2u;
    q.rpm            = 3u;
    q.tpm            = 100u;

    // Acquire 1st & 2nd concurrent requests
    CHECK(store.try_acquire_request("hermes", q, 30u).allowed);
    clk.advance_sec(5);
    CHECK(store.try_acquire_request("hermes", q, 30u).allowed);

    // 3rd simultaneous request -> blocked by max_concurrent!
    auto r_conc = store.try_acquire_request("hermes", q, 10u);
    CHECK_FALSE(r_conc.allowed);
    CHECK(r_conc.retry_after_sec >= 1u);
    CHECK(r_conc.reason.find("max_concurrent") != std::string::npos);
    CHECK(store.quota_rejections_total() == 1u);

    // Release 1st request (actual 40 tokens, reserved 30) -> allows 3rd request within rpm=3 & tpm=100
    store.release_request("hermes", 40u, 30u);
    clk.advance_sec(5);
    CHECK(store.try_acquire_request("hermes", q, 20u).allowed);

    // Release 2nd & 3rd (actual 20 + 20 = 40 -> total window 80 tokens)
    store.release_request("hermes", 20u, 30u);
    store.release_request("hermes", 20u, 20u);

    // 4th request within 60s -> blocked by rpm=3!
    auto r_rpm = store.try_acquire_request("hermes", q, 5u);
    CHECK_FALSE(r_rpm.allowed);
    CHECK(r_rpm.retry_after_sec >= 1u);
    CHECK(r_rpm.retry_after_sec <= 60u);
    CHECK(r_rpm.reason.find("rpm") != std::string::npos);
    CHECK(store.quota_rejections_total() == 2u);

    // Advance 52s (t=62s, cutoff=2s) -> oldest req at t=0 expired, so rpm has room,
    // BUT window_tokens=80 (recorded at t=5s and t=10s) + estimated 30 > tpm=100 -> blocked by tpm!
    clk.advance_sec(52);
    auto r_tpm = store.try_acquire_request("hermes", q, 30u);
    CHECK_FALSE(r_tpm.allowed);
    CHECK(r_tpm.retry_after_sec >= 1u);
    CHECK(r_tpm.reason.find("tpm") != std::string::npos);
    CHECK(store.quota_rejections_total() == 3u);

    // Test tpm rejection when token_events is empty (in_flight_tokens alone hits tpm)
    ApiKeyQuota q_inflight{};
    q_inflight.tpm = 50u;
    CHECK(store.try_acquire_request("burst", q_inflight, 50u).allowed);
    auto r_tpm_if = store.try_acquire_request("burst", q_inflight, 10u);
    CHECK_FALSE(r_tpm_if.allowed);
    CHECK(r_tpm_if.retry_after_sec == 1u);
    store.release_request("burst", 0u, 999u); // Clamps in_flight_tokens to 0 safely

    // Advance 15s -> all token events at t=5..10s expire -> request succeeds again!
    clk.advance_sec(15);
    CHECK(store.try_acquire_request("hermes", q, 30u).allowed);
    store.release_request("hermes", 10u, 30u);
    // Double release does not underflow active_requests
    store.release_request("hermes", 0u, 0u);
}

// ===========================================================================
// 3. Concurrency-Adaptive Speculative n_max & Priority-Lane Queue Aging
// ===========================================================================
TEST_CASE("WP1B.3 Zone 1: compute_adaptive_draft_n_max & select_next_queued_job_index") {
    // Default curve: S=0 -> 0, S=1 -> 15, S>=2 -> 0 (pure batched decode)
    CHECK(compute_adaptive_draft_n_max(0u, 1u, 15u) == 0u);
    CHECK(compute_adaptive_draft_n_max(15u, 0u, 15u) == 0u);
    CHECK(compute_adaptive_draft_n_max(15u, 1u, 15u) == 15u);
    CHECK(compute_adaptive_draft_n_max(15u, 1u, 7u) == 7u);
    CHECK(compute_adaptive_draft_n_max(15u, 1u, 0u) == 0u);
    CHECK(compute_adaptive_draft_n_max(15u, 2u, 15u) == 0u);
    CHECK(compute_adaptive_draft_n_max(15u, 4u, 15u) == 0u);
    CHECK(compute_adaptive_draft_n_max(15u, 32u, 15u) == 0u);

    // Custom curve with S=2 reduced drafting and S>=3 light drafting
    AdaptiveDraftCurve custom{15u, 7u, 3u};
    CHECK(compute_adaptive_draft_n_max(12u, 1u, 15u, custom) == 12u);
    CHECK(compute_adaptive_draft_n_max(12u, 2u, 15u, custom) == 7u);
    CHECK(compute_adaptive_draft_n_max(12u, 2u, 4u, custom) == 4u);
    CHECK(compute_adaptive_draft_n_max(12u, 3u, 15u, custom) == 3u);
    CHECK(compute_adaptive_draft_n_max(12u, 8u, 2u, custom) == 2u);

    // Queue selection: empty, priority ordering, FIFO tie-breaking & anti-starvation aging
    CHECK(select_next_queued_job_index({}, 1000LL) == 0u);

    const int64_t t0 = 10'000'000'000LL;
    const std::vector<QueueCandidateInfo> cands = {
        {ApiKeyPriority::Low,    t0},
        {ApiKeyPriority::Normal, t0 + 1'000'000'000LL},
        {ApiKeyPriority::High,   t0 + 2'000'000'000LL},
        {ApiKeyPriority::High,   t0 + 3'000'000'000LL},
    };
    // At t0 + 3s (aging=5s): High (idx 2, earlier than idx 3) wins!
    CHECK(select_next_queued_job_index(cands, t0 + 3'000'000'000LL, 5'000'000'000LL) == 2u);

    // With aging_step_ns == 0 (aging disabled): High still wins even much later
    CHECK(select_next_queued_job_index(cands, t0 + 100'000'000'000LL, 0LL) == 2u);

    // At t0 + 16s (aging=5s): Low waited 16s (+3 boost -> eff 3), Normal waited 15s (+3 -> eff 4),
    // High waited 14s (+2 -> eff 4) -> Normal (idx 1) has earlier enqueue than High (idx 2) so Normal wins!
    CHECK(select_next_queued_job_index(cands, t0 + 16'000'000'000LL, 5'000'000'000LL) == 1u);

    // Fresh High vs aged Low (waited 15s -> +3 boost = eff 3 > fresh High eff 2) -> Low wins!
    const std::vector<QueueCandidateInfo> starve = {
        {ApiKeyPriority::Low,  t0},
        {ApiKeyPriority::High, t0 + 15'000'000'000LL},
    };
    CHECK(select_next_queued_job_index(starve, t0 + 15'000'000'000LL, 5'000'000'000LL) == 0u);

    // Clock skew (now < enqueue) handled safely without underflow
    CHECK(select_next_queued_job_index(starve, t0 - 1'000'000'000LL, 5'000'000'000LL) == 1u);
}

// ===========================================================================
// 4. Refcounted Multi-Slot (S=32) PagedKvManager + RadixPrefixTree + Mid-Block CoW
// ===========================================================================
TEST_CASE("WP1B.3 Zone 1: 32 simultaneous refcounted slots, fork_seq, mid-block Full+SWA CoW & OOM rollback") {
    // A) 32 simultaneous sequences sharing prefix blocks + safe partial release
    {
        auto mgr_res = PagedKvManager::create(make_multi_slot_kv_cfg(96u, 160u));
        REQUIRE(mgr_res.ok());
        auto& mgr = mgr_res.value();

        RadixPrefixTree radix(&mgr);
        mgr.set_full_block_evict_callback([&](int32_t blk) { radix.on_block_evicted(blk); });

        // Populate 2 shared prefix blocks (32 tokens) via seq 100, insert into radix, then free seq 100
        std::vector<int32_t> prefix(32u);
        std::iota(prefix.begin(), prefix.end(), 10);
        auto a0 = mgr.allocate_slots(100u, 32u);
        REQUIRE(a0.ok());
        REQUIRE(radix.insert_prefix(prefix, a0.value().full_block_table, a0.value().swa_block_table).ok());
        REQUIRE(mgr.free_seq(100u).ok());
        CHECK(mgr.reclaimable_full_blocks() == 96u); // All 96 blocks free or unreferenced-cached!

        // Attach 32 simultaneous slots (seq_id 0..31) to the SAME shared prefix blocks!
        for (uint32_t s = 0u; s < 32u; ++s) {
            auto m = radix.match_prefix(prefix);
            REQUIRE(m.matched_tokens == 32u);
            REQUIRE(mgr.attach_prefix(s, m.matched_tokens, m.full_block_ids, m.swa_block_ids, m.swa_start_logical_blk).ok());
            // Each slot allocates 1 private decode token -> distinct physical tail block
            auto d = mgr.allocate_slots(s, 1u);
            REQUIRE(d.ok());
            CHECK(d.value().cow_copies.empty()); // Exact block boundary (32 % 16 == 0) -> no partial CoW needed
        }
        CHECK(mgr.stats().active_sequences == 32u);
        CHECK(mgr.check_invariants());
        CHECK(mgr.block_ref_count(a0.value().full_block_table[0]) == 32u);

        // Free first 16 slots -> remaining 16 slots STILL have refcount == 16 and intact tables!
        for (uint32_t s = 0u; s < 16u; ++s) {
            REQUIRE(mgr.free_seq(s).ok());
        }
        CHECK(mgr.stats().active_sequences == 16u);
        CHECK(mgr.block_ref_count(a0.value().full_block_table[0]) == 16u);
        CHECK(mgr.check_invariants());

        for (uint32_t s = 16u; s < 32u; ++s) {
            REQUIRE(mgr.free_seq(s).ok());
        }
        CHECK(mgr.stats().active_sequences == 0u);
        CHECK(mgr.reclaimable_full_blocks() == 96u);
        CHECK(mgr.reclaimable_swa_blocks() == 160u);
        CHECK(mgr.check_invariants());
    }

    // B) fork_seq & mid-block Copy-on-Write for BOTH Full and SWA partial tail blocks
    {
        auto mgr_res = PagedKvManager::create(make_multi_slot_kv_cfg(16u, 16u));
        REQUIRE(mgr_res.ok());
        auto& mgr = mgr_res.value();

        // Error checks on fork_seq
        CHECK_FALSE(mgr.fork_seq(999u, 1u).ok()); // missing src

        // seq 0 has 20 tokens (1 full block + 4 tokens in partial tail block 1)
        auto a0 = mgr.allocate_slots(0u, 20u);
        REQUIRE(a0.ok());
        const int32_t orig_full_tail = mgr.full_block_table(0u)[1];
        const int32_t orig_swa_tail  = mgr.swa_block_table(0u)[1];

        // Fork seq 0 -> seq 1 (shares blocks via refcount=2!)
        REQUIRE(mgr.fork_seq(0u, 1u).ok());
        CHECK_FALSE(mgr.fork_seq(0u, 1u).ok()); // duplicate dst
        CHECK(mgr.seq_len(1u) == 20u);
        CHECK(mgr.block_ref_count(orig_full_tail) == 2u);
        CHECK(mgr.swa_block_ref_count(orig_swa_tail) == 2u);

        // seq 1 appends 1 token inside partial tail block (pos 20, offset 4) -> MUST trigger Full + SWA CoW!
        auto cow_alloc = mgr.allocate_slots(1u, 1u);
        REQUIRE(cow_alloc.ok());
        REQUIRE(cow_alloc.value().cow_copies.size() == 2u);

        bool saw_full_cow = false;
        bool saw_swa_cow  = false;
        for (const auto& op : cow_alloc.value().cow_copies) {
            CHECK(op.valid_tokens == 4u);
            if (!op.is_swa) {
                saw_full_cow = true;
                CHECK(op.src_block == orig_full_tail);
                CHECK(op.dst_block != orig_full_tail);
                CHECK(mgr.full_block_table(1u)[1] == op.dst_block);
            } else {
                saw_swa_cow = true;
                CHECK(op.src_block == orig_swa_tail);
                CHECK(op.dst_block != orig_swa_tail);
                CHECK(mgr.swa_block_table(1u)[1] == op.dst_block);
            }
        }
        CHECK(saw_full_cow);
        CHECK(saw_swa_cow);
        // seq 0's blocks MUST remain completely untouched with refcount=1!
        CHECK(mgr.full_block_table(0u)[1] == orig_full_tail);
        CHECK(mgr.swa_block_table(0u)[1] == orig_swa_tail);
        CHECK(mgr.block_ref_count(orig_full_tail) == 1u);
        CHECK(mgr.swa_block_ref_count(orig_swa_tail) == 1u);
        CHECK(mgr.check_invariants());
    }

    // C) Mid-block CoW OOM rollback (Full OOM & SWA OOM) leaves zero leaked refcounts!
    {
        // Exhaust Full pool (only 2 full blocks total -> seq 0 uses both, fork -> seq 1 CoW must fail cleanly!)
        auto mgr_f = PagedKvManager::create(make_multi_slot_kv_cfg(2u, 16u));
        REQUIRE(mgr_f.ok());
        REQUIRE(mgr_f.value().allocate_slots(0u, 20u).ok());
        REQUIRE(mgr_f.value().fork_seq(0u, 1u).ok());
        CHECK_FALSE(mgr_f.value().allocate_slots(1u, 1u).ok());
        CHECK(mgr_f.value().seq_len(1u) == 20u);
        CHECK(mgr_f.value().check_invariants());

        // Exhaust SWA pool (swa_ring_blocks=4 -> seq 0 uses all 4 SWA blocks with 52 tokens = 3*16 + 4 tail;
        // fork -> seq 1 CoW triggers Full CoW then fails SWA CoW & rolls back Full CoW with zero leaks!)
        auto mgr_s = PagedKvManager::create(make_multi_slot_kv_cfg(16u, 4u));
        REQUIRE(mgr_s.ok());
        REQUIRE(mgr_s.value().allocate_slots(0u, 52u).ok());
        REQUIRE(mgr_s.value().fork_seq(0u, 1u).ok());
        CHECK_FALSE(mgr_s.value().allocate_slots(1u, 1u).ok());
        CHECK(mgr_s.value().seq_len(1u) == 52u);
        CHECK(mgr_s.value().check_invariants());
    }
}

// ===========================================================================
// 5. Batched Attention Helpers, BatchDecodeMailbox, Autopilot, Base Runner & Metrics
// ===========================================================================
TEST_CASE("WP1B.3 Zone 1: Batched FA2 split helpers, BatchDecodeMailbox, Autopilot -np & Prometheus/Snapshot") {
    // A) select_paged_attention_batched_splits & scratch size
    CHECK(select_paged_attention_batched_splits(0u, 32u, 128u, 1024u) == 1u);
    CHECK(select_paged_attention_batched_splits(4u, 0u, 128u, 1024u) == 1u);
    CHECK(select_paged_attention_batched_splits(4u, 32u, 128u, 128u) == 1u);
    CHECK(select_paged_attention_batched_splits(1u, 16u, 128u, 8192u) > 1u);
    CHECK(select_paged_attention_batched_splits(8u, 16u, 128u, 4096u, 2u) == 2u);
    CHECK(select_paged_attention_batched_splits(16u, 32u, 128u, 4096u) >= 1u);

    CHECK(paged_attention_batched_required_scratch_bytes(8u, 16u, 128u, 64u, 1u) == 0u);
    CHECK(paged_attention_batched_required_scratch_bytes(0u, 16u, 128u, 1024u, 4u) == 0u);
    CHECK(paged_attention_batched_required_scratch_bytes(8u, 16u, 128u, 1024u, 4u) > 0u);

    // B) BatchDecodeMailbox & BatchStepParams POD + wait helper
    static_assert(std::is_trivially_copyable_v<BatchDecodeMailbox>);
    static_assert(std::is_trivially_copyable_v<BatchStepParams>);
    BatchDecodeMailbox mb{};
    mb.completed_seq     = 5u;
    mb.batch_size        = 2u;
    mb.sampled_tokens[0] = 42;
    mb.sampled_tokens[1] = 99;
    CHECK(batch_mailbox_wait_for_seq(&mb, 5u, std::chrono::milliseconds(5)).ok());
    CHECK_FALSE(batch_mailbox_wait_for_seq(nullptr, 1u, std::chrono::milliseconds(1)).ok());
    CHECK_FALSE(batch_mailbox_wait_for_seq(&mb, 99u, std::chrono::milliseconds(2)).ok());

    // C) Autopilot parallel_slots clamping [1..32] & Muse SWA scaling
    {
        AutopilotInput in{};
        in.hw.probed        = true;
        in.hw.cpu_cores     = 16;
        in.hw.ram_total_mib = 65536u;
        in.hw.ram_avail_mib = 58000u;
        GpuDeviceInfo g{};
        g.device_index       = 0;
        g.rocm_ordinal       = 0;
        g.gfx_target_version = 110000;
        g.arch               = classify_gfx_version(110000);
        g.vram_total_mib     = 20480u;
        g.vram_used_mib      = 256u;
        g.vram_free_mib      = 20224u;
        g.render_accessible  = true;
        g.is_discrete        = true;
        g.is_free            = true;
        in.hw.gpus.push_back(g);

        in.model.architecture          = "muse-glimmer";
        in.model.block_count           = 52u;
        in.model.head_count            = 32u;
        in.model.head_count_kv         = 2u;
        in.model.context_length        = 262144u;
        in.model.dense_bytes           = 14900ULL * 1024ULL * 1024ULL;
        in.model.total_tensor_bytes    = in.model.dense_bytes;
        in.model.dominant_weight_quant = GgufQuantType::Q4_K;

        in.overrides.parallel_slots = 0u; // Clamped to 1
        auto p1 = plan_autopilot(in);
        REQUIRE(p1.supported);
        CHECK(p1.parallel_slots == 1u);

        in.overrides.parallel_slots = 8u;
        auto p8 = plan_autopilot(in);
        REQUIRE(p8.supported);
        CHECK(p8.parallel_slots == 8u);

        in.overrides.parallel_slots = 99u; // Clamped to 32
        auto p32 = plan_autopilot(in);
        REQUIRE(p32.supported);
        CHECK(p32.parallel_slots == 32u);
    }

    // D) IModelRunner default decode_batch & prefill_slice fallbacks
    {
        MinimalBaseRunner base;
        BatchDecodeRequest empty_req{};
        auto er = base.decode_batch(empty_req);
        REQUIRE(er.ok());
        CHECK(er.value().next_tokens.empty());

        std::vector<BatchDecodeItem> items;
        BatchDecodeItem it1{};
        it1.seq_id = 1u; it1.token_id = 5;
        BatchDecodeItem it2{};
        it2.seq_id = 2u; it2.token_id = 6;
        items.push_back(it1);
        items.push_back(it2);
        BatchDecodeRequest breq{items};
        auto br = base.decode_batch(breq);
        REQUIRE(br.ok());
        REQUIRE(br.value().next_tokens.size() == 2u);
        CHECK(br.value().next_tokens[0] == 11);
        CHECK(br.value().next_tokens[1] == 12);

        base.fail_decode = true;
        CHECK_FALSE(base.decode_batch(breq).ok());

        PrefillSliceRequest sreq{};
        const std::array<int32_t, 4> toks = {1, 2, 3, 4};
        sreq.seq_id             = 0u;
        sreq.full_prompt_tokens = toks;
        sreq.cursor             = 0u;
        sreq.max_slice_tokens   = 4u;
        auto sr = base.prefill_slice(sreq);
        REQUIRE(sr.ok());
        CHECK(sr.value().completed);
        CHECK(sr.value().next_token == 7);

        base.fail_prefill = true;
        CHECK_FALSE(base.prefill_slice(sreq).ok());
    }

    // E) Prometheus /metrics & /api/snapshot WP 1B.3 fields
    {
        ServerMetricsSnapshot m{};
        m.model_id                     = "Muse-30B";
        m.architecture                 = "muse-glimmer";
        m.world_size                   = 2u;
        m.active_slots                 = 6u;
        m.queued_requests              = 3u;
        m.active_draft_n_max           = 0u;
        m.batched_decode_steps_total   = 42u;
        m.prefill_interleaves_total    = 5u;
        m.thermal_throttle_active      = true;
        m.thermal_throttle_level       = ThrottleLevel::Warm;
        m.max_temp_c                   = 89.5;
        m.temp_available               = true;
        m.vram_pressure_ratio          = 0.78;
        m.vram_pressure_available      = true;
        m.quota_rejections_total       = 4u;

        const std::string prom = format_prometheus_metrics(m);
        CHECK(prom.find("valinor_active_slots 6") != std::string::npos);
        CHECK(prom.find("valinor_queued_requests 3") != std::string::npos);
        CHECK(prom.find("valinor_active_draft_n_max 0") != std::string::npos);
        CHECK(prom.find("valinor_batched_decode_steps_total 42") != std::string::npos);
        CHECK(prom.find("valinor_prefill_interleaves_total 5") != std::string::npos);
        CHECK(prom.find("valinor_thermal_throttle_active 1") != std::string::npos);
        CHECK(prom.find("valinor_vram_pressure_ratio 0.78") != std::string::npos);
        CHECK(prom.find("valinor_quota_rejections_total 4") != std::string::npos);

        const auto snap = format_snapshot_json(m);
        CHECK(snap["active_slots"].is_array());
        CHECK(snap["active_slot_count"] == 6u);
        CHECK(snap["queued_requests"] == 3u);
        CHECK(snap["active_draft_n_max"] == 0u);
        CHECK(snap["batched_decode_steps_total"] == 42u);
        CHECK(snap["prefill_interleaves_total"] == 5u);
        CHECK(snap["throttle_state"] == "warm");
        CHECK(snap["thermal_throttle_active"] == true);
        CHECK(snap["quota_rejections_total"] == 4u);
    }
}
