#include <doctest.h>

#include "valinor/core/fault_injector.hpp"
#include "valinor/core/health_guard.hpp"
#include "valinor/core/hw_probe.hpp"

#include <chrono>
#include <unordered_map>

using namespace valinor::core;

namespace {

class StubEnv final : public IEnvProvider {
public:
    std::unordered_map<std::string, std::string> vars;
    std::optional<std::string> get(std::string_view name) const override {
        auto it = vars.find(std::string(name));
        return it == vars.end() ? std::nullopt : std::optional<std::string>(it->second);
    }
};

} // namespace

TEST_CASE("AMD PCI ID, marketing-name, bandwidth, and arch classification across RDNA2/3/3.5/4") {
    CHECK(classify_amd_pci_device(0x7550, "") == 120001);
    CHECK(classify_amd_pci_device(0x7590, "") == 120000);
    CHECK(classify_amd_pci_device(0x744C, "") == 110000);
    CHECK(classify_amd_pci_device(0x747E, "") == 110001);
    CHECK(classify_amd_pci_device(0x7480, "") == 110002);
    CHECK(classify_amd_pci_device(0x1586, "") == 110501);
    CHECK(classify_amd_pci_device(0x73BF, "") == 100300);
    CHECK(classify_amd_pci_device(0x73DF, "") == 100301);
    CHECK(classify_amd_pci_device(0x73EF, "") == 100302);
    CHECK(classify_amd_pci_device(0x164E, "") == 100306);

    CHECK(classify_amd_pci_device(0, "AMD Radeon RX 9070 XT") == 120001);
    CHECK(classify_amd_pci_device(0, "AMD Radeon AI PRO R9700") == 120001);
    CHECK(classify_amd_pci_device(0, "AMD Radeon RX 9060 XT") == 120000);
    CHECK(classify_amd_pci_device(0, "AMD Radeon RX 7900 XTX") == 110000);
    CHECK(classify_amd_pci_device(0, "AMD Radeon RX 7800 XT") == 110001);
    CHECK(classify_amd_pci_device(0, "AMD Radeon RX 7600") == 110002);
    CHECK(classify_amd_pci_device(0, "AMD Radeon 8060S Graphics") == 110501);
    CHECK(classify_amd_pci_device(0, "AMD Radeon RX 6800 XT") == 100300);
    CHECK(classify_amd_pci_device(0, "AMD Radeon RX 6750 XT") == 100301);
    CHECK(classify_amd_pci_device(0, "AMD Radeon RX 6650 XT") == 100302);
    CHECK(classify_amd_pci_device(0, "AMD Radeon(TM) 610M") == 100306);
    CHECK(classify_amd_pci_device(0, "Unknown Adapter") == 0);

    CHECK(classify_gfx_version(120001) == GpuArch::Gfx12);
    CHECK(classify_gfx_version(110000) == GpuArch::Gfx11);
    CHECK(classify_gfx_version(110501) == GpuArch::Gfx11);
    CHECK(is_unified_gfx_version(110501));
    CHECK_FALSE(is_unified_gfx_version(110000));
    CHECK(classify_gfx_version(100300) == GpuArch::Gfx103);
    CHECK(classify_gfx_version(90000) == GpuArch::Unknown);

    CHECK(is_m1_supported_gpu_arch(GpuArch::Gfx11));
    CHECK(is_m1_supported_gpu_arch(GpuArch::Gfx12));
    CHECK_FALSE(is_m1_supported_gpu_arch(GpuArch::Gfx103));
    CHECK_FALSE(is_m1_supported_gpu_arch(GpuArch::Unknown));

    CHECK(gpu_arch_name(GpuArch::Gfx11) == "gfx11");
    CHECK(gpu_arch_name(GpuArch::Gfx12) == "gfx12");
    CHECK(gpu_arch_name(GpuArch::Gfx103) == "gfx103");
    CHECK(gpu_arch_name(GpuArch::Unknown) == "unknown");
    CHECK(gpu_arch_name(static_cast<GpuArch>(99)) == "unknown");

    // Bandwidth baselines across all architectures
    CHECK(estimate_gpu_bandwidth_gbps(110501, 65536, true) == doctest::Approx(256.0));
    CHECK(estimate_gpu_bandwidth_gbps(120001, 16384, false) == doctest::Approx(640.0));
    CHECK(estimate_gpu_bandwidth_gbps(120000, 16384, false) == doctest::Approx(320.0));
    CHECK(estimate_gpu_bandwidth_gbps(110000, 24576, false) == doctest::Approx(960.0));
    CHECK(estimate_gpu_bandwidth_gbps(110000, 20480, false) == doctest::Approx(800.0));
    CHECK(estimate_gpu_bandwidth_gbps(110000, 16384, false) == doctest::Approx(576.0));
    CHECK(estimate_gpu_bandwidth_gbps(110001, 16384, false) == doctest::Approx(624.0));
    CHECK(estimate_gpu_bandwidth_gbps(110001, 12288, false) == doctest::Approx(432.0));
    CHECK(estimate_gpu_bandwidth_gbps(110002, 8192, false) == doctest::Approx(288.0));
    CHECK(estimate_gpu_bandwidth_gbps(100300, 16384, false) == doctest::Approx(512.0));
    CHECK(estimate_gpu_bandwidth_gbps(100301, 12288, false) == doctest::Approx(384.0));
    CHECK(estimate_gpu_bandwidth_gbps(100302, 8192, false) == doctest::Approx(256.0));
    CHECK(estimate_gpu_bandwidth_gbps(999999, 8192, false) == doctest::Approx(300.0));
}

TEST_CASE("GPU free-for-plan heuristics across VRAM classes, busy cards, iGPUs, and Strix Halo") {
    GpuDeviceInfo g;
    g.render_accessible = true;
    g.is_discrete       = true;

    // 20 GiB free (used <= 3072), 48 GiB free via 80% ratio even with 4096 used, and busy
    g.vram_total_mib = 20480; g.vram_used_mib = 512; g.vram_free_mib = 19968;
    CHECK(is_gpu_free_for_plan(g));
    g.vram_total_mib = 49152; g.vram_used_mib = 4096; g.vram_free_mib = 45056;
    CHECK(is_gpu_free_for_plan(g));
    g.vram_total_mib = 20480; g.vram_used_mib = 10240; g.vram_free_mib = 10240;
    CHECK_FALSE(is_gpu_free_for_plan(g));

    // 16 GiB desktop-idle vs busy
    g.vram_total_mib = 16384; g.vram_used_mib = 2048; g.vram_free_mib = 14336;
    CHECK(is_gpu_free_for_plan(g));
    g.vram_used_mib = 4096; g.vram_free_mib = 12288; // 75% free ratio passes
    CHECK(is_gpu_free_for_plan(g));
    g.vram_used_mib = 6000; g.vram_free_mib = 10384;
    CHECK_FALSE(is_gpu_free_for_plan(g));

    // 12 GiB free vs busy
    g.vram_total_mib = 12288; g.vram_used_mib = 1024; g.vram_free_mib = 11264;
    CHECK(is_gpu_free_for_plan(g));
    g.vram_used_mib = 3072; g.vram_free_mib = 9216; // 75% free ratio passes
    CHECK(is_gpu_free_for_plan(g));
    g.vram_used_mib = 5000; g.vram_free_mib = 7288;
    CHECK_FALSE(is_gpu_free_for_plan(g));

    // 8 GiB free vs busy
    g.vram_total_mib = 8192; g.vram_used_mib = 1024; g.vram_free_mib = 7168;
    CHECK(is_gpu_free_for_plan(g));
    g.vram_used_mib = 2048; g.vram_free_mib = 6144; // 75% free ratio passes
    CHECK(is_gpu_free_for_plan(g));
    g.vram_used_mib = 3072; g.vram_free_mib = 5120;
    CHECK_FALSE(is_gpu_free_for_plan(g));

    // 610M iGPU (< 7 GiB)
    GpuDeviceInfo igpu;
    igpu.render_accessible = true;
    igpu.is_discrete       = false;
    igpu.vram_total_mib    = 2048;
    igpu.vram_free_mib     = 1800;
    CHECK_FALSE(is_gpu_free_for_plan(igpu));

    // Strix Halo unified APU
    GpuDeviceInfo halo;
    halo.render_accessible = true;
    halo.is_unified        = true;
    halo.vram_total_mib    = 65536;
    halo.vram_free_mib     = 60000;
    CHECK(is_gpu_free_for_plan(halo));
    halo.vram_free_mib = 8192;
    CHECK_FALSE(is_gpu_free_for_plan(halo));

    // LXC permission denied
    g.vram_total_mib = 20480; g.vram_used_mib = 512; g.vram_free_mib = 19968;
    g.render_accessible = false;
    CHECK_FALSE(is_gpu_free_for_plan(g));

    // CAT3-R5-L3: Preserving inaccessible renderD* nodes through apply_visible_devices_filter
    // keeps render_accessible=false intact (with accessible GPUs ordered first for ROCm ordinals).
    {
        GpuDeviceInfo accessible = g;
        accessible.device_index      = 0;
        accessible.drm_render_minor  = 129;
        accessible.render_accessible = true;
        accessible.is_free           = is_gpu_free_for_plan(accessible);

        GpuDeviceInfo blocked = g;
        blocked.device_index      = 1;
        blocked.drm_render_minor  = 128;
        blocked.render_accessible = false;
        blocked.is_free           = is_gpu_free_for_plan(blocked);

        StubEnv env;
        bool exp = false;
        auto mixed = apply_visible_devices_filter({accessible, blocked}, env, exp);
        REQUIRE(mixed.size() == 2u);
        CHECK(mixed[0].rocm_ordinal == 0);
        CHECK(mixed[0].render_accessible);
        CHECK(mixed[0].is_free);
        CHECK(mixed[1].rocm_ordinal == 1);
        CHECK_FALSE(mixed[1].render_accessible);
        CHECK_FALSE(mixed[1].is_free);
        CHECK(mixed[1].drm_render_minor == 128);

        // All-inaccessible LXC container preserves the KFD node so Autopilot reports LXC permissions.
        auto all_blocked = apply_visible_devices_filter({blocked}, env, exp);
        REQUIRE(all_blocked.size() == 1u);
        CHECK_FALSE(all_blocked[0].render_accessible);
        CHECK(all_blocked[0].drm_render_minor == 128);
    }
}

TEST_CASE("HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES filtering, memd RAM clamping, and hardware signature") {
    CHECK(parse_visible_ordinal_list("").empty());
    CHECK(parse_visible_ordinal_list(" , abc , -1 , 99 , 2 , ").size() == 1);

    std::vector<GpuDeviceInfo> all(3);
    all[0].device_index = 0; all[0].gfx_target_version = 110000; all[0].vram_total_mib = 20480; all[0].is_discrete = true;
    all[1].device_index = 1; all[1].gfx_target_version = 120001; all[1].vram_total_mib = 16384; all[1].is_discrete = true;
    all[2].device_index = 2; all[2].gfx_target_version = 100306; all[2].vram_total_mib = 2048;  all[2].is_discrete = false;

    StubEnv env;
    bool exp = false;
    auto vis_default = apply_visible_devices_filter(all, env, exp);
    CHECK_FALSE(exp);
    REQUIRE(vis_default.size() == 3);
    CHECK(vis_default[1].rocm_ordinal == 1);

    // ROCR_VISIBLE_DEVICES fallback
    env.vars["ROCR_VISIBLE_DEVICES"] = "1";
    auto vis_rocr = apply_visible_devices_filter(all, env, exp);
    CHECK(exp);
    REQUIRE(vis_rocr.size() == 1);
    CHECK(vis_rocr[0].device_index == 1);

    // HIP_VISIBLE_DEVICES overrides ROCR_VISIBLE_DEVICES
    env.vars["HIP_VISIBLE_DEVICES"] = " 1 , , 0 , 99 ";
    auto vis_explicit = apply_visible_devices_filter(all, env, exp);
    CHECK(exp);
    REQUIRE(vis_explicit.size() == 2);
    CHECK(vis_explicit[0].device_index == 1);
    CHECK(vis_explicit[0].rocm_ordinal == 0);
    CHECK(vis_explicit[1].device_index == 0);
    CHECK(vis_explicit[1].rocm_ordinal == 1);

    // Effective RAM clamps to ram_total_mib when memd_credit exceeds free gap
    HardwareSnapshot hw1;
    hw1.cpu_cores = 16; hw1.ram_total_mib = 65536; hw1.ram_avail_mib = 50000;
    hw1.memd_resident_credit_mib = 30000;
    CHECK(hw1.effective_ram_avail_mib() == 65536);

    hw1.gpus = {all[0], all[1]};
    HardwareSnapshot hw2 = hw1;
    hw2.gpus = {all[1], all[0]};
    CHECK(compute_hardware_signature(hw1) == compute_hardware_signature(hw2));

    hw2.ram_total_mib = 131072;
    CHECK(compute_hardware_signature(hw1) != compute_hardware_signature(hw2));
}

TEST_CASE("RealHwProbe live OS probe smoke test and FaultInjector error path") {
    RealEnvProvider env;
    RealHwProbe probe(/*memd_credit_mib=*/4096);

    {
        ScopedFault fault(kFaultHwProbeFail, Status::Error(ErrorCode::InternalError, "probe failed"));
        auto fail_res = probe.probe(env);
        CHECK_FALSE(fail_res.ok());
        CHECK(fail_res.error_code() == ErrorCode::InternalError);
    }

    auto res = probe.probe(env);
    REQUIRE(res.ok());
    const auto& hw = res.value();
    CHECK(hw.probed);
    CHECK(hw.cpu_cores >= 1);
    CHECK(hw.ram_total_mib > 1024);
    CHECK(hw.memd_resident_credit_mib == 4096);

#if defined(_WIN32)
    CHECK(hw.is_windows);
    bool saw_9070 = false;
    for (const auto& g : hw.gpus) {
        if (g.gfx_target_version == 120001) {
            saw_9070 = true;
            CHECK(g.arch == GpuArch::Gfx12);
            CHECK(g.is_discrete);
            CHECK(g.vram_total_mib >= 15000);
        }
        if (g.gfx_target_version == 100306) {
            CHECK_FALSE(g.is_discrete);
            CHECK_FALSE(g.is_free);
        }
    }
    MESSAGE("Windows live probe detected " << hw.gpus.size()
            << " AMD adapter(s), RAM=" << hw.ram_total_mib << " MiB, RX9070=" << saw_9070);
#endif
}

TEST_CASE("probe_os_health cached fast-path returns consistent VRAM budget without DLL reload stalls") {
    auto first = probe_os_health();
    REQUIRE(first.ok());

    const auto t0 = std::chrono::steady_clock::now();
    auto second = probe_os_health();
    const auto elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    REQUIRE(second.ok());

#if defined(_WIN32)
    // Cached DXGI adapter query must avoid LoadLibraryA/CreateDXGIFactory1 (~15-22 ms) stalls.
    CHECK(elapsed_ms < 5.0);
    if (first.value().vram_available) {
        CHECK(second.value().vram_available);
        CHECK(second.value().is_wddm_budget);
        CHECK(second.value().vram_budget_mib > 0u);
        CHECK(second.value().vram_total_bytes > 0u);

        // MED-4 regression 1: stale IDXGIFactory1 (!IsCurrent()) triggers clean re-enumeration.
        {
            ScopedFault stale_fault(kFaultDxgiFactoryStale);
            auto recovered = probe_os_health();
            REQUIRE(recovered.ok());
            CHECK(recovered.value().vram_available);
            CHECK(recovered.value().is_wddm_budget);
            CHECK(recovered.value().vram_budget_mib > 0u);
        }

        // Subsequent poll after re-enumeration returns to cached fast-path (< 5 ms).
        const auto t1 = std::chrono::steady_clock::now();
        auto post_stale = probe_os_health();
        const auto post_stale_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t1).count();
        REQUIRE(post_stale.ok());
        CHECK(post_stale.value().vram_available);
        CHECK(post_stale_ms < 5.0);

        // MED-4 regression 2: transient QueryVideoMemoryInfo() failure (WDDM TDR / DEVICE_REMOVED)
        // releases cached COM objects, re-enumerates once via CreateDXGIFactory1, and retries cleanly.
        {
            ScopedFault vmi_once_fault(kFaultDxgiQueryVmiFail);
            auto recovered = probe_os_health();
            REQUIRE(recovered.ok());
            CHECK(recovered.value().vram_available);
            CHECK(recovered.value().is_wddm_budget);
            CHECK(recovered.value().vram_budget_mib > 0u);
        }

        // MED-4 regression 3: persistent QueryVideoMemoryInfo() failure during ongoing TDR releases
        // stale handles cleanly without crashing, and the next poll recovers once TDR clears.
        {
            ScopedFault vmi_always_fault(
                kFaultDxgiQueryVmiFail,
                Status::Error(ErrorCode::InjectedFault, "simulated ongoing TDR"),
                /*always=*/true);
            auto mid_tdr = probe_os_health();
            REQUIRE(mid_tdr.ok());
            CHECK_FALSE(mid_tdr.value().vram_available);
        }
        auto post_tdr = probe_os_health();
        REQUIRE(post_tdr.ok());
        CHECK(post_tdr.value().vram_available);
        CHECK(post_tdr.value().is_wddm_budget);
        CHECK(post_tdr.value().vram_budget_mib > 0u);
    }
#else
    (void)elapsed_ms;
#endif
}
