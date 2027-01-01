#include "valinor/core/autopilot.hpp"
#include "valinor/core/diagnostics.hpp"
#include "valinor/core/gguf.hpp"
#include "valinor/core/health_guard.hpp"
#include "valinor/core/hw_probe.hpp"
#include "valinor/core/log.hpp"
#include "valinor/core/sys_interfaces.hpp"
#include "valinor/engine/hooks.hpp"
#include "valinor/engine/hooks/lora_hook.hpp"
#include "valinor/engine/kernels/kv_layout.hpp"
#include "valinor/engine/kv/elastic_kv.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/model_runner.hpp"
#include "valinor/engine/runtime/hip_raii.hpp"
#include "valinor/engine/spec/dflash2_drafter.hpp"
#include "valinor/engine/spec/suffix_drafter.hpp"
#include "valinor/engine/vision/muse_vision.hpp"
#include "valinor/engine/vocab/tokenizer.hpp"
#include "valinor/server/api_keys.hpp"
#include "valinor/server/chat_template.hpp"
#include "valinor/server/conversation_cache.hpp"
#include "valinor/server/http_server.hpp"
#include "valinor/server/memd_client.hpp"
#include "valinor/server/monitor_store.hpp"
#include "valinor/server/reconfigure.hpp"
#include "valinor/server/scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <system_error>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <timeapi.h>
#endif

namespace {

using namespace valinor;

#if defined(_WIN32)
// Request 1 ms Windows multimedia timer resolution for the server lifetime so
// loopback TCP connect/accept and thread wakeups avoid 15.625 ms timer quantization.
class ScopedWinTimerPeriod {
public:
    explicit ScopedWinTimerPeriod(UINT period_ms = 1u) noexcept : period_ms_(period_ms) {
        active_ = (timeBeginPeriod(period_ms_) == TIMERR_NOERROR);
    }
    ~ScopedWinTimerPeriod() noexcept {
        if (active_) {
            (void)timeEndPeriod(period_ms_);
        }
    }
    ScopedWinTimerPeriod(const ScopedWinTimerPeriod&) = delete;
    ScopedWinTimerPeriod& operator=(const ScopedWinTimerPeriod&) = delete;

private:
    UINT period_ms_ = 1u;
    bool active_    = false;
};

void write_stderr_raw(const char* text) noexcept {
    if (text == nullptr) {
        return;
    }
    HANDLE h = GetStdHandle(STD_ERROR_HANDLE);
    if (h == nullptr || h == INVALID_HANDLE_VALUE) {
        return;
    }
    DWORD len = 0u;
    while (text[len] != '\0') {
        ++len;
    }
    DWORD written = 0u;
    (void)WriteFile(h, text, len, &written, nullptr);
}

// Pre-cached main executable image bounds populated once at startup in install_crash_handler()
// so format_module_rva() NEVER calls GetModuleHandleExA (which acquires LdrpLoaderLock!)
// inside the Win32 SEH exception filter (F-R3-SEH-01).
struct CachedSelfModule {
    uintptr_t base = 0u;
    uintptr_t end  = 0u;
    char      name[MAX_PATH]{};
};

CachedSelfModule g_self_module{};

void format_module_rva(void* addr, char* out, size_t out_sz) noexcept {
    if (out == nullptr || out_sz == 0u) {
        return;
    }
    out[0] = '\0';
    const auto ip = reinterpret_cast<uintptr_t>(addr);
    if (addr != nullptr &&
        g_self_module.base != 0u &&
        g_self_module.end > g_self_module.base &&
        ip >= g_self_module.base &&
        ip < g_self_module.end) {
        const auto rva = static_cast<unsigned long long>(ip - g_self_module.base);
        const char* mod_name = (g_self_module.name[0] != '\0') ? g_self_module.name : "valinor-server.exe";
        (void)std::snprintf(out, out_sz, "%s+0x%llx", mod_name, rva);
    } else {
        (void)std::snprintf(out, out_sz, "0x%llx", static_cast<unsigned long long>(ip));
    }
}

// Stack-only (0 heap allocations) SEH crash reporter so production crashes emit exact
// exception code, faulting module+RVA, and stack frames to stderr before termination.
std::atomic_flag g_seh_in_progress = ATOMIC_FLAG_INIT;

LONG WINAPI valinor_unhandled_exception_filter(EXCEPTION_POINTERS* ep) noexcept {
    if (g_seh_in_progress.test_and_set(std::memory_order_acq_rel)) {
        write_stderr_raw("\nFATAL [valinor-server] Re-entrant Win32 exception during crash dump; aborting.\n");
        return EXCEPTION_EXECUTE_HANDLER;
    }
    char buf[512]{};
    const DWORD code = (ep != nullptr && ep->ExceptionRecord != nullptr)
                           ? ep->ExceptionRecord->ExceptionCode
                           : 0u;
    void* fault_addr = (ep != nullptr && ep->ExceptionRecord != nullptr)
                           ? ep->ExceptionRecord->ExceptionAddress
                           : nullptr;
    char fault_loc[256]{};
    format_module_rva(fault_addr, fault_loc, sizeof(fault_loc));
    const auto name = core::format_win32_exception_name(static_cast<uint32_t>(code));
    (void)std::snprintf(
        buf,
        sizeof(buf),
        "\nFATAL [valinor-server] Unhandled Win32 exception: %.*s (0x%08lX) at %s | tid=%lu\n",
        static_cast<int>(name.size()),
        name.data(),
        static_cast<unsigned long>(code),
        fault_loc,
        static_cast<unsigned long>(GetCurrentThreadId()));
    write_stderr_raw(buf);

    void* frames[32]{};
    const USHORT n_frames = CaptureStackBackTrace(0u, 32u, frames, nullptr);
    for (USHORT fi = 0u; fi < n_frames; ++fi) {
        char frame_loc[256]{};
        format_module_rva(frames[fi], frame_loc, sizeof(frame_loc));
        (void)std::snprintf(
            buf,
            sizeof(buf),
            "  #%02u %s\n",
            static_cast<unsigned>(fi),
            frame_loc);
        write_stderr_raw(buf);
    }
    return EXCEPTION_EXECUTE_HANDLER;
}

void install_crash_handler() noexcept {
    HMODULE self_mod = GetModuleHandleA(nullptr);
    if (self_mod != nullptr) {
        const auto base    = reinterpret_cast<uintptr_t>(self_mod);
        g_self_module.base = base;
        const auto* dos    = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        if (dos->e_magic == IMAGE_DOS_SIGNATURE && dos->e_lfanew > 0) {
            const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(
                base + static_cast<uintptr_t>(dos->e_lfanew));
            if (nt->Signature == IMAGE_NT_SIGNATURE) {
                g_self_module.end = base + static_cast<uintptr_t>(nt->OptionalHeader.SizeOfImage);
            }
        }
        char path[MAX_PATH]{};
        const DWORD n        = GetModuleFileNameA(self_mod, path, MAX_PATH);
        const char* mod_name = "valinor-server.exe";
        if (n > 0u) {
            mod_name = path;
            for (DWORD i = 0u; i < n; ++i) {
                if (path[i] == '\\' || path[i] == '/') {
                    mod_name = path + i + 1u;
                }
            }
        }
        (void)std::snprintf(g_self_module.name, sizeof(g_self_module.name), "%s", mod_name);
    }
    (void)SetUnhandledExceptionFilter(valinor_unhandled_exception_filter);
}
#endif

volatile std::sig_atomic_t g_stop_requested = 0;

void signal_handler(int) {
    g_stop_requested = 1;
}

struct ServerCliOptions {
    bool                  show_help             = false;
    bool                  auto_dry_run          = false;
    bool                  dry_run_json          = false;
    bool                  ignore_busy_gpus      = false;
    bool                  valinor_auto          = true;
    bool                  no_initial_model      = false;
    bool                  allow_unloaded        = false;
    std::filesystem::path model_path;
    std::filesystem::path draft_path;
    std::filesystem::path mmproj_path;
    std::filesystem::path loop_adapter_path;
    std::filesystem::path models_dir;
    std::string           host                  = "127.0.0.1";
    int                   port                  = 9931;
    std::optional<uint32_t> n_ctx;
    std::optional<uint32_t> n_ubatch;
    std::optional<engine::kernels::KvDtype> kv_k;
    std::optional<engine::kernels::KvDtype> kv_v;
    bool                  no_graphs             = false;
    std::optional<uint32_t> tp_world_size;
    uint32_t              tp_same_gpu           = 0u;
    std::optional<uint32_t> tp_q8_prefill_threshold;
    std::optional<core::TpDraftShardMode> tp_draft_shard_mode;
    std::optional<core::Gfx12NativeWmmaMode> gfx12_native_wmma_mode;
    std::optional<core::Gfx12TiledActMode> gfx12_tiled_act_mode;
    std::string           api_key;
    std::filesystem::path api_key_file;
    bool                  enable_dev_reconfigure = false;
    std::optional<bool>   suffix_draft_override;
    std::optional<uint32_t> suffix_depth_override;
    std::optional<uint32_t> spec_draft_n_max;
    std::filesystem::path   spec_draft_vocab_path;
    std::string           reasoning             = "auto";
    std::string           reasoning_preserve    = "auto";
    std::string           reasoning_effort      = "high";
    int32_t               reasoning_budget      = -1;
    float                 default_temp              = 0.7f;
    float                 default_top_p             = 0.9f;
    uint32_t              default_top_k             = 40u;
    float                 default_min_p             = 0.05f;
    float                 default_repeat_penalty    = 1.0f;
    int32_t               default_repeat_last_n     = 64;
    float                 default_presence_penalty  = 0.0f;
    float                 default_frequency_penalty = 0.0f;
    float                 default_dry_multiplier    = 0.0f;
    float                 default_xtc_probability   = 0.0f;
    float                 default_typical_p         = 1.0f;
    int64_t               default_seed              = -1;
    std::optional<bool>   disable_fusion;
    std::optional<bool>   dense_f16;
    std::optional<bool>   wres_fuse;
    std::optional<bool>   moe_shadow_patch;
    std::optional<std::string> monitor_data_dir;
    std::optional<bool>   kv_host_sparse;
    std::optional<bool>   ubatch_fit_nkv;
    std::optional<bool>   spec_skip_prefill_taps;
    std::optional<uint32_t> spec_prefill_evict;
    std::optional<bool>   dense_host_stream;
    std::optional<bool>   host_embed;
    std::optional<bool>   host_drafter_fc;
    std::optional<uint32_t> overflow_ffn_layers;
    engine::DenseStreamDecodeMode dense_stream_decode = engine::DenseStreamDecodeMode::Auto;
    std::optional<uint32_t>            loop_count;
    std::optional<uint32_t>            loop_start;
    std::optional<uint32_t>            loop_end;
    std::optional<uint32_t>            loop_max_count;
    std::optional<engine::LoopKvMode>  loop_kv_mode;
    uint32_t              idle_unload_sec       = 0u;
    bool                  auto_reload_on_request = true;
    bool                  no_webui              = false;
    std::optional<bool>   mmproj_lazy_gpu;
    std::optional<uint32_t> mmproj_gpu_ttl_sec;
    bool                  mmproj_offload        = true;
    uint64_t              vision_cache_ram_mib  = 512u;
    std::optional<uint32_t> parallel_slots;
    std::optional<uint32_t> decode_deadline_ms;
    double                thermal_soft_c        = 92.0;
    double                thermal_hard_c        = 98.0;
    uint32_t              thermal_cooldown_ms   = 25u;
    bool                  no_health_guard       = false;
    bool                  profile_roofline      = false;
    std::filesystem::path config_dir;
    std::optional<int64_t> cache_ram_mib;
    std::optional<int64_t> cache_disk_mib;
    std::filesystem::path cache_disk_dir;
    bool                  cache_prompt          = true;
    bool                  prompt_learn          = true;
    uint32_t              prompt_learn_min_tokens = 256u;
    uint32_t              prompt_learn_min_hits   = 2u;
    uint32_t              prompt_learn_max_pinned = 8u;
    std::vector<engine::hooks::LoraCliSpec>        lora_specs;
    std::vector<engine::hooks::LoraDefaultCliSpec> lora_default_specs;
    bool                  elastic_kv              = false;
    uint32_t              elastic_kv_near_tokens  = 1024u;
};

void print_usage() {
    std::cout
        << "Valinor Native Multi-Protocol Inference Server (valinor-server)\n"
        << "Usage:\n"
        << "  valinor-server --valinor-auto-dry-run [--json] -m <model.gguf> [-md <draft.gguf>]\n"
        << "  valinor-server -m <model.gguf> [options]\n\n"
        << "Options:\n"
        << "  -m, --model <path>         Path to GGUF model file\n"
        << "  -md, --draft-model <path>  Optional DFlash2 drafter GGUF\n"
        << "  --mmproj <path>            Optional multimodal vision projector GGUF\n"
        << "  --mmproj-lazy-gpu          Keep vision projector in RAM until image arrives (default: on)\n"
        << "  --no-mmproj-lazy-gpu       Keep vision projector permanently resident in VRAM\n"
        << "  --mmproj-gpu-ttl <SEC>     Seconds before lazy vision GPU lease releases to 0 MiB (default: 30)\n"
        << "  --no-mmproj-offload        Run vision projector on CPU instead of GPU\n"
        << "  --vision-cache-ram <MiB>   SHA-256 multi-turn vision embedding RAM cache cap (default: 512, 0=off)\n"
        << "  --no-initial-model         Start server in standby mode without loading a model\n"
        << "  --allow-unloaded           Allow starting without -m (standby mode for /api/models/load)\n"
        << "  --models-dir <dir>         Restrict POST /api/models/load paths to files under <dir>\n"
        << "  --idle-unload-sec <N>      Auto-unload model after N idle seconds (0 = off)\n"
        << "  --no-auto-reload           Return 503 after idle unload instead of auto-reloading\n"
        << "  --host <addr>              Bind address (default: 127.0.0.1)\n"
        << "  --port <port>              Listen port (default: 9931)\n"
        << "  -c, --ctx-size <N>         Context window size\n"
        << "  --kv-k, -ctk <dtype>       K cache dtype: f16|fp8|q8|q6|q5|q4\n"
        << "  --kv-v, -ctv <dtype>       V cache dtype: f16|fp8|q8|q6|q5|q4\n"
        << "  --elastic-kv               Enable Elastic KV near-F16 / far-Q6/Q4 precision tiering under VRAM pressure\n"
        << "  --no-elastic-kv            Disable Elastic KV precision tiering (default: off)\n"
        << "  --elastic-kv-near <N>      Recent near-window tokens kept in high precision (multiple of 16, default: 1024)\n"
        << "  --lora <[id=]path[:scale]> Register a GGUF LoRA adapter (bare path derives id from filename; repeatable)\n"
        << "  --lora-default <spec>      Activate a registered LoRA by default: <id>, <id>:<scale>, or 'all' (repeatable)\n"
        << "  --valinor-auto <on|off>    Enable or disable Autopilot (default: on)\n"
        << "  --valinor-auto-dry-run     Print Autopilot hardware/memory plan and exit\n"
        << "  --ignore-busy              Treat busy GPUs as idle during --valinor-auto-dry-run estimation\n"
        << "  --no-graphs                Disable static HIP Graph capture\n"
        << "  --tp <N>                   Physical N-GPU tensor parallel (1..N, overrides Autopilot)\n"
        << "  --tp-same-gpu [N]          Virtual N-rank TP on 1 GPU (default N=2)\n"
        << "  --tp-draft-shard <m>       TP-shard multi-layer drafters: auto | on | off (default: auto, n_layers>=3)\n"
        << "  --no-tp-draft-shard        Disable TP drafter sharding (Rank-0-only kill switch)\n"
        << "  --gfx12-native-wmma <m>    RDNA 4 (gfx12) native FP8 WMMA prefill: auto | on | off (default: auto)\n"
        << "  --no-gfx12-native-wmma     Disable gfx12 native WMMA prefill (FP16-unpack kill switch)\n"
        << "  --gfx12-tiled-act <m>      RDNA 4 (gfx12) contiguous-tiled x_fp8 prefill: auto | on | off (default: auto)\n"
        << "  --no-gfx12-tiled-act       Disable gfx12 tiled x_fp8 activation layout (row-major kill switch)\n"
        << "  --tp-q8-prefill-threshold <T> Token threshold for Q8 prefill AllReduce (default: 64, 0=off)\n"
        << "  --api-key <key>            Require API key (Bearer or x-api-key)\n"
        << "  --api-key-file <path>      Live-watched file of named API keys\n"
        << "  --enable-dev-reconfigure   Enable GET/POST /dev/reconfigure control endpoint\n"
        << "  --suffix-draft             Enable always-on zero-VRAM suffix/n-gram drafter (default: on)\n"
        << "  --no-suffix-draft          Disable zero-VRAM suffix/n-gram drafter\n"
        << "  --suffix-depth <N>         Max suffix draft continuation tokens (0 = off, default: --spec-draft-n-max if given, else 8)\n"
        << "  --spec-draft-n-max <N>     Max speculative draft tree nodes (0..15, 0=paused, default: 15)\n"
        << "  --reasoning <mode>         Default thinking mode: auto | on | off (default: auto)\n"
        << "  --reasoning-preserve <m>   Preserve prior thinking blocks: auto | on | off (default: auto)\n"
        << "  --no-reasoning-preserve    Strip prior assistant thinking blocks in multi-turn history\n"
        << "  --reasoning-effort <lvl>   Default reasoning effort: none|minimal|low|medium|high|xhigh\n"
        << "  --reasoning-budget <N>     Default thinking token budget (-1 = unrestricted, 0 = immediate end, >0 = max thinking tokens)\n"
        << "  --temp <F>                 Default sampling temperature (default: 0.7)\n"
        << "  --top-p <F>                Default nucleus top_p (default: 0.9)\n"
        << "  --top-k <N>                Default top_k (default: 40, 0 = off)\n"
        << "  --min-p <F>                Default min_p (default: 0.05)\n"
        << "  --repeat-penalty <F>       Default repeat penalty (default: 1.0)\n"
        << "  --repeat-last-n <N>        Default repeat lookback window (-1 = full, 0 = off, default: 64)\n"
        << "  --presence-penalty <F>     Default presence penalty (default: 0.0)\n"
        << "  --frequency-penalty <F>    Default frequency penalty (default: 0.0)\n"
        << "  --dry-multiplier <F>       Default DRY repetition penalty multiplier (default: 0.0)\n"
        << "  --xtc-probability <F>      Default XTC probability (default: 0.0)\n"
        << "  --typical-p <F>            Default locally typical sampling p (default: 1.0)\n"
        << "  --seed <N>                 Default RNG seed (-1 = random per request, default: -1)\n"
        << "  --disable-fusion           Disable fused decode kernel paths (live-toggleable)\n"
        << "  --dense-f16                Force FP16 dense WMMA prefill path (live-toggleable)\n"
        << "  --wres-fuse / --no-wres-fuse Toggle tiled-act / residual fusion (default: on)\n"
        << "  --moe-shadow-patch         Enable MoE shadow patch toggle (live-toggleable)\n"
        << "  --monitor-data-dir <path|none> Override Monitor telemetry/JSONL directory ('none' = in-memory)\n"
        << "  --kv-host-sparse           Place KV cache pools in GPU-mapped pinned host RAM (~1 MiB VRAM)\n"
        << "  --no-kv-host-sparse        Keep KV cache pools resident in GPU VRAM\n"
        << "  --spec-skip-prefill-taps   Skip non-tail prefill drafter taps\n"
        << "  --no-spec-skip-prefill-taps Disable skipping non-tail prefill drafter taps\n"
        << "  --spec-prefill-evict <N>   Evict drafter lease during prefills >= N tokens\n"
        << "  --ubatch-fit-nkv           Fit prefill ubatch dynamically to live n_kv bucket\n"
        << "  --no-ubatch-fit-nkv        Disable dynamic n_kv-bucketed ubatch fitting\n"
        << "  --dense-host-stream        Enable DENSE_HOST_STREAM (0 MiB WDDM Shared spill)\n"
        << "  --no-dense-host-stream     Disable DENSE_HOST_STREAM (force ALL_VRAM)\n"
        << "  --host-embed               Place repacked token_embd.weight in GPU-mapped pinned host RAM\n"
        << "  --no-host-embed            Keep token_embd.weight in VRAM\n"
        << "  --host-drafter-fc          Place DFlash2 fc.weight in pinned host RAM (staged during decode tail)\n"
        << "  --no-host-drafter-fc       Keep DFlash2 fc.weight resident in VRAM\n"
        << "  --overflow-ffn-layers <N>  Stream N interleaved overflow FFN layers from pinned host RAM\n"
        << "  --dense-stream-decode <m>  Decode streaming mode: auto | mapped | staged (default: auto)\n"
        << "  -b, --batch-size <N>       Max prefill chunk / batch size\n"
        << "  -ub, --ubatch-size <N>     Max prefill micro-batch size\n"
        << "  --loop-adapter <path>      Optional standalone looping adapter GGUF\n"
        << "  --loop-count <N>           Layer loop repetitions (default: model/adapter or 1)\n"
        << "  --loop-max-count <N>       Max pre-allocated loop iterations (PerIter/Shared)\n"
        << "  --loop-start <L>           Loop start layer index\n"
        << "  --loop-end <L>             Loop end layer index (exclusive)\n"
        << "  --loop-kv-mode <mode>      shared | per_iter (default: shared)\n"
        << "  --no-webui                 Disable built-in web UI\n"
        << "  -np, --parallel <N>        Number of concurrent decode slots (1..32, default: 1)\n"
        << "  --decode-deadline-ms <ms>  Prefill/decode interleaving deadline budget (default: 50 when -np > 1)\n"
        << "  --thermal-soft-c <degC>    Thermal soft-throttle threshold in Celsius (default: 92)\n"
        << "  --thermal-hard-c <degC>    Thermal critical-throttle threshold in Celsius (default: 98)\n"
        << "  --thermal-cooldown-ms <ms> Cooldown pacing in Critical thermal/VRAM state (default: 25)\n"
        << "  --no-health-guard          Disable thermal/VRAM self-protection guardrails\n"
        << "  --profile-roofline         Enable live per-phase Roofline Profiler\n"
        << "  --config-dir <dir>         Override tuned-profiles config directory\n"
        << "  --cache-ram <MiB>          Host RAM KV cache budget in MiB (0 disables, auto-sized by Autopilot)\n"
        << "  --no-cache-ram             Disable Host RAM KV cache pool\n"
        << "  --cache-disk <MiB>         Persistent .valkv disk cache cap in MiB (default: 16384, <= 15% free disk)\n"
        << "  --no-cache-disk            Disable persistent .valkv disk conversation parking\n"
        << "  --cache-disk-dir <path>    Override .valkv disk cache directory (default: <data_dir>/kv-cache)\n"
        << "  --cache-prompt             Enable KV prefix prompt caching (VRAM/RAM/Disk, default: on)\n"
        << "  --no-cache-prompt          Disable KV prefix prompt caching for cold benchmarking\n"
        << "  --prompt-learn             Enable automatic shared system-prompt learning & pre-warm (default: on)\n"
        << "  --no-prompt-learn          Disable automatic system-prompt learning\n"
        << "  --prompt-learn-min-tokens <N> Minimum shared prefix tokens to learn (default: 256)\n"
        << "  --prompt-learn-min-hits <N>   Minimum shared prefix hits before pinning (default: 2)\n"
        << "  --prompt-learn-max-pinned <N> Maximum pinned learned prefixes per model (default: 8)\n";
}

engine::kernels::KvDtype map_core_kv_dtype(core::KvDtype dt) noexcept {
    switch (dt) {
        case core::KvDtype::F16: return engine::kernels::KvDtype::F16;
        case core::KvDtype::Fp8: return engine::kernels::KvDtype::Fp8;
        case core::KvDtype::Q8:  return engine::kernels::KvDtype::Q8;
        case core::KvDtype::Q6:  return engine::kernels::KvDtype::Q6;
        case core::KvDtype::Q5:  return engine::kernels::KvDtype::Q5;
        case core::KvDtype::Q4:  return engine::kernels::KvDtype::Q4;
    }
    return engine::kernels::KvDtype::F16;
}

bool parse_args(int argc, char** argv, ServerCliOptions& opts, std::vector<std::string>& raw_args, std::string& err) {
    raw_args.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        raw_args.emplace_back(argv[i]);
    }

    auto require_next = [&](int& i, std::string_view flag) -> std::optional<std::string_view> {
        if (i + 1 >= argc) {
            err = "missing value for " + std::string(flag);
            return std::nullopt;
        }
        return std::string_view(argv[++i]);
    };

    auto parse_u32 = [&](std::string_view flag, std::string_view val, uint32_t& out) -> bool {
        try {
            const std::string s(val);
            if (s.empty() || s[0] == '-') {
                err = "invalid unsigned integer '" + s + "' for " + std::string(flag);
                return false;
            }
            size_t idx = 0u;
            const unsigned long v = std::stoul(s, &idx, 10);
            if (idx != s.size() || v > UINT32_MAX) {
                err = "invalid unsigned integer '" + s + "' for " + std::string(flag);
                return false;
            }
            out = static_cast<uint32_t>(v);
            return true;
        } catch (const std::exception&) {
            err = "invalid unsigned integer '" + std::string(val) + "' for " + std::string(flag);
            return false;
        }
    };

    auto parse_u64 = [&](std::string_view flag, std::string_view val, uint64_t& out) -> bool {
        try {
            const std::string s(val);
            if (s.empty() || s[0] == '-') {
                err = "invalid unsigned integer '" + s + "' for " + std::string(flag);
                return false;
            }
            size_t idx = 0u;
            const unsigned long long v = std::stoull(s, &idx, 10);
            if (idx != s.size()) {
                err = "invalid unsigned integer '" + s + "' for " + std::string(flag);
                return false;
            }
            out = static_cast<uint64_t>(v);
            return true;
        } catch (const std::exception&) {
            err = "invalid unsigned integer '" + std::string(val) + "' for " + std::string(flag);
            return false;
        }
    };

    auto parse_i32 = [&](std::string_view flag, std::string_view val, int& out) -> bool {
        try {
            const std::string s(val);
            size_t idx = 0u;
            const int v = std::stoi(s, &idx, 10);
            if (idx != s.size()) {
                err = "invalid integer '" + s + "' for " + std::string(flag);
                return false;
            }
            out = v;
            return true;
        } catch (const std::exception&) {
            err = "invalid integer '" + std::string(val) + "' for " + std::string(flag);
            return false;
        }
    };

    auto parse_i64 = [&](std::string_view flag, std::string_view val, int64_t& out) -> bool {
        try {
            const std::string s(val);
            size_t idx = 0u;
            const long long v = std::stoll(s, &idx, 10);
            if (idx != s.size()) {
                err = "invalid integer '" + s + "' for " + std::string(flag);
                return false;
            }
            out = static_cast<int64_t>(v);
            return true;
        } catch (const std::exception&) {
            err = "invalid integer '" + std::string(val) + "' for " + std::string(flag);
            return false;
        }
    };

    auto parse_f64 = [&](std::string_view flag, std::string_view val, double& out) -> bool {
        try {
            const std::string s(val);
            size_t idx = 0u;
            const double v = std::stod(s, &idx);
            if (idx != s.size() || !std::isfinite(v)) {
                err = "invalid number '" + s + "' for " + std::string(flag);
                return false;
            }
            out = v;
            return true;
        } catch (const std::exception&) {
            err = "invalid number '" + std::string(val) + "' for " + std::string(flag);
            return false;
        }
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            opts.show_help = true;
            return true;
        } else if (arg == "-m" || arg == "--model") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.model_path = std::filesystem::path(*v);
        } else if (arg == "-md" || arg == "--draft-model") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.draft_path = std::filesystem::path(*v);
        } else if (arg == "--mmproj") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.mmproj_path = std::filesystem::path(*v);
        } else if (arg == "--mmproj-lazy-gpu") {
            opts.mmproj_lazy_gpu = true;
        } else if (arg == "--no-mmproj-lazy-gpu") {
            opts.mmproj_lazy_gpu = false;
        } else if (arg == "--mmproj-gpu-ttl") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed)) return false;
            opts.mmproj_gpu_ttl_sec = parsed;
        } else if (arg == "--no-mmproj-offload") {
            opts.mmproj_offload = false;
        } else if (arg == "--vision-cache-ram") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint64_t parsed = 0u;
            if (!parse_u64(arg, *v, parsed)) return false;
            opts.vision_cache_ram_mib = parsed;
        } else if (arg == "--no-initial-model") {
            opts.no_initial_model = true;
            opts.allow_unloaded   = true;
        } else if (arg == "--allow-unloaded") {
            opts.allow_unloaded = true;
        } else if (arg == "--models-dir") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.models_dir = std::filesystem::path(*v);
        } else if (arg == "--idle-unload-sec") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!parse_u32(arg, *v, opts.idle_unload_sec)) return false;
        } else if (arg == "--no-auto-reload") {
            opts.auto_reload_on_request = false;
        } else if (arg == "--loop-adapter") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.loop_adapter_path = std::filesystem::path(*v);
        } else if (arg == "--host") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.host = std::string(*v);
        } else if (arg == "--port") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!parse_i32(arg, *v, opts.port) || opts.port < 0 || opts.port > 65535) {
                err = "invalid --port '" + std::string(*v) + "' (expected 0..65535)";
                return false;
            }
        } else if (arg == "-c" || arg == "--ctx-size" || arg == "--ctx") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed)) return false;
            opts.n_ctx = parsed;
        } else if (arg == "-b" || arg == "--batch-size" || arg == "-ub" || arg == "--ubatch-size") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed)) return false;
            opts.n_ubatch = parsed;
        } else if (arg == "--kv-k" || arg == "-ctk" || arg == "--cache-type-k") {
            auto v = require_next(i, arg);
            if (!v) return false;
            const auto dt = core::parse_kv_dtype(*v);
            if (!dt.has_value()) {
                err = "invalid --kv-k dtype: " + std::string(*v) + " (expected f16|fp8|q8|q6|q5|q4)";
                return false;
            }
            opts.kv_k = map_core_kv_dtype(*dt);
        } else if (arg == "--kv-v" || arg == "-ctv" || arg == "--cache-type-v") {
            auto v = require_next(i, arg);
            if (!v) return false;
            const auto dt = core::parse_kv_dtype(*v);
            if (!dt.has_value()) {
                err = "invalid --kv-v dtype: " + std::string(*v) + " (expected f16|fp8|q8|q6|q5|q4)";
                return false;
            }
            opts.kv_v = map_core_kv_dtype(*dt);
        } else if (arg == "--valinor-auto") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.valinor_auto = (*v != "off" && *v != "0" && *v != "false");
        } else if (arg == "--no-valinor-auto") {
            opts.valinor_auto = false;
        } else if (arg == "--valinor-auto-dry-run") {
            opts.auto_dry_run = true;
        } else if (arg == "--json" || arg == "--valinor-auto-dry-run-json") {
            opts.dry_run_json = true;
        } else if (arg == "--ignore-busy") {
            opts.ignore_busy_gpus = true;
        } else if (arg == "--no-graphs") {
            opts.no_graphs = true;
        } else if (arg == "--tp") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed)) return false;
            opts.tp_world_size = parsed;
        } else if (arg == "--tp-same-gpu") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                if (!parse_u32(arg, argv[++i], opts.tp_same_gpu)) return false;
            } else {
                opts.tp_same_gpu = 2u;
            }
        } else if (arg == "--tp-q8-prefill-threshold") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed)) return false;
            opts.tp_q8_prefill_threshold = parsed;
        } else if (arg == "--tp-draft-shard") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto m = core::parse_tp_draft_shard_mode(*v);
            if (!m.has_value()) {
                err = "invalid --tp-draft-shard mode: " + std::string(*v) + " (expected auto|on|off)";
                return false;
            }
            opts.tp_draft_shard_mode = *m;
        } else if (arg == "--no-tp-draft-shard") {
            opts.tp_draft_shard_mode = core::TpDraftShardMode::Off;
        } else if (arg == "--gfx12-native-wmma") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto m = core::parse_gfx12_native_wmma_mode(*v);
            if (!m.has_value()) {
                err = "invalid --gfx12-native-wmma mode: " + std::string(*v) + " (expected auto|on|off)";
                return false;
            }
            opts.gfx12_native_wmma_mode = *m;
        } else if (arg == "--no-gfx12-native-wmma") {
            opts.gfx12_native_wmma_mode = core::Gfx12NativeWmmaMode::Off;
        } else if (arg == "--gfx12-tiled-act") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto m = core::parse_gfx12_tiled_act_mode(*v);
            if (!m.has_value()) {
                err = "invalid --gfx12-tiled-act mode: " + std::string(*v) + " (expected auto|on|off)";
                return false;
            }
            opts.gfx12_tiled_act_mode = *m;
        } else if (arg == "--no-gfx12-tiled-act") {
            opts.gfx12_tiled_act_mode = core::Gfx12TiledActMode::Off;
        } else if (arg == "--api-key") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.api_key = std::string(*v);
        } else if (arg == "--api-key-file") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.api_key_file = std::filesystem::path(*v);
        } else if (arg == "--enable-dev-reconfigure") {
            opts.enable_dev_reconfigure = true;
        } else if (arg == "--suffix-draft") {
            opts.suffix_draft_override = true;
        } else if (arg == "--no-suffix-draft") {
            opts.suffix_draft_override = false;
        } else if (arg == "--suffix-depth") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t d = 0u;
            if (!parse_u32(arg, *v, d)) return false;
            opts.suffix_depth_override = d;
            opts.suffix_draft_override = (d > 0u);
        } else if (arg == "--spec-draft-n-max") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed) || parsed > 15u) {
                err = "invalid --spec-draft-n-max '" + std::string(*v) + "' (expected 0..15)";
                return false;
            }
            opts.spec_draft_n_max = parsed;
        } else if (arg == "--spec-draft-vocab") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.spec_draft_vocab_path = std::filesystem::path(*v);
        } else if (arg == "--reasoning") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (*v != "auto" && *v != "on" && *v != "off") {
                err = "invalid --reasoning '" + std::string(*v) + "' (expected auto|on|off)";
                return false;
            }
            opts.reasoning = std::string(*v);
        } else if (arg == "--reasoning-preserve") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (*v != "auto" && *v != "on" && *v != "off") {
                err = "invalid --reasoning-preserve '" + std::string(*v) + "' (expected auto|on|off)";
                return false;
            }
            opts.reasoning_preserve = std::string(*v);
        } else if (arg == "--no-reasoning-preserve") {
            opts.reasoning_preserve = "off";
        } else if (arg == "--reasoning-effort") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (*v == "default" || *v == "auto") {
                opts.reasoning_effort = "high";
            } else if (*v == "none" || *v == "minimal" || *v == "low" ||
                       *v == "medium" || *v == "high" || *v == "xhigh") {
                opts.reasoning_effort = std::string(*v);
            } else {
                err = "invalid --reasoning-effort '" + std::string(*v) +
                      "' (expected none|minimal|low|medium|high|xhigh|default|auto)";
                return false;
            }
        } else if (arg == "--reasoning-budget") {
            auto v = require_next(i, arg);
            if (!v) return false;
            int64_t parsed = -1;
            if (!parse_i64(arg, *v, parsed) || parsed < -1 ||
                parsed > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                err = "invalid --reasoning-budget '" + std::string(*v) + "' (expected >= -1)";
                return false;
            }
            opts.reasoning_budget = static_cast<int32_t>(parsed);
        } else if (arg == "--temp") {
            auto v = require_next(i, arg);
            if (!v) return false;
            double d = 0.0;
            if (!parse_f64(arg, *v, d) || d < 0.0) {
                err = "invalid --temp '" + std::string(*v) + "' (expected >= 0)";
                return false;
            }
            opts.default_temp = static_cast<float>(d);
        } else if (arg == "--top-p") {
            auto v = require_next(i, arg);
            if (!v) return false;
            double d = 0.0;
            if (!parse_f64(arg, *v, d) || d <= 0.0 || d > 1.0) {
                err = "invalid --top-p '" + std::string(*v) + "' (expected (0, 1])";
                return false;
            }
            opts.default_top_p = static_cast<float>(d);
        } else if (arg == "--top-k") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!parse_u32(arg, *v, opts.default_top_k)) return false;
        } else if (arg == "--min-p") {
            auto v = require_next(i, arg);
            if (!v) return false;
            double d = 0.0;
            if (!parse_f64(arg, *v, d) || d < 0.0 || d > 1.0) {
                err = "invalid --min-p '" + std::string(*v) + "' (expected [0, 1])";
                return false;
            }
            opts.default_min_p = static_cast<float>(d);
        } else if (arg == "--repeat-penalty") {
            auto v = require_next(i, arg);
            if (!v) return false;
            double d = 0.0;
            if (!parse_f64(arg, *v, d) || d <= 0.0) {
                err = "invalid --repeat-penalty '" + std::string(*v) + "' (expected > 0)";
                return false;
            }
            opts.default_repeat_penalty = static_cast<float>(d);
        } else if (arg == "--repeat-last-n") {
            auto v = require_next(i, arg);
            if (!v) return false;
            int parsed = 0;
            if (!parse_i32(arg, *v, parsed) || parsed < -1) {
                err = "invalid --repeat-last-n '" + std::string(*v) + "' (expected >= -1)";
                return false;
            }
            opts.default_repeat_last_n = parsed;
        } else if (arg == "--presence-penalty") {
            auto v = require_next(i, arg);
            if (!v) return false;
            double d = 0.0;
            if (!parse_f64(arg, *v, d)) return false;
            opts.default_presence_penalty = static_cast<float>(d);
        } else if (arg == "--frequency-penalty") {
            auto v = require_next(i, arg);
            if (!v) return false;
            double d = 0.0;
            if (!parse_f64(arg, *v, d)) return false;
            opts.default_frequency_penalty = static_cast<float>(d);
        } else if (arg == "--dry-multiplier") {
            auto v = require_next(i, arg);
            if (!v) return false;
            double d = 0.0;
            if (!parse_f64(arg, *v, d) || d < 0.0) {
                err = "invalid --dry-multiplier '" + std::string(*v) + "' (expected >= 0)";
                return false;
            }
            opts.default_dry_multiplier = static_cast<float>(d);
        } else if (arg == "--xtc-probability") {
            auto v = require_next(i, arg);
            if (!v) return false;
            double d = 0.0;
            if (!parse_f64(arg, *v, d) || d < 0.0 || d > 1.0) {
                err = "invalid --xtc-probability '" + std::string(*v) + "' (expected [0, 1])";
                return false;
            }
            opts.default_xtc_probability = static_cast<float>(d);
        } else if (arg == "--typical-p" || arg == "--typical") {
            auto v = require_next(i, arg);
            if (!v) return false;
            double d = 0.0;
            if (!parse_f64(arg, *v, d) || d <= 0.0 || d > 1.0) {
                err = "invalid --typical-p '" + std::string(*v) + "' (expected (0, 1])";
                return false;
            }
            opts.default_typical_p = static_cast<float>(d);
        } else if (arg == "--seed") {
            auto v = require_next(i, arg);
            if (!v) return false;
            int64_t parsed = -1;
            if (!parse_i64(arg, *v, parsed) || parsed < -1) {
                err = "invalid --seed '" + std::string(*v) + "' (expected >= -1)";
                return false;
            }
            opts.default_seed = parsed;
        } else if (arg == "--disable-fusion") {
            opts.disable_fusion = true;
        } else if (arg == "--no-disable-fusion") {
            opts.disable_fusion = false;
        } else if (arg == "--dense-f16") {
            opts.dense_f16 = true;
        } else if (arg == "--no-dense-f16") {
            opts.dense_f16 = false;
        } else if (arg == "--wres-fuse") {
            opts.wres_fuse = true;
        } else if (arg == "--no-wres-fuse") {
            opts.wres_fuse = false;
        } else if (arg == "--moe-shadow-patch") {
            opts.moe_shadow_patch = true;
        } else if (arg == "--no-moe-shadow-patch") {
            opts.moe_shadow_patch = false;
        } else if (arg == "--monitor-data-dir") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.monitor_data_dir = std::string(*v);
        } else if (arg == "--kv-host-sparse") {
            opts.kv_host_sparse = true;
        } else if (arg == "--no-kv-host-sparse") {
            opts.kv_host_sparse = false;
        } else if (arg == "--spec-skip-prefill-taps") {
            opts.spec_skip_prefill_taps = true;
        } else if (arg == "--no-spec-skip-prefill-taps") {
            opts.spec_skip_prefill_taps = false;
        } else if (arg == "--spec-prefill-evict") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed)) return false;
            opts.spec_prefill_evict = parsed;
        } else if (arg == "--ubatch-fit-nkv") {
            opts.ubatch_fit_nkv = true;
        } else if (arg == "--no-ubatch-fit-nkv") {
            opts.ubatch_fit_nkv = false;
        } else if (arg == "--dense-host-stream") {
            opts.dense_host_stream = true;
        } else if (arg == "--no-dense-host-stream") {
            opts.dense_host_stream = false;
        } else if (arg == "--host-embed") {
            opts.host_embed = true;
        } else if (arg == "--no-host-embed") {
            opts.host_embed = false;
        } else if (arg == "--host-drafter-fc") {
            opts.host_drafter_fc = true;
        } else if (arg == "--no-host-drafter-fc") {
            opts.host_drafter_fc = false;
        } else if (arg == "--overflow-ffn-layers") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed)) return false;
            opts.overflow_ffn_layers = parsed;
        } else if (arg == "--dense-stream-decode") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto dm = engine::parse_dense_stream_decode_mode(*v);
            if (!dm.has_value()) {
                err = "invalid --dense-stream-decode mode: " + std::string(*v) + " (expected auto|mapped|staged)";
                return false;
            }
            opts.dense_stream_decode = *dm;
        } else if (arg == "--loop-count") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed)) return false;
            opts.loop_count = parsed;
        } else if (arg == "--loop-max-count") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed)) return false;
            opts.loop_max_count = parsed;
        } else if (arg == "--loop-start") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed)) return false;
            opts.loop_start = parsed;
        } else if (arg == "--loop-end") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed)) return false;
            opts.loop_end = parsed;
        } else if (arg == "--loop-kv-mode") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto m = engine::parse_loop_kv_mode(*v);
            if (!m.has_value()) {
                err = "invalid --loop-kv-mode: " + std::string(*v) + " (expected shared|per_iter)";
                return false;
            }
            opts.loop_kv_mode = *m;
        } else if (arg == "--no-webui") {
            opts.no_webui = true;
        } else if (arg == "-np" || arg == "--parallel") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed)) return false;
            opts.parallel_slots = std::clamp<uint32_t>(parsed, 1u, engine::runtime::kMaxParallelSlots);
        } else if (arg == "--decode-deadline-ms") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed)) return false;
            opts.decode_deadline_ms = parsed;
        } else if (arg == "--thermal-soft-c") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!parse_f64(arg, *v, opts.thermal_soft_c)) return false;
        } else if (arg == "--thermal-hard-c") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!parse_f64(arg, *v, opts.thermal_hard_c)) return false;
        } else if (arg == "--thermal-cooldown-ms") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!parse_u32(arg, *v, opts.thermal_cooldown_ms)) return false;
        } else if (arg == "--no-health-guard") {
            opts.no_health_guard = true;
        } else if (arg == "--profile-roofline") {
            opts.profile_roofline = true;
        } else if (arg == "--config-dir") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.config_dir = std::filesystem::path(*v);
        } else if (arg == "--cache-ram") {
            auto v = require_next(i, arg);
            if (!v) return false;
            int64_t parsed = 0;
            if (!parse_i64(arg, *v, parsed)) return false;
            opts.cache_ram_mib = std::max<int64_t>(0, parsed);
        } else if (arg == "--no-cache-ram") {
            opts.cache_ram_mib = 0;
        } else if (arg == "--cache-disk") {
            auto v = require_next(i, arg);
            if (!v) return false;
            int64_t parsed = 0;
            if (!parse_i64(arg, *v, parsed)) return false;
            opts.cache_disk_mib = std::max<int64_t>(0, parsed);
        } else if (arg == "--no-cache-disk") {
            opts.cache_disk_mib = 0;
        } else if (arg == "--cache-disk-dir") {
            auto v = require_next(i, arg);
            if (!v) return false;
            opts.cache_disk_dir = std::filesystem::path(*v);
        } else if (arg == "--cache-prompt") {
            opts.cache_prompt = true;
        } else if (arg == "--no-cache-prompt") {
            opts.cache_prompt = false;
        } else if (arg == "--prompt-learn") {
            opts.prompt_learn = true;
        } else if (arg == "--no-prompt-learn") {
            opts.prompt_learn = false;
        } else if (arg == "--prompt-learn-min-tokens") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!parse_u32(arg, *v, opts.prompt_learn_min_tokens)) return false;
        } else if (arg == "--prompt-learn-min-hits") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!parse_u32(arg, *v, opts.prompt_learn_min_hits)) return false;
        } else if (arg == "--prompt-learn-max-pinned") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (!parse_u32(arg, *v, opts.prompt_learn_max_pinned)) return false;
        } else if (arg == "--lora") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto parsed = engine::hooks::parse_lora_cli_spec(*v);
            if (!parsed.ok()) {
                err = parsed.status().message;
                return false;
            }
            for (const auto& existing : opts.lora_specs) {
                if (existing.id == parsed.value().id) {
                    err = "duplicate --lora adapter id '" + parsed.value().id + "'";
                    return false;
                }
            }
            opts.lora_specs.push_back(std::move(parsed.value()));
        } else if (arg == "--lora-default") {
            auto v = require_next(i, arg);
            if (!v) return false;
            auto parsed = engine::hooks::parse_lora_default_cli_spec(*v);
            if (!parsed.ok()) {
                err = parsed.status().message;
                return false;
            }
            opts.lora_default_specs.push_back(std::move(parsed.value()));
        } else if (arg == "--elastic-kv") {
            opts.elastic_kv = true;
        } else if (arg == "--no-elastic-kv") {
            opts.elastic_kv = false;
        } else if (arg == "--elastic-kv-near") {
            auto v = require_next(i, arg);
            if (!v) return false;
            uint32_t parsed = 0u;
            if (!parse_u32(arg, *v, parsed) || parsed == 0u ||
                (parsed % engine::kernels::kKvBlockSize) != 0u) {
                err = "invalid --elastic-kv-near '" + std::string(*v) +
                      "' (expected positive multiple of " + std::to_string(engine::kernels::kKvBlockSize) + ")";
                return false;
            }
            opts.elastic_kv             = true;
            opts.elastic_kv_near_tokens = parsed;
        } else if (arg == "--jinja" || arg == "--metrics") {
            // llama-server's: always so here
        } else if (arg == "--spec-type") {
            auto v = require_next(i, arg);
            if (!v) return false;
            if (*v != "draft-dflash") {
                err = "--spec-type " + std::string(*v) + " is not in this engine (only draft-dflash, with -md)";
                return false;
            }
        } else if (arg == "-ngl" || arg == "--gpu-layers" || arg == "--n-gpu-layers" || arg == "-ngld" ||
                   arg == "--gpu-layers-draft" || arg == "--n-gpu-layers-draft" || arg == "-fit" || arg == "--fit" ||
                   arg == "-lm" || arg == "--load-mode" || arg == "-ctkd" || arg == "--cache-type-k-draft" ||
                   arg == "-ctvd" || arg == "--cache-type-v-draft" || arg == "-a" || arg == "--alias" ||
                   arg == "-dev" || arg == "--device" || arg == "-lv" || arg == "--verbosity") {
            // llama-server's, so that its command starts this engine too: the engine decides these itself
            auto v = require_next(i, arg);
            if (!v) return false;
            std::cerr << "[valinor-server] " << arg << " " << *v << ": decided by the engine, not used\n";
        } else {
            err = "unrecognized option: " + std::string(arg);
            return false;
        }
    }
    return true;
}

uint64_t compute_lora_vram_bytes_for_autopilot(
    const std::vector<engine::hooks::LoraCliSpec>& specs,
    uint32_t max_batch) {
    if (specs.empty()) {
        return 0u;
    }
    uint64_t total_bytes    = 0u;
    size_t   valid_adapters = 0u;
    for (const auto& ls : specs) {
        auto est = engine::hooks::estimate_lora_gguf_vram_bytes(ls.path);
        if (est.ok()) {
            total_bytes += est.value();
            ++valid_adapters;
        } else {
            (void)core::log_diag_warn(
                "server",
                "lora",
                "Skipping unreadable LoRA GGUF during Autopilot VRAM estimation",
                "adapter_id=" + ls.id + " path=" + ls.path.string() + " error=" + est.status().to_string(),
                "Verify --lora <[id=]path[:scale]> points to a readable GGUF LoRA adapter file.");
        }
    }
    if (valid_adapters > 0u) {
        total_bytes +=
            static_cast<uint64_t>(std::max<uint32_t>(max_batch, 32u)) *
            engine::hooks::kMaxLoraRank * sizeof(float);
    }
    return total_bytes;
}

int run_autopilot_dry_run(const ServerCliOptions& opts, const std::vector<std::string>& raw_args) {
    if (opts.model_path.empty()) {
        (void)core::log_diag_error(
            "server",
            "cli",
            "Missing required model flag '-m' / '--model' for --valinor-auto-dry-run",
            "flag=-m/--model not provided",
            "Pass '-m <path/to/model.gguf>' with '--valinor-auto-dry-run' (run 'valinor-server --help' for usage).");
        return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    core::RealEnvProvider env;
    core::RealHwProbe     probe;
    auto hw_res = probe.probe(env);
    if (!hw_res.ok()) {
        (void)core::log_diag_error(
            "server",
            "hw-probe",
            "Hardware probe failed during --valinor-auto-dry-run",
            "error=" + hw_res.status().to_string(),
            "Verify AMD ROCm/HIP driver installation, /dev/kfd + /dev/dri permissions, or DXGI adapter access.");
        return 1;
    }
    auto model_res = core::read_gguf_summary(opts.model_path);
    if (!model_res.ok()) {
        (void)core::log_diag_error(
            "server",
            "gguf",
            "Failed reading model GGUF metadata",
            "path=" + opts.model_path.string() + " error=" + model_res.status().to_string(),
            "Verify the GGUF path exists, is readable, and is not truncated or corrupted (re-download if checksum fails).");
        return 1;
    }

    core::AutopilotInput inp{};
    inp.hw         = std::move(hw_res.value());
    inp.model      = std::move(model_res.value());
    inp.overrides  = core::parse_user_overrides(raw_args, env);
    inp.config_dir = opts.config_dir.empty() ? core::default_config_dir(env) : opts.config_dir;

    if (!opts.draft_path.empty()) {
        auto dr = core::read_gguf_summary(opts.draft_path);
        if (!dr.ok()) {
            (void)core::log_diag_error(
                "server",
                "gguf",
                "Failed reading draft GGUF metadata",
                "path=" + opts.draft_path.string() + " error=" + dr.status().to_string(),
                "Verify the -md draft GGUF file path and integrity, or omit -md.");
            return 1;
        }
        inp.drafter = std::move(dr.value());
    }
    if (!opts.mmproj_path.empty()) {
        std::error_code ec;
        inp.overrides.has_mmproj   = true;
        inp.overrides.mmproj_bytes = std::filesystem::file_size(opts.mmproj_path, ec);
    }
    if (!opts.lora_specs.empty()) {
        const uint32_t est_ub =
            (opts.n_ubatch.has_value() && *opts.n_ubatch > 0u)
                ? *opts.n_ubatch
                : ((inp.overrides.n_ubatch.has_value() && *inp.overrides.n_ubatch > 0)
                       ? static_cast<uint32_t>(*inp.overrides.n_ubatch)
                       : ((inp.overrides.n_batch.has_value() && *inp.overrides.n_batch > 0)
                              ? static_cast<uint32_t>(*inp.overrides.n_batch)
                              : 2048u));
        inp.lora_weights_bytes = compute_lora_vram_bytes_for_autopilot(opts.lora_specs, est_ub);
    }
    inp.overrides.ignore_busy_gpus = inp.overrides.ignore_busy_gpus || opts.ignore_busy_gpus;

    auto plan = core::plan_autopilot(inp);
    if (plan.supported && !opts.mmproj_path.empty()) {
        constexpr uint64_t kMiB = 1024ull * 1024ull;
        if (!opts.mmproj_offload) {
            plan.planned_vision_extra_mib = 0u;
            plan.planned_total_vram_mib   =
                plan.planned_static_weights_mib + plan.planned_state_kv_mib +
                plan.planned_scratch_mib + plan.planned_dynamic_pool_mib +
                plan.planned_lora_mib;
        } else {
            auto vis_est        = engine::vision::MuseVisionEncoder::estimate_required_dynamic_pool_bytes(opts.mmproj_path);
            auto vis_stream_est = engine::vision::MuseVisionEncoder::estimate_streaming_dynamic_pool_bytes(opts.mmproj_path);
            if (vis_est.ok() && vis_stream_est.ok()) {
                uint64_t r0_cap_bytes = 0u;
                if (plan.planned_vram_budget_mib > 0u) {
                    const uint64_t safety_mib =
                        (!plan.ranks.empty() && plan.ranks[0].vram_budget_mib > 0u) ? 128u : 256u;
                    r0_cap_bytes = (plan.planned_vram_budget_mib > safety_mib)
                                       ? ((plan.planned_vram_budget_mib - safety_mib) * kMiB)
                                       : 0u;
                }
                const uint64_t existing_r0_dyn = plan.planned_dynamic_pool_mib * kMiB;
                const uint64_t r0_pre_vision_bytes =
                    (plan.planned_static_weights_mib + plan.planned_state_kv_mib +
                     plan.planned_scratch_mib + plan.planned_lora_mib) * kMiB + existing_r0_dyn;

                engine::vision::VisionPoolSizingInput vsin{};
                vsin.full_vram_bytes         = vis_est.value();
                vsin.streaming_vram_bytes    = vis_stream_est.value();
                vsin.existing_dyn_pool_bytes = existing_r0_dyn;
                vsin.has_rank0_headroom      = (r0_cap_bytes > 0u);
                vsin.rank0_headroom_bytes    = (r0_cap_bytes > r0_pre_vision_bytes)
                                                   ? (r0_cap_bytes - r0_pre_vision_bytes)
                                                   : 0u;
                vsin.lazy_gpu                = opts.mmproj_lazy_gpu.value_or(plan.active ? plan.mmproj_lazy_gpu : true);

                const uint64_t vis_extra = engine::vision::compute_vision_dynamic_pool_extra_bytes(vsin);
                if (engine::vision::should_downgrade_vision_to_lazy_gpu(vsin)) {
                    plan.mmproj_lazy_gpu = true;
                    plan.warnings.push_back(
                        "Vision --no-mmproj-lazy-gpu exceeds Rank-0 local VRAM headroom; "
                        "auto-downgraded to lazy streaming GPU mode.");
                }
                plan.planned_vision_extra_mib = (vis_extra + kMiB - 1u) / kMiB;
                plan.planned_total_vram_mib   =
                    plan.planned_static_weights_mib + plan.planned_state_kv_mib +
                    plan.planned_scratch_mib + plan.planned_dynamic_pool_mib +
                    plan.planned_vision_extra_mib + plan.planned_lora_mib;
            }
        }
    }
    const auto t1   = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (opts.dry_run_json || inp.overrides.dry_run_json) {
        std::cout << core::format_autopilot_plan_json(plan) << "\n";
    } else {
        std::cout << core::format_autopilot_plan_text(plan);
        std::cout << "  dry_run_elapsed_ms : " << ms << "\n";
    }
    return 0;
}

struct DrafterAuxOwners {
    std::unique_ptr<engine::spec::DFlash2Drafter> dflash;
    std::unique_ptr<engine::spec::SuffixDrafter>  suffix;
};

struct LoadedBundleMeta {
    uint32_t resolved_draft_n_max        = 15u;
    float    resolved_tree_alpha         = 0.7f;
    float    resolved_tree_min_p         = 0.02f;
    bool     resolved_suffix_draft       = true;
    uint32_t resolved_parallel           = 1u;
    bool     resolved_kv_host_sparse     = false;
    int64_t  resolved_cache_ram_mib      = 0;
    int64_t  resolved_cache_disk_mib     = 16384;
};

core::Result<server::LoadedModelBundle> load_native_model_bundle(
    const ServerCliOptions& base_opts,
    const std::vector<std::string>& raw_args,
    const server::ModelLoadSpec& spec,
    bool is_initial_load,
    LoadedBundleMeta* out_meta = nullptr) {
    if (auto vst = server::validate_local_gguf_path(spec.model_path, base_opts.models_dir, "model"); !vst.ok()) {
        (void)core::log_diag_error(
            "server",
            "gguf",
            "Model GGUF path validation failed",
            "path=" + spec.model_path + " error=" + vst.to_string(),
            "Verify the -m / --model file path is a local regular GGUF file (within --models-dir if set).");
        return vst;
    }
    const std::filesystem::path model_path(spec.model_path);
    std::error_code ec;

    std::filesystem::path draft_path =
        !spec.draft_model_path.empty() ? std::filesystem::path(spec.draft_model_path) : std::filesystem::path{};
    if (!draft_path.empty()) {
        if (auto vst = server::validate_local_gguf_path(spec.draft_model_path, base_opts.models_dir, "draft_model"); !vst.ok()) {
            (void)core::log_diag_error(
                "server",
                "drafter",
                "Draft model GGUF path validation failed",
                "path=" + spec.draft_model_path + " error=" + vst.to_string(),
                "Verify the -md / --draft-model file path or omit -md to run without speculative drafting.");
            return vst;
        }
    }

    std::filesystem::path mmproj_path =
        !spec.mmproj_path.empty() ? std::filesystem::path(spec.mmproj_path) : std::filesystem::path{};
    if (!mmproj_path.empty()) {
        if (auto vst = server::validate_local_gguf_path(spec.mmproj_path, base_opts.models_dir, "mmproj"); !vst.ok()) {
            (void)core::log_diag_error(
                "server",
                "vision",
                "Vision projector (--mmproj) GGUF path validation failed",
                "path=" + spec.mmproj_path + " error=" + vst.to_string(),
                "Verify the --mmproj file path or omit --mmproj to run text-only.");
            return vst;
        }
    }

    std::filesystem::path loop_adapter_path =
        !spec.loop_adapter_path.empty() ? std::filesystem::path(spec.loop_adapter_path) : std::filesystem::path{};
    if (!loop_adapter_path.empty()) {
        if (auto vst = server::validate_local_gguf_path(spec.loop_adapter_path, base_opts.models_dir, "loop_adapter"); !vst.ok()) {
            (void)core::log_diag_error(
                "server",
                "gguf",
                "Loop adapter GGUF path validation failed",
                "path=" + spec.loop_adapter_path + " error=" + vst.to_string(),
                "Verify the --loop-adapter file path or omit --loop-adapter.");
            return vst;
        }
    }

    core::RealEnvProvider env;

    // 1. Load clean-room DFA UTF-8 BPE tokenizer & Jinja chat template directly from GGUF
    auto tok_res = engine::vocab::Tokenizer::load_from_gguf_path(model_path);
    if (!tok_res.ok()) {
        (void)core::log_diag_error(
            "server",
            "gguf",
            "Failed reading GGUF model/tokenizer metadata",
            "path=" + model_path.string() + " error=" + tok_res.status().to_string(),
            "Verify the GGUF file is complete, readable, and not corrupted (check SHA-256 or re-download).");
        return tok_res.status();
    }
    auto tokenizer = std::move(tok_res.value());

    const std::string bos_str =
        (tokenizer.bos_token_id() >= 0) ? std::string(tokenizer.token_text(tokenizer.bos_token_id())) : std::string{};
    const std::string eos_str =
        (tokenizer.eos_token_id() >= 0) ? std::string(tokenizer.token_text(tokenizer.eos_token_id())) : std::string{};
    auto tmpl_res = server::ChatTemplateEngine::create(tokenizer.chat_template(), bos_str, eos_str);
    if (!tmpl_res.ok()) {
        (void)core::log_diag_warn(
            "server",
            "chat-template",
            "GGUF chat_template parse failed; applied ChatML fallback",
            "path=" + model_path.string() + " error=" + tmpl_res.status().to_string() + " fallback=ChatML",
            "Inspect tokenizer.chat_template in the GGUF if chat formatting differs from expected.");
        tmpl_res = server::ChatTemplateEngine::create("", bos_str, eos_str);
    }

    // 2. Discover HIP GPU(s) & optionally consult Autopilot
    auto devs = engine::runtime::query_hip_device_info();
    if (!devs.ok()) {
        (void)core::log_diag_error(
            "server",
            "hw-probe",
            "HIP GPU enumeration failed",
            "error=" + devs.status().to_string(),
            "Verify AMD ROCm/HIP driver installation, /dev/kfd + /dev/dri permissions, and HIP_VISIBLE_DEVICES.");
        return devs.status();
    }
    auto pref = engine::runtime::select_preferred_hip_device(devs.value());
    if (!pref.ok()) {
        (void)core::log_diag_error(
            "server",
            "hw-probe",
            "No compatible Wave32 RDNA 3/4 GPU selected",
            "devices_found=" + std::to_string(devs.value().size()) + " error=" + pref.status().to_string(),
            "Ensure a supported RDNA 3/4 (gfx11/gfx12) GPU is visible via HIP_VISIBLE_DEVICES, or use Valinor Classic for RDNA 2.");
        return pref.status();
    }
    const int device_id = pref.value();
    core::GpuArch gpu_arch = core::GpuArch::Unknown;
    for (const auto& d : devs.value()) {
        if (d.device_id == device_id) {
            gpu_arch = d.arch;
            break;
        }
    }

    std::optional<core::KvDtype>            spec_kv_k_core;
    std::optional<engine::kernels::KvDtype> spec_kv_k;
    if (spec.kv_k.has_value()) {
        const auto dt = core::parse_kv_dtype(*spec.kv_k);
        if (!dt.has_value()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid kv_k dtype: " + *spec.kv_k);
        }
        spec_kv_k_core = *dt;
        spec_kv_k      = map_core_kv_dtype(*dt);
    }
    std::optional<core::KvDtype>            spec_kv_v_core;
    std::optional<engine::kernels::KvDtype> spec_kv_v;
    if (spec.kv_v.has_value()) {
        const auto dt = core::parse_kv_dtype(*spec.kv_v);
        if (!dt.has_value()) {
            return core::Status::Error(core::ErrorCode::InvalidArgument, "invalid kv_v dtype: " + *spec.kv_v);
        }
        spec_kv_v_core = *dt;
        spec_kv_v      = map_core_kv_dtype(*dt);
    }

    const bool has_explicit_ctx  = spec.ctx.has_value() || (is_initial_load && base_opts.n_ctx.has_value());
    const bool has_explicit_kv_k = spec_kv_k.has_value() || (is_initial_load && base_opts.kv_k.has_value());
    const bool has_explicit_kv_v = spec_kv_v.has_value() || (is_initial_load && base_opts.kv_v.has_value());
    const bool has_explicit_tp   = spec.tp.has_value() || (is_initial_load && base_opts.tp_world_size.has_value());
    const bool has_explicit_par  = spec.parallel.has_value() || base_opts.parallel_slots.has_value();

    uint32_t                 resolved_ctx                = spec.ctx.value_or(base_opts.n_ctx.value_or(4096u));
    uint32_t                 resolved_ubatch             = base_opts.n_ubatch.value_or(512u);
    engine::kernels::KvDtype resolved_kv_k               = spec_kv_k.value_or(base_opts.kv_k.value_or(engine::kernels::KvDtype::F16));
    engine::kernels::KvDtype resolved_kv_v               = spec_kv_v.value_or(base_opts.kv_v.value_or(engine::kernels::KvDtype::F16));
    uint32_t                 resolved_split_k            = 0u;
    uint32_t                 resolved_tp_q8_threshold    = base_opts.tp_q8_prefill_threshold.value_or(
        env.is_set("VALINOR_TP_Q8_PREFILL_THRESHOLD")
            ? static_cast<uint32_t>(std::max<int64_t>(0, env.get_int("VALINOR_TP_Q8_PREFILL_THRESHOLD", 64)))
            : 64u);
    bool                     resolved_gfx12_native_wmma  = (gpu_arch == core::GpuArch::Gfx12);
    if (auto vgw = env.get("VALINOR_GFX12_NATIVE_WMMA"); vgw.has_value()) {
        if (auto m = core::parse_gfx12_native_wmma_mode(*vgw); m.has_value()) {
            resolved_gfx12_native_wmma = (*m == core::Gfx12NativeWmmaMode::Auto)
                                             ? (gpu_arch == core::GpuArch::Gfx12)
                                             : (*m == core::Gfx12NativeWmmaMode::On);
        }
    }
    if (base_opts.gfx12_native_wmma_mode.has_value()) {
        resolved_gfx12_native_wmma = (*base_opts.gfx12_native_wmma_mode == core::Gfx12NativeWmmaMode::Auto)
                                         ? (gpu_arch == core::GpuArch::Gfx12)
                                         : (*base_opts.gfx12_native_wmma_mode == core::Gfx12NativeWmmaMode::On);
    }
    const bool               default_gfx12_tiled         = (gpu_arch == core::GpuArch::Gfx12) && resolved_gfx12_native_wmma;
    bool                     resolved_gfx12_tiled_act    = default_gfx12_tiled;
    if (auto vta = env.get("VALINOR_GFX12_TILED_ACT"); vta.has_value()) {
        if (auto m = core::parse_gfx12_tiled_act_mode(*vta); m.has_value()) {
            resolved_gfx12_tiled_act = (*m == core::Gfx12TiledActMode::Auto)
                                           ? default_gfx12_tiled
                                           : (*m == core::Gfx12TiledActMode::On);
        }
    }
    if (base_opts.gfx12_tiled_act_mode.has_value()) {
        resolved_gfx12_tiled_act = (*base_opts.gfx12_tiled_act_mode == core::Gfx12TiledActMode::Auto)
                                       ? default_gfx12_tiled
                                       : (*base_opts.gfx12_tiled_act_mode == core::Gfx12TiledActMode::On);
    }
    float                    resolved_tree_alpha         = 0.7f;
    float                    resolved_tree_min_p         = 0.02f;
    uint32_t                 resolved_draft_n_max        = base_opts.spec_draft_n_max.value_or(15u);
    uint32_t                 resolved_tp                 = spec.tp.value_or(base_opts.tp_world_size.value_or(0u));
    bool                     resolved_suffix_draft       = base_opts.suffix_draft_override.value_or(true);
    uint32_t                 resolved_suffix_depth       = base_opts.suffix_depth_override.value_or(
        base_opts.spec_draft_n_max.value_or(8u)); // asked for longer guesses: from repeated text too
    bool                     resolved_kv_host_sparse     = spec.kv_host_sparse.value_or(
        base_opts.kv_host_sparse.value_or(
            env.is_set("VALINOR_KV_HOST_SPARSE") ? env.get_bool("VALINOR_KV_HOST_SPARSE", false) : false));
    bool                     resolved_ubatch_fit_nkv     = base_opts.ubatch_fit_nkv.value_or(false);
    bool                     resolved_skip_prefill_taps  = base_opts.spec_skip_prefill_taps.value_or(false);
    uint32_t                 resolved_spec_prefill_evict = base_opts.spec_prefill_evict.value_or(0u);
    bool                     resolved_host_embed         = base_opts.host_embed.value_or(false);
    bool                     resolved_host_drafter_fc    = base_opts.host_drafter_fc.value_or(
        env.is_set("VALINOR_HOST_DRAFTER_FC")
            ? (env.get_int("VALINOR_HOST_DRAFTER_FC", 0) != 0)
            : false);
    uint32_t                 resolved_overflow_ffn       = base_opts.overflow_ffn_layers.value_or(0u);
    uint32_t                 resolved_parallel           = spec.parallel.value_or(base_opts.parallel_slots.value_or(1u));
    int64_t                  resolved_cache_ram_mib      = base_opts.cache_ram_mib.value_or(
        env.is_set("VALINOR_CACHE_RAM") ? std::max<int64_t>(0, env.get_int("VALINOR_CACHE_RAM", 0)) : 0);
    int64_t                  resolved_cache_disk_mib     = base_opts.cache_disk_mib.value_or(
        env.is_set("VALINOR_CACHE_DISK") ? std::max<int64_t>(0, env.get_int("VALINOR_CACHE_DISK", 16384)) : 16384);
    std::optional<core::AutopilotPlan> active_plan;
    std::vector<core::GpuDeviceInfo>   probed_gpus;
    auto model_summary_res = core::read_gguf_summary(model_path);

    bool env_tp_auto = false;
    if (!has_explicit_tp) {
        if (auto vtp = env.get("VALINOR_TP"); vtp.has_value()) {
            if (auto parsed = core::parse_valinor_tp_env(*vtp); parsed.has_value()) {
                if (parsed->explicit_world_size.has_value()) {
                    resolved_tp = static_cast<uint32_t>(*parsed->explicit_world_size);
                } else if (parsed->enabled) {
                    env_tp_auto = true;
                }
            }
        }
    }

    if (base_opts.valinor_auto) {
        core::RealHwProbe probe;
        auto hw_res = probe.probe(env);
        if (hw_res.ok() && model_summary_res.ok()) {
            probed_gpus = hw_res.value().gpus;
            core::AutopilotInput inp{};
            inp.hw         = std::move(hw_res.value());
            inp.model      = model_summary_res.value();
            inp.overrides  = core::parse_user_overrides(raw_args, env);
            if (spec.ctx.has_value())      inp.overrides.n_ctx          = static_cast<int32_t>(*spec.ctx);
            if (spec.tp.has_value())       inp.overrides.tp_world_size  = static_cast<int32_t>(*spec.tp);
            if (spec.parallel.has_value()) inp.overrides.parallel_slots = static_cast<int32_t>(*spec.parallel);
            if (spec_kv_k_core.has_value()) {
                inp.overrides.kv_k_dtype = *spec_kv_k_core;
                inp.overrides.src_kv_k   = core::SettingSource::Cli;
            }
            if (spec_kv_v_core.has_value()) {
                inp.overrides.kv_v_dtype = *spec_kv_v_core;
                inp.overrides.src_kv_v   = core::SettingSource::Cli;
            }
            if (spec.kv_host_sparse.has_value()) {
                inp.overrides.kv_host_sparse  = *spec.kv_host_sparse;
                inp.overrides.src_host_sparse = core::SettingSource::Cli;
            }
            inp.config_dir = base_opts.config_dir.empty() ? core::default_config_dir(env) : base_opts.config_dir;
            if (!draft_path.empty()) {
                if (auto dr = core::read_gguf_summary(draft_path); dr.ok()) {
                    inp.drafter = std::move(dr.value());
                }
            }
            if (!mmproj_path.empty()) {
                inp.overrides.has_mmproj   = true;
                inp.overrides.mmproj_bytes = std::filesystem::file_size(mmproj_path, ec);
            }
            if (!base_opts.lora_specs.empty()) {
                const uint32_t est_ub =
                    (base_opts.n_ubatch.has_value() && *base_opts.n_ubatch > 0u)
                        ? *base_opts.n_ubatch
                        : ((inp.overrides.n_ubatch.has_value() && *inp.overrides.n_ubatch > 0)
                               ? static_cast<uint32_t>(*inp.overrides.n_ubatch)
                               : ((inp.overrides.n_batch.has_value() && *inp.overrides.n_batch > 0)
                                      ? static_cast<uint32_t>(*inp.overrides.n_batch)
                                      : 2048u));
                inp.lora_weights_bytes = compute_lora_vram_bytes_for_autopilot(base_opts.lora_specs, est_ub);
            }
            const auto plan = core::plan_autopilot(inp);
            for (const auto& w : plan.warnings) {
                (void)core::log_diag_warn(
                    "server",
                    "autopilot",
                    w,
                    "model=" + model_path.string(),
                    "Run 'valinor-server --valinor-auto-dry-run -m <model.gguf>' to inspect or adjust overrides.");
            }
            if (!plan.supported && !plan.reject_reason.empty()) {
                const bool is_compat =
                    (plan.model_tier == core::ModelSupportTier::Unsupported) ||
                    model_summary_res.value().has_dropped_legacy_quants();
                const bool is_oom =
                    (plan.reject_reason.find("OOM guard") != std::string::npos);
                const bool is_perm =
                    (plan.reject_reason.find("permission") != std::string::npos) ||
                    (plan.reject_reason.find("renderD") != std::string::npos);
                const core::ErrorCode rej_code =
                    is_compat ? core::ErrorCode::UnsupportedFormat
                              : (is_oom ? core::ErrorCode::OutOfMemory
                                        : (is_perm ? core::ErrorCode::PermissionDenied
                                                   : core::ErrorCode::UnsupportedHardware));
                const std::string_view rej_sub =
                    is_compat ? "model-compat" : (is_oom ? "vram" : "hw-probe");
                const std::string_view rej_fix =
                    is_compat ? "Use a supported model architecture / Tier-A quant (Q4_K_M, IQ4_KS, IQ3_S, Q8_0, BF16) or select Valinor Classic."
                              : (is_oom ? "Enable --dense-host-stream, lower --ctx-size / -ctk q8 -ctv q4, disable -md, or pick a smaller quant."
                                        : (is_perm ? "Add user to 'render'/'video' group, run 'chmod 666 /dev/dri/renderD*', or enable LXC /dev/dri passthrough."
                                                   : "Close competing GPU processes, verify HIP_VISIBLE_DEVICES, or select Valinor Classic for RDNA 2 GPUs."));
                (void)core::log_diag_error(
                    "server",
                    rej_sub,
                    "Autopilot rejected model/hardware configuration",
                    "model=" + model_path.string() + " detail=" + plan.reject_reason,
                    rej_fix);
                return core::Status::Error(
                    rej_code,
                    "Autopilot rejected configuration: " + plan.reject_reason);
            }
            if (plan.active && plan.supported) {
                active_plan = plan;
                if (!has_explicit_ctx && plan.n_ctx > 0) {
                    resolved_ctx = static_cast<uint32_t>(plan.n_ctx);
                }
                if (!base_opts.n_ubatch.has_value() && plan.n_ubatch > 0) {
                    resolved_ubatch = static_cast<uint32_t>(plan.n_ubatch);
                }
                if (!has_explicit_kv_k) {
                    resolved_kv_k = map_core_kv_dtype(plan.kv_k_dtype);
                }
                if (!has_explicit_kv_v) {
                    resolved_kv_v = map_core_kv_dtype(plan.kv_v_dtype);
                }
                if (plan.gemm_split_k > 0) {
                    resolved_split_k = static_cast<uint32_t>(plan.gemm_split_k);
                }
                if (!base_opts.tp_q8_prefill_threshold.has_value()) {
                    resolved_tp_q8_threshold = static_cast<uint32_t>(std::max<int32_t>(0, plan.tp_q8_prefill_threshold));
                }
                if (!base_opts.gfx12_native_wmma_mode.has_value() ||
                    *base_opts.gfx12_native_wmma_mode == core::Gfx12NativeWmmaMode::Auto) {
                    resolved_gfx12_native_wmma = plan.gfx12_native_wmma;
                }
                if (!base_opts.gfx12_tiled_act_mode.has_value() ||
                    *base_opts.gfx12_tiled_act_mode == core::Gfx12TiledActMode::Auto) {
                    resolved_gfx12_tiled_act = plan.gfx12_tiled_act;
                }
                if (resolved_tp == 0u && !plan.is_same_gpu_tp && plan.world_size >= 2) {
                    resolved_tp = static_cast<uint32_t>(plan.world_size);
                }
                resolved_tree_alpha = static_cast<float>(plan.tree_alpha);
                resolved_tree_min_p = static_cast<float>(plan.tree_min_p);
                if (!base_opts.spec_draft_n_max.has_value() && plan.draft_n_max > 0) {
                    resolved_draft_n_max = static_cast<uint32_t>(plan.draft_n_max);
                }
                if (!base_opts.suffix_draft_override.has_value()) {
                    resolved_suffix_draft = (plan.suffix_lookup_depth > 0);
                }
                if (!base_opts.suffix_depth_override.has_value() && !base_opts.spec_draft_n_max.has_value() &&
                    plan.suffix_lookup_depth > 0) {
                    resolved_suffix_depth = static_cast<uint32_t>(plan.suffix_lookup_depth);
                }
                resolved_kv_host_sparse = plan.kv_host_sparse;
                if (!base_opts.ubatch_fit_nkv.has_value()) {
                    resolved_ubatch_fit_nkv = plan.ubatch_fit_nkv;
                }
                if (!base_opts.spec_skip_prefill_taps.has_value()) {
                    resolved_skip_prefill_taps = plan.spec_skip_prefill_taps;
                }
                if (!base_opts.spec_prefill_evict.has_value() && plan.spec_prefill_evict_tokens > 0) {
                    resolved_spec_prefill_evict = static_cast<uint32_t>(plan.spec_prefill_evict_tokens);
                }
                if (!base_opts.host_embed.has_value()) {
                    resolved_host_embed = plan.host_embed;
                }
                if (!base_opts.host_drafter_fc.has_value() && !env.is_set("VALINOR_HOST_DRAFTER_FC")) {
                    resolved_host_drafter_fc = plan.host_drafter_fc;
                }
                if (!base_opts.overflow_ffn_layers.has_value()) {
                    resolved_overflow_ffn = plan.host_stream_ffn_layers;
                }
                if (!has_explicit_par && plan.parallel_slots > 0) {
                    resolved_parallel = std::clamp<uint32_t>(
                        static_cast<uint32_t>(plan.parallel_slots), 1u, engine::runtime::kMaxParallelSlots);
                }
                if (!base_opts.cache_ram_mib.has_value()) {
                    resolved_cache_ram_mib = std::max<int64_t>(0, plan.cache_ram_mib);
                }
                if (!base_opts.cache_disk_mib.has_value()) {
                    resolved_cache_disk_mib = std::max<int64_t>(0, plan.cache_disk_mib);
                }
                if (const auto orig_draft = draft_path;
                    core::apply_autopilot_draft_decision(plan, draft_path)) {
                    (void)core::log_diag_warn(
                        "server",
                        "drafter",
                        "Autopilot disabled drafter for local-VRAM fit",
                        "draft_file=" + orig_draft.string() +
                            " planned_vram_mib=" + std::to_string(plan.planned_total_vram_mib) +
                            " budget_mib=" + std::to_string(plan.planned_vram_budget_mib) +
                            " status=disabled",
                        "Enable --dense-host-stream, lower --ctx-size / -ctk q8 -ctv q4, or omit -md.");
                }
            }
        }
    }
    if (base_opts.dense_host_stream.has_value()) {
        if (!*base_opts.dense_host_stream) {
            if (!base_opts.host_embed.has_value())          resolved_host_embed      = false;
            if (!base_opts.host_drafter_fc.has_value())     resolved_host_drafter_fc = false;
            if (!base_opts.overflow_ffn_layers.has_value()) resolved_overflow_ffn    = 0u;
        } else if (!base_opts.valinor_auto && !base_opts.host_embed.has_value()) {
            resolved_host_embed = true;
        }
    }
    if (resolved_tp == 0u && env_tp_auto) {
        const bool preserve_order =
            env.is_set("HIP_VISIBLE_DEVICES") || env.is_set("ROCR_VISIBLE_DEVICES");
        const auto tp_devs = engine::runtime::filter_tp_hip_devices(devs.value(), preserve_order);
        resolved_tp = (tp_devs.size() >= 2u) ? static_cast<uint32_t>(tp_devs.size()) : 1u;
    }

    // 3. Create & load model runner
    auto runner_res = engine::ModelRegistry::global().create_for_gguf(model_path);
    if (!runner_res.ok()) {
        (void)core::log_diag_error(
            "server",
            "model-compat",
            "Failed creating runner for model GGUF",
            "path=" + model_path.string() + " error=" + runner_res.status().to_string(),
            "Verify the GGUF architecture is supported by Valinor Native or select Valinor Classic in valinor-launcher.");
        return runner_res.status();
    }
    auto runner = std::move(runner_res.value());

    engine::EngineLoadConfig lcfg{};
    lcfg.model_path                = model_path;
    lcfg.max_ctx                   = resolved_ctx;
    lcfg.max_prefill_chunk         = resolved_ubatch;
    lcfg.max_parallel_slots        = resolved_parallel;
    if (base_opts.elastic_kv) {
        server::ElasticKvBudgetInput ekin{};
        ekin.kv_k_dtype            = resolved_kv_k;
        ekin.kv_v_dtype            = resolved_kv_v;
        ekin.has_explicit_kv_k     = has_explicit_kv_k;
        ekin.has_explicit_kv_v     = has_explicit_kv_v;
        ekin.requested_near_tokens = base_opts.elastic_kv_near_tokens;
        ekin.max_ctx               = resolved_ctx;
        ekin.max_prefill_chunk     = resolved_ubatch;
        ekin.max_parallel_slots    = resolved_parallel;
        if (active_plan.has_value() && !resolved_kv_host_sparse && model_summary_res.ok()) {
            const auto& ms = model_summary_res.value();
            const uint32_t ws = std::max<uint32_t>(
                1u,
                (resolved_tp > 0u) ? resolved_tp : static_cast<uint32_t>(std::max(1, active_plan->world_size)));
            ekin.rank0_kv_heads = (ms.head_count_kv > 0u)
                                      ? std::max<uint32_t>(1u, (ms.head_count_kv + ws - 1u) / ws)
                                      : 0u;
            ekin.head_dim = (ms.key_length > 0u)
                                ? ms.key_length
                                : ((ms.embedding_length > 0u && ms.head_count > 0u)
                                       ? (ms.embedding_length / ms.head_count)
                                       : 128u);
            ekin.swa_window = ms.sliding_window;
            if (ms.architecture == "nemotron_h_moe") {
                // Nemotron-H hybrid: attention layers are the non-Mamba/non-MoE layers (6 full layers on Cascade-3).
                ekin.n_full_layers = (ms.n_attn_layers > 0u)
                                         ? ms.n_attn_layers
                                         : ((ms.block_count > 0u) ? std::max<uint32_t>(1u, ms.block_count / 8u) : 0u);
                ekin.n_swa_layers  = 0u;
            } else if (ms.sliding_window > 0u && ms.architecture == "muse-glimmer") {
                ekin.n_full_layers = (ms.block_count + 3u) / 4u;
                ekin.n_swa_layers  = ms.block_count - ekin.n_full_layers;
            } else if (ms.sliding_window > 0u) {
                ekin.n_full_layers = 0u;
                ekin.n_swa_layers  = ms.block_count;
            } else {
                ekin.n_full_layers = ms.block_count;
                ekin.n_swa_layers  = 0u;
            }
            constexpr uint64_t kMiB = 1024ull * 1024ull;
            if (active_plan->planned_vram_budget_mib > active_plan->planned_total_vram_mib + 256u) {
                ekin.spare_vram_bytes =
                    (active_plan->planned_vram_budget_mib - active_plan->planned_total_vram_mib - 256u) * kMiB;
            }
            ekin.enforce_budget = (ekin.n_full_layers > 0u && ekin.rank0_kv_heads > 0u);
        }

        auto ek_plan_res = server::plan_server_elastic_kv_under_budget(ekin);
        if (!ek_plan_res.ok()) {
            (void)core::log_diag_error(
                "server",
                "elastic-kv",
                "Invalid Elastic KV near/far KV cache configuration",
                "near_k=" + std::string(engine::kernels::kv_dtype_name(resolved_kv_k)) +
                    " near_v=" + std::string(engine::kernels::kv_dtype_name(resolved_kv_v)) +
                    " near_window_tokens=" + std::to_string(base_opts.elastic_kv_near_tokens) +
                    " error=" + ek_plan_res.status().to_string(),
                "Use higher-precision near KV dtypes (e.g. -ctk f16 -ctv f16 or -ctk q8 -ctv q8) with --elastic-kv, or pass --no-elastic-kv when forcing Q4 KV.");
            return ek_plan_res.status();
        }
        const auto& ekp = ek_plan_res.value();
        if (ekp.bypassed_for_budget) {
            constexpr uint64_t kMiB = 1024ull * 1024ull;
            (void)core::log_diag_warn(
                "server",
                "elastic-kv",
                "Bypassed --elastic-kv to stay within Autopilot local VRAM budget",
                "kv_k=" + std::string(engine::kernels::kv_dtype_name(ekp.resolved_kv_k)) +
                    " kv_v=" + std::string(engine::kernels::kv_dtype_name(ekp.resolved_kv_v)) +
                    " budget_kv_mib=" + std::to_string(ekp.budget_kv_bytes / kMiB) +
                    " near_window_tokens=" + std::to_string(base_opts.elastic_kv_near_tokens),
                "Lower --ctx-size, reduce --elastic-kv-near, or pass --valinor-auto off with explicit -ctk/-ctv.");
        } else {
            resolved_kv_k = ekp.resolved_kv_k;
            resolved_kv_v = ekp.resolved_kv_v;
            lcfg.elastic_kv = ekp.elastic_cfg;
            if (ekp.promoted_k || ekp.promoted_v || ekp.shrunk_near_window) {
                (void)core::log_diag_info(
                    "server",
                    "elastic-kv",
                    "Configured Elastic KV within Autopilot KV VRAM budget",
                    "near_k=" + std::string(engine::kernels::kv_dtype_name(ekp.elastic_cfg.near_k_dtype)) +
                        " near_v=" + std::string(engine::kernels::kv_dtype_name(ekp.elastic_cfg.near_v_dtype)) +
                        " far_k=" + std::string(engine::kernels::kv_dtype_name(ekp.elastic_cfg.far_k_dtype)) +
                        " far_v=" + std::string(engine::kernels::kv_dtype_name(ekp.elastic_cfg.far_v_dtype)) +
                        " near_window_tokens=" + std::to_string(ekp.elastic_cfg.near_window_tokens),
                    "Pass explicit -ctk/-ctv and --elastic-kv-near to customize near/far KV tiers.");
            }
        }
    }
    lcfg.kv_k_dtype                = resolved_kv_k;
    lcfg.kv_v_dtype                = resolved_kv_v;
    lcfg.kv_backing                = resolved_kv_host_sparse
                                         ? engine::runtime::KvBackingMode::HostMappedSparse
                                         : engine::runtime::KvBackingMode::Vram;
    lcfg.enable_graphs             = !base_opts.no_graphs;
    lcfg.host_embed                = resolved_host_embed;
    lcfg.overflow_ffn_layers       = resolved_overflow_ffn;
    lcfg.dense_stream_decode_mode  = base_opts.dense_stream_decode;
    lcfg.ubatch_fit_nkv            = resolved_ubatch_fit_nkv;
    lcfg.spec_skip_prefill_taps    = resolved_skip_prefill_taps;
    lcfg.spec_prefill_evict_tokens = resolved_spec_prefill_evict;
    lcfg.tp_q8_prefill_threshold   = resolved_tp_q8_threshold;
    lcfg.gfx12_native_wmma         = resolved_gfx12_native_wmma;
    lcfg.gfx12_tiled_act           = resolved_gfx12_tiled_act;
    if (active_plan.has_value()) {
        if (active_plan->host_arena_mode == core::HostArenaMode::AllVram) {
            // CAT3-R5-H2: Explicit UINT64_MAX sentinel for unlimited ALL-VRAM placement so 0 bytes
            // unambiguously means 0 MiB VRAM experts (100% host RAM placement on tight GPUs).
            lcfg.moe_vram_expert_budget_bytes = std::numeric_limits<uint64_t>::max();
        } else {
            lcfg.moe_vram_expert_budget_bytes =
                active_plan->moe_vram_expert_budget_mib * 1024ull * 1024ull;
        }
    } else {
        lcfg.moe_vram_expert_budget_bytes = std::numeric_limits<uint64_t>::max();
    }
    lcfg.loop_adapter_path         = loop_adapter_path;
    lcfg.loop_start_override       = spec.loop_start;
    lcfg.loop_end_override         = spec.loop_end;
    lcfg.loop_count_override       = spec.loop_count;
    lcfg.loop_max_count_override   = spec.loop_max_count;
    lcfg.loop_kv_mode_override     = spec.loop_kv_mode;

    int rank0_device_id = device_id;
    if (base_opts.tp_same_gpu >= 2u) {
        lcfg.world = engine::runtime::WorldConfig::same_gpu_virtual_world(device_id, base_opts.tp_same_gpu, gpu_arch);
    } else if (active_plan.has_value() &&
               !active_plan->is_same_gpu_tp &&
               (resolved_tp == 0u || static_cast<uint32_t>(active_plan->world_size) == resolved_tp)) {
        auto mapped = engine::runtime::build_world_config_from_plan_and_hip_devices(
            *active_plan, probed_gpus, devs.value());
        if (mapped.ok()) {
            lcfg.world      = std::move(mapped.value());
            rank0_device_id = lcfg.world.ranks[0].device_id;
        } else {
            lcfg.world = engine::runtime::WorldConfig::single_gpu(device_id, gpu_arch);
        }
    } else if (resolved_tp >= 2u) {
        const bool preserve_order =
            env.is_set("HIP_VISIBLE_DEVICES") || env.is_set("ROCR_VISIBLE_DEVICES");
        const auto tp_devs = engine::runtime::filter_tp_hip_devices(devs.value(), preserve_order);
        if (tp_devs.size() >= resolved_tp) {
            engine::runtime::WorldConfig wcfg{};
            wcfg.rank             = 0u;
            wcfg.world_size       = resolved_tp;
            wcfg.same_gpu_virtual = false;
            wcfg.ranks.reserve(resolved_tp);
            for (uint32_t r = 0u; r < resolved_tp; ++r) {
                const auto& d = tp_devs[r];
                engine::runtime::RankDeviceInfo rinfo{};
                rinfo.rank               = r;
                rinfo.device_id          = d.device_id;
                rinfo.arch               = d.arch;
                rinfo.gfx_target_version = d.gfx_target_version;
                rinfo.vram_total_bytes   = d.vram_total_bytes;
                rinfo.vram_free_bytes    = d.vram_free_bytes;
                rinfo.bandwidth_gbps     = core::estimate_gpu_bandwidth_gbps(
                    d.gfx_target_version, d.vram_total_bytes / (1024ull * 1024ull), d.is_unified);
                rinfo.shard_weight       = 1.0 / static_cast<double>(resolved_tp);
                rinfo.is_unified         = d.is_unified;
                rinfo.name               = d.name;
                rinfo.pci_bus_id         = d.pci_bus_id;
                wcfg.ranks.push_back(std::move(rinfo));
            }
            lcfg.world      = std::move(wcfg);
            rank0_device_id = lcfg.world.ranks[0].device_id;
        } else {
            lcfg.world = engine::runtime::WorldConfig::single_gpu(device_id, gpu_arch);
        }
    } else {
        lcfg.world = engine::runtime::WorldConfig::single_gpu(device_id, gpu_arch);
    }

    const bool use_compact_drafter =
        (lcfg.world.world_size == 1u) && (lcfg.host_embed || lcfg.overflow_ffn_layers > 0u);
    const bool eff_host_drafter_fc =
        (lcfg.world.world_size == 1u) && resolved_host_drafter_fc;
    const uint32_t draft_max_ingest = use_compact_drafter ? 128u : 512u;

    uint64_t drafter_dyn_bytes = 0u;
    bool     use_tp_draft_shard = false;
    if (!draft_path.empty()) {
        auto dspec = engine::spec::read_dflash2_spec(draft_path);
        if (!dspec.ok()) {
            (void)core::log_diag_error(
                "server",
                "drafter",
                "Failed reading drafter GGUF specification",
                "draft_file=" + draft_path.string() + " error=" + dspec.status().to_string(),
                "Verify -md points to a valid DFlash2 drafter GGUF matching the target model, or omit -md.");
            return dspec.status();
        }
        lcfg.tap_layers = dspec.value().resolved_tap_layers();
        if (lcfg.world.world_size >= 2u) {
            core::TpDraftShardMode mode = core::TpDraftShardMode::Auto;
            if (base_opts.tp_draft_shard_mode.has_value()) {
                mode = *base_opts.tp_draft_shard_mode;
            } else if (auto v = env.get("VALINOR_TP_DRAFT_SHARD"); v.has_value()) {
                if (auto pm = core::parse_tp_draft_shard_mode(*v); pm.has_value()) {
                    mode = *pm;
                }
            }
            if (mode == core::TpDraftShardMode::On) {
                use_tp_draft_shard = true;
            } else if (mode == core::TpDraftShardMode::Off) {
                use_tp_draft_shard = false;
            } else if (active_plan.has_value() &&
                       static_cast<uint32_t>(active_plan->world_size) == lcfg.world.world_size) {
                use_tp_draft_shard = active_plan->tp_draft_shard;
            } else {
                use_tp_draft_shard = core::should_auto_tp_shard_drafter(
                    lcfg.world.world_size, dspec.value().n_layers);
            }
        }
        auto dyn_est = engine::spec::DFlash2Drafter::estimate_required_dynamic_pool_bytes(
            draft_path, lcfg.world.world_size, use_tp_draft_shard,
            eff_host_drafter_fc, draft_max_ingest);
        if (!dyn_est.ok()) {
            return dyn_est.status();
        }
        drafter_dyn_bytes = dyn_est.value();
    }
    uint64_t staging_2slot_bytes = 0u;
    if (lcfg.overflow_ffn_layers > 0u) {
        const uint64_t raw_layer_b =
            (model_summary_res.ok() && model_summary_res.value().ffn_dense_bytes > 0u &&
             model_summary_res.value().block_count > 0u)
                ? (model_summary_res.value().ffn_dense_bytes / model_summary_res.value().block_count)
                : (216ull << 20u);
        const uint64_t pad_b = std::min<uint64_t>(4ull << 20u, std::max<uint64_t>(65536ull, raw_layer_b / 16ull));
        const uint64_t per_rank_b =
            (raw_layer_b + pad_b + lcfg.world.world_size - 1u) / std::max<uint32_t>(1u, lcfg.world.world_size);
        staging_2slot_bytes = 2ull * ((per_rank_b + 255ull) & ~255ull) + (2ull << 20u);
    }
    const bool use_prefill_slab_staging =
        use_compact_drafter &&
        (lcfg.overflow_ffn_layers > 0u) &&
        (lcfg.spec_prefill_evict_tokens > 0u) &&
        (lcfg.max_parallel_slots == 1u) &&
        (drafter_dyn_bytes > 0u) &&
        ((active_plan.has_value() && active_plan->prefill_slab_decode_staging) ||
         (lcfg.max_prefill_chunk > 16u));
    if (!use_tp_draft_shard && lcfg.world.world_size >= 2u && drafter_dyn_bytes > 0u) {
        lcfg.dynamic_pool_bytes             = std::max<uint64_t>(lcfg.dynamic_pool_bytes, staging_2slot_bytes);
        lcfg.rank0_dynamic_pool_extra_bytes += drafter_dyn_bytes;
    } else if (use_prefill_slab_staging) {
        lcfg.dynamic_pool_bytes = std::max<uint64_t>(
            lcfg.dynamic_pool_bytes, std::max<uint64_t>(drafter_dyn_bytes, staging_2slot_bytes));
    } else {
        lcfg.dynamic_pool_bytes = std::max<uint64_t>(lcfg.dynamic_pool_bytes, drafter_dyn_bytes + staging_2slot_bytes);
    }
    const bool resolved_lazy =
        base_opts.mmproj_lazy_gpu.value_or(active_plan.has_value() ? active_plan->mmproj_lazy_gpu : true);
    bool resolved_lazy_effective = resolved_lazy;
    const uint32_t resolved_ttl =
        base_opts.mmproj_gpu_ttl_sec.value_or(
            active_plan.has_value() ? static_cast<uint32_t>(std::max(0, active_plan->mmproj_gpu_ttl_sec)) : 30u);

    if (!mmproj_path.empty() && base_opts.mmproj_offload) {
        auto vis_est = engine::vision::MuseVisionEncoder::estimate_required_dynamic_pool_bytes(mmproj_path);
        if (!vis_est.ok()) {
            return vis_est.status();
        }
        auto vis_stream_est = engine::vision::MuseVisionEncoder::estimate_streaming_dynamic_pool_bytes(mmproj_path);
        if (!vis_stream_est.ok()) {
            return vis_stream_est.status();
        }

        // Compute Rank 0 dedicated local VRAM headroom before adding vision DynamicPool so
        // tight 16 GiB GPUs (e.g. RX 9070 XT + 30B + DFlash2) reuse the existing DynamicPool
        // via streaming mode + transient drafter eviction instead of tripping Local VRAM guard!
        constexpr uint64_t kMiB = 1024ull * 1024ull;
        uint64_t r0_cap_bytes = 0u;
        if (active_plan.has_value() && !active_plan->ranks.empty()) {
            const auto& rp0 = active_plan->ranks[0];
            uint64_t cap_mib = rp0.vram_free_mib;
            if (rp0.vram_budget_mib > 0u) {
                cap_mib = (cap_mib > 0u) ? std::min(cap_mib, rp0.vram_budget_mib) : rp0.vram_budget_mib;
            }
            const uint64_t safety_mib = (rp0.vram_budget_mib > 0u) ? 128u : 256u;
            r0_cap_bytes = (cap_mib > safety_mib) ? ((cap_mib - safety_mib) * kMiB) : 0u;
        } else {
            if (probed_gpus.empty()) {
                if (auto hw_res = core::probe_os_hardware(env); hw_res.ok()) {
                    probed_gpus = std::move(hw_res.value().gpus);
                }
            }
            const core::GpuDeviceInfo* matched = nullptr;
            const std::string r0_bdf = !lcfg.world.ranks.empty() ? lcfg.world.ranks[0].pci_bus_id : std::string{};
            if (!r0_bdf.empty()) {
                for (const auto& pg : probed_gpus) {
                    if (pg.pci_bus_id == r0_bdf) {
                        matched = &pg;
                        break;
                    }
                }
            }
            if (matched == nullptr) {
                for (const auto& pg : probed_gpus) {
                    if (pg.is_discrete || pg.is_unified) {
                        matched = &pg;
                        break;
                    }
                }
            }
            if (matched != nullptr && matched->vram_free_mib > 0u) {
                uint64_t cap_mib = matched->vram_free_mib;
                if (matched->vram_budget_mib > 0u) {
                    cap_mib = std::min(cap_mib, matched->vram_budget_mib);
                }
                const uint64_t safety_mib = (matched->vram_budget_mib > 0u) ? 128u : 256u;
                r0_cap_bytes = (cap_mib > safety_mib) ? ((cap_mib - safety_mib) * kMiB) : 0u;
            } else if (!lcfg.world.ranks.empty() && lcfg.world.ranks[0].vram_free_bytes > 256ull * kMiB) {
                r0_cap_bytes = lcfg.world.ranks[0].vram_free_bytes - 256ull * kMiB;
            }
        }

        const uint64_t existing_r0_dyn = lcfg.dynamic_pool_bytes + lcfg.rank0_dynamic_pool_extra_bytes;
        uint64_t r0_pre_vision_bytes   = existing_r0_dyn;
        if (active_plan.has_value() && active_plan->planned_static_weights_mib > 0u) {
            r0_pre_vision_bytes =
                (active_plan->planned_static_weights_mib +
                 active_plan->planned_state_kv_mib +
                 active_plan->planned_scratch_mib +
                 active_plan->planned_lora_mib) * kMiB + existing_r0_dyn;
        } else if (model_summary_res.ok()) {
            const auto& ms = model_summary_res.value();
            uint64_t dense_b = (ms.dense_bytes > 0u) ? ms.dense_bytes : ms.total_tensor_bytes;
            if (lcfg.host_embed && dense_b > ms.embed_bytes) {
                dense_b -= ms.embed_bytes;
            }
            if (lcfg.overflow_ffn_layers > 0u && ms.block_count > 0u && ms.ffn_dense_bytes > 0u) {
                const uint64_t off_b = (ms.ffn_dense_bytes / ms.block_count) * lcfg.overflow_ffn_layers;
                dense_b = (dense_b > off_b) ? (dense_b - off_b) : 0u;
            }
            const double w_share = (!lcfg.world.ranks.empty() && lcfg.world.ranks[0].shard_weight > 0.0)
                                       ? lcfg.world.ranks[0].shard_weight
                                       : (1.0 / static_cast<double>(std::max<uint32_t>(1u, lcfg.world.world_size)));
            const uint64_t rank0_static_b = static_cast<uint64_t>(static_cast<double>(dense_b) * w_share * 1.04);
            // Accurately estimate Rank-0 KV + scratch even when --valinor-auto off!
            uint64_t kv_est_b = 512ull * kMiB;
            if (lcfg.kv_backing == engine::runtime::KvBackingMode::HostMappedSparse) {
                kv_est_b = 1ull * kMiB;
            } else if (ms.block_count > 0u && ms.head_count_kv > 0u) {
                const uint32_t hd = (ms.key_length > 0u)
                                        ? ms.key_length
                                        : ((ms.embedding_length > 0u && ms.head_count > 0u)
                                               ? (ms.embedding_length / ms.head_count)
                                               : 128u);
                const uint32_t ws = std::max<uint32_t>(1u, lcfg.world.world_size);
                const uint32_t r0_kv_heads = std::max<uint32_t>(1u, (ms.head_count_kv + ws - 1u) / ws);
                const uint64_t blk_b =
                    engine::kernels::kv_block_bytes(lcfg.kv_k_dtype, r0_kv_heads, hd) +
                    engine::kernels::kv_block_bytes(lcfg.kv_v_dtype, r0_kv_heads, hd);
                uint32_t n_swa = 0u;
                uint32_t n_full = ms.block_count;
                if (ms.sliding_window > 0u) {
                    if (ms.architecture == "muse-glimmer") {
                        n_full = (ms.block_count + 3u) / 4u;
                        n_swa  = ms.block_count - n_full;
                    } else {
                        n_full = 0u;
                        n_swa  = ms.block_count;
                    }
                }
                const uint32_t kBs = engine::kernels::kKvBlockSize;
                const uint64_t full_blks =
                    static_cast<uint64_t>((lcfg.max_ctx + kBs - 1u) / kBs) * std::max<uint32_t>(1u, lcfg.max_parallel_slots);
                const uint64_t swa_toks = (ms.sliding_window > 0u)
                                              ? (std::min<uint32_t>(lcfg.max_ctx, ms.sliding_window) + lcfg.max_prefill_chunk + kBs)
                                              : 0u;
                const uint64_t swa_blks =
                    static_cast<uint64_t>((swa_toks + kBs - 1u) / kBs) * std::max<uint32_t>(1u, lcfg.max_parallel_slots);
                kv_est_b = (static_cast<uint64_t>(n_full) * full_blks +
                            static_cast<uint64_t>(n_swa) * swa_blks) * blk_b + 64ull * kMiB;
            }
            const uint64_t lora_vram_b =
                base_opts.lora_specs.empty()
                    ? 0u
                    : compute_lora_vram_bytes_for_autopilot(
                          base_opts.lora_specs,
                          std::max<uint32_t>(
                              lcfg.max_prefill_chunk,
                              std::max<uint32_t>(lcfg.max_parallel_slots, 32u)));
            const uint64_t scratch_est_b = 512ull * kMiB;
            r0_pre_vision_bytes = rank0_static_b + kv_est_b + scratch_est_b + lora_vram_b + existing_r0_dyn;
        }

        engine::vision::VisionPoolSizingInput vsin{};
        vsin.full_vram_bytes         = vis_est.value();
        vsin.streaming_vram_bytes    = vis_stream_est.value();
        vsin.existing_dyn_pool_bytes = existing_r0_dyn;
        vsin.has_rank0_headroom      = (r0_cap_bytes > 0u);
        vsin.rank0_headroom_bytes    = (r0_cap_bytes > r0_pre_vision_bytes) ? (r0_cap_bytes - r0_pre_vision_bytes) : 0u;
        vsin.lazy_gpu                = resolved_lazy;

        const uint64_t vis_extra = engine::vision::compute_vision_dynamic_pool_extra_bytes(vsin);
        if (engine::vision::should_downgrade_vision_to_lazy_gpu(vsin)) {
            resolved_lazy_effective = true;
            (void)core::log_diag_warn(
                "server",
                "vision",
                "Downgraded vision encoder from --no-mmproj-lazy-gpu to lazy streaming GPU mode to preserve local VRAM headroom",
                "mmproj=" + mmproj_path.string() +
                    " required_mib=" + std::to_string((vsin.full_vram_bytes + kMiB - 1u) / kMiB) +
                    " headroom_mib=" + std::to_string(vsin.rank0_headroom_bytes / kMiB) +
                    " extra_mib=" + std::to_string((vis_extra + kMiB - 1u) / kMiB) +
                    " mode=lazy_streaming_gpu",
                "Keep --mmproj-lazy-gpu enabled (default) or reduce --ctx-size to keep vision permanently resident.");
        }
        lcfg.rank0_dynamic_pool_extra_bytes += vis_extra;
    }

    // 3a. Optional per-request LoRA adapter registry & host validation (--lora <id=path[:scale]>).
    //     Host loading & architecture validation (M8) run fail-fast BEFORE reading model weights;
    //     GPU upload runs right AFTER runner->load() so multi-GPU TP shard plans (C1, including
    //     row-parallel A-column slicing and Mamba-2 5-span gathered SsmIn) match the loaded runner!
    //     When no --lora flags are supplied, lcfg.lora_hook stays nullptr (0% hot-path overhead).
    std::shared_ptr<engine::hooks::LoraHook> lora_hook;
    const std::string expected_model_arch =
        model_summary_res.ok() ? model_summary_res.value().architecture : std::string{};
    if (!base_opts.lora_specs.empty()) {
        auto lh = std::make_shared<engine::hooks::LoraHook>();
        for (const auto& ls : base_opts.lora_specs) {
            if (auto lst = lh->registry().load_from_gguf(
                    ls.path, ls.id, ls.scale, nullptr, expected_model_arch); !lst.ok()) {
                (void)core::log_diag_error(
                    "server",
                    "lora",
                    "Failed loading LoRA adapter GGUF",
                    "adapter_id=" + ls.id + " path=" + ls.path.string() + " error=" + lst.to_string(),
                    "Verify --lora <id=path[:scale]> points to a valid GGUF LoRA adapter matching the model architecture.");
                return lst;
            }
        }
        lcfg.lora_hook = lh.get();
        lora_hook      = std::move(lh);
    }

    if (auto st = runner->load(lcfg); !st.ok()) {
        return st;
    }

    // 3a-post. Finalize LoRA architecture check against loaded runner spec (M8) and upload
    //          per-rank TP-sharded LoRA weights using the runner's exact shard layout (C1).
    if (lora_hook != nullptr) {
        if (auto ast = lora_hook->validate_against_model_arch(runner->spec().architecture); !ast.ok()) {
            return ast;
        }
        std::vector<int> rank_devs;
        if (!lcfg.world.ranks.empty()) {
            rank_devs.reserve(lcfg.world.ranks.size());
            for (const auto& r : lcfg.world.ranks) {
                rank_devs.push_back(r.device_id);
            }
        } else {
            rank_devs.push_back(rank0_device_id);
        }
        const uint32_t max_lora_T = std::max<uint32_t>(
            std::max<uint32_t>(lcfg.max_prefill_chunk, runner->max_batch_tokens()),
            std::max<uint32_t>(lcfg.max_parallel_slots, 32u));
        const auto shard_plan = runner->build_lora_tp_shard_plan();
        const engine::LoraTpShardPlan* plan_ptr =
            (!shard_plan.empty() && shard_plan.world_size() == static_cast<uint32_t>(rank_devs.size()))
                ? &shard_plan
                : nullptr;
        if (auto ist = lora_hook->init_gpu_ranks(rank_devs, max_lora_T, 0u, plan_ptr); !ist.ok()) {
            (void)core::log_diag_error(
                "server",
                "lora",
                "Failed uploading LoRA adapters to GPU",
                "adapters=" + std::to_string(base_opts.lora_specs.size()) +
                    " world_size=" + std::to_string(rank_devs.size()) +
                    " error=" + ist.to_string(),
                "Verify GPU VRAM headroom, TP shard layout, and ROCm device availability, then retry.");
            return ist;
        }
    }

    // 3b. Optional clean-room Muse Vision Encoder (--mmproj, --mmproj-lazy-gpu, --mmproj-gpu-ttl)
    //     Always loads into host RAM first (0 MiB VRAM); eager lease (if !resolved_lazy_effective) runs AFTER Step 4
    //     so DFlash2 always secures its DynamicPool first without load-order contention.
    std::shared_ptr<engine::vision::MuseVisionEncoder> vision_encoder;
    if (!mmproj_path.empty()) {
        auto vis = std::make_shared<engine::vision::MuseVisionEncoder>();
        engine::vision::MuseVisionConfig vcfg{};
        vcfg.mmproj_path     = mmproj_path;
        vcfg.lazy_gpu        = resolved_lazy_effective;
        vcfg.gpu_ttl_sec     = resolved_ttl;
        vcfg.offload_to_gpu  = base_opts.mmproj_offload;
        vcfg.cache_ram_bytes = base_opts.vision_cache_ram_mib * 1024ull * 1024ull;
        if (auto vst = vis->load(vcfg); !vst.ok()) {
            (void)core::log_diag_error(
                "server",
                "vision",
                "Failed loading vision projector (--mmproj)",
                "mmproj=" + mmproj_path.string() + " error=" + vst.to_string(),
                "Verify --mmproj points to a valid matching vision projector GGUF, or omit --mmproj for text-only serving.");
            return vst;
        }
        vision_encoder = std::move(vis);
    }

    // 4. Optional DFlash2 / Suffix drafter attachment (strict lifetime ownership via aux_owner!)
    std::unique_ptr<engine::IDrafter> active_drafter;
    std::shared_ptr<DrafterAuxOwners> aux_owners;

    if (runner->is_gpu_runner()) {
        if (resolved_split_k > 0u) {
            runner->set_gemm_split_k_override(resolved_split_k);
        }
        if (base_opts.profile_roofline) {
            runner->set_profile_roofline(true);
        }
        std::unique_ptr<engine::spec::DFlash2Drafter> dflash_owner;
        std::unique_ptr<engine::spec::SuffixDrafter>  suffix_owner;
        if (!draft_path.empty()) {
            auto df = std::make_unique<engine::spec::DFlash2Drafter>();
            engine::spec::DFlash2LoadConfig dcfg{};
            dcfg.draft_path                = draft_path;
            dcfg.device_id                 = rank0_device_id;
            dcfg.vram_arena                = runner->rank_arena_ptr(0u);
            dcfg.shared_token_embd         = runner->shared_token_embd_tensor(0u);
            dcfg.shared_lm_head            = runner->shared_lm_head_tensor(0u);
            if (!base_opts.spec_draft_vocab_path.empty()) {
                auto dv_res = engine::spec::load_draft_vocab_file(base_opts.spec_draft_vocab_path);
                if (!dv_res.ok()) {
                    (void)core::log_diag_error(
                        "server",
                        "drafter",
                        "Failed loading --spec-draft-vocab file",
                        "path=" + base_opts.spec_draft_vocab_path.string() + " error=" + dv_res.status().to_string(),
                        "Verify --spec-draft-vocab points to a valid binary int32 token ID table.");
                    return dv_res.status();
                }
                dcfg.draft_to_target_vocab = std::move(dv_res.value());
            }
            if (runner->world_size() >= 2u) {
                dcfg.tp_lm_head_ranks.reserve(runner->world_size());
                dcfg.tp_ranks.reserve(runner->world_size());
                for (uint32_t r = 0u; r < runner->world_size(); ++r) {
                    engine::spec::DFlash2TpLmHeadRank tr{};
                    tr.device_id    = runner->rank_device_id(r);
                    tr.W_lm_head    = runner->shared_lm_head_tensor(r);
                    tr.vocab_offset = runner->shared_lm_head_vocab_offset(r);
                    tr.stream       = runner->rank_stream_ptr(r);
                    dcfg.tp_lm_head_ranks.push_back(tr);

                    engine::spec::DFlash2TpRankConfig rk{};
                    rk.rank                = r;
                    rk.device_id           = runner->rank_device_id(r);
                    rk.vram_arena          = runner->rank_arena_ptr(r);
                    rk.shared_token_embd   = runner->shared_token_embd_tensor(r);
                    rk.shared_lm_head      = runner->shared_lm_head_tensor(r);
                    rk.vocab_offset        = runner->shared_lm_head_vocab_offset(r);
                    rk.stream              = runner->rank_stream_ptr(r);
                    rk.tap_bufs_dev        = runner->tap_buffers_dev(r);
                    rk.header_tap_bufs_dev = runner->header_tap_buffers_dev(r);
                    dcfg.tp_ranks.push_back(std::move(rk));
                }
                dcfg.tp_world      = runner->tp_world_ptr();
                dcfg.tp_shard_body = use_tp_draft_shard;
            }
            dcfg.lm_logit_scale            = 1.0f;
            dcfg.lm_logit_softcap          = 0.0f;
            dcfg.evict_for_prefill_enabled = true;
            dcfg.enable_graphs             = !base_opts.no_graphs;
            dcfg.host_fc_weight            = eff_host_drafter_fc;
            dcfg.max_ingest_tokens         = draft_max_ingest;
            if (eff_host_drafter_fc && runner->decode_staging_slab_dev(0u) != nullptr) {
                dcfg.fc_stage_vram_ptr   = runner->decode_staging_slab_dev(0u);
                dcfg.fc_stage_vram_bytes = runner->decode_staging_slab_bytes(0u);
            }
#if defined(VALINOR_HAS_HIP) && VALINOR_HAS_HIP && !defined(_WIN32)
            // Promote selector codebooks (~395 MiB) into VRAM ONLY when the target fits natively
            // (zero DENSE_HOST_STREAM overflow) and >= 576 MiB free VRAM remains on rank 0.
            if (lcfg.overflow_ffn_layers == 0u && !lcfg.host_embed && !lcfg.world.same_gpu_virtual) {
                auto dg = engine::runtime::HipDeviceGuard::make(rank0_device_id);
                if (dg.ok()) {
                    size_t free_b = 0u, total_b = 0u;
                    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
                        free_b >= 576ull * 1024ull * 1024ull) {
                        dcfg.selector_codebooks_in_vram = true;
                    }
                }
            }
#endif
            if (auto st = df->load(dcfg); !st.ok()) {
                (void)core::log_diag_error(
                    "server",
                    "drafter",
                    "Failed loading DFlash2 drafter",
                    "draft_file=" + draft_path.string() + " error=" + st.to_string(),
                    "Verify the drafter GGUF matches the target model and VRAM budget, or omit -md.");
                return st;
            }
            if ((lcfg.host_embed || lcfg.overflow_ffn_layers > 0u) && runner->rank_arena_ptr(0u) != nullptr) {
                const auto& vt = runner->rank_arena_ptr(0u)->telemetry();
                const auto  ds = df->stats();
                const double m = 1.0 / (1024.0 * 1024.0);
                std::cerr << "[valinor-server] DENSE_HOST_STREAM: K=" << lcfg.overflow_ffn_layers
                          << " kv=" << engine::kernels::kv_dtype_name(lcfg.kv_k_dtype) << "/"
                          << engine::kernels::kv_dtype_name(lcfg.kv_v_dtype)
                          << " host_embed=" << (lcfg.host_embed ? "on" : "off")
                          << " host_drafter_fc=" << (eff_host_drafter_fc ? "on" : "off")
                          << " prefill_slab_staging=" << (use_prefill_slab_staging ? "on" : "off")
                          << " spec_evict=" << lcfg.spec_prefill_evict_tokens
                          << " | VRAM(Static=" << (static_cast<double>(vt.static_weights.capacity_bytes) * m)
                          << ", KV=" << (static_cast<double>(vt.state_and_kv.capacity_bytes) * m)
                          << ", Scratch=" << (static_cast<double>(vt.activation_scratch.capacity_bytes) * m)
                          << ", Dyn=" << (static_cast<double>(vt.dynamic_pool.capacity_bytes) * m)
                          << ", Total=" << (static_cast<double>(vt.total_vram_capacity_bytes) * m)
                          << " MiB, dflash_vram=" << (static_cast<double>(df->resident_vram_bytes()) * m)
                          << " MiB, host_fc=" << (static_cast<double>(ds.host_fc_bytes) * m) << " MiB)\n";
            }
            dflash_owner = std::move(df);
        }
        if (resolved_suffix_draft && resolved_suffix_depth > 0u) {
            engine::spec::SuffixDrafterConfig sdcfg{};
            sdcfg.max_draft_len = std::min<uint32_t>(resolved_suffix_depth, engine::DraftTree::kMaxNodes - 1u);
            auto sr = engine::spec::SuffixDrafter::create(sdcfg);
            if (!sr.ok()) {
                return sr.status();
            }
            suffix_owner = std::make_unique<engine::spec::SuffixDrafter>(std::move(sr.value()));
        }
        if (dflash_owner && suffix_owner) {
            aux_owners = std::make_shared<DrafterAuxOwners>();
            aux_owners->dflash = std::move(dflash_owner);
            aux_owners->suffix = std::move(suffix_owner);
            active_drafter = std::make_unique<engine::spec::CompositeDrafter>(
                aux_owners->suffix.get(), aux_owners->dflash.get());
        } else if (dflash_owner) {
            active_drafter = std::move(dflash_owner);
        } else if (suffix_owner) {
            active_drafter = std::move(suffix_owner);
        }

        // Where the memory went, in llama-server's words, for what already reads its log.
        {
            const double m = 1.0 / (1024.0 * 1024.0);
            for (uint32_t r = 0u; r < runner->world_size(); ++r) {
                auto* arena = runner->rank_arena_ptr(r);
                if (arena == nullptr) {
                    continue;
                }
                const auto&       vt   = arena->telemetry();
                const std::string card = "ROCm" + std::to_string(arena->device_id());
                const uint64_t    draft =
                    (r == 0u && active_drafter)
                        ? std::min<uint64_t>(active_drafter->resident_vram_bytes(), vt.dynamic_pool.capacity_bytes)
                        : 0u;
                std::fprintf(stderr, "load_tensors: %s model buffer size = %.2f MiB\n", card.c_str(),
                             static_cast<double>(vt.static_weights.capacity_bytes + draft) * m);
                std::fprintf(stderr, "llama_kv_cache: %s KV buffer size = %.2f MiB\n", card.c_str(),
                             static_cast<double>(vt.state_and_kv.capacity_bytes) * m);
                std::fprintf(stderr, "sched_reserve: %s compute buffer size = %.2f MiB\n", card.c_str(),
                             static_cast<double>(vt.activation_scratch.capacity_bytes +
                                                 vt.dynamic_pool.capacity_bytes - draft) * m);
            }
#if defined(__linux__)
            // The computer's own: the vision model waits there, with what the runtime keeps.
            std::ifstream status("/proc/self/status");
            double        host_kib = 0.0;
            for (std::string line; std::getline(status, line);) {
                if (line.rfind("RssAnon:", 0) == 0 || line.rfind("RssShmem:", 0) == 0) {
                    host_kib += std::strtod(line.c_str() + line.find(':') + 1, nullptr);
                }
            }
            // And what the card's driver holds of it for this process (GTT), which isn't in the above: with
            // HSA_USERPTR_FOR_PAGED_MEM=0 nearly all of it is there. Two files may be of one client: once each.
            std::set<std::string> clients;
            std::error_code       ec;
            for (std::filesystem::directory_iterator it("/proc/self/fdinfo", ec), end; !ec && it != end; it.increment(ec)) {
                std::ifstream info(it->path());
                std::string   client;
                double        gtt_kib = 0.0;
                for (std::string line; std::getline(info, line);) {
                    if (line.rfind("drm-client-id:", 0) == 0) {
                        client = line.substr(line.find(':') + 1);
                    } else if (line.rfind("drm-memory-gtt:", 0) == 0) {
                        gtt_kib = std::strtod(line.c_str() + line.find(':') + 1, nullptr);
                    }
                }
                if (!client.empty() && clients.insert(client).second) {
                    host_kib += gtt_kib;
                }
            }
            std::fprintf(stderr, "load_tensors: CPU model buffer size = %.2f MiB\n", host_kib / 1024.0);
#endif
        }

        // Eager vision GPU lease (only when --no-mmproj-lazy-gpu fits VRAM) runs AFTER drafter loads
        // so DFlash2 always claims its DynamicPool first without load-order contention.
        if (vision_encoder && !resolved_lazy_effective && base_opts.mmproj_offload &&
            runner->world_size() >= 1u && runner->rank_arena_ptr(0u) != nullptr &&
            runner->rank_arena_ptr(0u)->device_id() >= 0) {
            if (auto lst = vision_encoder->acquire_gpu_lease(*runner->rank_arena_ptr(0u)); !lst.ok()) {
                (void)core::log_diag_warn(
                    "server",
                    "vision",
                    "Eager vision GPU lease failed; downgraded to lazy GPU / CPU ViT fallback",
                    "mmproj=" + mmproj_path.string() + " error=" + lst.to_string() + " mode=lazy_or_cpu_vit",
                    "Enable --mmproj-lazy-gpu or pass --no-mmproj-offload for deterministic CPU ViT.");
            }
        }
    }

    if (out_meta != nullptr) {
        out_meta->resolved_draft_n_max    = resolved_draft_n_max;
        out_meta->resolved_tree_alpha     = resolved_tree_alpha;
        out_meta->resolved_tree_min_p     = resolved_tree_min_p;
        out_meta->resolved_suffix_draft   = resolved_suffix_draft;
        out_meta->resolved_parallel       = resolved_parallel;
        out_meta->resolved_kv_host_sparse = resolved_kv_host_sparse;
        out_meta->resolved_cache_ram_mib  = resolved_cache_ram_mib;
        out_meta->resolved_cache_disk_mib = resolved_cache_disk_mib;
    }

    server::LoadedModelBundle bundle{};
    bundle.model_id          = runner->spec().model_name.empty() ? model_path.stem().string() : runner->spec().model_name;
    bundle.model_path        = model_path.string();
    bundle.draft_model_path  = draft_path.string();
    bundle.mmproj_path       = mmproj_path.string();
    bundle.loop_adapter_path = loop_adapter_path.string();
    bundle.load_options      = spec;
    bundle.lora_hook         = std::move(lora_hook);
    bundle.runner            = std::move(runner);
    bundle.vision_encoder    = std::move(vision_encoder);
    bundle.aux_owner         = std::move(aux_owners);
    bundle.drafter           = std::move(active_drafter);
    bundle.tokenizer         = std::move(tokenizer);
    bundle.chat_template     = std::move(tmpl_res.value());
    return bundle;
}

} // namespace

int main(int argc, char** argv) {
#if defined(_WIN32)
    ULONG stack_guarantee = 65536u;
    (void)SetThreadStackGuarantee(&stack_guarantee);
    install_crash_handler();
#endif
    // Issue #2 (server half): force unbuffered stdout/stderr so piped launchers and redirected
    // log files receive [valinor-server] listening=http://... and every status line immediately.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    std::cout << std::unitbuf;
    std::cerr << std::unitbuf;

    ServerCliOptions         opts{};
    std::vector<std::string> raw_args;
    std::string              parse_err;
    if (!parse_args(argc, argv, opts, raw_args, parse_err)) {
        (void)core::log_diag_error(
            "server",
            "cli",
            "Invalid command-line argument",
            parse_err,
            "Run 'valinor-server --help' to inspect valid CLI flags and usage.");
        return 2;
    }
    if (opts.show_help || argc == 1) {
        print_usage();
        return 0;
    }
    if (opts.auto_dry_run) {
        return run_autopilot_dry_run(opts, raw_args);
    }

#if defined(_WIN32)
    const ScopedWinTimerPeriod win_timer_guard(1u);
#endif

    if (opts.elastic_kv) {
        const auto near_k = opts.kv_k.value_or(engine::kernels::KvDtype::F16);
        const auto near_v = opts.kv_v.value_or(engine::kernels::KvDtype::F16);
        auto ek_res = engine::kv::make_elastic_kv_config(near_k, near_v, opts.elastic_kv_near_tokens);
        if (!ek_res.ok()) {
            (void)core::log_diag_error(
                "server",
                "elastic-kv",
                "Invalid Elastic KV configuration",
                "near_k=" + std::string(engine::kernels::kv_dtype_name(near_k)) +
                    " near_v=" + std::string(engine::kernels::kv_dtype_name(near_v)) +
                    " near_window_tokens=" + std::to_string(opts.elastic_kv_near_tokens) +
                    " error=" + ek_res.status().to_string(),
                "Use higher-precision near KV dtypes (e.g. -ctk f16 -ctv f16 or -ctk q8 -ctv q8) with --elastic-kv, and ensure --elastic-kv-near is a positive multiple of 16.");
            return 2;
        }
    }

    if (!opts.lora_default_specs.empty()) {
        auto def_check = engine::hooks::resolve_default_lora_cli_specs(opts.lora_specs, opts.lora_default_specs);
        if (!def_check.ok()) {
            return 2;
        }
    }

    const bool standby_start = opts.no_initial_model || (opts.allow_unloaded && opts.model_path.empty());
    if (!standby_start && opts.model_path.empty()) {
        (void)core::log_diag_error(
            "server",
            "cli",
            "Missing required model flag '-m' / '--model'",
            "flag=-m/--model not provided",
            "Pass '-m <path/to/model.gguf>' or '--no-initial-model' / '--allow-unloaded' for standby mode (run 'valinor-server --help').");
        return 2;
    }

    core::RealEnvProvider env;
    if (!opts.enable_dev_reconfigure && env.get_bool("VALINOR_DEV_RECONFIGURE", false)) {
        opts.enable_dev_reconfigure = true;
    }

    // Optional Linux valinor-memd status check for Autopilot resident-RAM awareness
    if (auto memd_sock = env.get("VALINOR_MEMD_SOCK"); memd_sock.has_value() && !memd_sock->empty()) {
        auto st = server::MemdClient::query_status(*memd_sock);
        if (st.ok()) {
            std::cout << "[valinor-server] valinor-memd active (" << st.value().files.size()
                      << " file(s), " << (st.value().total_resident_bytes / (1024ull * 1024ull))
                      << " MiB resident)\n";
        }
    }

    LoadedBundleMeta init_meta{};
    init_meta.resolved_draft_n_max    = opts.spec_draft_n_max.value_or(15u);
    init_meta.resolved_suffix_draft   = opts.suffix_draft_override.value_or(true);
    init_meta.resolved_parallel       = opts.parallel_slots.value_or(1u);
    init_meta.resolved_kv_host_sparse = opts.kv_host_sparse.value_or(
        env.is_set("VALINOR_KV_HOST_SPARSE") ? env.get_bool("VALINOR_KV_HOST_SPARSE", false) : false);
    init_meta.resolved_cache_ram_mib  = opts.cache_ram_mib.value_or(
        env.is_set("VALINOR_CACHE_RAM") ? std::max<int64_t>(0, env.get_int("VALINOR_CACHE_RAM", 0)) : 0);
    init_meta.resolved_cache_disk_mib = opts.cache_disk_mib.value_or(
        env.is_set("VALINOR_CACHE_DISK") ? std::max<int64_t>(0, env.get_int("VALINOR_CACHE_DISK", 16384)) : 16384);

    server::ModelLoadSpec init_spec{};
    init_spec.model_path        = opts.model_path.string();
    init_spec.draft_model_path  = opts.draft_path.string();
    init_spec.mmproj_path       = opts.mmproj_path.string();
    init_spec.loop_adapter_path = opts.loop_adapter_path.string();
    init_spec.loop_count        = opts.loop_count;
    init_spec.loop_start        = opts.loop_start;
    init_spec.loop_end          = opts.loop_end;
    init_spec.loop_max_count    = opts.loop_max_count;
    init_spec.loop_kv_mode      = opts.loop_kv_mode;
    init_spec.ctx               = opts.n_ctx;
    init_spec.tp                = opts.tp_world_size;
    init_spec.parallel          = opts.parallel_slots;
    init_spec.kv_host_sparse    = opts.kv_host_sparse;

    server::LoadedModelBundle init_bundle{};
    if (!standby_start) {
        auto b_res = load_native_model_bundle(opts, raw_args, init_spec, /*is_initial_load=*/true, &init_meta);
        if (!b_res.ok()) {
            (void)core::log_diag_error(
                "server",
                "model-load",
                "Startup model load failed",
                "model=" + opts.model_path.string() + " error=" + b_res.status().to_string(),
                "Inspect the error context above (path, GGUF integrity, GPU permissions, or VRAM budget) and retry.");
            return 1;
        }
        init_bundle = std::move(b_res.value());
    }

    const uint32_t resolved_parallel = init_meta.resolved_parallel;
    const uint32_t resolved_decode_deadline_ms =
        opts.decode_deadline_ms.value_or(resolved_parallel > 1u ? 50u : 0u);

    // 5. Configure RuntimeConfigStore, ApiKeyStore, SystemHealthGuard, ServerScheduler & ValinorHttpServer
    server::RuntimeConfigSnapshot rcfg{};
    rcfg.dev_reconfigure_enabled   = opts.enable_dev_reconfigure;
    rcfg.no_graphs                 = opts.no_graphs;
    rcfg.draft_n_max               = std::min<uint32_t>(init_meta.resolved_draft_n_max, 15u);
    rcfg.tree_alpha                = init_meta.resolved_tree_alpha;
    rcfg.tree_min_p                = init_meta.resolved_tree_min_p;
    rcfg.decode_deadline_ms        = resolved_decode_deadline_ms;
    rcfg.loop_count                = init_bundle.runner
                                         ? std::max<uint32_t>(1u, init_bundle.runner->spec().loop_config.loop_count)
                                         : std::max<uint32_t>(1u, opts.loop_count.value_or(1u));
    rcfg.idle_unload_sec           = opts.idle_unload_sec;
    rcfg.auto_reload_on_request    = opts.auto_reload_on_request;
    rcfg.enable_prompt_cache       = opts.cache_prompt;
    rcfg.profile_roofline          = opts.profile_roofline;
    rcfg.reasoning                 = opts.reasoning;
    rcfg.reasoning_preserve        = opts.reasoning_preserve;
    rcfg.reasoning_effort          = opts.reasoning_effort;
    rcfg.reasoning_budget          = opts.reasoning_budget;
    rcfg.default_temp              = opts.default_temp;
    rcfg.default_top_p             = opts.default_top_p;
    rcfg.default_top_k             = opts.default_top_k;
    rcfg.default_min_p             = opts.default_min_p;
    rcfg.default_repeat_penalty    = opts.default_repeat_penalty;
    rcfg.default_repeat_last_n     = opts.default_repeat_last_n;
    rcfg.default_presence_penalty  = opts.default_presence_penalty;
    rcfg.default_frequency_penalty = opts.default_frequency_penalty;
    rcfg.default_dry_multiplier    = opts.default_dry_multiplier;
    rcfg.default_xtc_probability   = opts.default_xtc_probability;
    rcfg.default_typical_p         = opts.default_typical_p;
    rcfg.default_seed              = opts.default_seed;
    rcfg.disable_fusion            = opts.disable_fusion.value_or(env.get_bool("VALINOR_DISABLE_FUSION", false));
    rcfg.dense_f16                 = opts.dense_f16.value_or(env.get_bool("VALINOR_DENSE_F16", false));
    rcfg.wres_fuse                 = opts.wres_fuse.value_or(env.get_bool("VALINOR_WRES_FUSE", true));
    rcfg.moe_shadow_patch          = opts.moe_shadow_patch.value_or(env.get_bool("VALINOR_MOE_SHADOW_PATCH", false));
    server::RuntimeConfigStore runtime_store(rcfg);

    server::ApiKeyStore api_keys;
    if (!opts.api_key.empty()) {
        api_keys.set_inline_key(opts.api_key, "cli");
    }
    if (!opts.api_key_file.empty()) {
        if (auto st = api_keys.configure_key_file(opts.api_key_file); !st.ok()) {
            (void)core::log_diag_error(
                "server",
                "auth",
                "Failed loading --api-key-file",
                "path=" + opts.api_key_file.string() + " error=" + st.to_string(),
                "Verify --api-key-file exists, is readable, and contains valid key lines (one per line or 'name:key').");
            return 1;
        }
    }

    core::HealthGuardConfig hg_cfg{};
    hg_cfg.enabled              = !opts.no_health_guard;
    hg_cfg.thermal_soft_c       = opts.thermal_soft_c;
    hg_cfg.thermal_hard_c       = opts.thermal_hard_c;
    hg_cfg.critical_cooldown_ms = opts.thermal_cooldown_ms;
    auto health_guard = std::make_shared<core::SystemHealthGuard>(hg_cfg);

    // Tiered RAM/Disk KV Conversation Cache + System Prompt Learning (WP 1B.4 / ADR-0009)
    std::shared_ptr<server::ConversationCacheManager> conv_cache;
    {
        const auto data_dir = core::default_data_dir(env);
        std::filesystem::path disk_dir = opts.cache_disk_dir;
        if (disk_dir.empty()) {
            if (auto env_dir = env.get("VALINOR_CACHE_DISK_DIR"); env_dir.has_value() && !env_dir->empty()) {
                disk_dir = std::filesystem::path(*env_dir);
            } else {
                disk_dir = data_dir / "kv-cache";
            }
        }
        const std::filesystem::path learned_path =
            !opts.cache_disk_dir.empty()
                ? (opts.cache_disk_dir / "learned-prefixes.json")
                : (data_dir / "learned-prefixes.json");

        server::ConversationCacheConfig ccfg{};
        ccfg.ram_budget_bytes        = static_cast<uint64_t>(std::max<int64_t>(0, init_meta.resolved_cache_ram_mib)) * 1024ull * 1024ull;
        ccfg.disk_enabled            = (init_meta.resolved_cache_disk_mib > 0);
        ccfg.disk_budget_bytes       = static_cast<uint64_t>(std::max<int64_t>(0, init_meta.resolved_cache_disk_mib)) * 1024ull * 1024ull;
        ccfg.disk_dir                = disk_dir;
        ccfg.prompt_learn_enabled    = opts.cache_prompt && opts.prompt_learn &&
                                       (ccfg.ram_budget_bytes > 0u || ccfg.disk_enabled);
        ccfg.learned_prefixes_path   = learned_path;
        ccfg.prompt_learn_min_tokens = opts.prompt_learn_min_tokens;
        ccfg.prompt_learn_min_hits   = opts.prompt_learn_min_hits;
        ccfg.prompt_learn_max_pinned = opts.prompt_learn_max_pinned;

        auto cm = std::make_shared<server::ConversationCacheManager>(ccfg);
        if (init_bundle.runner) {
            if (auto cst = cm->initialize(init_bundle.runner->kv_cache_fingerprint()); !cst.ok()) {
                (void)core::log_diag_warn(
                    "server",
                    "disk-cache",
                    "Conversation cache initialization failed; continuing without RAM/disk KV persistence",
                    "dir=" + disk_dir.string() + " error=" + cst.to_string(),
                    "Verify write permissions and free space on --cache-disk-dir, or disable with --no-cache-disk.");
            } else {
                conv_cache = std::move(cm);
            }
        } else {
            // Standby mode: defer initialize() until first POST /api/models/load!
            conv_cache = std::move(cm);
        }
    }

    server::ModelLoaderFn model_loader = [opts, raw_args, resolved_parallel](
                                             const server::ModelLoadSpec& req_spec) -> core::Result<server::LoadedModelBundle> {
        ServerCliOptions loader_opts = opts;
        auto pre = server::preflight_model_load_spec(
            req_spec, opts.lora_specs, opts.models_dir, /*emit_cleared_warnings=*/true);
        if (!pre.ok()) {
            return pre.status();
        }
        loader_opts.lora_specs = std::move(pre.value().effective_loras);
        if (!req_spec.parallel.has_value()) {
            loader_opts.parallel_slots = resolved_parallel;
        }
        return load_native_model_bundle(loader_opts, raw_args, req_spec, /*is_initial_load=*/false, nullptr);
    };

    server::SchedulerConfig scfg{};
    scfg.model_id               = init_bundle.model_id;
    scfg.model_path             = init_bundle.model_path;
    scfg.draft_model_path       = init_bundle.draft_model_path;
    scfg.mmproj_path            = init_bundle.mmproj_path;
    scfg.loop_adapter_path      = init_bundle.loop_adapter_path;
    scfg.config_dir             = opts.config_dir.empty() ? core::default_config_dir(env) : opts.config_dir;
    scfg.initial_load_spec      = init_spec;
    scfg.num_slots              = resolved_parallel;
    scfg.enable_prompt_cache    = opts.cache_prompt;
    scfg.idle_unload_sec        = opts.idle_unload_sec;
    scfg.auto_reload_on_request = opts.auto_reload_on_request;
    scfg.model_preflight = [opts](const server::ModelLoadSpec& req_spec) -> core::Status {
        auto pre = server::preflight_model_load_spec(
            req_spec, opts.lora_specs, opts.models_dir, /*emit_cleared_warnings=*/false);
        return pre.ok() ? core::Status::Ok() : pre.status();
    };
    if (!opts.lora_default_specs.empty()) {
        auto resolved_defaults = init_bundle.lora_hook
                                     ? engine::hooks::resolve_default_lora_specs(
                                           init_bundle.lora_hook->registry(), opts.lora_default_specs)
                                     : engine::hooks::resolve_default_lora_cli_specs(
                                           opts.lora_specs, opts.lora_default_specs);
        if (!resolved_defaults.ok()) {
            return 1;
        }
        scfg.default_lora_adapters = std::move(resolved_defaults.value());
    }

    // Classic Monitor Telemetry & Request History Store (shared by scheduler & HTTP server)
    // CAT4-06: Honor --monitor-data-dir, VALINOR_MONITOR_DATA_DIR, AND --config-dir isolation
    // so isolated test/benchmark servers NEVER pollute the user's live requests.jsonl!
    server::MonitorStoreConfig mcfg{};
    {
        auto is_mem_only = [](std::string_view v) {
            return v == "none" || v == "off" || v == "memory";
        };
        if (opts.monitor_data_dir.has_value()) {
            if (is_mem_only(*opts.monitor_data_dir)) {
                mcfg.data_dir.clear();
            } else if (!opts.monitor_data_dir->empty()) {
                mcfg.data_dir = std::filesystem::path(*opts.monitor_data_dir);
            }
        } else if (const auto env_mon = env.get("VALINOR_MONITOR_DATA_DIR"); env_mon.has_value() && !env_mon->empty()) {
            if (is_mem_only(*env_mon)) {
                mcfg.data_dir.clear();
            } else {
                mcfg.data_dir = std::filesystem::path(*env_mon);
            }
        } else if (!opts.config_dir.empty()) {
            mcfg.data_dir = opts.config_dir / "monitor";
        } else {
            mcfg.data_dir = core::default_data_dir(env) / "monitor";
        }
    }
    server::MonitorStore monitor_store(std::move(mcfg));

    server::ServerScheduler scheduler(
        scfg,
        std::move(init_bundle.runner),
        std::move(init_bundle.drafter),
        std::move(init_bundle.tokenizer),
        std::move(init_bundle.chat_template),
        &runtime_store,
        nullptr,
        health_guard,
        &api_keys,
        conv_cache,
        std::move(model_loader),
        std::move(init_bundle.aux_owner),
        std::move(init_bundle.vision_encoder),
        &monitor_store,
        nullptr,
        std::move(init_bundle.lora_hook));
    scheduler.start();

    server::HttpServerConfig hcfg{};
    hcfg.host         = opts.host;
    hcfg.port         = opts.port;
    hcfg.http_threads = std::max<uint32_t>(32u, resolved_parallel * 4u);
    hcfg.enable_webui = !opts.no_webui;

    server::ValinorHttpServer http_srv(hcfg, &scheduler, &runtime_store, &api_keys, nullptr, &monitor_store);
    auto bind_res = http_srv.bind();
    if (!bind_res.ok()) {
        (void)core::log_diag_error(
            "server",
            "http",
            "Failed to bind HTTP server listen socket",
            "host=" + hcfg.host + " port=" + std::to_string(hcfg.port) + " error=" + bind_res.status().to_string(),
            "Pass a free --port <N> or stop the competing process currently bound to this address.");
        scheduler.stop();
        return 1;
    }

    g_stop_requested = 0;
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    std::atomic<bool> sig_monitor_done{false};
    std::thread sig_monitor([&]() {
        while (!sig_monitor_done.load(std::memory_order_acquire)) {
            if (g_stop_requested != 0) {
                http_srv.stop();
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    });

    const auto init_snap = scheduler.metrics_snapshot();
    std::cout << "[valinor-server] engine=valinor-native state=" << (init_snap.model_loaded ? "loaded" : "standby")
              << " model=" << (init_snap.model_id.empty() ? "none" : init_snap.model_id)
              << " arch=" << scheduler.architecture()
              << " world_size=" << scheduler.world_size()
              << " loop_count=" << init_snap.loop_count_active
              << " parallel=" << scfg.num_slots
              << " idle_unload_sec=" << opts.idle_unload_sec
              << " decode_deadline_ms=" << resolved_decode_deadline_ms
              << " suffix_draft=" << (init_meta.resolved_suffix_draft ? "on" : "off")
              << " kv_backing=" << (init_meta.resolved_kv_host_sparse ? "host_sparse" : "vram")
              << " elastic_kv=" << (opts.elastic_kv ? ("on(near=" + std::to_string(opts.elastic_kv_near_tokens) + ")") : "off")
              << " lora_adapters=" << opts.lora_specs.size()
              << " lora_defaults=" << [&]() {
                     if (scfg.default_lora_adapters.empty()) {
                         return std::string("none");
                     }
                     std::string s;
                     for (size_t i = 0u; i < scfg.default_lora_adapters.size(); ++i) {
                         if (i > 0u) s.push_back(',');
                         s += scfg.default_lora_adapters[i].adapter_id;
                     }
                     return s;
                 }()
              << " cache_ram_mib=" << (init_snap.cache_ram_budget_bytes / (1024ull * 1024ull))
              << " cache_disk_mib=" << (init_snap.cache_disk_budget_bytes / (1024ull * 1024ull))
              << " cache_prompt=" << (opts.cache_prompt ? "on" : "off")
              << " prewarmed=" << init_snap.learned_prefixes_prewarmed
              << " vision=" << (init_snap.vision_loaded ? "loaded" : "none")
              << " webui=" << (hcfg.enable_webui ? "on" : "off")
              << " listening=http://" << hcfg.host << ":" << bind_res.value() << "\n";

    auto run_st = http_srv.run_blocking();
    sig_monitor_done.store(true, std::memory_order_release);
    if (sig_monitor.joinable()) {
        sig_monitor.join();
    }
    scheduler.stop();

    if (!run_st.ok()) {
        (void)core::log_diag_error(
            "server",
            "http",
            "HTTP server listen loop terminated with error",
            "host=" + hcfg.host + " port=" + std::to_string(bind_res.value()) + " error=" + run_st.to_string(),
            "Check network interface availability / OS socket limits and restart valinor-server.");
        return 1;
    }
    return 0;
}
