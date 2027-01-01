# Valinor Agent Guide & Index

Repo: `chaples55/valinor-llm` — transitioning from legacy `llama.cpp` / `freriadoc/Avalon` (**Valinor Classic**) to our clean-room C++20 + AMD HIP inference stack (**Valinor Native**, under `/valinor/`).
Primary targets: AMD RDNA 3 (`gfx11-generic`, e.g., 1×/2× RX 7900 XT/XTX) and RDNA 4 (`gfx12-generic`, e.g., RX 9070 XT / RX 9060 XT) on Linux and Windows 11 with ROCm 10.2.
Binaries: `valinor-server` / `valinor-engine` (Valinor Native, OpenAI-compatible API), `llama-server` (Valinor Classic legacy, default `:9931`), and `valinor-launcher` (desktop GUI + `--headless` web UI, default `:18480`).

---

## Documentation Index (Load Only What You Need)

| File | Contents |
|---|---|
| [README.md](README.md) | Overview, transition status, BetterBench card, pre-built GUI Releases Quick Start |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Welcoming AI-first contribution guide, Valinor Native guardrails, verification tiers |
| [SECURITY.md](SECURITY.md) | Vulnerability reporting and safe local/LAN serving guidance |
| [valinor/THIRD_PARTY_NOTICES.md](valinor/THIRD_PARTY_NOTICES.md) | Pinned third-party dependencies (`FetchContent` SHAs & licenses) for Valinor Native |
| [tools/valinor-launcher/README.md](tools/valinor-launcher/README.md) | Cross-platform desktop Launcher GUI, `--headless` web UI, API keys, and CLI updater |
| [docs/BUILD-IT-YOURSELF.md](docs/BUILD-IT-YOURSELF.md) | Source builds (Linux ROCm/CUDA, Windows HIP) & headless CLI-only setup |
| [docs/VALINOR-AUTOPILOT.md](docs/VALINOR-AUTOPILOT.md) | GPU/RAM fit matrix, mixed XT+XTX ordering, Linux host tuning, overrides |
| [docs/VALINOR-FLAGS-REFERENCE.md](docs/VALINOR-FLAGS-REFERENCE.md) | All Valinor CLI flags & env vars with C++ defaults vs Autopilot defaults |
| [docs/VALINOR-FEATURES.md](docs/VALINOR-FEATURES.md) | TP, DFlash2/DFly2.1/DSpine/DSpine2, NemoChonk, RAM cache, `IQ4_KS`, manual launch recipes, CUDA build |
| [docs/DETAILED-BENCHMARKS.md](docs/DETAILED-BENCHMARKS.md) | Latest BetterBench `--quick`, multi-stream concurrency, and long-context tables by platform |
| [docs/HARDWARE-REPORTS.md](docs/HARDWARE-REPORTS.md) | Hardware performance report tables by model family (GPU, RAM, PCIe Gen, CPU, decode & prefill) |
| [docs/VALINOR-CHANGES.md](docs/VALINOR-CHANGES.md) | Dated changelog (append an entry on every feature/default change) |
| [docs/vision.md](docs/vision.md) | Vision projector (`--mmproj`) usage |
| [tools/server/README.md](tools/server/README.md) | Generic upstream `llama-server` HTTP API & flags (Classic) |

---

## Part 1: Valinor Native (`/valinor/` + `tools/valinor-launcher/`)

### Non-Negotiable Engineering Guardrails

1. **Clean-Room Firewall (Zero Tolerance):**
   - ZERO code copied or adapted from `ggml-org/llama.cpp`, `freriadoc/Avalon`, `Strata`, or any other engine inside `/valinor/`.
   - Strict `amdhip64`-only, Wave32-only (`__AMDGCN_WAVEFRONT_SIZE == 32`) — no `rocBLAS`, `hipBLAS`, `MIOpen`, `rocRAND`, `RCCL`, or parent-directory (`../`) includes.
   - Third-party deps (`doctest`, `nlohmann_json`, `cpp-httplib`, `minja`, `xgrammar`, `stb`) strictly via pinned 40-char Git SHA `FetchContent` recorded in `valinor/THIRD_PARTY_NOTICES.md`.
2. **Equal-Citizenship Quant Parity (All 33 Active Tier-A Quants):**
   - Ban unwaived single-quant speed hacks (`if (quant == QuantId::Q4_K)`). Every kernel fast path (`HasNonTemporalDecode`, universal `gfx12` OCP FP8 WMMA prefill, grouped multi-matrix QKVG, 2-pass split SwiGLU, fused `m_turn -> x_fp8`, BAR1 peer-push epilogues) must apply across all 33 active Tier-A quants (`check_quant_parity.py`). Only native float formats (`FP8`, `BF16`, `F16`) may skip dequant unpacking.
   - Wire ID gotchas: `IQ4_KS = 48` (distinct from `IQ4_K = 45`), `FP8 = 49`, `IQ2_M = 50`, `IQ3_XS = 51`.
3. **Profile-First & Anti-Benchmaxxing:**
   - Profile before editing hot paths (`--bench-quick --profile-roofline`, `--bench-quants`, `dev_server_bench.py`, or `rocprofv3`).
   - Use smooth, physically grounded thresholds — zero cliffs fitted to synthetic prompt lengths (`1656`/`6024`/`11984`/`23648`). Never regress `temp > 0`, `T=1`, `-np 8` concurrency, `32K+` long-context decode, or active-turn cache hygiene (`0 B` active-turn `.valkv` SSD writes, zero redundant RAM-to-VRAM re-uploads, compact deferred `learned-prefixes.json`).
4. **Actionable Structured Diagnostics:**
   - Emit engine/server errors and warnings via `valinor::core::log_diag_error` / `log_diag_warn` / `log_diag_info` (`valinor/core/include/valinor/core/diagnostics.hpp`) — single-line flushed `[valinor-<comp>] <LEVEL> [<subsystem>] <what> | <context> | Fix: <remediation>`.
   - Zero unlogged HTTP 5xx, zero bare numeric `hipError_t` (`hipGetErrorName` + `hipGetErrorString`), zero silent `catch (...) {}`, and zero leaked API keys (`check_error_logging.py`).
5. **Hardware Matrix, Portable Host Builds & Ecosystem Sync:**
   - Keep `plan_autopilot()` accurate across RDNA 3/3.5/4 SKUs, multi-GPU topologies, OSes, `16–256 GiB` RAM, and `--ignore-busy` (`valinor-test-autopilot-matrix`).
   - Compile base host targets strictly for portable `x86-64-v2` / SSE4.2 (`check_cpu_portability.py`); isolate AVX2/AVX-512 TUs behind runtime CPUID dispatch.
   - Keep CLI flags, GGUF arch/quant tables, HTTP/JSON schemas, and Launcher/Monitor/Updater contracts locked together (`check_ecosystem_sync.py`). Web UI assets (`tools/valinor-launcher/web/`, `valinor/monitor/web/`) are zero-NPM vanilla HTML/CSS/JS styled with existing theme CSS variables (plus tooltips in `tools/valinor-launcher/web/tooltips.js`).
6. **Kernel Safety, RAII & Zone 1 Testability:**
   - Strict RAII, zero mid-loop `hipMalloc`, `0.000 MiB` Windows WDDM Shared spill, `0 B` VGPR spill (`check_zero_spill.py`), `0` unguarded transcendental inline ASM (`VALUTransUseHazard`, `check_isa_hazards.py`), HIP Graph == `--no-graphs` bit-identical, and Tier-1 kill switches (`--gfx12-native-wmma off`, `--tp-draft-shard off`, `--tp-q8-prefill-threshold 0`) for Tier-3/WMMA paths.
   - Write Zone 1 unit tests alongside every change (`>= 95%` line / `>= 90%` branch, **`0` `LCOV_EXCL`**).
7. **Git Hygiene & Provenance Firewall:**
   - Do not commit or push without explicit human approval. Update `docs/VALINOR-CHANGES.md` on feature or default changes.
   - Never present Tier 1 (`valinor-engine`) or Tier 2 (`dev_server_bench.py`) dev-proxy results as official `BetterBench --quick` numbers.

### Build (Valinor Native)

```bash
# GPU build (Linux or Windows with ROCm 10.2; set VALINOR_GPU_TARGETS to your gfx arch)
cmake -S valinor -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVALINOR_ENABLE_HIP=ON -DVALINOR_GPU_TARGETS="gfx11-generic;gfx12-generic"
cmake --build build-native --target valinor-server valinor-engine -j

# Fast CPU-only Zone 1 unit-test build (no GPU required)
cmake -S valinor -B build-native-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVALINOR_ENABLE_HIP=OFF
cmake --build build-native-cpu -j
```

*(Optional CMake switches: `-DVALINOR_ENABLE_COVERAGE=ON`, `-DVALINOR_SANITIZERS=ASAN_UBSAN|TSAN`, `-DVALINOR_QUANTS="Q4_K;Q8_0"` for fast single-trait iteration.)*

### Verification Commands (Tier 0 → Tier 3)

```bash
# Tier 0 — Offline Fast Gate (< 2 min, works without a live server)
ctest --test-dir build-native --output-on-failure
python3 valinor/scripts/check_firewall.py --root valinor
python3 valinor/scripts/check_isa_hazards.py --root valinor
python3 valinor/scripts/check_cpu_portability.py --root valinor
python3 valinor/scripts/check_ecosystem_sync.py --repo-root .
python3 valinor/scripts/check_quant_parity.py --root valinor
python3 valinor/scripts/check_error_logging.py --root valinor
python3 valinor/scripts/test_dev_server_bench.py -v
python3 valinor/scripts/check_roofline_gate.py --selftest

# Tier 1 — Kernel & Quant A/B (18–34s/rig)
./build-native/bin/valinor-engine -m <model.gguf> [-md <draft.gguf>] --bench-quick --profile-roofline --bench-json after.json
./build-native/bin/valinor-engine --bench-quants --bench-quants-json bench_quants.json

# Tier 2 — Live Server & Hardening Gate (run against valinor-server with default caches ON)
python3 valinor/scripts/dev_server_bench.py --url http://127.0.0.1:8091 --server-bin ./build-native/bin/valinor-server \
  --model <model.gguf> [--draft <draft.gguf>] --strict-hardening --out tier2.json
python3 valinor/scripts/check_roofline_gate.py --preset muse-g1c --dev-proxy --hardening --tier2-win tier2.json
# Launcher integration: valinor-launcher --self-test && valinor-launcher --self-test-live --server-bin <valinor-server>
```

### Valinor Native Key Source Map

- Core (GGUF, Autopilot, Diagnostics, Config): `valinor/core/{include,src}/`
- Engine (Model Registry, Runners, Composable Blocks, HIP Kernels & 33 Quant Traits): `valinor/engine/{include,src}/`
- Server (HTTP/OpenAI API, Scheduler, Prefix/RAM/Disk KV Cache, XGrammar, `/dev/reconfigure`, `MonitorStore`): `valinor/server/{include,src}/`
- Built-in Monitor WebUI: `valinor/monitor/`
- Desktop Launcher, Headless Web UI, GGUF Scanner & Updater: `tools/valinor-launcher/`
- Verification & Hardening Gates: `valinor/scripts/`, `valinor/tests/{unit,gpu,server,e2e,python}/`

---

## Part 2: Valinor Classic (Legacy `llama-server` — Transitioning Out)

### Build (Linux ROCm)

```bash
# ROCm 10.2 tarball (no root; gfx110X=RDNA3, gfx120X-all=RDNA4, gfx103X-all=RDNA2)
export ROCM_PATH=~/rocm-10.2   # or /opt/rocm for ROCm 7.x
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=$ROCM_PATH \
  -DCMAKE_C_COMPILER=$ROCM_PATH/bin/amdclang \
  -DCMAKE_CXX_COMPILER=$ROCM_PATH/bin/amdclang++ \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_FLAGS="-isystem $ROCM_PATH/include"
cmake --build build -j$(nproc) --target llama-server
```

- `-isystem $ROCM_PATH/include` is required when distro headers exist in `/usr/include/hip` (avoids `__ocml_exp10_f32` errors).
- Windows HIP (ROCm 10.2 TheRock wheels or HIP SDK): builds & runs on `gfx1201` (RX 9070 XT) with Autopilot enabled (pre-HIP `DXGI` + `D3DKMT` + `GlobalMemoryStatusEx`). Uses `WIN_PAGE_CACHE` when experts fit in free RAM and a bounded Direct-I/O host arena (`WIN_ARENA`, `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`) + Windows working-set release for copied dense tensors and disk-backed PLE when streaming from SSD.
- CUDA: `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<sm>` (builds, not primary-tuned).

---

## Configure & Launch (Autopilot First)

Always test resolved config with dry-run (~20 ms, no GPU init) before starting a large model:

```bash
./build/bin/llama-server --valinor-auto-dry-run -m <model.gguf> [-md <draft.gguf>]
./build/bin/llama-server -m <model.gguf> [-md <draft.gguf>]
```

- **Precedence:** `Explicit CLI flag` > `Explicit env var` > `Valinor Autopilot` > `C++ default`.
- **Scope:** Linux and Windows AMD GPUs; activates only for GGUF architectures `qwen4exp`, `nemochonk`, `muse-glimmer`, `nemotron_h_moe`, and `hy_v4_flash` (`hy_v4` model/vision is also supported). No-op on NVIDIA or other architectures.
- **GPU detection:** Pre-HIP Linux KFD + DRM sysfs probe (`/dev/dri/renderD*` access checked, LXC-safe) or Windows `DXGI` + `D3DKMT` local-VRAM probe; supports RDNA2/RDNA3/RDNA3.5 (Strix Halo unified)/RDNA4 across 8–48 GiB tiers, skips small iGPUs and busy GPUs.
  - 2 free compatible GPUs -> auto `LLAMA_TP=1`, auto `GGML_TP_EXPERT_PCT0` (~47-48 symmetric w/ draft; auto-proportioned on mixed VRAM pairs with larger card auto-ordered to rank 0 when `HIP_VISIBLE_DEVICES` is unset).
  - 1 free GPU -> auto single-GPU (or opt-in `LLAMA_TP=1 LLAMA_TP_SAME_GPU=1` virtual-rank TP validation mode).
- **Common overrides:**
  - Disable Autopilot: `--valinor-auto off` or `VALINOR_AUTO=0`
  - Force 1 GPU on 2-GPU host: `LLAMA_TP=0` or `HIP_VISIBLE_DEVICES=0`
  - Force layer split instead of TP=2: `-sm layer`
  - Pin GPU order: `HIP_VISIBLE_DEVICES=0,1`
  - Long-context & dynamic prefill VRAM (all C++ default `off`/`0`, auto-managed by Autopilot on Linux & Windows discrete AMD GPUs): `--kv-host-sparse` / `--no-kv-host-sparse`, `--ubatch-fit-nkv` / `--no-ubatch-fit-nkv`, `--spec-skip-prefill-taps` / `--no-spec-skip-prefill-taps`, `--spec-prefill-evict N` (`0` = off), `--mmproj-lazy-gpu` / `--no-mmproj-lazy-gpu` (`--mmproj-gpu-ttl SEC`)

---

## Supported Models & Drafters

| Arch | Models | Companion Files (Auto-Discovered) | Drafters (`-md`, Auto-Detected) |
|---|---|---|---|
| `hy_v4_flash` | Tencent Hy4.1-flash (220B-A12B Latent MoE 16/512 + Sparse MLA/SWA + 33.1 GiB Engram PLE + iHC + Vision `--mmproj`) | `moe-cache-ranking*.bin` (auto-discovered) | `draft-dfly2` (rec., bundled DFly2.1 `Q4_0` `463 MiB`, adaptive `LLAMA_DFLY_ADAPT=1`) or no-draft |
| `nemotron_h_moe` | Nemotron-Labs-Cascade-3-30B-A3B (all Xylolabs quants `IQ3_XXS`..`Q8_0`/`BF16`, hybrid Mamba-2 + 6-layer NoPE GQA + 128-expert ReLU² MoE) | `moe-cache-ranking*.bin` (optional; 100% VRAM all-resident on 2× 20+ GiB TP) | `draft-dflash` (rec., `leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2`, auto Q4_0 `545 MiB`, `N=2688` padded-512) or no-draft |
| `muse-glimmer` | Muse-Glimmer-1.5-30B (all quants: `UD-IQ2_XXS`..`BF16` & `NVFP4`, dense + Vision `--mmproj`) | — (no MoE / no draft vocab needed) | `draft-dflash` (rec., `Q4_K_M`/`NVFP4`/`Q8_0`/`BF16`) |
| `nemochonk` | NemoChonk-Nano-95B (`IQ3_XXS` 36.5 GiB, `MXFP4_MOE` 51.0 GiB) | `moe-cache-ranking*.bin`, `nemochonk-en65k.bin` | `draft-dflash` (rec.), DSpine, `draft-mtp` |
| `qwen4exp` | Qwen3.8-Flash-Next 125B (`IQ3_KS` 89 GiB, `FloorFix IQ4_KS` 97.4 GiB, `Agnes IQ4_XS` 101.8 GiB) | `moe-cache-ranking*.bin` | `draft-dflash` (rec.), `draft-mtp` |
| `qwen4exp` | Qwen4-35B-A3B (`IQ4K` ~39 GiB, stock GGUFs) | `moe-cache-ranking*.bin`, `data/draft-vocab/en-fr.bin` | `draft-dflash` (rec.), `draft-dspine2`, `draft-mtp` |

---

## Continuous RAM Sizing & Linux Host Tuning

- **Smooth free-RAM-aware sizing (16 GB – 256+ GB, incl. 24/48/80/96/192 GB):** `margin` scales off **currently free/available RAM** (`avail * 8.5% Linux / 10% Win`, rising to `11% Linux / 15% Win` + active-pressure cushion under `PARTIAL_ARENA` / `WIN_ARENA` SSD streaming, with generalized `-1024 MiB` `PIN_ALL` rescue nudge); `--cache-ram` scales continuously at 45% (Linux) / 40% (Win) of excess headroom above 4 GiB up to `32768 MiB` (`0` whenever `PARTIAL_ARENA` / `WIN_ARENA` or headroom `< 6 GiB`). Auto-enables `--kv-host-sparse`, `--mmproj-lazy-gpu`, and `--spec-prefill-evict 16384` only when host RAM comfortably fits without pushing experts into `PARTIAL_ARENA`/`WIN_ARENA` (kept off on Strix Halo unified APUs and dense `muse-glimmer`).
- **Host sysctl/limits (recommended):**
  - `ulimit -l unlimited` (or `LimitMEMLOCK=infinity` in systemd)
  - `sysctl -w vm.compact_unevictable_allowed=0`
  - Multi-GPU: `echo on > /sys/bus/pci/drivers/amdgpu/0000:*/power/control` (prevents idle PSP resume wedges)

---

## Critical Invariants & Gotchas

- `LLAMA_TP=1` forces `LLAMA_STAGES=0` and `GGML_MOE_CACHE_EXPERT_SPLIT=0` in C++.
- `GGML_CUDA_MOE_SHEXP_STREAM` defaults to `0` across all GPUs and architectures, and `GPU_MAX_HW_QUEUES` is left untouched: on ROCm 10.2 with HIP Graph capture + TP=2, `SHEXP_STREAM=5` + `GPU_MAX_HW_QUEUES=3` regressed decode (~25%) and caused intermittent HIP graph deadlocks.
- `GGML_TYPE_IQ4_KS` uses GGUF type ID `48` (pre-Dec 7, 2026 type-45 packs read as `IQ4_K`).
- `LLAMA_TP_EXPERT_VRAM` defaults to `0` on `nemochonk` and `nemotron_h_moe` (`moe-cache` host-backed experts with automatic `PRELOAD_ALL` when experts fit in VRAM); set `1` only to opt into direct VRAM upload.
- `GGML_TP_FP16` defaults to `1` (`0` disables FP16 peer exchange).
- Do not commit or push without explicit human approval. Update `docs/VALINOR-CHANGES.md` when changing features or defaults.

---

## Key Source Map

- Auto-config & Launcher: `common/valinor-autopilot.{h,cpp}`, `tools/server/server.cpp`, `common/arg.cpp`, `tools/valinor-launcher/`
- Tensor Parallel: `src/llama-tp.cpp`, `src/llama-context.cpp`, `src/llama-model.cpp`, `ggml/src/ggml-cuda/tp-add-peer.cu`, `ggml/src/ggml-cuda/tp-vtopk.cu`
- MoE Cache & Arena: `ggml/src/ggml-cuda/moe-cache.{cu,cuh}`, `ggml/src/ggml-cuda/moe-cache-nemochonk.{cu,cuh}`, `ggml/src/ggml-cpu/nemochonk-moe-cpu.h`
- Speculative Decoding: `common/speculative.cpp`, `ggml/src/ggml-cuda/dflash2*.{cu,cuh}`, `ggml/src/ggml-cuda/dspine2*.{cu,cuh}`
- Model Graphs: `src/models/hy-v4-flash.cpp`, `src/models/dfly2-hy4.cpp`, `src/models/qwen4exp.cpp`, `src/models/nemochonk.cpp`, `src/models/muse-glimmer.cpp`, `src/models/nemotron-h.cpp`, `src/models/mamba-base.cpp`
- RDNA3/RDNA4 Kernels: `ggml/src/ggml-cuda/hy4-ops.{cu,cuh}`, `ggml/src/ggml-cuda/q4k-planar.{cu,cuh}`, `ggml/src/ggml-cuda/fattn-rdna-gqa16.cuh`, `ggml/src/ggml-cuda/gated_delta_net.cu`, `ggml/src/ggml-cuda/qwen4-hc.cu`, `ggml/src/ggml-cuda/moe-f16.cu`, `ggml/src/ggml-cuda/mmvq.cu`, `ggml/src/ggml-cuda/mmq.cu`, `ggml/src/ggml-cuda/ssm-scan.cu`, `ggml/src/ggml-cuda/ssm-conv.cu`, `ggml/src/ggml-cuda/norm.cu`
