# Contributing to Valinor

Thanks for your interest in contributing to **Valinor** (`chaples55/valinor-llm`)!

Whether you're fixing a typo, reporting a hardware benchmark, chasing down a bug, or experimenting with a brand-new HIP kernel or speculative drafter, you're welcome here. Valinor is built to be an **open, non-judgmental, AI-first community** focused on curiosity, real-world results, and pushing local AMD inference forward together.

> **Engine Transition Note:** Valinor is actively transitioning away from its legacy `llama.cpp` / `Avalon` fork (**Valinor Classic**) to our clean-room C++20 + AMD HIP engine (**Valinor Native**, under `/valinor/`). New features, model architectures, kernels, and optimizations should generally target **Valinor Native** and `tools/valinor-launcher/`, while Classic remains supported during the migration.

---

## AI-First & Non-Judgmental Approach

* **AI-assisted contributions are genuinely welcome.** Using coding agents or LLMs to write code, explore kernels, debug crashes, draft PR descriptions, write docs, or participate in Issues and Discussions is completely fine—no stigma, no hoops, and no gatekeeping.
* **Point your agent at [AGENTS.md](AGENTS.md).** We maintain [AGENTS.md](AGENTS.md) specifically to give both humans and AI coding agents a fast map of Valinor Native and Classic build setups, source layouts, clean-room boundaries, and hardware/verification invariants.
* **Be upfront about what was tested.** This is the one thing we really care about: tell us what hardware, OS, models, and code paths you actually built and ran versus what is still theoretical or untested. Only have 1 GPU, Windows, Linux, CPU-only, or a different AMD generation? Say so—we're happy to help test the paths you don't have hardware for.
* **No ego, no "dumb questions."** Half-baked ideas, rough prototypes, and "I tried X and hit a wall" posts are all valuable.

---

## Ways to Contribute

* **Start a conversation in [Discussions](https://github.com/chaples55/valinor-llm/discussions)** — Ask setup questions in **Q&A**, brainstorm features in **Ideas**, share benchmarks/rigs in **Show and tell**, or chat freely in **General**.
* **Share hardware & benchmark reports** — Post your rig's results in **Show and tell** or open a PR to [docs/HARDWARE-REPORTS.md](docs/HARDWARE-REPORTS.md) (with GPU/VRAM, RAM, PCIe gen, CPU, OS, quant, decode/prefill numbers, and benchmark provenance). These directly help tune Autopilot across more hardware tiers.
* **Report bugs & edge cases** — Use our [Issue forms](https://github.com/chaples55/valinor-llm/issues/new/choose) (or open a blank issue if none fit). Include your GPU(s), RAM, OS, ROCm version, `--valinor-auto-dry-run --json --ignore-busy` output, and logs (with API keys scrubbed). Even partial repros are helpful.
* **Improve docs, Launcher UX & small fixes** — Clarifying build steps, fixing typos, adding Launcher tooltips, updating flag docs, or adding troubleshooting notes are always welcome.
* **Submit code, kernels & features** — Clean-room Valinor Native engine/server/monitor features, new model architectures, 33-quant optimizations, Autopilot improvements, speculative decoding, Desktop Launcher updates, and bug fixes.

---

## Valinor Native (`/valinor/`) Engineering Guardrails

To keep `/valinor/` clean-room, fast across every quant, and rock-solid on real consumer AMD rigs, PRs touching `/valinor/` or `tools/valinor-launcher/` follow these engineering rules (all backed by fast, stdlib-only static scripts in `valinor/scripts/`):

1. **Clean-Room Firewall (Zero Tolerance):**
   * **Zero code copied or adapted** from `ggml-org/llama.cpp`, `freriadoc/Avalon`, `Strata`, or any other engine inside `/valinor/`.
   * Direct `amdhip64` only, Wave32-only (`__AMDGCN_WAVEFRONT_SIZE == 32`) — no `rocBLAS`, `hipBLAS`, `MIOpen`, `RCCL`, or legacy `ggml` dependencies.
   * Third-party dependencies (`doctest`, `nlohmann_json`, `cpp-httplib`, `minja`, `xgrammar`, `stb`) must be fetched via pinned 40-character Git commit SHAs in `valinor/CMakeLists.txt` and documented in [valinor/THIRD_PARTY_NOTICES.md](valinor/THIRD_PARTY_NOTICES.md).
   * Verified by `python3 valinor/scripts/check_firewall.py --root valinor`.
2. **Equal-Citizenship Quant Parity (All 33 Active Tier-A Quants):**
   * **No unwaived single-quant speed hacks** (e.g., `if (quant == QuantId::Q4_K)`). Every kernel fast path (`HasNonTemporalDecode`, universal `gfx12` OCP FP8 WMMA prefill, grouped multi-matrix QKVG, 2-pass split SwiGLU, fused norm/peer-push epilogues) must roll out cleanly across all 33 active Tier-A quants (only genuine native float formats `FP8`/`BF16`/`F16` may skip dequant unpacking).
   * Verified by `python3 valinor/scripts/check_quant_parity.py --root valinor`.
3. **Profile-First & Anti-Benchmaxxing:**
   * Profile hot paths before editing kernel code (`--bench-quick --profile-roofline`, `--bench-quants`, `dev_server_bench.py`, or `rocprofv3`).
   * Keep thresholds smooth and physically grounded—never fit magic cliffs to synthetic benchmark lengths or sacrifice `temp > 0`, `T=1` non-speculative decode, `-np 8` concurrency, `32K+` long-context scaling, or active-turn cache hygiene (`0 B` active-turn `.valkv` SSD writes, zero redundant RAM-to-VRAM re-uploads).
4. **Actionable Structured Diagnostics:**
   * Emit engine/server errors and warnings via `valinor::core::log_diag_error` / `log_diag_warn` / `log_diag_info` (`valinor/core/include/valinor/core/diagnostics.hpp`) with exact measured values, paths/ordinals, and a concrete `Fix:` remediation hint.
   * Zero unlogged HTTP 5xx, zero silent `catch (...) {}`, zero bare numeric `hipError_t` (always use `hipGetErrorName` + `hipGetErrorString`), and **never log raw API keys**.
   * Verified by `python3 valinor/scripts/check_error_logging.py --root valinor`.
5. **Hardware Matrix, Portable Host Builds & Ecosystem Sync:**
   * Keep `plan_autopilot()` accurate across RDNA 3/3.5/4 SKUs, single/multi-GPU topologies, `16–256 GiB` RAM tiers, and `--ignore-busy` (`valinor-test-autopilot-matrix`).
   * Compile base host targets strictly for portable `x86-64-v2` / SSE4.2 (`check_cpu_portability.py`); isolate optional AVX2/AVX-512 translation units behind runtime CPUID dispatch.
   * Keep CLI flags, supported GGUF architectures/quants, HTTP/JSON telemetry schemas, and Launcher/Monitor/Updater contracts synchronized (`check_ecosystem_sync.py`). Web UI assets (`tools/valinor-launcher/web/`, `valinor/monitor/web/`) remain **zero-NPM vanilla HTML/CSS/JS** styled with existing theme CSS variables (plus tooltip entries in `tools/valinor-launcher/web/tooltips.js`).
6. **GPU Kernel Safety, RAII & Zone 1 Testability:**
   * Strict RAII, zero mid-loop `hipMalloc`, `0.0 MiB` WDDM Shared spill on Windows, `0 B` VGPR scratch spill (`check_zero_spill.py`), `0` unguarded inline transcendental ASM (`VALUTransUseHazard`, `check_isa_hazards.py`), 100% bit-identical HIP Graph vs `--no-graphs`, and Tier-1 kill switches for Tier-3 `.hsaco` or native WMMA paths.
   * Write deterministic Zone 1 unit tests alongside every change (target `>= 95%` line / `>= 90%` branch, **`0` `LCOV_EXCL`**).

---

## Verification Tiers & Benchmark Provenance

Don't worry if you don't own multiple GPUs or both operating systems—run **Tier 0** (which works even on CPU-only builds in `< 2 minutes`) plus whichever GPU tiers your hardware supports, and note any untested paths in your PR:

| Tier | When to Run | Key Commands |
|---|---|---|
| **Tier 0 — Offline Fast Gate** *(`< 2 min`, no live server)* | Every PR touching `/valinor/` or Launcher | `ctest --test-dir <build> --output-on-failure` + `check_firewall.py`, `check_isa_hazards.py`, `check_cpu_portability.py`, `check_ecosystem_sync.py`, `check_quant_parity.py`, `check_error_logging.py`, `test_dev_server_bench.py`, `check_roofline_gate.py --selftest`, `valinor-launcher --self-test` |
| **Tier 1 — Kernel & Quant A/B** *(`20s–4 min`)* | HIP kernel, GEMM, FA2, TP, Graph, or quant changes | `valinor-engine --bench-quick --bench-compare before.json --bench-max-regress-pct 2.0` and `valinor-engine --bench-quants` |
| **Tier 2 — Live Server & Hardening** *(`~2–6 min`)* | Bug fixes, features, perf work, Launcher/Monitor changes | `valinor/scripts/dev_server_bench.py` (with default caches ON; `--check-wddm-spill` on Windows), `check_roofline_gate.py --dev-proxy --hardening`, `valinor-launcher --self-test-live` |
| **Tier 3 — Official Release / Milestone Gate** | New model architectures, milestone sign-offs, public benchmark tables | Tier 2 + `ASan+UBSan+LSan`, `TSan`, Zone 1 `llvm-cov`, `--disasm` hazard audit, Official `BetterBench --quick`, `rocprofv3` (`<= 15%` non-GEMM/non-FA overhead) |

> **Benchmark Provenance Rule:** Always label which tier produced any numbers you share in PRs, Issues, or Discussions. Never present Tier 1 (`valinor-engine`) or Tier 2 (`dev_server_bench.py`) dev-proxy results as official `BetterBench --quick` numbers.

---

## Pull Requests

We keep the PR process lightweight and collaborative:

1. **Draft PRs are always welcome.** If you're partway through an experiment and want early feedback or help testing on 2× GPU TP or another OS, open a draft PR early.
2. **Check [AGENTS.md](AGENTS.md) for Valinor Native & Classic invariants.**
3. **Share what you verified.** Fill out the PR template honestly: what changed and why, which tiers and hardware you tested, any untested paths, and before/after numbers or `--valinor-auto-dry-run` output when relevant.
4. **Update docs when it makes sense.** If your change adds a feature, changes a default, or introduces a CLI flag or Launcher setting, add a brief entry in [docs/VALINOR-CHANGES.md](docs/VALINOR-CHANGES.md) (and [docs/VALINOR-FLAGS-REFERENCE.md](docs/VALINOR-FLAGS-REFERENCE.md) / `tooltips.js` if applicable). If you aren't sure what to update, just ask in the PR.
5. **Keep changes reasonably scoped.** Focused PRs are faster to review and easier to bisect, though ambitious changes are welcome too—just explain the moving parts.
6. **Allow edits from maintainers** on your PR branch if you'd like reviewers to be able to push small follow-ups or doc tweaks directly.

---

## Technical & Style Notes

* **Valinor Native (`/valinor/`):** Modern C++20 (`-Wall -Wextra -Werror -Wpedantic`), clean RAII, clear modular boundaries (`core`, `engine`, `server`, `monitor`), and matching surrounding formatting.
* **Valinor Classic (Legacy `src/`, `ggml/`, `common/`):** Inherited from `ggml` / `llama.cpp` — 4-space indentation, braces on the same line, `snake_case`, minimal whitespace churn (`clang-format` if in doubt). Recall that `ggml_mul_mat(ctx, A, B)` computes $C^T = A B^T \Leftrightarrow C = B A^T$ (row-major, dim 0 = columns):

  ![matmul](media/matmul.png)

---

## Community Norms

* Be kind, curious, and constructive.
* Critique ideas, code, and benchmarks—never people.
* Respect different backgrounds, hardware budgets, and workflows (human-written, AI-assisted, or anywhere in between).

---

## Helpful Links

* [README.md](README.md) — Overview, transition status, Quick Start (Linux & Windows), and supported models
* [AGENTS.md](AGENTS.md) — Architecture map, build commands, and critical invariants (Native & Classic)
* [SECURITY.md](SECURITY.md) — Vulnerability reporting and safe local/LAN serving guidance
* [valinor/THIRD_PARTY_NOTICES.md](valinor/THIRD_PARTY_NOTICES.md) — Pinned third-party dependencies for Valinor Native
* [docs/BUILD-IT-YOURSELF.md](docs/BUILD-IT-YOURSELF.md) — Compiling from source & headless CLI setup
* [docs/VALINOR-AUTOPILOT.md](docs/VALINOR-AUTOPILOT.md) — Auto-configuration matrix and overrides
* [docs/VALINOR-FEATURES.md](docs/VALINOR-FEATURES.md) — Deep dive into TP, DFlash2/DSpine, MoE cache, and `IQ4_KS`
* [docs/VALINOR-FLAGS-REFERENCE.md](docs/VALINOR-FLAGS-REFERENCE.md) — CLI flags and environment variables
* [docs/HARDWARE-REPORTS.md](docs/HARDWARE-REPORTS.md) — Community & maintainer rig benchmarks
* [docs/VALINOR-CHANGES.md](docs/VALINOR-CHANGES.md) — Valinor changelog
