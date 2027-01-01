# Valinor Cross-Platform Desktop Launcher (`valinor-launcher`)

Lightweight, native desktop configurator, live telemetry monitor, and self-updater for **Valinor** (`llama-server`) on **Windows** and **Linux**.

## Architecture

- **Shared C++17 Core** (`launcher-core`, `gguf-scanner`, `http-client`, `log-parser`, `updater`, `hw-monitor`):
  - **Windows:** Native Win32 **WebView2** desktop shell (zero `WebView2Loader.dll` required), DXGI/D3DKMT/PDH 1 Hz telemetry (including disk read/write B/s and process WorkingSet), 3-stage runtime/ROCm DLL probe (`ggml-base`/`ggml-cpu` → `ggml-hip` → `llama-common`, distinguishing missing OpenMP/CRT DLLs from missing ROCm), bundled redistributable LLVM `libomp.dll`, Job Object process lifecycle, and `valinor-updater.exe` atomic swap & rollback helper.
  - **Linux:** Dynamically loaded **WebKitGTK** desktop shell (zero hard compile/runtime GTK dependency) with automatic `--headless` / browser fallback for servers, DRM sysfs + `/proc` telemetry (including `/proc/diskstats` and `VmRSS`), zero-ROCm-`DT_NEEDED` boot (so the ROCm auto-downloader works on fresh installs), `fork/exec` + `PR_SET_PDEATHSIG` process lifecycle, and atomic symlink release updates (`~/.local/share/valinor/current`).
- **Shared Embedded Web UI** (`web/`): Built directly into the binary via CMake (zero Node/npm), with a light and a dark look that follow the system by default. To work on it in a browser without building, see [`web-mock/`](web-mock/README.md).

## Features

- **Local GGUF Auto-Discovery & Built-in Model Defaults:** Scans configured folders (collapsing multi-shard GGUFs automatically) and populates categorized dropdowns for Models, Drafters (DFlash2, DFly2.1, DSpine, DSpine2, MTP), Draft Vocabs, and Vision Projectors (`mmproj`). When the selected model includes a supported built-in MTP drafter, built-in vision encoder, or auto-matched draft vocabulary, **★ Model Default** appears automatically in the respective dropdown.
- **Memory Stack:** Every GPU is drawn to scale with the model's weights, context, workspace and other apps' memory inside it, next to system RAM. It shows before loading whether the settings fit and offers fixes when they don't. The panel collapses to narrow bars.
- **Live Telemetry & Requests:** Decode and prefill speed, draft acceptance, expert cache hits, CPU and disk at 1 Hz, with a warning at heavy disk writes. The request log shows live rows, images, and who sent each request (API key name, or IP address).
- **Dynamic Thinking & Reasoning Controls:** Inspects GGUF chat templates and model families to show/hide **Thinking Mode**, **Default Reasoning Level**, **Thinking Token Budget**, and **Preserve Thinking** automatically.
- **Tuning Page:** Every setting in one searchable page (memory, drafter, experts, context, sampling, server, kernels, extra arguments), with a live command line to copy. Changes to a running server can be applied or discarded.
- **Managed Named API Keys (`⚡ Live Sync`):** Open **Settings → API keys** to manage named API keys. Create cryptographically random (`val_...`) or custom API keys with **friendly names** (e.g. `"Alice (Laptop)"`, `"Home Assistant"`, `"Cursor IDE"`), mask/reveal full keys, copy in one click, inline-rename, temporarily disable/re-enable without deleting, or delete keys. Keys are stored globally across profiles in `<config_dir>/api-keys.json` (mode `0600` on Linux) and synced to `<config_dir>/api-keys.active.txt` for `llama-server --api-key-file` so raw secrets never appear on the CLI or in logs. Because `llama-server` live-reloads `--api-key-file` on disk, adding, toggling, or revoking keys takes effect **immediately on the next request with zero restart**, and **⚡ Hot Reload** stays authenticated automatically.
- **Settings Page:** Appearance, model folders, network (port and access from other devices), API keys, updates, ROCm and engine.
- **ELI5 Tooltips Everywhere:** Every setting has a plain-English tooltip on hover or focus explaining what it does and which hardware/use cases benefit from it.
- **Sub-Second Hot Reload (`/dev/reconfigure`):** Tracks launched vs edited config and offers **Apply now** when only live-reloadable settings changed (thinking, reasoning level/budget, draft `n_max` clamping, decode deadline, sampling, and kernel/MoE flags) — no model reboot needed.
- **Log Page:** Live server output that can follow new lines, with copy and clear.
- **Self-Updater & One-Click ROCm 10.2:** Tracks versioned GitHub Releases with SHA-256 verification and one-click rollback, plus automatic GPU family detection (`gfx103X`/`gfx110X`/`gfx120X`) for one-click AMD TheRock 10.2 runtime setup.

## CLI Options

```bash
valinor-launcher --headless --ui-host 0.0.0.0 --ui-port 18479 --ui-token <secret>
valinor-launcher --autostart
valinor-launcher --check-update
valinor-launcher --update
valinor-launcher --rollback
valinor-launcher --self-test
```

- `--ui-token <token>` (or env `VALINOR_LAUNCHER_UI_TOKEN`): Sets the UI control-plane access token sent via `X-Valinor-Ui-Token` or `Authorization: Bearer <token>`. When omitted, a fresh 256-bit cryptographically random per-launch token is generated automatically (embedded seamlessly for local loopback desktop sessions, and printed once to stdout for remote `--headless --ui-host 0.0.0.0` operators without embedding the secret in unauthenticated HTML).
- `--update-repo <owner/repo>`: Explicit CLI opt-in to allowlist an alternate GitHub repository for self-updates (by default locked to `chaples55/valinor-llm`; HTTP `POST /api/settings` cannot point the updater at arbitrary repositories).
- `--autostart` starts `llama-server` with the last saved profile/configuration. It refuses to run before the launcher has a saved configuration; on first use, open the launcher normally and select a model first.
