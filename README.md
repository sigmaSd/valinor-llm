# Valinor

> [!IMPORTANT]
> **Transitioning Away from `llama.cpp` → Valinor Native (`/valinor/`):** Valinor is actively migrating from its legacy `llama.cpp` / `Avalon` fork (**Valinor Classic**) to **Valinor Native**, our clean-room C++20 + direct AMD HIP (`amdhip64` Wave32) inference engine built from scratch for AMD RDNA 3 & RDNA 4 GPUs.
>
> **Valinor Native** is available today as an opt-in **Developer Preview** in `v1.3.0` (selectable in **Valinor Launcher** or via `VALINOR_ENGINE=native`) supporting **`Nemotron-Labs-Cascade-3-30B-A3B`** (`nemotron_h_moe` Hybrid Mamba-2 + 128-expert MoE + DFlash2), **`Muse-Glimmer-1.5-30B`** (+ Vision & DFlash2), and generic dense models across all 33 active Tier-A quantization formats — now with full LoRA support (always-on defaults, per-request prompt reuse, `token_embd`/`FfnGate`/`FfnUp`, TP=2 sharded, and Launcher LoRA UI), `--elastic-kv` DualTierPool, and the redesigned Valinor Launcher UI. Legacy `llama-server` (**Valinor Classic**) remains bundled during the transition until every flagship model family is migrated and verified against our zero-regression gates.

**Valinor** (`chaples55/valinor-llm`) lets you run large local AI models fast on **AMD Radeon GPUs** (Windows and Linux) — with a point-and-click desktop app and automatic setup, no manual tuning required.

Valinor pairs a clean-room AMD HIP engine (**Valinor Native**, `/valinor/`) alongside our legacy [llama.cpp](https://github.com/ggml-org/llama.cpp) / [freriadoc/Avalon](https://github.com/freriadoc/Avalon) backend (**Valinor Classic**), delivering automatic **1-GPU and 2-GPU Tensor Parallel**, smart GPU+RAM+Disk caching for giant models, fast GPU speculative decoding, vision support, and a standard OpenAI-compatible HTTP API.

<p align="center"><img src="media/valinor-overview-card.png" alt="Valinor on 7900 XT — BetterBench Weighted Decode, 32k Prefill &amp; Max Concurrent Decode Overview (1× vs 2× GPU TP)" width="100%"></p>

*Full per-model benchmark tables live in [docs/DETAILED-BENCHMARKS.md](docs/DETAILED-BENCHMARKS.md). Results from other GPUs and rigs live in [docs/HARDWARE-REPORTS.md](docs/HARDWARE-REPORTS.md).*

---

## Quick Start (Recommended)

The easiest way to use Valinor is the **Valinor Launcher** from [**GitHub Releases**](https://github.com/chaples55/valinor-llm/releases/latest). It works out of the box with **AMD RX 6000 (RDNA2), RX 7000 (RDNA3), RX 9000 (RDNA4), and Strix Halo** GPUs.

### Windows

1. Download and run **`Valinor-Setup-win-x64.exe`** from the [**Latest Release**](https://github.com/chaples55/valinor-llm/releases/latest) (no admin required — or use **`valinor-win-x64-hip.zip`** for a portable folder).
2. Open **Valinor Launcher**. If prompted, click once to install the **AMD ROCm 10.2** runtime automatically.
3. Point it at your folder of `.gguf` models, pick a model, and click **Start Server**.

### Linux

1. Download and run **`Valinor-Installer-linux-x64.run`** from the [**Latest Release**](https://github.com/chaples55/valinor-llm/releases/latest) (no root required):
   ```bash
   chmod +x Valinor-Installer-linux-x64.run
   ./Valinor-Installer-linux-x64.run
   ```
   Or install the latest versioned release in one line:
   ```bash
   curl -fsSL https://github.com/chaples55/valinor-llm/releases/latest/download/install.sh | bash
   ```
   *(Add `--systemd` to also run the Launcher web UI headless on port `18479`, or extract **`valinor-linux-x64-hip.tar.gz`** for a portable install.)*
2. Open **Valinor Launcher** from your app menu (or run `valinor-launcher`), let it install **ROCm 10.2** if needed, choose your `.gguf` folder, and click **Start Server**.

### Connecting Your Apps

Once the server is running:
- **Built-in Chat & Monitor:** Open the link shown in Valinor Launcher (default `http://127.0.0.1:18480`).
- **Any OpenAI-compatible app** (Open WebUI, Cursor, Continue, Cline, OpenCode, etc.): Set the Base URL to `http://127.0.0.1:18480/v1` (or `:9931/v1` if running `llama-server` directly from the CLI).

> **Headless servers or building from source:** Every release already includes the standalone server CLIs (`valinor-server` / `llama-server`) and `valinor-launcher --headless`. To compile **Valinor Native** (`/valinor/`) or **Valinor Classic** from source, see [docs/BUILD-IT-YOURSELF.md](docs/BUILD-IT-YOURSELF.md) and [AGENTS.md](AGENTS.md).

---

## Supported Models

Valinor automatically detects and tunes six model families (other GGUF models also run via standard `llama.cpp`):

| Model | Best For | Recommended Quant | Typical Hardware | Drafter & Vision |
|---|---|---|---|---|
| **[Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF)** | Fastest everyday coding, math & chat | `IQ4_NL_M` (18.9 GB) or `Q3_M` (17.0 GB for 16 GB GPUs) | 16+ GB GPU, 32+ GB RAM | [DFlash2](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2) (text-only) |
| **[Muse-Glimmer-1.5-30B](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)** | Dense 30B quality + Vision | `Q4_K` / `UD-Q4_K_XL` (14.6 GB) or [GSQ-RCO `IQ3_S`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (12.5 GiB) | 16–20+ GB GPU | [DFlash2](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) + Vision (`--mmproj`) |
| **[Qwen4-35B-A3B](https://huggingface.co/freriadoc/Qwen4-35B-A3B-Avalon-GGUF)** | Fast all-rounder + Vision, up to 1M context | `Avalon IQ4K` (~39 GiB) or `UD-Q4_K_XL` (~34 GiB) | 16+ GB GPU, 48–64+ GB RAM | DFlash2 (`en-fr.bin`), DSpine2, or MTP + Vision |
| **[NemoChonk-Nano-95B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** | Strong 95B coding/reasoning + Vision | `IQ3_XXS` (36.5 GiB) or `MXFP4_MOE` (51.0 GiB) | 16–20+ GB GPU, 64+ GB RAM | [DFlash2](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2), DSpine, or MTP + Vision |
| **[Qwen3.8-Flash-Next 125B](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF)** | Heavyweight 125B reasoning & coding + Vision | [Agnes `IQ4_XS`](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF) (101.8 GiB, rec.) or [Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF) (89.0 GiB) | 1–2× 20+ GB GPU, 96–128+ GB RAM | DFlash2 (`Q8_0-FR65k`) or MTP + Vision |
| **[Tencent Hy4.1-flash 220B](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF)** | Frontier-scale 220B MoE + Vision | [`Xylolabs IQ2_M`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (91.9 GB) | 1–2× 20+ GB GPU, 128 GB RAM | Bundled **DFly2.1** (`Q4_0`) + Vision |

*Just drop a model's `.gguf` (plus optional drafter or `--mmproj` vision file) into your model folder — Valinor Launcher and Autopilot discover and pair them automatically.*

---

## Why Valinor?

- **Zero-Config Autopilot:** Automatically detects your AMD GPU(s), free VRAM, system RAM (`16–256+ GB`), models, drafters, and vision projectors to pick fast, crash-safe settings out of the box.
- **Friendly Desktop App & Live Monitor:** Includes one-click ROCm 10.2 setup, plain-English tooltips, live GPU/RAM/disk-wear telemetry, saved profiles, hot-reloadable settings, named API keys, and built-in auto-updates with rollback.
- **Automatic 2-GPU Tensor Parallel:** Have two compatible AMD GPUs (even mixed VRAM like RX 7900 XT + XTX)? Valinor automatically splits every layer across both cards for major speedups with no extra host RAM.
- **Run Huge Models on Consumer Hardware:** Keeps hot MoE experts on your GPU and cold experts in system RAM (or streams safely from NVMe when RAM is tight), while supporting long 256K–1M contexts on 16–24 GB cards.
- **Fast Speculative Decoding:** Native GPU drafters (**DFlash2**, **DFly2.1**, **DSpine**, **DSpine2**, and **MTP**) multiply token generation speed with the same output quality.
- **Multi-User & Multi-Chat Ready:** Handles multiple concurrent requests smoothly, parks inactive conversations in RAM so switching chats stays instant, and loads vision projectors on demand without wasting VRAM while chatting in text.

---

## Documentation

| Guide | What's Inside |
|---|---|
| [tools/valinor-launcher/README.md](tools/valinor-launcher/README.md) | Desktop Launcher GUI, headless web UI, API keys, and CLI updater |
| [docs/DETAILED-BENCHMARKS.md](docs/DETAILED-BENCHMARKS.md) | Latest BetterBench, concurrency, and long-context numbers by platform |
| [docs/HARDWARE-REPORTS.md](docs/HARDWARE-REPORTS.md) | Community and maintainer results across different GPUs, CPUs, and RAM sizes |
| [docs/vision.md](docs/vision.md) | Using image input (`--mmproj`) with vision-capable models |
| [docs/VALINOR-AUTOPILOT.md](docs/VALINOR-AUTOPILOT.md) | Hardware/RAM fit matrix, dry-run preview, Linux tuning, and override flags |
| [docs/BUILD-IT-YOURSELF.md](docs/BUILD-IT-YOURSELF.md) | Compiling from source (Linux ROCm/CUDA, Windows HIP) & headless CLI setup |
| [docs/VALINOR-FEATURES.md](docs/VALINOR-FEATURES.md) | Deep-dive architecture notes, manual launch recipes, and `IQ4_KS` details |
| [docs/VALINOR-FLAGS-REFERENCE.md](docs/VALINOR-FLAGS-REFERENCE.md) | Complete CLI flags and environment variables reference |
| [docs/VALINOR-CHANGES.md](docs/VALINOR-CHANGES.md) | Dated changelog of features, default changes, and fixes |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Welcoming, AI-first contributor guide, Valinor Native guardrails & verification tiers |
| [AGENTS.md](AGENTS.md) | Human & AI coding agent index for Valinor Native and Classic |
| [SECURITY.md](SECURITY.md) | Vulnerability reporting and safe local/LAN serving guidance |

---

## Community & Contributing

Valinor is an **open, welcoming, AI-first community**—human-written and AI-assisted issues, benchmarks, ideas, and pull requests are all welcome.

- **Questions & Setup Help:** [Discussions → Q&A](https://github.com/chaples55/valinor-llm/discussions/categories/q-a)
- **Ideas & Roadmap:** [Discussions → Ideas](https://github.com/chaples55/valinor-llm/discussions/categories/ideas)
- **Hardware Reports & Setups:** [Discussions → Show and tell](https://github.com/chaples55/valinor-llm/discussions/categories/show-and-tell) (or PR directly to [docs/HARDWARE-REPORTS.md](docs/HARDWARE-REPORTS.md))
- **Free-Form Chat:** [Discussions → General](https://github.com/chaples55/valinor-llm/discussions/categories/general)
- **Bugs, Build Issues, Optimizations & Feature Requests:** [Open an Issue](https://github.com/chaples55/valinor-llm/issues/new/choose) (structured forms + free-form blank issue option)
- **Contributing Code or Docs:** Start with [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) (including the clean-room firewall and Tier 0–3 verification gates for `/valinor/`).

---

## Contributors

- [@calebrio02](https://github.com/calebrio02) — NemoChonk `PARTIAL_ARENA` prefill streaming, NVMe/H2D compute overlap, fused `Q8_0` DSA top-k/tile attention, adaptive `ring_ahead`, `LLAMA_MTP_WINDOW` draft KV fixes, multi-shape arena lending, and `qwen4exp` vision + MTP fixes.
- [@Sasurtio](https://github.com/Sasurtio) — Non-graph pinned H2D async copy batching (`set_tensor_async` single-wait per run) and first RDNA4 2× RX 9060 XT TP=2 hardware report.

## Credits

- [freriadoc/Avalon](https://github.com/freriadoc/Avalon) — upstream Avalon engine, dynamic VRAM/RAM expert cache, hosted MoE, and Qwen3.8/Qwen4 work.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) & ggml authors — the foundation.
- [buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp), [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), [Strata](https://github.com/Niko1221/Strata), [Carnelian](https://github.com/android-imdad/Carnelian), [Radiance](https://codeberg.org/StillDeadcode/radiance/pulls/1394), and [drluoto / Vitronia](https://github.com/drluoto) — expert caching, quant types, draft vocabularies, and RDNA3 kernel inspiration.
- [Tencent](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF), [Qwen](https://huggingface.co/Qwen), [Mistral AI](https://huggingface.co/mistralai), [NVIDIA / Xylolabs](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF), [leventct](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2), and [TensorFold](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) — models and drafter checkpoints.

## License

MIT — see [LICENSE](LICENSE) and [valinor/LICENSE](valinor/LICENSE) (third-party notices for Valinor Native live in [valinor/THIRD_PARTY_NOTICES.md](valinor/THIRD_PARTY_NOTICES.md)). Model weights remain subject to their respective licenses (e.g., Qwen Community License, Mistral license).
