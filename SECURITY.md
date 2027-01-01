# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **Valinor** (`chaples55/valinor-llm`), please report it privately so we can investigate and ship a fix before public disclosure:

- **Preferred:** Open a private [GitHub Security Advisory](https://github.com/chaples55/valinor-llm/security/advisories/new).
- **Non-sensitive hardening fixes** (e.g., input validation, dependency bumps, or defensive bounds checks with no active exploit risk) can be opened directly as public pull requests.

Please include enough detail to reproduce the issue (affected binary/component, OS, version/commit, and a minimal proof-of-concept or steps to trigger). Consistent with [CONTRIBUTING.md](CONTRIBUTING.md), AI-assisted security research and reports are welcome—just make sure your finding is verified and clearly demonstrates the impact.

---

## Scope

In-scope components maintained by Valinor:

- **Valinor Native (`/valinor/`):** GGUF/model loader, tokenizer/chat-template handling, HTTP/OpenAI server, API key authentication & rate/quota checks, Monitor WebUI, and persistent KV cache I/O.
- **Valinor Launcher & Updater (`tools/valinor-launcher/`, `packaging/`):** Desktop GUI, `--headless` remote web UI, `launcher.json` handling, release manifest verification, and self-updater/installer scripts.
- **Valinor Classic (`src/`, `ggml/`, `common/`, `tools/server/`):** Legacy `llama-server` paths still shipped during the transition to Valinor Native. *(Upstream vulnerabilities originating solely in `llama.cpp` should also be reported to `ggml-org/llama.cpp` where appropriate.)*

Third-party libraries pinned in [valinor/THIRD_PARTY_NOTICES.md](valinor/THIRD_PARTY_NOTICES.md) (`doctest`, `nlohmann_json`, `cpp-httplib`, `minja`, `xgrammar`, `stb`) should generally be reported upstream, though we welcome advisories or PRs to bump pinned SHAs when a CVE affects Valinor.

---

## Running Valinor Safely

### Local vs. LAN / Untrusted Network Exposure
- By default, `valinor-server`, `llama-server`, and `valinor-launcher` bind to **`127.0.0.1` (loopback only)**.
- If you expose Valinor on your LAN (`--host 0.0.0.0` or `valinor-launcher --headless --ui-host 0.0.0.0`):
  - Enable API key authentication (`--api-key-file` or Launcher named API keys).
  - Restrict network access with a firewall, Tailscale/WireGuard VPN, or a TLS-terminating reverse proxy rather than exposing raw HTTP directly to the public internet.
- **Secret hygiene:** Valinor Native is designed to never log raw API keys or credentials in `[valinor-<comp>]` diagnostics or HTTP responses. Please still scrub any keys/tokens from `launcher.json`, launch commands, or proxy logs before sharing them in public Issues or Discussions.

### Untrusted Model Files (`.gguf`) & Vision Inputs
- GGUF files contain complex metadata, chat templates, and binary tensor headers. Download weights from trusted sources and verify checksums when available.
- When testing untrusted models or exposing vision/multimodal endpoints to untrusted inputs, run the server inside an isolated container, VM, or unprivileged user account.

### Auto-Updater & Release Artifacts
- `valinor-launcher` and `valinor-updater` pull strictly from versioned GitHub Releases on `chaples55/valinor-llm` with downgrade protection enabled. If you verify downloads manually, confirm the archive SHA-256 against the release manifest.
