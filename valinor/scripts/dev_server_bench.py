#!/usr/bin/env python3
"""Valinor Native Tier 2 Fast Real-Server Proxy Benchmark & Regression Guard.

Clean-room, stdlib-only Python 3 benchmark harness exercising 100% of the live
valinor-server HTTP/SSE serving path across all phases:
  - Phase 0: Pre-flight (/health, /v1/models, /api/snapshot), optional binary
             SHA-256, and live Autopilot-vs-Actual VRAM allocation drift check
             (--valinor-auto-dry-run --json --ignore-busy or --dry-run-json).
  - Phase 1: Single-stream HTTP/SSE decode across ADR-0012 weighted categories
             (default `agentic_v1` 8 categories: chat, thinking, code, prose,
             file_edit, summarization, math, json; or `--legacy` `legacy_bb6`
             exact 6 categories: code, reasoning, prose, json, file_edit,
             summarization) with unique per-request nonces, strict
             cached_tokens == 0 hygiene, and exact 1:1 burst-collapsed SSE
             update gap math (2.0 ms threshold).
  - Phase 2: Fast cold prefill sweep at realistic non-power-of-two depths
             (default 1656, 6024, 11984, 23648) with 1-shot tokenizer ratio
             self-calibration and cached_tokens == 0 assertion.
  - Phase 3: Multi-stream concurrency burst (default -np 8 or auto slot detection).
  - Phase 4A: Hermes 6-turn growing multi-turn cache hygiene & real temp=0.7
              sampling torture (prefix-tree continuity, zero active-turn SSD
              write storm, zero redundant RAM->VRAM re-upload, compact
              learned-prefixes.json, temp=0.7 acceptance, unlimited max_tokens
              & >SWA branch resilience).
  - Phase 4B: Long-context decode scaling curve (512 -> 8K -> 16K -> 32K [-> 48K])
              gated against physical KV-cache VRAM read bandwidth.
  - Phase 4C: Live semantic telemetry contract on /api/snapshot?history=1,
              /api/requests?limit=50, and /api/summary.
  - Background OS/VRAM observer (Windows direct PDH ctypes + DXGI snapshot,
    Linux DRM sysfs + snapshot) enforcing wddm_shared_spill_mib <= 0.1 MiB.

Zero third-party Python dependencies (strictly Python 3 standard library).
Exit codes: 0 = PASS, 1 = REGRESSION or GUARD FAILURE, 2 = CLI/usage error.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import ctypes
import datetime
import glob
import hashlib
import http.client
import io
import json
import math
import os
import pathlib
import platform
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union


SCHEMA_VERSION = 1
PROVENANCE_TIER = "tier2_dev_proxy"
TOOL_NAME = "valinor_dev_server_bench"

WEIGHT_PROFILE_AGENTIC = "agentic_v1"
WEIGHT_PROFILE_LEGACY = "legacy_bb6"

DEFAULT_AGENTIC_MAX_TOKENS = 2048
DEFAULT_LEGACY_MAX_TOKENS = 192
DEFAULT_AGENTIC_REASONING_EFFORT = "medium"

# ADR-0012 default internal weighting (`agentic_v1`, 8 categories, sum = 1.00)
AGENTIC_CATEGORY_WEIGHTS: Dict[str, float] = {
    "chat": 0.25,
    "thinking": 0.20,
    "code": 0.15,
    "prose": 0.10,
    "file_edit": 0.10,
    "summarization": 0.10,
    "math": 0.05,
    "json": 0.05,
}

# Exact prior 6-category BetterBench-aligned weighting (`legacy_bb6`, `--legacy`, sum = 1.00)
LEGACY_CATEGORY_WEIGHTS: Dict[str, float] = {
    "code": 0.30,
    "reasoning": 0.20,
    "prose": 0.15,
    "json": 0.15,
    "file_edit": 0.10,
    "summarization": 0.10,
}

# Default module-level alias points to ADR-0012 `agentic_v1`
CATEGORY_WEIGHTS: Dict[str, float] = AGENTIC_CATEGORY_WEIGHTS

# Exact prior 6-category BetterBench-aligned prompt suite (`--legacy` / `legacy_bb6`).
# Preserved bit-for-bit for historical Gate G1C/G1D apples-to-apples comparisons.
LEGACY_CATEGORY_PROMPTS: Dict[str, List[Tuple[str, str]]] = {
    "code": [
        (
            "code-lru-ttl",
            "Write a thread-safe Python 3.11+ LRU cache with per-entry TTL using OrderedDict and RLock "
            "(get, put, purge_expired, stats) plus two concise unit assertions.",
        ),
        (
            "code-ring-buffer",
            "Write a C++20 SPSC bounded ring buffer template using std::atomic acquire/release, "
            "power-of-two masking, try_push, try_pop, and alignas(64) with brief ordering notes.",
        ),
    ],
    "reasoning": [
        (
            "reasoning-scheduler",
            "Jobs A=7, B=4, C=5, D=6 min run non-preemptively on two identical workers from t=0. "
            "C waits for B; D waits until t>=3 after A starts. Prove minimum makespan and give the schedule.",
        ),
        (
            "reasoning-combinatorics",
            "A cluster has 9 nodes in 3 racks of 3. Count 4-node quorums with <=2 nodes per rack and "
            ">=1 node from Rack 1, then verify by subtracting invalid subsets from C(9,4).",
        ),
    ],
    "prose": [
        (
            "prose-subsea-cables",
            "Write a concise technical essay explaining how subsea fiber cables are laid, powered with "
            "high-voltage DC for optical repeaters, and repaired at sea after anchor cuts.",
        ),
        (
            "prose-clock-sync",
            "Explain clearly why sub-microsecond datacenter time sync is hard, tracing quartz drift "
            "and NTP asymmetry through hardware-timestamped PTP and atomic references.",
        ),
    ],
    "json": [
        (
            "json-deploy-spec",
            "Output ONLY valid JSON (no markdown fences) for a 3-service inference deployment with keys: "
            "cluster_name, region, services ([{name, replicas, port, gpu_count, health_path}]), and metrics_port.",
        ),
        (
            "json-telemetry-schema",
            "Output ONLY valid JSON (no markdown fences) for a benchmark manifest with keys: "
            "run_id, gpu_model, workloads ([{id, prompt_tokens, output_tokens, ttft_ms, tok_per_sec}]), and status.",
        ),
    ],
    "file_edit": [
        (
            "file-edit-pool",
            "Fix the off-by-one check and missing lock in release(); output only the fixed class.\n\n"
            "```python\n"
            "class BlockPool:\n"
            "    def __init__(self, n): self.free, self.used, self.lk = list(range(n)), {}, Lock()\n"
            "    def alloc(self, o):\n"
            "        with self.lk:\n"
            "            if len(self.free) <= 1: self.free.append(next(iter(self.used)))\n"
            "            b = self.free.pop(); self.used[b] = o; return b\n"
            "    def release(self, b):\n"
            "        if b in self.used: del self.used[b]; self.free.append(b)\n"
            "```",
        ),
        (
            "file-edit-parser",
            "Fix the file leak and 'data:' slice bug; output only the fixed function.\n\n"
            "```python\n"
            "def parse_sse(path):\n"
            "    f = open(path, encoding='utf-8'); out = []\n"
            "    for s in map(str.strip, f):\n"
            "        if not s.startswith('data:'): continue\n"
            "        p = s[6:]\n"
            "        if p == '[DONE]': return out\n"
            "        out.append(json.loads(p))\n"
            "    return out\n"
            "```",
        ),
    ],
    "summarization": [
        (
            "summ-incident",
            "Summarize into Root Cause, Timeline, and Prevention:\n\n"
            "IR-412: At 14:12 UTC West-2 p99 jumped 42->390 ms. At 14:21 a container pre-puller "
            "raised VRAM from 15.1 to 15.9 GiB on 16 GiB cards, causing PCIe spill. "
            "Rollback at 14:29 restored 41 ms p99 with zero 5xx.",
        ),
        (
            "summ-architecture",
            "Summarize in 3 short bullets:\n\n"
            "TB-089: Speculative decode verifies 8-15 draft tokens per pass for 3-6x speedup. "
            "On 8k-32k prefills, evicting draft leases and capturing tail taps preserves prefill "
            "speed and restores speculative decode immediately.",
        ),
    ],
}

# ADR-0012 Rev 2 default 8-category agentic prompt suite (`agentic_v1`).
# Each category carries 2 distinct calibrated prompts so passes=2 exercises varied tokens
# even in deterministic greedy (temp=0, seed=42) mode.
# - `chat`: 4-turn short conversational scripts (~10-25 words per user message)
# - `thinking`: crisp ~40-65-word non-echoing engineering RCA / design trade-off prompts
PromptPayload = Union[str, List[str]]

AGENTIC_CATEGORY_PROMPTS: Dict[str, List[Tuple[str, PromptPayload]]] = {
    "chat": [
        (
            "chat-homelab-upgrades",
            [
                "I'm building a quiet home server for local coding models and backups. "
                "Should I buy a second NVMe drive or a UPS first?",
                "Makes sense. What battery size would I actually need for a 300-watt "
                "machine to shut down cleanly during a power blip?",
                "Got it. Once the UPS is covered, is it better to separate the OS and "
                "model weights onto two drives?",
                "Thanks! What single monthly maintenance check would you put on a reminder "
                "so those backups don't silently fail?",
            ],
        ),
        (
            "chat-travel-workflow",
            [
                "I'm traveling for ten days with flaky hotel Wi-Fi. What's the simplest "
                "offline workflow for reviewing pull requests and taking notes?",
                "Nice. Is there anything easy to forget before boarding that usually "
                "breaks when git or local docs go offline?",
                "Good catch. How would you back up those markdown notes on the road "
                "without relying on constant cloud sync?",
                "Sounds easy enough. When I get back online, what's the cleanest way to "
                "sync everything without merge headaches?",
            ],
        ),
    ],
    "thinking": [
        (
            "thinking-p99-spike-rca",
            "After a connection-pool refactor, our API holds 18 ms median latency, but p99 spikes "
            "to 2.4 s every five minutes when a background metrics job flushes. CPU stays low, heap "
            "is flat, and SQL plans didn't change, yet active sockets briefly double. Diagnose the "
            "likely cause, weigh timeout tuning versus pool isolation, and outline a quick verification test.",
        ),
        (
            "thinking-cache-eviction-design",
            "Our multi-tenant inference server shares one VRAM KV block pool between interactive "
            "chats (strict TTFT SLA) and 24K-token batch summarizers. Whenever three batch jobs "
            "overlap, chat p99 TTFT triples as warm prefixes get evicted. Explain why plain LRU "
            "fails, compare partitioned pools against a reserved interactive floor, note one "
            "batch-starvation risk, and recommend a safe rollout.",
        ),
    ],
    "code": list(LEGACY_CATEGORY_PROMPTS["code"]),
    "prose": list(LEGACY_CATEGORY_PROMPTS["prose"]),
    "file_edit": list(LEGACY_CATEGORY_PROMPTS["file_edit"]),
    "summarization": list(LEGACY_CATEGORY_PROMPTS["summarization"]),
    "math": [
        (
            "math-odd-sum-quadratic",
            "Prove step by step that the sum of the first n odd positive integers equals n^2, "
            "then solve 3x^2 - 14x + 8 = 0 and verify both roots.",
        ),
        ("math-combinatorics", LEGACY_CATEGORY_PROMPTS["reasoning"][1][1]),
    ],
    "json": list(LEGACY_CATEGORY_PROMPTS["json"]),
}

CATEGORY_PROMPTS: Dict[str, List[Tuple[str, PromptPayload]]] = AGENTIC_CATEGORY_PROMPTS


def resolve_phase1_max_tokens(max_tokens_arg: Optional[int], legacy_weights: bool = False) -> int:
    """Resolve Phase 1 max_tokens per ADR-0012 Rev 2 (2048 default in agentic_v1; 192 in --legacy)."""
    if max_tokens_arg is not None:
        return max(1, int(max_tokens_arg))
    return DEFAULT_LEGACY_MAX_TOKENS if legacy_weights else DEFAULT_AGENTIC_MAX_TOKENS


def resolve_phase1_reasoning_effort(
    reasoning_effort_arg: Optional[str], legacy_weights: bool = False
) -> Optional[str]:
    """Resolve Phase 1 reasoning_effort per ADR-0012 Rev 2.

    In `agentic_v1` mode, default to `'medium'` so reasoning-effort-aware models (e.g. Muse-Glimmer
    where server-default `high` = 256 consumes ~2,200-2,900 thinking tokens before emitting content)
    still perform genuine chain-of-thought reasoning (~400-1,050 tokens) AND emit full category
    content cleanly inside `max_tokens = 2048`. Non-effort templates ignore the field cleanly.
    In `--legacy` mode, omit `reasoning_effort` completely to preserve exact prior legacy payloads.
    Pass `--reasoning-effort server` to omit the field explicitly in `agentic_v1` mode.
    """
    if reasoning_effort_arg is not None:
        cleaned = str(reasoning_effort_arg).strip().lower()
        if not cleaned or cleaned in ("server", "default", "unset"):
            return None
        return cleaned
    return None if legacy_weights else DEFAULT_AGENTIC_REASONING_EFFORT


def resolve_weight_profile_spec(
    legacy_weights: bool = False,
) -> Tuple[str, Dict[str, float], Dict[str, List[Tuple[str, PromptPayload]]]]:
    """Return (weight_profile, category_weights, category_prompts) per ADR-0012."""
    if legacy_weights:
        return WEIGHT_PROFILE_LEGACY, dict(LEGACY_CATEGORY_WEIGHTS), {k: list(v) for k, v in LEGACY_CATEGORY_PROMPTS.items()}
    return WEIGHT_PROFILE_AGENTIC, dict(AGENTIC_CATEGORY_WEIGHTS), AGENTIC_CATEGORY_PROMPTS


def infer_doc_weight_profile(doc: Any) -> Optional[str]:
    """Extract or infer weight_profile ('agentic_v1' or 'legacy_bb6') from a report/baseline JSON."""
    if not isinstance(doc, dict):
        return None
    for candidate in (
        doc.get("weight_profile"),
        (doc.get("config") or {}).get("weight_profile") if isinstance(doc.get("config"), dict) else None,
        (doc.get("phase1_decode") or {}).get("weight_profile") if isinstance(doc.get("phase1_decode"), dict) else None,
        (doc.get("summary") or {}).get("weight_profile") if isinstance(doc.get("summary"), dict) else None,
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()

    key_sources: List[Any] = [
        doc.get("weights"),
        (doc.get("config") or {}).get("weights") if isinstance(doc.get("config"), dict) else None,
        (doc.get("phase1_decode") or {}).get("weights") if isinstance(doc.get("phase1_decode"), dict) else None,
        (doc.get("phase1_decode") or {}).get("categories") if isinstance(doc.get("phase1_decode"), dict) else None,
        doc.get("single_stream"),
        doc.get("categories"),
    ]
    for src in key_sources:
        keys: List[str] = []
        if isinstance(src, dict):
            keys = [str(k) for k in src.keys()]
        elif isinstance(src, list):
            keys = [str(item.get("category", "")) for item in src if isinstance(item, dict)]
        if not keys:
            continue
        kset = set(keys)
        if "reasoning" in kset:
            return WEIGHT_PROFILE_LEGACY
        if kset & {"chat", "thinking", "math"}:
            return WEIGHT_PROFILE_AGENTIC
    return None


CONCURRENCY_PROMPTS: List[str] = [
    "Provide a detailed multi-section technical explanation comparing hash table open addressing (linear probing, quadratic probing, Robin Hood hashing) against separate chaining, including cache locality, load-factor cliffs, deletion tombstones, and memory allocator overhead.",
    "Provide a detailed multi-section technical explanation of paged KV cache allocation versus contiguous per-sequence buffers, covering physical block tables, internal fragmentation bounds, copy-on-write prefix sharing, and sliding-window block recycling.",
    "Provide a detailed multi-section technical explanation of TCP congestion control from AIMD and slow start through CUBIC and BBR, including queue buildup, packet-loss signals, bandwidth-delay product sizing, and fairness trade-offs.",
    "Provide a detailed multi-section technical explanation of why B-trees and B+ trees outperform binary search trees on block-oriented NVMe storage, covering node fanout, page-aligned I/O, write amplification, and crash-consistent copy-on-write updates.",
    "Provide a detailed multi-section technical explanation comparing acquire-release memory ordering against sequential consistency in C++20 atomics, including hardware store buffers, ARM versus x86 fence costs, and lock-free producer-consumer invariants.",
    "Provide a detailed multi-section technical explanation of how radix trees accelerate shared prompt prefix matching in multi-turn LLM serving, covering block-aligned node keys, reference-counted pinning, LRU eviction ordering, and partial-match fallback.",
    "Provide a detailed multi-section technical explanation of how SIMD warp and Wave32 wavefront divergence degrades GPU ALU utilization on branch-heavy code, covering execution masks, reconvergence stacks, predication, and data-layout sorting mitigations.",
    "Provide a detailed multi-section technical explanation of the trade-offs between FP8, INT4, and mixed-precision weight quantization for LLM decode bandwidth and prefill compute, covering group scales, outlier sensitivity, dequant ALU overhead, and roofline balance.",
]

# Non-repetitive technical paragraph templates for realistic prefill & Phase 4 prefix generation.
_FILLER_TOPICS: List[str] = [
    "memory hierarchy alignment, cache-line coalescing, and asynchronous DMA overlap across PCIe lanes",
    "paged attention block tables, reference counting, and copy-on-write prefix sharing across slots",
    "sliding-window attention ring buffers, physical block recycling, and sequence truncation invariants",
    "matrix-multiply accumulator tiling, shared-memory bank-conflict avoidance, and register pressure",
    "speculative verification trees, acceptance probability calibration, and draft eviction thresholds",
    "HTTP/1.1 chunked transfer framing, Server-Sent Events flushing, and TCP_NODELAY latency control",
    "quantized dequantization unpacking, group-scale alignment, and mixed-precision dot-product pipelines",
    "tensor-parallel all-reduce rings, barrier-free peer signaling, and rank-zero logit aggregation",
    "deterministic greedy argmax tie-breaking, seeded pseudo-random sampling, and grammar mask pruning",
    "VRAM budget reservation, hardware thermal hysteresis, and non-blocking health telemetry polling",
]

_FILLER_METRICS: List[str] = [
    "bandwidth utilization", "tail update latency", "resident footprint", "prefill throughput",
    "block pool headroom", "prefix reuse ratio", "DMA overlap efficiency", "scheduler fairness",
    "register occupancy", "kernel launch overhead", "token acceptance length", "queue wait time",
]


# ---------------------------------------------------------------------------
# Pure Numeric & SSE Math Helpers (Directly Unit-Testable)
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile matching BetterBench / check_roofline_gate.py."""
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    k = (len(s) - 1) * max(0.0, min(100.0, float(pct))) / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def collapse_update_gaps(
    raw_gaps_ms: Sequence[float],
    burst_threshold_ms: float = 2.0,
) -> Tuple[List[float], int]:
    """Collapse sub-threshold speculative SSE burst gaps into true inter-update gaps.

    Matches Section 4.2 & BetterBench 1:1:
      - Accumulates consecutive inter-chunk gaps until a gap >= burst_threshold_ms
        is seen, emitting the full inter-update interval from burst start to next
        burst start.
      - Returns (collapsed_gaps_ms, num_collapsed_updates).
      - When raw_gaps_ms is empty, returns ([], 1) assuming >= 1 delta arrived.
      - When all gaps are < burst_threshold_ms (single burst), returns ([], 1).
    """
    if not raw_gaps_ms:
        return [], 1
    collapsed: List[float] = []
    acc = 0.0
    for g in raw_gaps_ms:
        val = float(g)
        acc += val
        if val >= burst_threshold_ms:
            collapsed.append(acc)
            acc = 0.0
    if collapsed:
        return collapsed, len(collapsed) + 1
    return [], 1


def compute_sse_timing_metrics(
    t_sent: float,
    t_end: float,
    delta_timestamps: Sequence[float],
    prompt_tokens: int,
    completion_tokens: int,
    burst_threshold_ms: float = 2.0,
) -> Dict[str, Any]:
    """Compute exact BetterBench-compatible TTFT, burst-collapsed gaps, tok/upd & decode TPS."""
    wall_ms = max(0.0, (t_end - t_sent) * 1000.0)
    if not delta_timestamps:
        return {
            "ttft_ms": round(wall_ms, 4),
            "wall_ms": round(wall_ms, 4),
            "raw_gaps_ms": [],
            "collapsed_gaps_ms": [],
            "num_collapsed_updates": 0,
            "update_p50_ms": 0.0,
            "update_p99_ms": 0.0,
            "tokens_per_update": 0.0,
            "decode_tps": 0.0,
            "total_tps": 0.0,
            "client_pp_tps": round(prompt_tokens / (wall_ms / 1000.0), 4) if (prompt_tokens > 0 and wall_ms > 0.0) else 0.0,
        }

    t_first = float(delta_timestamps[0])
    t_last = float(delta_timestamps[-1])
    ttft_ms = max(0.0, (t_first - t_sent) * 1000.0)
    raw_gaps_ms = [
        max(0.0, (float(delta_timestamps[i]) - float(delta_timestamps[i - 1])) * 1000.0)
        for i in range(1, len(delta_timestamps))
    ]
    collapsed_gaps_ms, num_updates = collapse_update_gaps(raw_gaps_ms, burst_threshold_ms=burst_threshold_ms)

    eff_ctok = completion_tokens if completion_tokens > 0 else len(delta_timestamps)
    decode_span_s = max(0.0, t_last - t_first)
    if eff_ctok > 1 and decode_span_s > 0.0:
        decode_tps = (eff_ctok - 1) / decode_span_s
    elif eff_ctok > 0 and wall_ms > 0.0:
        decode_tps = eff_ctok / (wall_ms / 1000.0)
    else:
        decode_tps = 0.0

    total_tps = (eff_ctok / (wall_ms / 1000.0)) if (eff_ctok > 0 and wall_ms > 0.0) else 0.0
    client_pp_tps = (prompt_tokens / (ttft_ms / 1000.0)) if (prompt_tokens > 0 and ttft_ms > 0.0) else 0.0
    tokens_per_update = (eff_ctok / num_updates) if (eff_ctok > 0 and num_updates > 0) else 0.0

    gap_basis = collapsed_gaps_ms if collapsed_gaps_ms else raw_gaps_ms
    upd_p50 = percentile(gap_basis, 50.0) if gap_basis else 0.0
    upd_p99 = percentile(gap_basis, 99.0) if gap_basis else 0.0

    return {
        "ttft_ms": round(ttft_ms, 4),
        "wall_ms": round(wall_ms, 4),
        "raw_gaps_ms": [round(g, 5) for g in raw_gaps_ms],
        "collapsed_gaps_ms": [round(g, 5) for g in collapsed_gaps_ms],
        "num_collapsed_updates": num_updates,
        "update_p50_ms": round(upd_p50, 4),
        "update_p99_ms": round(upd_p99, 4),
        "tokens_per_update": round(tokens_per_update, 4),
        "decode_tps": round(decode_tps, 4),
        "total_tps": round(total_tps, 4),
        "client_pp_tps": round(client_pp_tps, 4),
    }


def depth_bucket_info(target_depth: int) -> Tuple[str, int, str]:
    """Map realistic target token depth to (short_label, bucket_depth, summary_key)."""
    if target_depth <= 3000:
        return "2k", 2000, "prefill_2k_tps"
    if target_depth <= 9000:
        return "8k", 8000, "prefill_8k_tps"
    if target_depth <= 18000:
        return "16k", 16000, "prefill_16k_tps"
    if target_depth <= 36000:
        return "32k", 32000, "prefill_32k_tps"
    k = max(1, int(round(target_depth / 1000.0)))
    return f"{k}k", k * 1000, f"prefill_{k}k_tps"


def build_synthetic_document(
    nonce: str,
    target_tokens: int,
    chars_per_token: float = 4.0,
    salt: str = "doc",
) -> str:
    """Build deterministic, varied technical prose targeting ~target_tokens."""
    target_chars = max(64, int(round(target_tokens * max(1.5, min(8.0, chars_per_token)))))
    parts: List[str] = [
        f"[nonce={nonce}][corpus={salt}] Engineering Reference Manual.\n"
    ]
    cur_len = len(parts[0])
    sec_idx = 1
    while cur_len < target_chars:
        topic = _FILLER_TOPICS[(sec_idx - 1) % len(_FILLER_TOPICS)]
        metric_a = _FILLER_METRICS[(sec_idx * 3) % len(_FILLER_METRICS)]
        metric_b = _FILLER_METRICS[(sec_idx * 5 + 2) % len(_FILLER_METRICS)]
        digest = hashlib.blake2b(
            f"{nonce}:{salt}:{sec_idx}".encode("utf-8"), digest_size=4
        ).hexdigest()
        para = (
            f"Section {sec_idx} (ref-{digest}): Subsystem node {sec_idx:04d} coordinates {topic}. "
            f"During sustained workload sweeps, operators track {metric_a} alongside {metric_b} "
            f"to confirm bounded allocation below device budget, clean block recycling after stream "
            f"completion, and predictable tail latency across concurrent queues.\n"
        )
        parts.append(para)
        cur_len += len(para)
        sec_idx += 1

    text = "".join(parts)
    if len(text) > target_chars:
        cut = text.rfind(" ", 0, target_chars)
        if cut > 64:
            text = text[:cut]
        else:
            text = text[:target_chars]
    return text


def make_nonce() -> str:
    return uuid.uuid4().hex[:12]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().upper()


# ---------------------------------------------------------------------------
# Stdlib HTTP / SSE Client (TCP_NODELAY, Chunk-Immediate Streaming)
# ---------------------------------------------------------------------------


def _iter_sse_lines(resp: http.client.HTTPResponse):
    """Yield complete decoded SSE lines immediately as HTTP chunks arrive (via read1)."""
    buf = bytearray()
    while True:
        chunk = resp.read1(8192)
        if not chunk:
            if buf:
                yield buf.decode("utf-8", errors="replace")
            break
        buf.extend(chunk)
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                break
            line_bytes = bytes(buf[:nl])
            del buf[: nl + 1]
            yield line_bytes.decode("utf-8", errors="replace")


class HttpClient:
    """Minimal stdlib HTTP/HTTPS client with TCP_NODELAY for exact SSE timing."""

    def __init__(self, base_url: str, api_key: str = "", timeout: float = 120.0) -> None:
        parsed = urllib.parse.urlparse(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme in --url '{base_url}' (expected http or https)")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.api_key = api_key
        self.timeout = float(timeout)

    def _open_conn(self, timeout: Optional[float] = None) -> http.client.HTTPConnection:
        t = self.timeout if timeout is None else float(timeout)
        if self.scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(self.host, self.port, timeout=t)
        else:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=t)
        conn.connect()
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        return conn

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        hdrs: Dict[str, str] = {"Accept": "application/json"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def get_json(self, path: str, timeout: Optional[float] = None) -> Tuple[int, Optional[Dict[str, Any]], str]:
        full_path = f"{self.base_path}{path}"
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn = self._open_conn(timeout=timeout)
            conn.request("GET", full_path, headers=self._headers())
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            status = int(resp.status)
            if not raw.strip():
                return status, None, ""
            try:
                parsed = json.loads(raw)
                return status, parsed if isinstance(parsed, dict) else {"data": parsed}, ""
            except json.JSONDecodeError as exc:
                return status, None, f"invalid JSON from GET {path}: {exc}"
        except Exception as exc:
            return 0, None, f"GET {path} failed: {exc}"
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def get_text(self, path: str, timeout: Optional[float] = None) -> Tuple[int, str, str]:
        full_path = f"{self.base_path}{path}"
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn = self._open_conn(timeout=timeout)
            conn.request("GET", full_path, headers=self._headers({"Accept": "text/plain, */*"}))
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            return int(resp.status), raw, ""
        except Exception as exc:
            return 0, "", f"GET {path} failed: {exc}"
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def post_json(
        self,
        path: str,
        payload: Dict[str, Any],
        timeout: Optional[float] = None,
    ) -> Tuple[int, Optional[Dict[str, Any]], str]:
        full_path = f"{self.base_path}{path}"
        body_bytes = json.dumps(payload).encode("utf-8")
        headers = self._headers(
            {
                "Content-Type": "application/json",
                "Content-Length": str(len(body_bytes)),
            }
        )
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn = self._open_conn(timeout=timeout)
            conn.request("POST", full_path, body=body_bytes, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            status = int(resp.status)
            if not raw.strip():
                return status, None, ""
            try:
                parsed = json.loads(raw)
                return status, parsed if isinstance(parsed, dict) else {"data": parsed}, ""
            except json.JSONDecodeError as exc:
                return status, None, f"invalid JSON from POST {path}: {exc}"
        except Exception as exc:
            return 0, None, f"POST {path} failed: {exc}"
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def post_chat_stream(
        self,
        payload: Dict[str, Any],
        burst_threshold_ms: float = 2.0,
        timeout: Optional[float] = None,
        include_text: bool = False,
    ) -> Dict[str, Any]:
        """POST /v1/chat/completions with stream=true and capture per-chunk SSE timestamps."""
        full_path = f"{self.base_path}/v1/chat/completions"
        body_bytes = json.dumps(payload).encode("utf-8")
        headers = self._headers(
            {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Content-Length": str(len(body_bytes)),
            }
        )

        conn: Optional[http.client.HTTPConnection] = None
        delta_timestamps: List[float] = []
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        commentary_parts: List[str] = []
        finish_reason: Optional[str] = None
        usage: Dict[str, Any] = {}
        timings: Dict[str, Any] = {}
        sse_error: Optional[str] = None
        http_status = 0

        try:
            conn = self._open_conn(timeout=timeout)
            t_sent = time.perf_counter()
            conn.request("POST", full_path, body=body_bytes, headers=headers)
            resp = conn.getresponse()
            http_status = int(resp.status)

            if http_status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")[:512]
                t_end = time.perf_counter()
                return {
                    "ok": False,
                    "http_status": http_status,
                    "error": f"HTTP {http_status}: {err_body}",
                    "ttft_ms": round((t_end - t_sent) * 1000.0, 4),
                    "wall_ms": round((t_end - t_sent) * 1000.0, 4),
                    "t_first": None,
                    "t_last": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                    "finish_reason": None,
                    "update_gaps_ms": [],
                    "collapsed_gaps_ms": [],
                    "update_p50_ms": 0.0,
                    "update_p99_ms": 0.0,
                    "tokens_per_update": 0.0,
                    "decode_tps": 0.0,
                    "total_tps": 0.0,
                    "client_pp_tps": 0.0,
                    "server_pp_tps": None,
                    "pp_tps": 0.0,
                    "timings": {},
                }

            # Read SSE stream immediately as HTTP chunks arrive (zero byte-by-byte overhead).
            for raw_line in _iter_sse_lines(resp):
                line = raw_line.strip()
                if not line or line.startswith(":") or line.startswith("event:"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str:
                    continue
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue

                if "error" in chunk and chunk["error"] is not None:
                    err_obj = chunk["error"]
                    if isinstance(err_obj, dict):
                        sse_error = f"{err_obj.get('type', 'sse_error')}: {err_obj.get('message', err_obj)}"
                    else:
                        sse_error = str(err_obj)
                    continue

                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]

                choices = chunk.get("choices")
                if isinstance(choices, list) and choices:
                    c0 = choices[0] if isinstance(choices[0], dict) else {}
                    delta = c0.get("delta") if isinstance(c0.get("delta"), dict) else {}
                    c_txt = delta.get("content")
                    r_txt = delta.get("reasoning_content")
                    comm_txt = delta.get("commentary")
                    has_content = isinstance(c_txt, str) and len(c_txt) > 0
                    has_reasoning = isinstance(r_txt, str) and len(r_txt) > 0
                    has_commentary = isinstance(comm_txt, str) and len(comm_txt) > 0
                    if has_content or has_reasoning or has_commentary:
                        delta_timestamps.append(time.perf_counter())
                        if has_content:
                            content_parts.append(c_txt)
                        if has_reasoning:
                            reasoning_parts.append(r_txt)
                        if has_commentary:
                            commentary_parts.append(comm_txt)
                    fr = c0.get("finish_reason")
                    if fr is not None:
                        finish_reason = str(fr)

            t_end = time.perf_counter()
        except Exception as exc:
            t_end = time.perf_counter()
            return {
                "ok": False,
                "http_status": http_status,
                "error": f"SSE request failed: {exc}",
                "ttft_ms": 0.0,
                "wall_ms": 0.0,
                "t_first": None,
                "t_last": None,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
                "finish_reason": None,
                "update_gaps_ms": [],
                "collapsed_gaps_ms": [],
                "update_p50_ms": 0.0,
                "update_p99_ms": 0.0,
                "tokens_per_update": 0.0,
                "decode_tps": 0.0,
                "total_tps": 0.0,
                "client_pp_tps": 0.0,
                "server_pp_tps": None,
                "pp_tps": 0.0,
                "timings": {},
            }
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

        prompt_tokens = int(
            usage.get("prompt_tokens")
            if usage.get("prompt_tokens") is not None
            else (timings.get("prompt_n") or 0)
        )
        completion_tokens = int(
            usage.get("completion_tokens")
            if usage.get("completion_tokens") is not None
            else (
                timings.get("predicted_n")
                if timings.get("predicted_n") is not None
                else len(delta_timestamps)
            )
        )
        ptd = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
        if "cached_tokens" in ptd and ptd["cached_tokens"] is not None:
            cached_tokens = int(ptd["cached_tokens"])
        elif "cache_n" in timings and timings["cache_n"] is not None:
            cached_tokens = int(timings["cache_n"])
        else:
            cached_tokens = 0

        timing_stats = compute_sse_timing_metrics(
            t_sent=t_sent,
            t_end=t_end,
            delta_timestamps=delta_timestamps,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            burst_threshold_ms=burst_threshold_ms,
        )

        server_pp_raw = timings.get("prompt_per_second")
        server_pp_tps = (
            round(float(server_pp_raw), 4)
            if (server_pp_raw is not None and float(server_pp_raw) > 0.0)
            else None
        )
        if server_pp_tps is not None and cached_tokens == 0:
            primary_pp_tps = server_pp_tps
        else:
            primary_pp_tps = timing_stats["client_pp_tps"]

        ok = sse_error is None
        out_rec: Dict[str, Any] = {
            "ok": ok,
            "http_status": http_status,
            "error": sse_error,
            "ttft_ms": timing_stats["ttft_ms"],
            "wall_ms": timing_stats["wall_ms"],
            "t_first": delta_timestamps[0] if delta_timestamps else None,
            "t_last": delta_timestamps[-1] if delta_timestamps else None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "finish_reason": finish_reason,
            "delta_chunks": len(delta_timestamps),
            "update_gaps_ms": timing_stats["raw_gaps_ms"],
            "collapsed_gaps_ms": timing_stats["collapsed_gaps_ms"],
            "num_collapsed_updates": timing_stats["num_collapsed_updates"],
            "update_p50_ms": timing_stats["update_p50_ms"],
            "update_p99_ms": timing_stats["update_p99_ms"],
            "tokens_per_update": timing_stats["tokens_per_update"],
            "decode_tps": timing_stats["decode_tps"],
            "total_tps": timing_stats["total_tps"],
            "client_pp_tps": timing_stats["client_pp_tps"],
            "server_pp_tps": server_pp_tps,
            "pp_tps": primary_pp_tps,
            "timings": timings,
            "content_chars": sum(len(p) for p in content_parts),
            "reasoning_chars": sum(len(p) for p in reasoning_parts),
            "commentary_chars": sum(len(p) for p in commentary_parts),
        }
        if include_text:
            out_rec["content_text"] = "".join(content_parts)
            out_rec["reasoning_text"] = "".join(reasoning_parts)
            out_rec["commentary_text"] = "".join(commentary_parts)
        return out_rec


# ---------------------------------------------------------------------------
# Background OS / VRAM Observer (Windows Direct PDH ctypes + Linux DRM sysfs)
# ---------------------------------------------------------------------------


def detect_windows_server_pid(host: str, port: int) -> Optional[int]:
    """Best-effort detection of local valinor-server.exe PID on Windows."""
    if sys.platform != "win32":
        return None
    if host not in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
        return None

    # 1. Match exact listening TCP port via netstat -ano -p tcp
    try:
        proc = subprocess.run(
            ["netstat", "-ano", "-p", "tcp"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            port_suffix = f":{port}"
            for line in proc.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[0].upper() == "TCP" and parts[3].upper() == "LISTENING":
                    local_addr = parts[1]
                    if local_addr.endswith(port_suffix):
                        try:
                            pid = int(parts[4])
                            if pid > 0:
                                return pid
                        except ValueError:
                            pass
    except Exception:
        pass

    # 2. Fallback: tasklist for valinor-server.exe
    try:
        proc = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq valinor-server.exe", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            reader = csv.reader(io.StringIO(proc.stdout))
            for row in reader:
                if len(row) >= 2 and "valinor-server" in row[0].lower():
                    try:
                        pid = int(row[1].strip())
                        if pid > 0:
                            return pid
                    except ValueError:
                        pass
    except Exception:
        pass

    return None


class _PdhFmtCounterValue(ctypes.Structure):
    _fields_ = [
        ("CStatus", ctypes.c_uint32),
        ("largeValue", ctypes.c_int64),
    ]


class _PdhFmtCounterValueItemW(ctypes.Structure):
    _fields_ = [
        ("szName", ctypes.c_wchar_p),
        ("FmtValue", _PdhFmtCounterValue),
    ]


class _WinPdhGpuSampler:
    """Zero-overhead direct pdh.dll ctypes sampler for Windows GPU Process Memory."""

    PDH_FMT_LARGE = 0x00000400
    PDH_MORE_DATA = 0x800007D2

    def __init__(self) -> None:
        self._pdh: Any = None
        self._query = ctypes.c_void_p(0)
        self._counters: Dict[str, ctypes.c_void_p] = {}
        self.available = False
        self.error = ""
        self._init_pdh()

    def _init_pdh(self) -> None:
        if sys.platform != "win32":
            return
        try:
            pdh = ctypes.WinDLL("pdh.dll")
            pdh.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            pdh.PdhOpenQueryW.restype = ctypes.c_uint32
            pdh.PdhAddEnglishCounterW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_wchar_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            pdh.PdhAddEnglishCounterW.restype = ctypes.c_uint32
            pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
            pdh.PdhCollectQueryData.restype = ctypes.c_uint32
            pdh.PdhGetFormattedCounterArrayW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_void_p,
            ]
            pdh.PdhGetFormattedCounterArrayW.restype = ctypes.c_uint32
            pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
            pdh.PdhCloseQuery.restype = ctypes.c_uint32

            q = ctypes.c_void_p(0)
            st = pdh.PdhOpenQueryW(None, None, ctypes.byref(q))
            if st != 0:
                self.error = f"PdhOpenQueryW failed: 0x{st:08x}"
                return

            counter_specs = {
                "dedicated": r"\GPU Process Memory(*)\Dedicated Usage",
                "local": r"\GPU Process Memory(*)\Local Usage",
                "non_local": r"\GPU Process Memory(*)\Non-Local Usage",
                "shared": r"\GPU Process Memory(*)\Shared Usage",
            }
            handles: Dict[str, ctypes.c_void_p] = {}
            for key, path in counter_specs.items():
                hc = ctypes.c_void_p(0)
                cst = pdh.PdhAddEnglishCounterW(q, path, None, ctypes.byref(hc))
                if cst == 0:
                    handles[key] = hc
            if not handles:
                pdh.PdhCloseQuery(q)
                self.error = "No GPU Process Memory PDH counters available"
                return

            self._pdh = pdh
            self._query = q
            self._counters = handles
            self.available = True
        except Exception as exc:
            self.error = str(exc)
            self.available = False

    def _read_counter_by_luid_for_pid(self, hc: ctypes.c_void_p, pid_prefix: str) -> Dict[str, int]:
        """Read PDH counter array grouped per adapter LUID for a specific process PID."""
        buf_size = ctypes.c_uint32(0)
        item_count = ctypes.c_uint32(0)
        st = self._pdh.PdhGetFormattedCounterArrayW(
            hc, self.PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), None
        )
        if st != self.PDH_MORE_DATA or buf_size.value == 0:
            return {}

        raw = ctypes.create_string_buffer(buf_size.value)
        st = self._pdh.PdhGetFormattedCounterArrayW(
            hc, self.PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), raw
        )
        if st != 0 or item_count.value == 0:
            return {}

        arr_type = _PdhFmtCounterValueItemW * item_count.value
        items = ctypes.cast(raw, ctypes.POINTER(arr_type)).contents
        by_luid: Dict[str, int] = {}
        for idx in range(item_count.value):
            name = items[idx].szName
            if not name:
                continue
            low = name.lower()
            if low.startswith(pid_prefix):
                if items[idx].FmtValue.CStatus == 0:
                    val = int(items[idx].FmtValue.largeValue)
                    if val >= 0:
                        luid_key = low[len(pid_prefix):] or "default"
                        by_luid[luid_key] = by_luid.get(luid_key, 0) + val
        return by_luid

    def sample(self, server_pid: int, world_size: int = 1) -> Optional[Dict[str, Any]]:
        if not self.available or server_pid <= 0:
            return None
        try:
            st = self._pdh.PdhCollectQueryData(self._query)
            if st != 0:
                return None
            pid_prefix = f"pid_{server_pid}_"
            per_metric_luids: Dict[str, Dict[str, int]] = {}
            all_luids: set[str] = set()
            for key, hc in self._counters.items():
                luids_map = self._read_counter_by_luid_for_pid(hc, pid_prefix)
                per_metric_luids[key] = luids_map
                all_luids.update(luids_map.keys())
            if not all_luids:
                return None
            mib = 1024.0 * 1024.0
            per_luid_mib: Dict[str, Dict[str, float]] = {}
            for luid in sorted(all_luids):
                per_luid_mib[luid] = {
                    f"{k}_mib": per_metric_luids.get(k, {}).get(luid, 0) / mib
                    for k in ("dedicated", "local", "non_local", "shared")
                }
            return select_primary_luid_metrics(per_luid_mib, world_size=max(1, world_size))
        except Exception:
            return None

    def close(self) -> None:
        if self._pdh is not None and self._query.value:
            try:
                self._pdh.PdhCloseQuery(self._query)
            except Exception:
                pass
            self._query = ctypes.c_void_p(0)
        self.available = False


def select_primary_luid_metrics(
    per_luid_mib: Dict[str, Dict[str, float]],
    world_size: int = 1,
) -> Dict[str, Any]:
    """Select the primary discrete GPU LUID(s) by Dedicated Usage.

    Prevents Windows integrated-GPU (UMA) LUIDs from double-counting pinned host
    RAM as Local Usage or Shared Usage alongside the discrete GPU LUID.
    """
    if not per_luid_mib:
        return {"dedicated_mib": 0.0, "local_mib": 0.0, "non_local_mib": 0.0, "shared_mib": 0.0, "demotion_mib": 0.0, "primary_luids": []}

    ranked = sorted(
        per_luid_mib.items(),
        key=lambda kv: (kv[1].get("dedicated_mib", 0.0), kv[1].get("local_mib", 0.0)),
        reverse=True,
    )
    selected = ranked[: max(1, int(world_size))]
    # Per-GPU maxima for budget/demotion comparison; primary LUID metrics for 1-GPU
    max_ded = max(m.get("dedicated_mib", 0.0) for _, m in selected)
    max_loc = max(m.get("local_mib", m.get("dedicated_mib", 0.0)) for _, m in selected)
    max_nonloc = max(m.get("non_local_mib", 0.0) for _, m in selected)
    max_shr = max(m.get("shared_mib", 0.0) for _, m in selected)
    max_demotion = max(
        max(0.0, m.get("dedicated_mib", 0.0) - m.get("local_mib", m.get("dedicated_mib", 0.0)))
        for _, m in selected
    )
    return {
        "dedicated_mib": max_ded,
        "local_mib": max_loc,
        "non_local_mib": max_nonloc,
        "shared_mib": max_shr,
        "demotion_mib": max_demotion,
        "primary_luids": [luid for luid, _ in selected],
    }


def _sample_win_typeperf_fallback(server_pid: int, world_size: int = 1) -> Optional[Dict[str, Any]]:
    """Fallback typeperf single-shot sampler grouped per LUID if pdh.dll is unavailable."""
    if sys.platform != "win32" or server_pid <= 0:
        return None
    counters = [
        rf"\GPU Process Memory(pid_{server_pid}_*)\Dedicated Usage",
        rf"\GPU Process Memory(pid_{server_pid}_*)\Local Usage",
        rf"\GPU Process Memory(pid_{server_pid}_*)\Shared Usage",
    ]
    try:
        proc = subprocess.run(
            ["typeperf", "-sc", "1", *counters],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode != 0:
            return None
        rows = list(csv.reader(io.StringIO(proc.stdout)))
        data_rows = [r for r in rows if len(r) >= 2 and r[0].strip() and not r[0].startswith("(PDH")]
        header_rows = [r for r in rows if len(r) >= 2 and r[0].startswith("(PDH")]
        if not header_rows or not data_rows:
            return None
        hdr = header_rows[0]
        vals = data_rows[-1]
        per_luid: Dict[str, Dict[str, float]] = {}
        mib = 1024.0 * 1024.0
        luid_re = re.compile(r"pid_\d+_([^)]+)\)", re.IGNORECASE)
        for col_name, raw_v in zip(hdr[1:], vals[1:]):
            try:
                v = float(raw_v)
            except ValueError:
                continue
            m = luid_re.search(col_name)
            luid = m.group(1).lower() if m else "default"
            entry = per_luid.setdefault(luid, {"dedicated_mib": 0.0, "local_mib": 0.0, "non_local_mib": 0.0, "shared_mib": 0.0})
            low = col_name.lower()
            if "dedicated usage" in low:
                entry["dedicated_mib"] += v / mib
            elif "local usage" in low and "non-local" not in low:
                entry["local_mib"] += v / mib
            elif "shared usage" in low:
                entry["shared_mib"] += v / mib
        return select_primary_luid_metrics(per_luid, world_size=world_size) if per_luid else None
    except Exception:
        return None


def _sample_linux_drm_sysfs() -> Optional[Dict[str, float]]:
    """Lightweight stdlib Linux AMD GPU VRAM & temperature reader from /sys/class/drm.

    F-MEM-01: Reports max single-GPU VRAM as `vram_used_mib` / `vram_total_mib` so per-GPU
    comparisons match single-GPU budgets, while exposing multi-GPU totals separately as
    `aggregate_vram_used_mib` / `aggregate_vram_total_mib`.
    """
    if not sys.platform.startswith("linux"):
        return None
    per_gpu_used: List[int] = []
    per_gpu_total: List[int] = []
    gtt_used_bytes = 0
    max_temp_c = 0.0
    for card_dir in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        used_p = pathlib.Path(card_dir) / "mem_info_vram_used"
        tot_p = pathlib.Path(card_dir) / "mem_info_vram_total"
        gtt_p = pathlib.Path(card_dir) / "mem_info_gtt_used"
        if used_p.is_file() and tot_p.is_file():
            try:
                u = int(used_p.read_text(encoding="utf-8").strip())
                t = int(tot_p.read_text(encoding="utf-8").strip())
                if t > 0:
                    per_gpu_used.append(u)
                    per_gpu_total.append(t)
                if gtt_p.is_file():
                    gtt_used_bytes += int(gtt_p.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                pass
        for tfile in glob.glob(os.path.join(card_dir, "hwmon", "hwmon*", "temp*_input")):
            try:
                mc = int(pathlib.Path(tfile).read_text(encoding="utf-8").strip())
                c = mc / 1000.0
                if 0.0 < c < 150.0 and c > max_temp_c:
                    max_temp_c = c
            except (OSError, ValueError):
                pass
    if not per_gpu_total:
        return None
    mib = 1024.0 * 1024.0
    return {
        "vram_used_mib": max(per_gpu_used) / mib,
        "vram_total_mib": max(per_gpu_total) / mib,
        "aggregate_vram_used_mib": sum(per_gpu_used) / mib,
        "aggregate_vram_total_mib": sum(per_gpu_total) / mib,
        "gpu_count": float(len(per_gpu_total)),
        "gtt_used_mib": gtt_used_bytes / mib,
        "max_temp_c": max_temp_c,
    }


class OsVramObserver:
    """Background daemon thread polling OS VRAM / WDDM counters + /api/snapshot."""

    def __init__(
        self,
        client: HttpClient,
        check_wddm_spill: bool,
        server_pid: Optional[int] = None,
        world_size: int = 1,
        interval_s: float = 0.5,
        enabled: bool = True,
    ) -> None:
        self._client = client
        self._check_wddm_spill = check_wddm_spill
        self._server_pid = server_pid
        self._world_size = max(1, int(world_size))
        self._interval_s = max(0.1, float(interval_s))
        self._enabled = enabled
        self._phase_lock = threading.Lock()
        self._phase = "preflight"
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: List[Dict[str, Any]] = []
        self._pdh: Optional[_WinPdhGpuSampler] = None
        self._observer_method = "snapshot_only"

    def set_phase(self, phase: str) -> None:
        with self._phase_lock:
            self._phase = phase

    def _current_phase(self) -> str:
        with self._phase_lock:
            return self._phase

    def start(self) -> None:
        if not self._enabled:
            return
        if sys.platform == "win32":
            if self._server_pid is None:
                self._server_pid = detect_windows_server_pid(self._client.host, self._client.port)
            if self._server_pid and self._server_pid > 0:
                self._pdh = _WinPdhGpuSampler()
                if self._pdh.available:
                    self._observer_method = "windows_pdh_ctypes + snapshot"
                else:
                    self._observer_method = "windows_typeperf_fallback + snapshot"
            else:
                self._observer_method = "snapshot_only"
        elif sys.platform.startswith("linux"):
            self._observer_method = "linux_drm_sysfs + snapshot"
        else:
            self._observer_method = "snapshot_only"

        self._thread = threading.Thread(target=self._run, name="os-vram-observer", daemon=True)
        self._thread.start()

    def _poll_once(self) -> None:
        sample: Dict[str, Any] = {
            "ts": time.perf_counter(),
            "phase": self._current_phase(),
        }
        # 1. OS-level GPU counters
        if sys.platform == "win32" and self._server_pid:
            os_mem: Optional[Dict[str, Any]] = None
            if self._pdh is not None and self._pdh.available:
                os_mem = self._pdh.sample(self._server_pid, world_size=self._world_size)
            elif self._check_wddm_spill:
                os_mem = _sample_win_typeperf_fallback(self._server_pid, world_size=self._world_size)
            if os_mem is not None:
                sample["win_pdh"] = os_mem
        elif sys.platform.startswith("linux"):
            drm = _sample_linux_drm_sysfs()
            if drm is not None:
                sample["linux_drm"] = drm

        # 2. Server /api/snapshot telemetry
        st, snap, _ = self._client.get_json("/api/snapshot", timeout=2.0)
        if st == 200 and isinstance(snap, dict):
            mib = 1024.0 * 1024.0
            snap_rec: Dict[str, Any] = {}
            if snap.get("os_vram_used_bytes") is not None:
                snap_rec["os_vram_used_mib"] = float(snap["os_vram_used_bytes"]) / mib
            if snap.get("os_vram_total_bytes") is not None:
                snap_rec["os_vram_total_mib"] = float(snap["os_vram_total_bytes"]) / mib
            if snap.get("vram_used_bytes") is not None:
                snap_rec["vram_used_mib"] = float(snap["vram_used_bytes"]) / mib
            if snap.get("vram_pressure_ratio") is not None:
                snap_rec["vram_pressure_ratio"] = float(snap["vram_pressure_ratio"])
            if snap.get("max_temp_c") is not None:
                snap_rec["max_temp_c"] = float(snap["max_temp_c"])
            if snap.get("throttle_state") is not None:
                snap_rec["throttle_state"] = str(snap["throttle_state"])
            if snap.get("thermal_throttle_active") is not None:
                snap_rec["thermal_throttle_active"] = bool(snap["thermal_throttle_active"])
            if snap.get("wddm_shared_spill_mib") is not None:
                snap_rec["wddm_shared_spill_mib"] = float(snap["wddm_shared_spill_mib"])
            if snap.get("peak_local_mib") is not None:
                snap_rec["peak_local_mib"] = float(snap["peak_local_mib"])
            if snap.get("dxgi_local_budget_mib") is not None:
                snap_rec["dxgi_local_budget_mib"] = float(snap["dxgi_local_budget_mib"])
            sample["snapshot"] = snap_rec

        self._samples.append(sample)

    def _run(self) -> None:
        while not self._stop_ev.is_set():
            t0 = time.perf_counter()
            self._poll_once()
            elapsed = time.perf_counter() - t0
            wait_s = max(0.05, self._interval_s - elapsed)
            self._stop_ev.wait(wait_s)

    def stop_and_summarize(self, preflight_snapshot: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self._thread is not None:
            self._stop_ev.set()
            self._thread.join(timeout=3.0)
        if self._pdh is not None:
            self._pdh.close()

        # If background thread did not collect a sample (e.g. ultra-fast mock run), do one final poll
        if self._enabled and not self._samples:
            self._poll_once()

        return summarize_os_vram_samples(
            samples=self._samples,
            platform_name=sys.platform,
            observer_method=self._observer_method,
            server_pid=self._server_pid,
            check_wddm_spill=self._check_wddm_spill,
            preflight_snapshot=preflight_snapshot,
        )


def summarize_os_vram_samples(
    samples: Sequence[Dict[str, Any]],
    platform_name: str,
    observer_method: str,
    server_pid: Optional[int],
    check_wddm_spill: bool,
    preflight_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Summarize collected OS VRAM / WDDM samples into deterministic telemetry & pass/fail."""
    mib = 1024.0 * 1024.0
    pdh_all = [s["win_pdh"] for s in samples if isinstance(s.get("win_pdh"), dict)]
    active_phases = {
        "phase1_decode",
        "phase2_prefill",
        "phase3_concurrency",
        "phase4_guards",
        "phase4a_hermes",
        "phase4b_long_ctx",
        "phase4c_telemetry",
    }
    pdh_active = [
        s["win_pdh"]
        for s in samples
        if isinstance(s.get("win_pdh"), dict) and s.get("phase") in active_phases
    ]
    if not pdh_active and len(pdh_all) > 1:
        pdh_active = pdh_all[1:]
    elif not pdh_active:
        pdh_active = pdh_all

    snaps = [s["snapshot"] for s in samples if isinstance(s.get("snapshot"), dict)]
    if preflight_snapshot and not snaps:
        snaps = [
            {
                k: v
                for k, v in {
                    "os_vram_used_mib": (
                        float(preflight_snapshot["os_vram_used_bytes"]) / mib
                        if preflight_snapshot.get("os_vram_used_bytes") is not None
                        else None
                    ),
                    "os_vram_total_mib": (
                        float(preflight_snapshot["os_vram_total_bytes"]) / mib
                        if preflight_snapshot.get("os_vram_total_bytes") is not None
                        else None
                    ),
                    "vram_pressure_ratio": preflight_snapshot.get("vram_pressure_ratio"),
                    "max_temp_c": preflight_snapshot.get("max_temp_c"),
                    "wddm_shared_spill_mib": preflight_snapshot.get("wddm_shared_spill_mib"),
                    "peak_local_mib": preflight_snapshot.get("peak_local_mib"),
                    "dxgi_local_budget_mib": preflight_snapshot.get("dxgi_local_budget_mib"),
                }.items()
                if v is not None
            }
        ]

    drm_all = [s["linux_drm"] for s in samples if isinstance(s.get("linux_drm"), dict)]

    # Snapshot DXGI budget & OS VRAM readings
    dxgi_budget_vals = [
        float(sn["dxgi_local_budget_mib"])
        for sn in snaps
        if sn.get("dxgi_local_budget_mib") is not None and float(sn["dxgi_local_budget_mib"]) > 0.0
    ]
    if not dxgi_budget_vals:
        dxgi_budget_vals = [
            float(sn["os_vram_total_mib"])
            for sn in snaps
            if sn.get("os_vram_total_mib") is not None and float(sn["os_vram_total_mib"]) > 0.0
        ]
    dxgi_budget_mib = round(min(dxgi_budget_vals), 2) if dxgi_budget_vals else 0.0

    snap_used_vals = [
        float(sn["os_vram_used_mib"])
        for sn in snaps
        if sn.get("os_vram_used_mib") is not None and float(sn["os_vram_used_mib"]) > 0.0
    ]
    snap_peak_used_mib = round(max(snap_used_vals), 2) if snap_used_vals else 0.0

    snap_pressure_vals = [
        float(sn["vram_pressure_ratio"])
        for sn in snaps
        if sn.get("vram_pressure_ratio") is not None
    ]
    peak_pressure_ratio = round(max(snap_pressure_vals), 4) if snap_pressure_vals else 0.0

    temp_vals = [
        float(sn["max_temp_c"])
        for sn in snaps
        if sn.get("max_temp_c") is not None and float(sn["max_temp_c"]) > 0.0
    ] + [
        float(d["max_temp_c"])
        for d in drm_all
        if d.get("max_temp_c") is not None and float(d["max_temp_c"]) > 0.0
    ]
    peak_temp_c = round(max(temp_vals), 1) if temp_vals else 0.0

    throttle_events = sum(
        1
        for sn in snaps
        if sn.get("thermal_throttle_active") is True
        or str(sn.get("throttle_state", "normal")).lower() not in ("", "normal", "none", "ok")
    )

    # Explicit snapshot-provided WDDM spill (used by mocks or future server export)
    snap_spill_vals = [
        float(sn["wddm_shared_spill_mib"])
        for sn in snaps
        if sn.get("wddm_shared_spill_mib") is not None
    ]
    snap_peak_local_vals = [
        float(sn["peak_local_mib"])
        for sn in snaps
        if sn.get("peak_local_mib") is not None
    ]

    peak_dedicated_mib: Optional[float] = None
    peak_local_mib: Optional[float] = None
    peak_shared_mib: Optional[float] = None
    peak_vram_demotion_mib: Optional[float] = None
    active_shared_delta_mib: Optional[float] = None
    raw_shared_delta_mib: Optional[float] = None
    wddm_shared_spill_mib: Optional[float] = None

    primary_luids: List[str] = []
    if pdh_all:
        ded_vals = [float(p.get("dedicated_mib", 0.0)) for p in pdh_all]
        loc_vals = [float(p.get("local_mib", p.get("dedicated_mib", 0.0))) for p in pdh_all]
        shr_vals = [float(p.get("shared_mib", 0.0)) for p in pdh_all]
        act_shr_vals = [float(p.get("shared_mib", 0.0)) for p in pdh_active]
        demotions = [
            float(p["demotion_mib"])
            if p.get("demotion_mib") is not None
            else max(0.0, float(p.get("dedicated_mib", 0.0)) - float(p.get("local_mib", p.get("dedicated_mib", 0.0))))
            for p in pdh_all
        ]
        for p in pdh_all:
            if isinstance(p.get("primary_luids"), list) and p["primary_luids"]:
                primary_luids = list(p["primary_luids"])
                break

        peak_dedicated_mib = round(max(ded_vals), 2)
        peak_local_mib = round(max(loc_vals), 2)
        peak_shared_mib = round(max(shr_vals), 2)
        peak_vram_demotion_mib = round(max(demotions), 4)
        raw_shared_delta_mib = round(max(0.0, max(shr_vals) - shr_vals[0]), 4) if shr_vals else 0.0
        active_shared_delta_mib = (
            round(max(0.0, max(act_shr_vals) - act_shr_vals[0]), 4) if act_shr_vals else 0.0
        )
        wddm_shared_spill_mib = round(max(peak_vram_demotion_mib, active_shared_delta_mib), 4)
    elif snap_spill_vals:
        wddm_shared_spill_mib = round(max(snap_spill_vals), 4)
        peak_local_mib = (
            round(max(snap_peak_local_vals), 2)
            if snap_peak_local_vals
            else (snap_peak_used_mib if snap_peak_used_mib > 0.0 else None)
        )
    elif drm_all:
        peak_local_mib = round(max(float(d["vram_used_mib"]) for d in drm_all), 2)
        if dxgi_budget_mib == 0.0:
            dxgi_budget_mib = round(max(float(d["vram_total_mib"]) for d in drm_all), 2)
    elif snap_peak_used_mib > 0.0:
        peak_local_mib = snap_peak_used_mib

    peak_aggregate_vram_mib: Optional[float] = None
    aggregate_vram_total_mib: Optional[float] = None
    if drm_all:
        agg_u = [float(d.get("aggregate_vram_used_mib", d["vram_used_mib"])) for d in drm_all]
        agg_t = [float(d.get("aggregate_vram_total_mib", d["vram_total_mib"])) for d in drm_all]
        if agg_u:
            peak_aggregate_vram_mib = round(max(agg_u), 2)
        if agg_t:
            aggregate_vram_total_mib = round(max(agg_t), 2)

    # If snapshot explicitly reports higher spill than PDH, preserve the max (never hide a spill)
    if snap_spill_vals and wddm_shared_spill_mib is not None:
        wddm_shared_spill_mib = round(max(wddm_shared_spill_mib, max(snap_spill_vals)), 4)

    local_headroom_mib: Optional[float] = None
    if peak_local_mib is not None and dxgi_budget_mib > 0.0:
        local_headroom_mib = round(dxgi_budget_mib - peak_local_mib, 2)

    passed = True
    detail_parts: List[str] = []
    if wddm_shared_spill_mib is not None:
        detail_parts.append(f"wddm_shared_spill={wddm_shared_spill_mib:.3f} MiB (limit <= 0.1)")
        if wddm_shared_spill_mib > 0.1 + 1e-9:
            passed = False
    elif check_wddm_spill and platform_name == "win32":
        passed = False
        detail_parts.append("WDDM spill check enabled but no Windows GPU Process Memory or snapshot spill telemetry collected")

    if check_wddm_spill and peak_local_mib is not None and dxgi_budget_mib > 0.0:
        detail_parts.append(f"peak_local={peak_local_mib:.2f} / budget={dxgi_budget_mib:.2f} MiB")
        if peak_local_mib >= dxgi_budget_mib:
            passed = False

    if not detail_parts:
        if peak_local_mib is not None:
            detail_parts.append(f"peak_vram={peak_local_mib:.2f} MiB")
        else:
            detail_parts.append("no OS VRAM counters available")

    return {
        "platform": platform_name,
        "observer_method": observer_method,
        "server_pid": server_pid,
        "primary_luids": primary_luids,
        "samples_count": len(samples),
        "pdh_samples_count": len(pdh_all),
        "wddm_check_enabled": check_wddm_spill,
        "wddm_shared_spill_mib": wddm_shared_spill_mib,
        "peak_vram_demotion_mib": peak_vram_demotion_mib,
        "active_shared_delta_mib": active_shared_delta_mib,
        "raw_shared_delta_mib": raw_shared_delta_mib,
        "peak_dedicated_mib": peak_dedicated_mib,
        "peak_local_mib": peak_local_mib,
        "peak_aggregate_vram_mib": peak_aggregate_vram_mib,
        "aggregate_vram_total_mib": aggregate_vram_total_mib,
        "peak_shared_mib": peak_shared_mib,
        "dxgi_local_budget_mib": dxgi_budget_mib if dxgi_budget_mib > 0.0 else None,
        "local_headroom_mib": local_headroom_mib,
        "snapshot_peak_os_vram_used_mib": snap_peak_used_mib if snap_peak_used_mib > 0.0 else None,
        "snapshot_peak_vram_pressure_ratio": peak_pressure_ratio,
        "peak_temp_c": peak_temp_c if peak_temp_c > 0.0 else None,
        "throttle_events": throttle_events,
        "passed": passed,
        "detail": "; ".join(detail_parts),
    }


# ---------------------------------------------------------------------------
# Hardening Helpers: Phase 0 Drift, Prometheus, Cache Audit, Phase 4B & 4C
# ---------------------------------------------------------------------------

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[Nn][Aa][Nn]|[+-]?[Ii][Nn][Ff])$"
)

_KV_BYTES_PER_ELEM: Dict[str, float] = {
    "f16": 2.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "f8": 1.0,
    "q8": 1.0625,
    "q8_0": 1.0625,
    "q6": 0.8125,
    "q5": 0.6875,
    "q4": 0.5625,
    "q4_0": 0.5625,
}


def _finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _unwrap_json_list(obj: Any) -> Optional[List[Any]]:
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict) and isinstance(obj.get("data"), list):
        return obj["data"]
    return None


def parse_prometheus_metrics(text: str) -> Dict[str, float]:
    """Parse Prometheus text exposition lines into {metric_name: float_value}."""
    out: Dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name = m.group(1)
        f = _finite_float(m.group(2))
        if f is not None:
            out[name] = f
    return out


def extract_actual_vram_mib(snapshot: Dict[str, Any]) -> Tuple[Optional[float], str]:
    """Extract live peak per-GPU local loaded VRAM in MiB from /api/snapshot (F-MEM-01)."""
    mib = 1024.0 * 1024.0

    max_local_mib = _finite_float(snapshot.get("max_gpu_local_vram_used_mib"))
    if max_local_mib is not None and max_local_mib > 0.0:
        return round(max_local_mib, 2), "max_gpu_local_vram_used_mib"

    gpus = snapshot.get("gpus")
    if isinstance(gpus, list) and gpus:
        gpu_used_vals = [
            float(_finite_float(g.get("vram_used")) or 0.0)
            for g in gpus
            if isinstance(g, dict) and (_finite_float(g.get("vram_used")) or 0.0) > 0.0
        ]
        if gpu_used_vals:
            src = "max(gpus[].vram_used)" if len(gpu_used_vals) > 1 else "gpus[0].vram_used"
            return round(max(gpu_used_vals) / mib, 2), src

    metrics = snapshot.get("metrics")
    if isinstance(metrics, dict):
        m_max_loc = _finite_float(metrics.get("max_gpu_local_vram_used_mib"))
        if m_max_loc is not None and m_max_loc > 0.0:
            return round(m_max_loc, 2), "metrics.max_gpu_local_vram_used_mib"
        mem = metrics.get("memory")
        if isinstance(mem, dict) and mem:
            mem_used_vals: List[float] = []
            for entry in mem.values():
                if not isinstance(entry, dict):
                    continue
                loc_m = _finite_float(entry.get("local_vram_used_mib"))
                if loc_m is not None and loc_m > 0.0:
                    mem_used_vals.append(loc_m)
                    continue
                tot = _finite_float(entry.get("device_total"))
                free = _finite_float(entry.get("device_free"))
                if tot is not None and free is not None and tot > 0.0:
                    used_b = max(0.0, tot - free)
                    if used_b > 0.0:
                        mem_used_vals.append(used_b / mib)
            if mem_used_vals:
                src = "max(metrics.memory.*)" if len(mem_used_vals) > 1 else "metrics.memory.GPU0"
                return round(max(mem_used_vals), 2), src

    for key in ("os_vram_used_bytes", "vram_used_bytes"):
        val = _finite_float(snapshot.get(key))
        if val is not None and val > 0.0:
            return round(val / mib, 2), key

    peak_loc = _finite_float(snapshot.get("peak_local_mib"))
    if peak_loc is not None and peak_loc > 0.0:
        return round(peak_loc, 2), "peak_local_mib"

    return None, "unavailable"


def evaluate_autopilot_vram_drift(
    dry_run_plan: Dict[str, Any],
    snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate Phase 0 Autopilot-vs-Actual VRAM allocation drift gate (WP-H1 §4)."""
    zones = {
        "static_weights_mib": round(float(_finite_float(dry_run_plan.get("planned_static_weights_mib")) or 0.0), 2),
        "state_kv_mib": round(float(_finite_float(dry_run_plan.get("planned_state_kv_mib")) or 0.0), 2),
        "scratch_mib": round(float(_finite_float(dry_run_plan.get("planned_scratch_mib")) or 0.0), 2),
        "dynamic_pool_mib": round(float(_finite_float(dry_run_plan.get("planned_dynamic_pool_mib")) or 0.0), 2),
        "vision_extra_mib": round(float(_finite_float(dry_run_plan.get("planned_vision_extra_mib")) or 0.0), 2),
    }
    planned_total = _finite_float(dry_run_plan.get("planned_total_vram_mib"))
    if planned_total is None or planned_total <= 0.0:
        planned_total = sum(zones.values())
    planned_budget = float(_finite_float(dry_run_plan.get("planned_vram_budget_mib")) or 0.0)
    actual_vram_mib, actual_src = extract_actual_vram_mib(snapshot)

    if dry_run_plan.get("supported") is False:
        rej = str(dry_run_plan.get("reject_reason") or "unsupported plan")
        return {
            "skipped": False,
            "pass": False,
            "passed": False,
            "planned_total_vram_mib": round(float(planned_total), 2),
            "planned_vram_budget_mib": round(planned_budget, 2),
            "actual_vram_mib": actual_vram_mib,
            "actual_vram_source": actual_src,
            "drift_mib": None,
            "drift_pct": None,
            "zones": zones,
            "under_estimate_fail": False,
            "over_estimate_fail": False,
            "detail": f"Autopilot dry-run reported supported=false: {rej}",
        }

    if planned_total <= 0.0 or actual_vram_mib is None or actual_vram_mib <= 0.0:
        return {
            "skipped": False,
            "pass": False,
            "passed": False,
            "planned_total_vram_mib": round(float(planned_total), 2),
            "planned_vram_budget_mib": round(planned_budget, 2),
            "actual_vram_mib": actual_vram_mib,
            "actual_vram_source": actual_src,
            "drift_mib": None,
            "drift_pct": None,
            "zones": zones,
            "under_estimate_fail": False,
            "over_estimate_fail": False,
            "detail": (
                f"Cannot evaluate VRAM drift: planned_total_vram_mib={planned_total:.2f}, "
                f"actual_vram_mib={actual_vram_mib} (source={actual_src})"
            ),
        }

    drift_mib = actual_vram_mib - planned_total
    drift_pct = (drift_mib / planned_total) * 100.0
    under_est_fail = (actual_vram_mib > planned_total * 1.05) and ((actual_vram_mib - planned_total) > 256.0)
    over_est_fail = (planned_total > actual_vram_mib * 1.15) and ((planned_total - actual_vram_mib) > 512.0)
    passed = not (under_est_fail or over_est_fail)

    if under_est_fail:
        verdict_note = (
            f"FAIL under-estimate: actual {actual_vram_mib:.1f} MiB > planned {planned_total:.1f} MiB "
            f"(+{drift_mib:.1f} MiB / {drift_pct:+.2f}%; limit <= +5% or <= +256 MiB)"
        )
    elif over_est_fail:
        verdict_note = (
            f"FAIL over-estimate: planned {planned_total:.1f} MiB > actual {actual_vram_mib:.1f} MiB "
            f"({drift_mib:+.1f} MiB / {drift_pct:+.2f}%; limit <= -15% or <= -512 MiB)"
        )
    else:
        verdict_note = (
            f"PASS: actual {actual_vram_mib:.1f} MiB ({actual_src}) vs planned {planned_total:.1f} MiB "
            f"(budget {planned_budget:.1f} MiB, drift {drift_mib:+.1f} MiB / {drift_pct:+.2f}%)"
        )

    return {
        "skipped": False,
        "pass": passed,
        "passed": passed,
        "planned_total_vram_mib": round(planned_total, 2),
        "planned_vram_budget_mib": round(planned_budget, 2),
        "actual_vram_mib": round(actual_vram_mib, 2),
        "actual_vram_source": actual_src,
        "drift_mib": round(drift_mib, 2),
        "drift_pct": round(drift_pct, 2),
        "zones": zones,
        "under_estimate_fail": under_est_fail,
        "over_estimate_fail": over_est_fail,
        "detail": verdict_note,
    }


def snapshot_cache_disk_dir(cache_disk_dir: Optional[pathlib.Path]) -> Dict[str, Any]:
    """Capture a snapshot of all .valkv files (size & mtime_ns) in --cache-disk-dir."""
    if cache_disk_dir is None:
        return {"configured": False, "exists": False, "files": {}, "file_count": 0, "total_bytes": 0}
    if not cache_disk_dir.is_dir():
        return {
            "configured": True,
            "path": str(cache_disk_dir),
            "exists": False,
            "files": {},
            "file_count": 0,
            "total_bytes": 0,
        }
    files: Dict[str, Dict[str, int]] = {}
    total_bytes = 0
    for entry in sorted(cache_disk_dir.rglob("*.valkv")):
        if not entry.is_file():
            continue
        try:
            st = entry.stat()
        except OSError:
            continue
        rel = entry.relative_to(cache_disk_dir).as_posix()
        files[rel] = {"size_bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
        total_bytes += int(st.st_size)
    return {
        "configured": True,
        "path": str(cache_disk_dir),
        "exists": True,
        "files": files,
        "file_count": len(files),
        "total_bytes": total_bytes,
    }


def inspect_learned_prefixes_file(path: Optional[pathlib.Path]) -> Dict[str, Any]:
    """Inspect learned-prefixes.json for compactness, line count, mtime_ns, and content digest."""
    if path is None:
        return {"configured": False, "exists": False}
    if not path.is_file():
        return {"configured": True, "path": str(path), "exists": False}
    try:
        st = path.stat()
        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        line_count = len(lines) if text else 0
        has_pretty_indent = ("\n  \"" in text) or ("\n    \"" in text)
        digest = hashlib.sha256(raw).hexdigest()[:16]
        valid_json = True
        try:
            json.loads(text)
        except json.JSONDecodeError:
            valid_json = False
        return {
            "configured": True,
            "path": str(path),
            "exists": True,
            "size_bytes": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "line_count": line_count,
            "has_pretty_indent": has_pretty_indent,
            "valid_json": valid_json,
            "sha256_prefix": digest,
        }
    except OSError as exc:
        return {"configured": True, "path": str(path), "exists": False, "error": str(exc)}


def _read_server_cache_counters(client: HttpClient) -> Dict[str, Any]:
    """Fetch cache & spec counters from /api/snapshot and optional /metrics."""
    out: Dict[str, Any] = {
        "snapshot_ok": False,
        "metrics_ok": False,
        "cache_ram_hits_total": None,
        "cache_disk_writes_bytes_total": None,
        "cache_disk_pinned_writes_bytes_total": None,
        "cache_disk_unpinned_writes_bytes_total": None,
        "cache_disk_entries": None,
        "cache_disk_used_bytes": None,
        "learned_prefixes_pinned": None,
        "learned_prefix_hits_total": None,
        "spec_steps_total": None,
        "spec_accepted_tokens_total": None,
    }
    st_s, snap, _ = client.get_json("/api/snapshot", timeout=5.0)
    if st_s == 200 and isinstance(snap, dict):
        out["snapshot_ok"] = True
        for key in (
            "cache_ram_hits_total",
            "cache_disk_writes_bytes_total",
            "cache_disk_pinned_writes_bytes_total",
            "cache_disk_unpinned_writes_bytes_total",
            "cache_disk_entries",
            "cache_disk_used_bytes",
            "learned_prefixes_pinned",
            "learned_prefix_hits_total",
        ):
            v = _finite_float(snap.get(key))
            if v is not None:
                out[key] = int(v)
        metrics_blk = snap.get("metrics") if isinstance(snap.get("metrics"), dict) else {}
        cache_blk = metrics_blk.get("cache") if isinstance(metrics_blk.get("cache"), dict) else {}
        for key in (
            "cache_disk_writes_bytes_total",
            "cache_disk_pinned_writes_bytes_total",
            "cache_disk_unpinned_writes_bytes_total",
        ):
            if out[key] is None:
                v = _finite_float(cache_blk.get(key))
                if v is not None:
                    out[key] = int(v)
        spec_blk = metrics_blk.get("spec") if isinstance(metrics_blk.get("spec"), dict) else {}
        if _finite_float(spec_blk.get("steps")) is not None:
            out["spec_steps_total"] = int(spec_blk["steps"])

    st_m, m_txt, _ = client.get_text("/metrics", timeout=5.0)
    if st_m == 200 and m_txt:
        out["metrics_ok"] = True
        pm = parse_prometheus_metrics(m_txt)
        prom_map = {
            "valinor_cache_ram_hits_total": "cache_ram_hits_total",
            "valinor_cache_disk_writes_bytes_total": "cache_disk_writes_bytes_total",
            "valinor_cache_disk_pinned_writes_bytes_total": "cache_disk_pinned_writes_bytes_total",
            "valinor_cache_disk_unpinned_writes_bytes_total": "cache_disk_unpinned_writes_bytes_total",
            "valinor_cache_disk_entries": "cache_disk_entries",
            "valinor_cache_disk_used_bytes": "cache_disk_used_bytes",
            "valinor_learned_prefixes_pinned": "learned_prefixes_pinned",
            "valinor_learned_prefix_hits_total": "learned_prefix_hits_total",
            "valinor:spec_steps_total": "spec_steps_total",
            "valinor:spec_accepted_tokens_total": "spec_accepted_tokens_total",
        }
        for prom_k, dst_k in prom_map.items():
            if prom_k in pm and out[dst_k] is None:
                out[dst_k] = int(pm[prom_k])
    return out


def estimate_kv_bytes_per_tok(
    arch: str,
    kv_k: str = "q8",
    kv_v: str = "q4",
    world_size: int = 1,
    override_bpt: float = 0.0,
) -> Tuple[float, float]:
    """Return (full_attn_bytes_per_tok, swa_ramp_bytes_per_tok) for physical KV read time."""
    if override_bpt > 0.0:
        return float(override_bpt), 0.0

    k_bpe = _KV_BYTES_PER_ELEM.get(kv_k.strip().lower(), 1.0625)
    v_bpe = _KV_BYTES_PER_ELEM.get(kv_v.strip().lower(), 0.5625)
    q8q4_ratio = (k_bpe + v_bpe) / (1.0625 + 0.5625)
    arch_low = arch.strip().lower().replace("_", "-")

    if arch_low == "muse-glimmer":
        # Muse-Glimmer-1.5-30B: 13 full-attention layers (~1480 MiB at 262,144 tok Q8/Q4 = 5920 B/tok)
        # plus 39 SWA-4096 layers (capped at 4096 tokens, ~16,224 B/tok ramp between 512 and 4096).
        return round(5920.0 * q8q4_ratio, 2), round(16224.0 * q8q4_ratio, 2)
    if arch_low == "nemotron-h-moe":
        return round(1080.0 * q8q4_ratio, 2), 0.0
    if arch_low == "nemochonk":
        return round(3328.0 * q8q4_ratio, 2), 0.0
    if arch_low == "hy-v4-flash":
        k_ratio = k_bpe / 1.0625
        return round(11120.0 * k_ratio, 2), 0.0
    if arch_low == "qwen4exp":
        return round(8320.0 * q8q4_ratio, 2), 0.0

    # Generic 32-layer GQA-8 head_dim=128 dense model fallback
    _ = world_size
    return round(32.0 * 8.0 * 128.0 * (k_bpe + v_bpe), 2), 0.0


def estimate_attn_flops_per_kv_tok(
    arch: str,
    spec_tokens: int = 16,
) -> Tuple[float, float]:
    """Return (full_attn_flops_per_kv_tok, swa_ramp_flops_per_kv_tok) for a decode/verify step.

    CAT5-B2(c): Each KV token attended across Q heads (T query tokens, head_dim D) costs
    2 * 2 * T * n_head_q * D FLOPs (Q*K^T + P*V) per attention layer.
    """
    t = max(1, int(spec_tokens))
    arch_low = arch.strip().lower().replace("_", "-")
    if arch_low == "muse-glimmer":
        # Muse-Glimmer-1.5-30B: 13 full layers + 39 SWA layers, n_head_q=32, head_dim=128
        per_layer = float(4 * t * 32 * 128)
        return per_layer * 13.0, per_layer * 39.0
    if arch_low == "nemotron-h-moe":
        return float(4 * t * 32 * 128 * 6), 0.0
    if arch_low == "nemochonk":
        return float(4 * t * 32 * 128 * 13), 0.0
    return float(4 * t * 32 * 128 * 32), 0.0


def evaluate_long_ctx_decode_scaling(
    curve: Sequence[Dict[str, Any]],
    calibrated_read_gbps: float,
    kv_bytes_per_tok: float,
    swa_ramp_bytes_per_tok: float = 0.0,
    peak_wmma_tflops: float = 0.0,
    attn_flops_per_kv_tok: float = 0.0,
    swa_ramp_flops_per_kv_tok: float = 0.0,
) -> Dict[str, Any]:
    """Evaluate Phase 4B long-context decode scaling against combined KV-BW + WMMA compute physics."""
    measured = [e for e in curve if not e.get("skipped")]
    failed_reqs = [e for e in measured if not e.get("ok")]
    ok_entries = [e for e in measured if e.get("ok") and float(e.get("step_p50_ms") or 0.0) > 0.0]

    if len(ok_entries) < 2:
        passed = (len(failed_reqs) == 0) and (len(measured) < 2)
        return {
            "pass": passed,
            "passed": passed,
            "base_kv_tokens": ok_entries[0]["kv_tokens"] if ok_entries else None,
            "high_kv_tokens": None,
            "base_step_p50_ms": ok_entries[0]["step_p50_ms"] if ok_entries else None,
            "high_step_p50_ms": None,
            "delta_ms": None,
            "kv_bytes_read_at_len": 0,
            "physical_kv_read_ms": 0.0,
            "physical_attn_compute_ms": 0.0,
            "physical_floor_ms": 0.0,
            "limit_ms": 1.5,
            "detail": (
                f"Only {len(ok_entries)} valid long-ctx decode depths measured (failed={len(failed_reqs)})"
            ),
        }

    ok_sorted = sorted(ok_entries, key=lambda x: int(x.get("target_kv_tokens") or x.get("kv_tokens") or 0))
    base_entry = ok_sorted[0]
    # Prefer 32K point if measured, otherwise highest measured depth (>= 16K or highest available)
    high_entry = ok_sorted[-1]
    for e in ok_sorted:
        if int(e.get("target_kv_tokens") or 0) == 32768:
            high_entry = e
            break

    base_kv = int(base_entry.get("kv_tokens") or base_entry.get("target_kv_tokens") or 512)
    high_kv = int(high_entry.get("kv_tokens") or high_entry.get("target_kv_tokens") or 32768)
    base_ms = float(base_entry["step_p50_ms"])
    high_ms = float(high_entry["step_p50_ms"])
    delta_ms = high_ms - base_ms

    delta_full_toks = max(0, high_kv - base_kv)
    swa_ramp_toks = max(0, min(high_kv, 4096) - min(base_kv, 4096)) if swa_ramp_bytes_per_tok > 0.0 else 0
    kv_bytes_read = int(round(delta_full_toks * kv_bytes_per_tok + swa_ramp_toks * swa_ramp_bytes_per_tok))
    eff_bw_gbps = max(1.0, float(calibrated_read_gbps))
    physical_kv_read_ms = (kv_bytes_read / (eff_bw_gbps * 1e9)) * 1000.0

    # CAT5-B2(c): Account for BOTH KV memory bandwidth AND attention WMMA compute FLOPs!
    delta_attn_flops = 0.0
    physical_attn_compute_ms = 0.0
    if peak_wmma_tflops > 0.0 and attn_flops_per_kv_tok > 0.0:
        swa_flop_toks = max(0, min(high_kv, 2048) - min(base_kv, 2048)) if swa_ramp_flops_per_kv_tok > 0.0 else 0
        delta_attn_flops = delta_full_toks * attn_flops_per_kv_tok + swa_flop_toks * swa_ramp_flops_per_kv_tok
        physical_attn_compute_ms = (delta_attn_flops / (float(peak_wmma_tflops) * 1e12)) * 1000.0

    physical_floor_ms = physical_kv_read_ms + physical_attn_compute_ms
    limit_ms = max(1.5, 2.5 * physical_kv_read_ms, 1.75 * physical_floor_ms)
    passed = (len(failed_reqs) == 0) and (delta_ms <= limit_ms + 1e-9)

    comp_note = (
        f" + attn_compute={physical_attn_compute_ms:.3f} ms @ {peak_wmma_tflops:.1f} TFLOPS"
        if physical_attn_compute_ms > 0.0
        else ""
    )
    detail = (
        f"kv {base_kv}->{high_kv} tok: step_p50 {base_ms:.2f}->{high_ms:.2f} ms "
        f"(delta={delta_ms:+.2f} ms vs limit <= {limit_ms:.2f} ms; "
        f"phys_kv_read={physical_kv_read_ms:.3f} ms for {kv_bytes_read / (1024.0 * 1024.0):.1f} MiB "
        f"@ {eff_bw_gbps:.1f} GB/s{comp_note})"
    )
    if failed_reqs:
        detail += f"; {len(failed_reqs)} depth request(s) failed"

    return {
        "pass": passed,
        "passed": passed,
        "base_kv_tokens": base_kv,
        "high_kv_tokens": high_kv,
        "base_step_p50_ms": round(base_ms, 4),
        "high_step_p50_ms": round(high_ms, 4),
        "delta_ms": round(delta_ms, 4),
        "kv_bytes_read_at_len": kv_bytes_read,
        "physical_kv_read_ms": round(physical_kv_read_ms, 4),
        "physical_attn_compute_ms": round(physical_attn_compute_ms, 4),
        "physical_floor_ms": round(physical_floor_ms, 4),
        "limit_ms": round(limit_ms, 4),
        "detail": detail,
    }


def evaluate_phase4c_telemetry(
    snapshot: Dict[str, Any],
    requests_rows: Optional[Sequence[Dict[str, Any]]],
    summary_doc: Optional[Dict[str, Any]],
    expected_completed_requests: int,
    cold_prefill_peak_tps: float,
    strict_hardening: bool = False,
) -> Dict[str, Any]:
    """Evaluate Phase 4C 5 live semantic telemetry invariants (pure & unit-testable)."""
    has_snap_rich = isinstance(snapshot, dict) and any(
        k in snapshot for k in ("history", "metrics", "last")
    )
    endpoints_available = (requests_rows is not None) or (summary_doc is not None) or has_snap_rich

    if not endpoints_available:
        if strict_hardening:
            return {
                "skipped": False,
                "endpoints_available": False,
                "pass": False,
                "passed": False,
                "requests_expected": min(50, max(0, int(expected_completed_requests))),
                "requests_observed": 0,
                "cold_prefill_peak_tps": round(cold_prefill_peak_tps, 2),
                "invariants": {},
                "detail": "FAIL (--strict-hardening): /api/requests, /api/summary, and /api/snapshot?history=1 unavailable",
            }
        return {
            "skipped": True,
            "endpoints_available": False,
            "pass": True,
            "passed": True,
            "requests_expected": min(50, max(0, int(expected_completed_requests))),
            "requests_observed": 0,
            "cold_prefill_peak_tps": round(cold_prefill_peak_tps, 2),
            "invariants": {},
            "detail": "skipped (server does not expose /api/requests or /api/snapshot?history=1)",
        }

    rows: List[Dict[str, Any]] = [r for r in (requests_rows or []) if isinstance(r, dict)]
    invariants: Dict[str, Dict[str, Any]] = {}

    # 1. 0.0 <= draft_acceptance <= 1.0 strictly across snapshot.metrics.spec, snapshot.last, summary, and every row
    acc_violations: List[str] = []
    acc_checked = 0

    def _check_acc(label: str, raw_val: Any) -> None:
        nonlocal acc_checked
        if raw_val is None:
            return
        acc_checked += 1
        fv = _finite_float(raw_val)
        if fv is None or fv < 0.0 or fv > 1.0:
            acc_violations.append(f"{label}={raw_val!r} (required 0.0 <= v <= 1.0)")

    metrics_blk = snapshot.get("metrics") if isinstance(snapshot.get("metrics"), dict) else {}
    spec_blk = metrics_blk.get("spec") if isinstance(metrics_blk.get("spec"), dict) else {}
    _check_acc("metrics.spec.acceptance", spec_blk.get("acceptance"))

    last_blk = snapshot.get("last") if isinstance(snapshot.get("last"), dict) else {}
    _check_acc("last.draft_acceptance", last_blk.get("draft_acceptance"))

    if isinstance(summary_doc, dict):
        for skey in ("since_restart", "all"):
            sub = summary_doc.get(skey)
            if isinstance(sub, dict):
                _check_acc(f"summary.{skey}.draft_acceptance", sub.get("draft_acceptance"))

    for idx, r in enumerate(rows):
        _check_acc(f"requests[{idx}].draft_acceptance", r.get("draft_acceptance"))

    invariants["draft_acceptance_bounds"] = {
        "pass": len(acc_violations) == 0,
        "passed": len(acc_violations) == 0,
        "checked_values": acc_checked,
        "violations": acc_violations,
        "detail": (
            f"PASS ({acc_checked} draft_acceptance values strictly in [0.0, 1.0])"
            if not acc_violations
            else f"FAIL: {'; '.join(acc_violations[:5])}"
        ),
    }

    # 2. draft_mean_len >= 1.0 whenever draft_steps > 0
    ml_violations: List[str] = []
    ml_checked = 0

    def _check_mean_len(label: str, steps_raw: Any, ml_raw: Any) -> None:
        nonlocal ml_checked
        st_f = _finite_float(steps_raw)
        if st_f is None or st_f <= 0.0:
            return
        ml_checked += 1
        ml_f = _finite_float(ml_raw)
        if ml_f is None or ml_f < 1.0:
            ml_violations.append(f"{label}: draft_steps={int(st_f)} but draft_mean_len={ml_raw!r} (required >= 1.0)")

    _check_mean_len("metrics.spec", spec_blk.get("steps"), spec_blk.get("mean_len"))
    _check_mean_len("last", last_blk.get("draft_steps"), last_blk.get("draft_mean_len"))
    for idx, r in enumerate(rows):
        _check_mean_len(f"requests[{idx}]", r.get("draft_steps"), r.get("draft_mean_len"))

    invariants["draft_mean_len_valid"] = {
        "pass": len(ml_violations) == 0,
        "passed": len(ml_violations) == 0,
        "checked_entries": ml_checked,
        "violations": ml_violations,
        "detail": (
            f"PASS ({ml_checked} entries with draft_steps > 0 have draft_mean_len >= 1.0)"
            if not ml_violations
            else f"FAIL: {'; '.join(ml_violations[:5])}"
        ),
    }

    # 3. max(history.prefill) > 0.0 AND (last.prefill_tps > 0.0 OR >= 1 request row has prefill_tps > 0.0)
    hist_blk = snapshot.get("history") if isinstance(snapshot.get("history"), dict) else {}
    hist_pf_raw = hist_blk.get("prefill")
    hist_pf_vals: List[float] = []
    if isinstance(hist_pf_raw, list):
        for x in hist_pf_raw:
            fx = _finite_float(x)
            if fx is not None:
                hist_pf_vals.append(fx)
    hist_pf_max = max(hist_pf_vals) if hist_pf_vals else 0.0
    last_pf = _finite_float(last_blk.get("prefill_tps"))
    row_pf_pos = sum(
        1 for r in rows if (_finite_float(r.get("prefill_tps")) or 0.0) > 0.0
    )
    pf_hist_ok = (len(hist_pf_vals) > 0 and hist_pf_max > 0.0) and (
        ((last_pf is not None) and last_pf > 0.0) or (row_pf_pos > 0)
    )
    invariants["prefill_history_alive"] = {
        "pass": pf_hist_ok,
        "passed": pf_hist_ok,
        "history_prefill_len": len(hist_pf_vals),
        "history_prefill_max": round(hist_pf_max, 2),
        "last_prefill_tps": last_pf,
        "requests_with_positive_prefill_tps": row_pf_pos,
        "detail": (
            f"PASS (max(history.prefill)={hist_pf_max:.1f}, last.prefill_tps={last_pf}, "
            f"rows_with_prefill_tps={row_pf_pos})"
            if pf_hist_ok
            else f"FAIL (history.prefill len={len(hist_pf_vals)} max={hist_pf_max:.1f}, "
            f"last.prefill_tps={last_pf}, rows_with_prefill_tps={row_pf_pos})"
        ),
    }

    # 4. Honest uncached prefill speed on warm cached turns (reused > 2000, 0 < prompt_n < 400)
    eff_cold_peak = float(cold_prefill_peak_tps)
    if eff_cold_peak <= 0.0:
        cold_row_pfs = [
            float(_finite_float(r.get("prefill_tps")) or 0.0)
            for r in rows
            if int(_finite_float(r.get("reused")) or 0) == 0
            and int(_finite_float(r.get("prompt_n")) or 0) >= 64
            and (_finite_float(r.get("prefill_tps")) or 0.0) > 0.0
        ]
        if cold_row_pfs:
            eff_cold_peak = max(cold_row_pfs)

    warm_pf_cap = eff_cold_peak * 1.5 if eff_cold_peak > 0.0 else 0.0
    warm_checked = 0
    warm_max_tps = 0.0
    warm_violations: List[str] = []
    for idx, r in enumerate(rows):
        reused = int(_finite_float(r.get("reused")) or 0)
        prompt_n = int(_finite_float(r.get("prompt_n")) or 0)
        prompt_tot = int(_finite_float(r.get("prompt_total")) or 0)
        pf_tps = _finite_float(r.get("prefill_tps"))
        if reused > 2000:
            uncached_expected = max(0, prompt_tot - reused) if prompt_tot > 0 else prompt_n
            if prompt_tot > 0 and prompt_n > (uncached_expected + 32):
                warm_violations.append(
                    f"requests[{idx}]: prompt_n={prompt_n} exceeds uncached (prompt_total={prompt_tot} - reused={reused}) + 32"
                )
            if (0 < prompt_n < 400) or (prompt_tot > 0 and 0 < uncached_expected < 400):
                warm_checked += 1
                if pf_tps is not None:
                    warm_max_tps = max(warm_max_tps, pf_tps)
                    if warm_pf_cap > 0.0 and pf_tps > warm_pf_cap + 1e-6:
                        warm_violations.append(
                            f"requests[{idx}]: reused={reused}, prompt_n={prompt_n}, "
                            f"prefill_tps={pf_tps:.1f} > 1.5x cold_peak ({warm_pf_cap:.1f})"
                        )

    invariants["honest_uncached_prefill_speed"] = {
        "pass": len(warm_violations) == 0,
        "passed": len(warm_violations) == 0,
        "warm_rows_checked": warm_checked,
        "max_warm_prefill_tps": round(warm_max_tps, 2),
        "cold_prefill_peak_tps": round(eff_cold_peak, 2),
        "max_allowed_warm_prefill_tps": round(warm_pf_cap, 2),
        "violations": warm_violations,
        "detail": (
            f"PASS ({warm_checked} warm rows checked, max_warm_pf={warm_max_tps:.1f} <= cap {warm_pf_cap:.1f} t/s)"
            if not warm_violations
            else f"FAIL: {'; '.join(warm_violations[:5])}"
        ),
    }

    # 5. Request log completeness: len(/api/requests) >= min(50, N_completed) with non-null fields
    expected_rows = min(50, max(0, int(expected_completed_requests)))
    log_violations: List[str] = []
    if requests_rows is None:
        log_violations.append("/api/requests?limit=50 unavailable")
    else:
        if len(rows) < expected_rows:
            log_violations.append(f"len(/api/requests)={len(rows)} < expected {expected_rows}")
        for idx, r in enumerate(rows):
            ts = _finite_float(r.get("t_start"))
            te = _finite_float(r.get("t_end"))
            if ts is None or te is None or te < ts:
                log_violations.append(f"requests[{idx}]: invalid t_start={r.get('t_start')!r}, t_end={r.get('t_end')!r}")
            gen_n = _finite_float(r.get("gen_n"))
            if (gen_n is None or gen_n > 1.0) and _finite_float(r.get("decode_tps")) is None:
                log_violations.append(f"requests[{idx}]: null decode_tps (gen_n={r.get('gen_n')!r})")
            prompt_n = _finite_float(r.get("prompt_n"))
            if prompt_n is not None and prompt_n > 0.0 and _finite_float(r.get("prefill_tps")) is None:
                log_violations.append(f"requests[{idx}]: null prefill_tps with prompt_n={int(prompt_n)}")

    invariants["request_log_completeness"] = {
        "pass": len(log_violations) == 0,
        "passed": len(log_violations) == 0,
        "expected_rows": expected_rows,
        "observed_rows": len(rows),
        "violations": log_violations,
        "detail": (
            f"PASS ({len(rows)} rows >= expected {expected_rows}, all fields valid)"
            if not log_violations
            else f"FAIL: {'; '.join(log_violations[:5])}"
        ),
    }

    all_passed = all(bool(inv["pass"]) for inv in invariants.values())
    failed_names = [k for k, inv in invariants.items() if not inv["pass"]]
    return {
        "skipped": False,
        "endpoints_available": True,
        "pass": all_passed,
        "passed": all_passed,
        "requests_expected": expected_rows,
        "requests_observed": len(rows),
        "cold_prefill_peak_tps": round(eff_cold_peak, 2),
        "invariants": invariants,
        "detail": (
            f"PASS (all {len(invariants)} live semantic telemetry invariants passed)"
            if all_passed
            else f"FAIL ({len(failed_names)}/{len(invariants)} failed: {', '.join(failed_names)})"
        ),
    }


def _resolve_model_args(
    model_arg: str,
    model_path_arg: Optional[pathlib.Path],
) -> Tuple[Optional[str], Optional[pathlib.Path]]:
    """Disambiguate --model (OpenAI model ID vs GGUF path) and --model-path cleanly."""
    raw = model_arg.strip()
    if model_path_arg is not None:
        # Explicit --model-path always wins for dry-run GGUF; keep --model as ID override unless identical path
        if raw and (raw == str(model_path_arg) or raw.lower().endswith(".gguf")):
            return None, model_path_arg
        return (raw or None), model_path_arg

    if not raw:
        return None, None

    looks_like_path = (
        raw.lower().endswith(".gguf")
        or ("/" in raw)
        or ("\\" in raw)
        or pathlib.Path(raw).is_file()
    )
    if looks_like_path:
        return None, pathlib.Path(raw)
    return raw, None


def _parse_json_from_stdout(stdout_text: str) -> Dict[str, Any]:
    """Parse JSON object from subprocess stdout, tolerating any leading log lines."""
    txt = stdout_text.strip()
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    idx = txt.find("{")
    if idx >= 0:
        obj = json.loads(txt[idx:])
        if isinstance(obj, dict):
            return obj
    raise ValueError("subprocess output did not contain a valid JSON object")


# ---------------------------------------------------------------------------
# Phase Runners
# ---------------------------------------------------------------------------


def run_phase0_preflight(
    client: HttpClient,
    model_override: Optional[str],
    server_exe: Optional[pathlib.Path],
    model_path: Optional[pathlib.Path],
    draft_path: Optional[pathlib.Path],
    mmproj_path: Optional[pathlib.Path] = None,
    dry_run_json_path: Optional[pathlib.Path] = None,
    skip_phase0: bool = False,
    max_ctx_override: int = 0,
    kv_k_override: str = "",
    kv_v_override: str = "",
    tp_override: int = 0,
    cache_ram_override: Optional[int] = None,
    cache_disk_override: Optional[int] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """Phase 0: /health, /v1/models, /api/snapshot + live Autopilot VRAM drift check."""
    t0 = time.perf_counter()
    errors: List[str] = []

    h_st, health, h_err = client.get_json("/health", timeout=10.0)
    if h_st != 200 or not isinstance(health, dict):
        errors.append(f"GET /health failed (status={h_st}): {h_err}")
        health = {}
    elif health.get("model_loaded") is False:
        errors.append("GET /health reports model_loaded=false")

    m_st, models_doc, m_err = client.get_json("/v1/models", timeout=10.0)
    discovered_model = ""
    max_model_len = 0
    if m_st == 200 and isinstance(models_doc, dict):
        mdata = models_doc.get("data", [])
        if isinstance(mdata, list) and mdata and isinstance(mdata[0], dict):
            discovered_model = str(mdata[0].get("id") or "")
            if mdata[0].get("max_model_len"):
                max_model_len = int(mdata[0]["max_model_len"])
            elif isinstance(mdata[0].get("meta"), dict) and mdata[0]["meta"].get("context_length"):
                max_model_len = int(mdata[0]["meta"]["context_length"])
    else:
        errors.append(f"GET /v1/models failed (status={m_st}): {m_err}")

    s_st, snapshot, _ = client.get_json("/api/snapshot", timeout=10.0)
    snapshot_available = s_st == 200 and isinstance(snapshot, dict)
    if not snapshot_available:
        snapshot = {}

    if max_model_len <= 0:
        srv_blk = snapshot.get("server") if isinstance(snapshot.get("server"), dict) else {}
        ctx_blk = snapshot.get("context") if isinstance(snapshot.get("context"), dict) else {}
        if srv_blk.get("n_ctx"):
            max_model_len = int(srv_blk["n_ctx"])
        elif ctx_blk.get("n_ctx"):
            max_model_len = int(ctx_blk["n_ctx"])

    model_id = model_override or discovered_model or str(snapshot.get("model") or health.get("model") or "default")
    arch = str(snapshot.get("arch") or health.get("arch") or "unknown")
    world_size = int(snapshot.get("world_size") or health.get("world_size") or 1)
    slots_list = snapshot.get("slots") if isinstance(snapshot.get("slots"), list) else []
    srv_blk_p = snapshot.get("server") if isinstance(snapshot.get("server"), dict) else {}
    slot_count = (
        len(slots_list)
        if slots_list
        else int(
            srv_blk_p.get("n_parallel")
            or snapshot.get("parallel")
            or snapshot.get("max_parallel_slots")
            or health.get("parallel")
            or health.get("n_parallel")
            or 1
        )
    )
    slot_count = max(1, slot_count)
    active_draft_n_max = int(snapshot.get("active_draft_n_max") or 0)
    kv_blocks_total = int(snapshot.get("kv_blocks_total") or 0)
    vram_used_bytes = int(snapshot.get("vram_used_bytes") or 0)

    # Optional binary SHA-256 + --valinor-auto-dry-run --json --ignore-busy / --dry-run-json drift check
    server_binary: Optional[Dict[str, Any]] = None
    dry_run_plan: Optional[Dict[str, Any]] = None
    autopilot_consistency: Dict[str, Any] = {
        "checked": False,
        "passed": True,
        "mismatches": [],
        "warnings": [],
    }
    phase0_drift: Dict[str, Any] = {
        "skipped": True,
        "reason": "--skip-phase0" if skip_phase0 else "no --server-bin/--model or --dry-run-json provided",
        "pass": True,
        "passed": True,
    }

    if server_exe is not None and not skip_phase0:
        if not server_exe.is_file():
            errors.append(f"--server-exe/--server-bin not found: {server_exe}")
        else:
            st_stat = server_exe.stat()
            server_binary = {
                "path": str(server_exe.resolve()),
                "sha256": sha256_file(server_exe),
                "size_bytes": int(st_stat.st_size),
                "mtime_utc": datetime.datetime.fromtimestamp(
                    st_stat.st_mtime, tz=datetime.timezone.utc
                ).isoformat(),
            }

    if not skip_phase0:
        if dry_run_json_path is not None:
            if not dry_run_json_path.is_file():
                msg = f"--dry-run-json file not found: {dry_run_json_path}"
                autopilot_consistency["checked"] = True
                autopilot_consistency["passed"] = False
                autopilot_consistency["mismatches"].append(msg)
                phase0_drift = {"skipped": False, "pass": False, "passed": False, "detail": msg}
                errors.append(msg)
            else:
                try:
                    dry_run_plan = json.loads(dry_run_json_path.read_text(encoding="utf-8"))
                    if not isinstance(dry_run_plan, dict):
                        raise ValueError("dry-run JSON root is not an object")
                except Exception as exc:
                    msg = f"failed parsing --dry-run-json ({dry_run_json_path}): {exc}"
                    autopilot_consistency["checked"] = True
                    autopilot_consistency["passed"] = False
                    autopilot_consistency["mismatches"].append(msg)
                    phase0_drift = {"skipped": False, "pass": False, "passed": False, "detail": msg}
                    errors.append(msg)
        elif server_exe is not None and server_exe.is_file() and model_path is not None:
            # F-AUTO-03: Forward live topology (--tp), context (-c), KV dtypes, mmproj,
            # drafter, and cache flags so Phase 0 dry-run matches the live server 1:1!
            cmd = [str(server_exe), "--valinor-auto-dry-run", "--json", "--ignore-busy", "--monitor-data-dir", "none", "-m", str(model_path)]
            if draft_path is not None:
                cmd.extend(["-md", str(draft_path)])
            if mmproj_path is not None:
                cmd.extend(["--mmproj", str(mmproj_path)])
            eff_tp = int(tp_override) if int(tp_override or 0) > 0 else int(world_size or 0)
            if eff_tp > 0:
                cmd.extend(["--tp", str(eff_tp)])
            eff_ctx_flag = int(max_ctx_override) if int(max_ctx_override or 0) > 0 else int(max_model_len or 0)
            if eff_ctx_flag > 0:
                cmd.extend(["-c", str(eff_ctx_flag)])
            if slot_count > 1:
                cmd.extend(["--parallel", str(slot_count)])
            if kv_k_override:
                cmd.extend(["--kv-k", kv_k_override])
            if kv_v_override:
                cmd.extend(["--kv-v", kv_v_override])
            if cache_ram_override is not None:
                if cache_ram_override <= 0:
                    cmd.append("--no-cache-ram")
                else:
                    cmd.extend(["--cache-ram", str(cache_ram_override)])
            if cache_disk_override is not None:
                if cache_disk_override <= 0:
                    cmd.append("--no-cache-disk")
                else:
                    cmd.extend(["--cache-disk", str(cache_disk_override)])
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20.0, check=False)
                if proc.returncode != 0 and ("--ignore-busy" in (proc.stderr or "") or "--monitor-data-dir" in (proc.stderr or "")):
                    # Fallback for older binaries lacking --ignore-busy or --monitor-data-dir
                    cmd_fallback: List[str] = []
                    skip_next = False
                    for tok in cmd:
                        if skip_next:
                            skip_next = False
                            continue
                        if tok == "--ignore-busy":
                            continue
                        if tok == "--monitor-data-dir":
                            skip_next = True
                            continue
                        cmd_fallback.append(tok)
                    proc = subprocess.run(cmd_fallback, capture_output=True, text=True, timeout=20.0, check=False)
                if proc.returncode != 0:
                    autopilot_consistency["checked"] = True
                    autopilot_consistency["passed"] = False
                    msg = f"--valinor-auto-dry-run exited {proc.returncode}: {proc.stderr.strip()[:200]}"
                    autopilot_consistency["mismatches"].append(msg)
                    phase0_drift = {"skipped": False, "pass": False, "passed": False, "detail": msg}
                    errors.append(msg)
                else:
                    dry_run_plan = _parse_json_from_stdout(proc.stdout)
            except Exception as exc:
                autopilot_consistency["checked"] = True
                autopilot_consistency["passed"] = False
                msg = f"failed running --valinor-auto-dry-run --json: {exc}"
                autopilot_consistency["mismatches"].append(msg)
                phase0_drift = {"skipped": False, "pass": False, "passed": False, "detail": msg}
                errors.append(msg)

        if isinstance(dry_run_plan, dict):
            autopilot_consistency["checked"] = True
            if dry_run_plan.get("supported") is False:
                rej = str(dry_run_plan.get("reject_reason") or "")
                rej_low = rej.lower()
                if "currently busy" in rej_low or "insufficient free vram" in rej_low:
                    autopilot_consistency["skipped_busy_gpu"] = True
                    autopilot_consistency["warnings"].append(
                        f"autopilot dry-run skipped consistency check because live server occupies GPU: {rej}"
                    )
                    phase0_drift = {
                        "skipped": True,
                        "reason": f"busy GPU rejected dry-run: {rej}",
                        "pass": True,
                        "passed": True,
                    }
                else:
                    msg = f"autopilot dry-run unsupported: {rej}"
                    autopilot_consistency["passed"] = False
                    autopilot_consistency["mismatches"].append(msg)
                    phase0_drift = evaluate_autopilot_vram_drift(dry_run_plan, snapshot)
                    errors.append(msg)
            else:
                dr_ws = int(dry_run_plan.get("world_size") or 0)
                if dr_ws > 0 and world_size > 0 and dr_ws != world_size:
                    msg = f"world_size mismatch: live={world_size} vs autopilot_dry_run={dr_ws}"
                    autopilot_consistency["passed"] = False
                    autopilot_consistency["mismatches"].append(msg)
                    errors.append(msg)
                dr_ctx = int(dry_run_plan.get("n_ctx") or 0)
                if dr_ctx > 0 and max_model_len > 0 and dr_ctx != max_model_len:
                    autopilot_consistency["warnings"].append(
                        f"n_ctx differs (explicit override?): live={max_model_len} vs autopilot_dry_run={dr_ctx}"
                    )
                phase0_drift = evaluate_autopilot_vram_drift(dry_run_plan, snapshot)
                if not phase0_drift["pass"]:
                    autopilot_consistency["passed"] = False
                    autopilot_consistency["mismatches"].append(phase0_drift["detail"])
                    errors.append(f"Phase 0 Autopilot VRAM drift failed: {phase0_drift['detail']}")

    elapsed_s = round(time.perf_counter() - t0, 3)
    phase0 = {
        "elapsed_s": elapsed_s,
        "health": health,
        "models_status": m_st,
        "snapshot_available": snapshot_available,
        "snapshot": snapshot,
        "model": model_id,
        "arch": arch,
        "world_size": world_size,
        "max_model_len": max_model_len,
        "slot_count": slot_count,
        "active_draft_n_max": active_draft_n_max,
        "kv_blocks_total": kv_blocks_total,
        "vram_used_bytes": vram_used_bytes,
        "server_binary": server_binary,
        "autopilot_dry_run": dry_run_plan,
        "autopilot_consistency": autopilot_consistency,
        "autopilot_drift": phase0_drift,
    }
    return phase0, phase0_drift, errors


def _make_cold_chat_payload(
    model: str,
    nonce: str,
    user_text: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    reasoning_effort: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "user", "content": f"[{nonce[:8]}] {user_text}"},
        ],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "seed": int(seed),
        "stream": True,
        "cache_prompt": False,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    return payload


def _run_multiturn_chat_pass(
    client: HttpClient,
    model: str,
    cat: str,
    pid: str,
    p_idx: int,
    turns: Sequence[str],
    max_tokens: int,
    temperature: float,
    seed: int,
    burst_threshold_ms: float,
    reasoning_effort: Optional[str] = None,
) -> Tuple[Dict[str, Any], int, List[str]]:
    """Execute a sequential multi-turn dialogue (Turn 1 cold nonce, Turns 2..N warm prefix reuse)."""
    # Isolate Pass 1+ from any residual in-VRAM KV blocks or immutable pre-system template preamble
    # left by earlier passes (best-effort POST /dev/reconfigure {"clear_kv": true}; gracefully
    # tolerates HTTP 403/404 when targeting an external server without --enable-dev-reconfigure).
    kv_clear_attempted = False
    kv_clear_http_status: Optional[int] = None
    kv_clear_ok = False
    if p_idx >= 1:
        post_json_fn = getattr(client, "post_json", None)
        if callable(post_json_fn):
            kv_clear_attempted = True
            rc_st, _rc_body, _rc_err = post_json_fn(
                "/dev/reconfigure",
                {"clear_kv": True},
                timeout=10.0,
            )
            kv_clear_http_status = int(rc_st)
            kv_clear_ok = (kv_clear_http_status == 200)

    nonce = make_nonce()
    # Prepend a pass-unique system prompt so chat templates that inject a long default system
    # header when no system message is present (e.g. Muse ATEM) never cross-hit Pass 1's KV prefix
    # on Pass 2 Turn 1 cold-cache verification.
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": f"Session {nonce[:8]}: concise, accurate technical assistant."}
    ]
    turn_recs: List[Dict[str, Any]] = []
    pass_errors: List[str] = []
    cold_cache_violations = 0

    for turn_idx, user_text in enumerate(turns):
        user_content = f"[{nonce[:8]}] {user_text}" if turn_idx == 0 else user_text
        messages.append({"role": "user", "content": user_content})
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [dict(m) for m in messages],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "seed": int(seed + p_idx * 16 + turn_idx),
            "stream": True,
            "cache_prompt": True,
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        t_rec = client.post_chat_stream(payload, burst_threshold_ms=burst_threshold_ms, include_text=True)
        content_txt = str(t_rec.pop("content_text", "") or "")
        _reasoning_txt = str(t_rec.pop("reasoning_text", "") or "")
        commentary_txt = str(t_rec.pop("commentary_text", "") or "")
        t_rec["turn"] = turn_idx + 1
        t_rec["user_words"] = len(user_text.split())
        turn_recs.append(t_rec)

        if not t_rec["ok"]:
            pass_errors.append(f"Phase 1 {cat}[{p_idx}] turn {turn_idx + 1} failed: {t_rec.get('error')}")
            break

        # Turn 1 must be strictly cold (cached_tokens == 0) on EVERY pass (p_idx >= 0), matching
        # check_roofline_gate.py's zero-tolerance cold_cache_hygiene audit. Turns 2..N expect warm
        # KV prefix reuse within the pass.
        if turn_idx == 0:
            t1_cached = int(t_rec.get("cached_tokens") or 0)
            max_allowed_preamble = 0
            if t1_cached > max_allowed_preamble:
                cold_cache_violations += 1
                reconf_hint = ""
                if p_idx >= 1 and kv_clear_attempted and not kv_clear_ok:
                    reconf_hint = (
                        f" (POST /dev/reconfigure clear_kv returned HTTP {kv_clear_http_status}; "
                        "start valinor-server with --enable-dev-reconfigure for cross-pass KV isolation)"
                    )
                pass_errors.append(
                    f"Phase 1 cold-cache violation in {cat}[{p_idx}] turn 1: "
                    f"cached_tokens={t1_cached} > {max_allowed_preamble}{reconf_hint}"
                )

        reply_clean = content_txt.strip()
        if not reply_clean:
            reply_clean = commentary_txt.strip() or "Understood."
        messages.append({"role": "assistant", "content": reply_clean})

    ok_turns = [t for t in turn_recs if t["ok"]]
    all_ok = (len(ok_turns) == len(turns)) and (len(ok_turns) > 0)
    t1 = turn_recs[0] if turn_recs else {}
    warm_turns = ok_turns[1:]

    cold_ttft_ms = float(t1.get("ttft_ms") or 0.0)
    cold_cached = int(t1.get("cached_tokens") or 0)
    cold_ptok = int(t1.get("prompt_tokens") or 0)
    cold_cli_pp = float(t1.get("client_pp_tps") or 0.0)
    cold_srv_pp = t1.get("server_pp_tps")
    cold_pp = float(t1.get("pp_tps") or 0.0)

    warm_ttfts_ms = [float(t["ttft_ms"]) for t in warm_turns]
    warm_cached_tokens = [int(t.get("cached_tokens") or 0) for t in warm_turns]
    warm_ttft_p50_ms = round(statistics.median(warm_ttfts_ms), 4) if warm_ttfts_ms else None

    total_ctok = sum(int(t.get("completion_tokens") or 0) for t in ok_turns)
    total_ptok = sum(int(t.get("prompt_tokens") or 0) for t in ok_turns)
    total_wall_ms = round(sum(float(t.get("wall_ms") or 0.0) for t in turn_recs), 4)
    total_content_chars = sum(int(t.get("content_chars") or 0) for t in ok_turns)
    total_reasoning_chars = sum(int(t.get("reasoning_chars") or 0) for t in ok_turns)
    total_commentary_chars = sum(int(t.get("commentary_chars") or 0) for t in ok_turns)
    finish_reasons = [t.get("finish_reason") for t in ok_turns]

    agg_raw_gaps: List[float] = []
    agg_collapsed_gaps: List[float] = []
    agg_num_updates = 0
    agg_decode_span_s = 0.0
    agg_decode_tokens = 0
    for t in ok_turns:
        t_raw = [float(g) for g in t.get("update_gaps_ms", [])]
        t_col = [float(g) for g in t.get("collapsed_gaps_ms", [])]
        agg_raw_gaps.extend(t_raw)
        agg_collapsed_gaps.extend(t_col)
        agg_num_updates += int(t.get("num_collapsed_updates") or 0)
        t_ctok = int(t.get("completion_tokens") or 0)
        t_span_s = sum(t_raw) / 1000.0
        if t_ctok > 1 and t_span_s > 0.0:
            agg_decode_tokens += t_ctok - 1
            agg_decode_span_s += t_span_s

    if agg_decode_tokens > 0 and agg_decode_span_s > 0.0:
        agg_decode_tps = agg_decode_tokens / agg_decode_span_s
    elif total_ctok > 0 and total_wall_ms > 0.0:
        agg_decode_tps = total_ctok / (total_wall_ms / 1000.0)
    else:
        agg_decode_tps = 0.0

    gap_basis = agg_collapsed_gaps if agg_collapsed_gaps else agg_raw_gaps
    agg_p50 = percentile(gap_basis, 50.0) if gap_basis else 0.0
    agg_p99 = percentile(gap_basis, 99.0) if gap_basis else 0.0
    agg_tpu = (total_ctok / agg_num_updates) if (total_ctok > 0 and agg_num_updates > 0) else 0.0
    agg_total_tps = (total_ctok / (total_wall_ms / 1000.0)) if (total_ctok > 0 and total_wall_ms > 0.0) else 0.0

    compact_turns = [
        {
            "turn": t["turn"],
            "user_words": t.get("user_words", 0),
            "ok": bool(t["ok"]),
            "http_status": int(t.get("http_status") or 0),
            "error": t.get("error"),
            "prompt_tokens": int(t.get("prompt_tokens") or 0),
            "cached_tokens": int(t.get("cached_tokens") or 0),
            "completion_tokens": int(t.get("completion_tokens") or 0),
            "ttft_ms": float(t.get("ttft_ms") or 0.0),
            "wall_ms": float(t.get("wall_ms") or 0.0),
            "decode_tps": float(t.get("decode_tps") or 0.0),
            "update_p50_ms": float(t.get("update_p50_ms") or 0.0),
            "update_p99_ms": float(t.get("update_p99_ms") or 0.0),
            "tokens_per_update": float(t.get("tokens_per_update") or 0.0),
            "num_collapsed_updates": int(t.get("num_collapsed_updates") or 0),
            "update_gaps_ms": list(t.get("update_gaps_ms", [])),
            "collapsed_gaps_ms": list(t.get("collapsed_gaps_ms", [])),
            "content_chars": int(t.get("content_chars") or 0),
            "reasoning_chars": int(t.get("reasoning_chars") or 0),
            "commentary_chars": int(t.get("commentary_chars") or 0),
            "finish_reason": t.get("finish_reason"),
        }
        for t in turn_recs
    ]

    combined: Dict[str, Any] = {
        "ok": all_ok,
        "http_status": int(turn_recs[-1].get("http_status") or 0) if turn_recs else 0,
        "error": next((t.get("error") for t in turn_recs if not t.get("ok")), None),
        "category": cat,
        "prompt_id": f"{pid}-p{p_idx}",
        "nonce": nonce,
        "multi_turn": True,
        "turn_count": len(turns),
        "completed_turns": len(ok_turns),
        "ttft_ms": round(cold_ttft_ms, 4),
        "warm_ttft_p50_ms": warm_ttft_p50_ms,
        "warm_ttfts_ms": [round(x, 4) for x in warm_ttfts_ms],
        "warm_cached_tokens": warm_cached_tokens,
        "wall_ms": total_wall_ms,
        "prompt_tokens": cold_ptok,
        "total_prompt_tokens": total_ptok,
        "completion_tokens": total_ctok,
        "cached_tokens": cold_cached,
        "kv_clear_attempted": kv_clear_attempted,
        "kv_clear_http_status": kv_clear_http_status,
        "kv_clear_ok": kv_clear_ok,
        "finish_reason": finish_reasons[-1] if finish_reasons else None,
        "finish_reasons": finish_reasons,
        "delta_chunks": sum(int(t.get("delta_chunks") or 0) for t in ok_turns),
        "update_gaps_ms": agg_raw_gaps,
        "collapsed_gaps_ms": agg_collapsed_gaps,
        "num_collapsed_updates": agg_num_updates,
        "update_p50_ms": round(agg_p50, 4),
        "update_p99_ms": round(agg_p99, 4),
        "tokens_per_update": round(agg_tpu, 4),
        "decode_tps": round(agg_decode_tps, 4),
        "total_tps": round(agg_total_tps, 4),
        "client_pp_tps": round(cold_cli_pp, 4),
        "server_pp_tps": cold_srv_pp,
        "pp_tps": round(cold_pp, 4),
        "content_chars": total_content_chars,
        "reasoning_chars": total_reasoning_chars,
        "commentary_chars": total_commentary_chars,
        "turns": compact_turns,
    }
    return combined, cold_cache_violations, pass_errors


def run_phase1_decode(
    client: HttpClient,
    model: str,
    passes: int,
    warmup: int,
    temperature: float,
    seed: int,
    max_tokens: int,
    burst_threshold_ms: float,
    on_phase_change: Optional[Callable[[str], None]] = None,
    legacy_weights: bool = False,
    reasoning_effort: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]], List[str]]:
    """Phase 1: ADR-0012 Rev 2 weighted single-stream HTTP/SSE decode categories."""
    weight_profile, active_weights, active_prompts = resolve_weight_profile_spec(legacy_weights)
    t0 = time.perf_counter()
    errors: List[str] = []
    warmup_records: List[Dict[str, Any]] = []

    if on_phase_change:
        on_phase_change("warmup")
    for w_idx in range(max(0, warmup)):
        nonce = make_nonce()
        payload = _make_cold_chat_payload(
            model=model,
            nonce=nonce,
            user_text="Write a two-line Python function returning the square of an integer.",
            max_tokens=min(32, max_tokens),
            temperature=temperature,
            seed=seed,
        )
        rec = client.post_chat_stream(payload, burst_threshold_ms=burst_threshold_ms)
        rec["warmup_index"] = w_idx
        rec["nonce"] = nonce
        warmup_records.append(rec)
        if not rec["ok"]:
            errors.append(f"Phase 1 warmup[{w_idx}] failed: {rec.get('error')}")

    if on_phase_change:
        on_phase_change("phase1_decode")

    single_stream: Dict[str, List[Dict[str, Any]]] = {}
    cat_summary: Dict[str, Dict[str, Any]] = {}
    cold_cache_violations = 0
    all_chat_warm_ttfts: List[float] = []

    for cat, weight in active_weights.items():
        prompts = active_prompts[cat]
        cat_recs: List[Dict[str, Any]] = []
        dec_vals: List[float] = []
        ttft_vals: List[float] = []
        warm_ttft_vals: List[float] = []
        warm_cached_vals: List[int] = []
        all_collapsed_gaps: List[float] = []
        all_fallback_gaps: List[float] = []
        tpu_vals: List[float] = []
        ctok_vals: List[int] = []
        cached_list: List[int] = []
        content_chars_total = 0
        reasoning_chars_total = 0
        commentary_chars_total = 0
        content_chars_per_pass: List[int] = []
        finish_reasons: List[Optional[str]] = []
        turns_per_pass = 1

        for p_idx in range(max(1, passes)):
            pid, pspec = prompts[p_idx % len(prompts)]
            is_multi = isinstance(pspec, (list, tuple)) and len(pspec) > 1
            if is_multi:
                turns_per_pass = len(pspec)
                rec, mt_cold_viol, mt_errs = _run_multiturn_chat_pass(
                    client=client,
                    model=model,
                    cat=cat,
                    pid=pid,
                    p_idx=p_idx,
                    turns=pspec,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed,
                    burst_threshold_ms=burst_threshold_ms,
                    reasoning_effort=reasoning_effort,
                )
                cold_cache_violations += mt_cold_viol
                errors.extend(mt_errs)
                cat_recs.append(rec)
                if not rec["ok"]:
                    continue
                cached_list.append(int(rec.get("cached_tokens") or 0))
                w_ttfts = [float(x) for x in rec.get("warm_ttfts_ms", [])]
                warm_ttft_vals.extend(w_ttfts)
                if cat == "chat":
                    all_chat_warm_ttfts.extend(w_ttfts)
                warm_cached_vals.extend(int(x) for x in rec.get("warm_cached_tokens", []))
                finish_reasons.extend(rec.get("finish_reasons", []))
            else:
                ptext = pspec[0] if isinstance(pspec, (list, tuple)) else str(pspec)
                nonce = make_nonce()
                payload = _make_cold_chat_payload(
                    model=model,
                    nonce=nonce,
                    user_text=ptext,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed + p_idx,
                    reasoning_effort=reasoning_effort,
                )
                rec = client.post_chat_stream(payload, burst_threshold_ms=burst_threshold_ms)
                rec["category"] = cat
                rec["prompt_id"] = f"{pid}-p{p_idx}"
                rec["nonce"] = nonce
                cat_recs.append(rec)

                if not rec["ok"]:
                    errors.append(f"Phase 1 {cat}[{p_idx}] failed: {rec.get('error')}")
                    continue

                ct_cached = int(rec.get("cached_tokens") or 0)
                cached_list.append(ct_cached)
                if ct_cached > 0:
                    cold_cache_violations += 1
                    errors.append(
                        f"Phase 1 cold-cache violation in {cat}[{p_idx}]: cached_tokens={ct_cached} > 0"
                    )
                finish_reasons.append(rec.get("finish_reason"))

            dec_vals.append(float(rec["decode_tps"]))
            ttft_vals.append(float(rec["ttft_ms"]))
            ctok_vals.append(int(rec.get("completion_tokens") or 0))
            c_ch = int(rec.get("content_chars") or 0)
            r_ch = int(rec.get("reasoning_chars") or 0)
            cm_ch = int(rec.get("commentary_chars") or 0)
            content_chars_total += c_ch
            reasoning_chars_total += r_ch
            commentary_chars_total += cm_ch
            content_chars_per_pass.append(c_ch)
            all_collapsed_gaps.extend(float(g) for g in rec.get("collapsed_gaps_ms", []))
            all_fallback_gaps.extend(float(g) for g in rec.get("update_gaps_ms", []))
            if float(rec.get("tokens_per_update", 0.0)) > 0.0:
                tpu_vals.append(float(rec["tokens_per_update"]))

        single_stream[cat] = cat_recs
        gap_pool = all_collapsed_gaps if all_collapsed_gaps else all_fallback_gaps
        csum: Dict[str, Any] = {
            "weight": weight,
            "passes": len(cat_recs),
            "ok_passes": len(dec_vals),
            "turns_per_pass": turns_per_pass,
            "completion_tokens_median": round(statistics.median(ctok_vals), 1) if ctok_vals else 0.0,
            "decode_tps_median": round(statistics.median(dec_vals), 4) if dec_vals else 0.0,
            "ttft_p50_ms": round(statistics.median(ttft_vals), 4) if ttft_vals else 0.0,
            "update_p50_ms": round(percentile(gap_pool, 50.0), 4) if gap_pool else 0.0,
            "update_p99_ms": round(percentile(gap_pool, 99.0), 4) if gap_pool else 0.0,
            "tokens_per_update_median": round(statistics.median(tpu_vals), 4) if tpu_vals else 0.0,
            "cached_tokens": cached_list,
            "content_chars": content_chars_total,
            "content_chars_min": min(content_chars_per_pass) if content_chars_per_pass else 0,
            "reasoning_chars": reasoning_chars_total,
            "commentary_chars": commentary_chars_total,
            "finish_reasons": finish_reasons,
        }
        if turns_per_pass > 1:
            csum["warm_ttft_p50_ms"] = round(statistics.median(warm_ttft_vals), 4) if warm_ttft_vals else None
            csum["warm_cached_tokens"] = warm_cached_vals
        cat_summary[cat] = csum

    # ADR-0012 Rev 2 Sanity Guard (`agentic_content_emission`):
    # In agentic_v1 mode (when max_tokens >= 512 / default 2048), flag FAIL if any category
    # ends with content_chars == 0 (catches silent <think> truncation immediately!).
    # Explicitly NOT enforced in --legacy mode (max_tokens = 192 intentionally truncates thinking models).
    guard_enforced = (not legacy_weights) and (int(max_tokens) >= 512)
    zero_content_cats: List[str] = []
    zero_content_violations: List[str] = []
    for cat in active_weights:
        cat_zero = False
        for rec in single_stream.get(cat, []):
            if not rec.get("ok"):
                continue
            if int(rec.get("content_chars") or 0) <= 0:
                cat_zero = True
                zero_content_violations.append(
                    f"{cat} ({rec.get('prompt_id')}): content_chars=0 "
                    f"(reasoning_chars={rec.get('reasoning_chars', 0)}, finish_reason={rec.get('finish_reason')!r})"
                )
            elif rec.get("multi_turn") and isinstance(rec.get("turns"), list):
                for t in rec["turns"]:
                    if t.get("ok") and int(t.get("content_chars") or 0) <= 0:
                        cat_zero = True
                        zero_content_violations.append(
                            f"{cat} ({rec.get('prompt_id')} turn {t.get('turn')}): content_chars=0 "
                            f"(reasoning_chars={t.get('reasoning_chars', 0)}, finish_reason={t.get('finish_reason')!r})"
                        )
        if cat_zero:
            zero_content_cats.append(cat)

    content_guard_passed = (not guard_enforced) or (len(zero_content_violations) == 0)
    if guard_enforced and not content_guard_passed:
        errors.append(
            f"Phase 1 agentic_content_emission guard failed ({len(zero_content_violations)} zero-content output(s)): "
            + "; ".join(zero_content_violations[:4])
        )
    content_emission_guard: Dict[str, Any] = {
        "name": "agentic_content_emission",
        "enforced": guard_enforced,
        "max_tokens": int(max_tokens),
        "passed": content_guard_passed,
        "zero_content_categories": zero_content_cats,
        "violations": zero_content_violations,
        "detail": (
            f"PASS (all {len(active_weights)} categories emitted content_chars > 0 at max_tokens={max_tokens})"
            if (guard_enforced and content_guard_passed)
            else (
                f"FAIL: {len(zero_content_violations)} zero-content output(s) in {zero_content_cats}: "
                + "; ".join(zero_content_violations[:3])
                if guard_enforced
                else f"not enforced (profile={weight_profile}, max_tokens={max_tokens})"
            )
        ),
    }

    # Weighted roll-up against declared ADR-0012 weight profile
    w_sum = 0.0
    w_dec = 0.0
    w_p50 = 0.0
    w_p99 = 0.0
    w_ttft = 0.0
    w_tpu = 0.0
    for cat, weight in active_weights.items():
        cm = cat_summary.get(cat)
        if cm and cm["ok_passes"] > 0:
            w_dec += weight * cm["decode_tps_median"]
            w_p50 += weight * cm["update_p50_ms"]
            w_p99 += weight * cm["update_p99_ms"]
            w_ttft += weight * cm["ttft_p50_ms"]
            w_tpu += weight * cm["tokens_per_update_median"]
            w_sum += weight

    chat_warm_ttft_p50_ms = round(statistics.median(all_chat_warm_ttfts), 4) if all_chat_warm_ttfts else None
    elapsed_s = round(time.perf_counter() - t0, 3)
    phase1 = {
        "weight_profile": weight_profile,
        "weights": dict(active_weights),
        "max_tokens": int(max_tokens),
        "reasoning_effort": reasoning_effort,
        "elapsed_s": elapsed_s,
        "warmup_records": warmup_records,
        "categories": cat_summary,
        "weighted_decode_tps": round(w_dec / w_sum, 4) if w_sum > 0.0 else 0.0,
        "update_p50_ms": round(w_p50 / w_sum, 4) if w_sum > 0.0 else 0.0,
        "update_p99_ms": round(w_p99 / w_sum, 4) if w_sum > 0.0 else 0.0,
        "tokens_per_update_median": round(w_tpu / w_sum, 4) if w_sum > 0.0 else 0.0,
        "cold_ttft_p50_ms": round(w_ttft / w_sum, 4) if w_sum > 0.0 else 0.0,
        "chat_warm_ttft_p50_ms": chat_warm_ttft_p50_ms,
        "cold_cache_violations": cold_cache_violations,
        "content_emission_guard": content_emission_guard,
    }
    return phase1, single_stream, errors


def run_phase2_prefill(
    client: HttpClient,
    model: str,
    depths: Sequence[int],
    max_model_len: int,
    prefill_runs: int,
    prefill_warmup: int,
    temperature: float,
    seed: int,
    burst_threshold_ms: float,
    on_phase_change: Optional[Callable[[str], None]] = None,
    skip_prefill: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], float, List[str]]:
    """Phase 2: Fast cold prefill sweep with 1-shot tokenizer ratio self-calibration."""
    if skip_prefill:
        return (
            {
                "skipped": True,
                "reason": "--skip-prefill",
                "elapsed_s": 0.0,
                "calibrated_chars_per_token": 4.0,
                "warmup": None,
                "depths": {},
                "cold_cache_violations": 0,
            },
            [],
            4.0,
            [],
        )
    t0 = time.perf_counter()
    if on_phase_change:
        on_phase_change("phase2_prefill")

    errors: List[str] = []
    chars_per_token = 4.0
    warmup_info: Optional[Dict[str, Any]] = None
    cold_cache_violations = 0

    usable_depths = [d for d in depths if not (max_model_len > 0 and d > max_model_len - 256)]

    # 1-shot warmup at the smallest usable depth to prime prefill kernels + calibrate chars/token
    if prefill_warmup > 0 and usable_depths:
        w_depth = usable_depths[0]
        for w_idx in range(prefill_warmup):
            nonce = make_nonce()
            body_text = build_synthetic_document(nonce, max(64, w_depth - 48), chars_per_token=chars_per_token, salt="pf-warm")
            user_prompt = (
                f"{body_text}\n\n"
                "Question: Reply with one short sentence stating the last section number shown above."
            )
            payload = _make_cold_chat_payload(
                model=model,
                nonce=nonce,
                user_text=user_prompt,
                max_tokens=16,
                temperature=temperature,
                seed=seed,
            )
            w_rec = client.post_chat_stream(payload, burst_threshold_ms=burst_threshold_ms)
            if not w_rec["ok"]:
                errors.append(f"Phase 2 warmup[{w_idx}] failed: {w_rec.get('error')}")
            else:
                ptok = int(w_rec.get("prompt_tokens") or 0)
                if ptok > 140:
                    est_body_tokens = max(32, ptok - 115)
                    measured_cpt = len(body_text) / float(est_body_tokens)
                    if 1.5 <= measured_cpt <= 8.0:
                        chars_per_token = measured_cpt
                elif ptok > 64:
                    est_body_tokens = max(32, ptok - 48)
                    measured_cpt = len(body_text) / float(est_body_tokens)
                    if 1.5 <= measured_cpt <= 8.0:
                        chars_per_token = measured_cpt
            warmup_info = {
                "target_depth": w_depth,
                "prompt_tokens": w_rec.get("prompt_tokens", 0),
                "ttft_ms": w_rec.get("ttft_ms", 0.0),
                "pp_tps": w_rec.get("pp_tps", 0.0),
                "cached_tokens": w_rec.get("cached_tokens", 0),
                "calibrated_chars_per_token": round(chars_per_token, 4),
            }

    prefill_list: List[Dict[str, Any]] = []
    depths_map: Dict[str, Dict[str, Any]] = {}

    for depth in depths:
        label, bucket_depth, summary_key = depth_bucket_info(depth)
        if label in depths_map:
            label = f"{label}_{depth}"
            summary_key = f"prefill_{depth}_tps"
        if max_model_len > 0 and depth > max_model_len - 256:
            entry: Dict[str, Any] = {
                "label": label,
                "summary_key": summary_key,
                "target_depth": depth,
                "bucket_depth": bucket_depth,
                "skipped": True,
                "reason": f"exceeds max_model_len {max_model_len} - 256",
                "prompt_tokens": [],
                "ttft_ms": [],
                "pp_tps": [],
                "server_prompt_per_second": [],
                "client_pp_tps": [],
                "cached_tokens": [],
                "cold_cache_violations": 0,
            }
            prefill_list.append(entry)
            depths_map[label] = entry
            continue

        ptoks: List[int] = []
        ttfts: List[float] = []
        pp_primary: List[float] = []
        pp_server: List[Optional[float]] = []
        pp_client: List[float] = []
        cached_list: List[int] = []
        depth_cache_violations = 0

        for r_idx in range(max(1, prefill_runs)):
            nonce = make_nonce()
            wrapper_overhead = 115 if depth >= 512 else 48
            body_text = build_synthetic_document(
                nonce=nonce,
                target_tokens=max(32, depth - wrapper_overhead),
                chars_per_token=chars_per_token,
                salt=f"pf-{depth}-r{r_idx}",
            )
            user_prompt = (
                f"{body_text}\n\n"
                "Question: Reply with one short sentence stating the last section number shown above."
            )
            payload = _make_cold_chat_payload(
                model=model,
                nonce=nonce,
                user_text=user_prompt,
                max_tokens=16,
                temperature=temperature,
                seed=seed + r_idx,
            )
            rec = client.post_chat_stream(payload, burst_threshold_ms=burst_threshold_ms)
            if not rec["ok"]:
                errors.append(f"Phase 2 prefill depth={depth}[{r_idx}] failed: {rec.get('error')}")
                continue

            ptok = int(rec.get("prompt_tokens") or 0)
            if ptok >= 1000 and r_idx == 0:
                refined_cpt = len(body_text) / float(max(64, ptok - wrapper_overhead))
                if 1.5 <= refined_cpt <= 8.0:
                    chars_per_token = refined_cpt
            ct_cached = int(rec.get("cached_tokens") or 0)
            ptoks.append(ptok)
            ttfts.append(float(rec["ttft_ms"]))
            pp_primary.append(float(rec["pp_tps"]))
            pp_server.append(rec["server_pp_tps"])
            pp_client.append(float(rec["client_pp_tps"]))
            cached_list.append(ct_cached)

            if ct_cached > 0:
                depth_cache_violations += 1
                cold_cache_violations += 1
                errors.append(
                    f"Phase 2 cold-cache violation at depth={depth}[{r_idx}]: cached_tokens={ct_cached} > 0"
                )

        srv_valid = [float(x) for x in pp_server if x is not None and x > 0.0]
        entry = {
            "label": label,
            "summary_key": summary_key,
            "target_depth": depth,
            "bucket_depth": bucket_depth,
            "skipped": False,
            "runs": len(pp_primary),
            "prompt_tokens": ptoks,
            "prompt_tokens_median": round(statistics.median(ptoks), 1) if ptoks else 0.0,
            "ttft_ms": [round(x, 4) for x in ttfts],
            "ttft_p50_ms": round(statistics.median(ttfts), 4) if ttfts else 0.0,
            "pp_tps": [round(x, 4) for x in pp_primary],
            "server_prompt_per_second": pp_server,
            "client_pp_tps": [round(x, 4) for x in pp_client],
            "pp_tps_median": round(statistics.median(pp_primary), 4) if pp_primary else 0.0,
            "server_pp_tps_median": round(statistics.median(srv_valid), 4) if srv_valid else None,
            "client_pp_tps_median": round(statistics.median(pp_client), 4) if pp_client else 0.0,
            "cached_tokens": cached_list,
            "cold_cache_violations": depth_cache_violations,
        }
        prefill_list.append(entry)
        depths_map[label] = entry

    elapsed_s = round(time.perf_counter() - t0, 3)
    phase2 = {
        "elapsed_s": elapsed_s,
        "calibrated_chars_per_token": round(chars_per_token, 4),
        "warmup": warmup_info,
        "depths": depths_map,
        "cold_cache_violations": cold_cache_violations,
    }
    return phase2, prefill_list, chars_per_token, errors


def run_phase3_concurrency(
    client: HttpClient,
    model: str,
    concurrency_spec: str,
    no_concurrency: bool,
    detected_slots: int,
    temperature: float,
    seed: int,
    burst_threshold_ms: float,
    on_phase_change: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Phase 3: Multi-stream concurrent HTTP/SSE decode burst."""
    if no_concurrency:
        return {
            "skipped": True,
            "reason": "--no-concurrency",
            "elapsed_s": 0.0,
            "concurrency": 0,
            "ok_streams": 0,
            "failed_streams": 0,
            "aggregate_decode_tps": None,
            "per_stream_decode_tps": {},
            "update_p50_ms": None,
            "update_p99_ms": None,
            "ttft_p50_ms": None,
            "records": [],
        }, []

    if concurrency_spec.strip().lower() == "auto":
        if detected_slots <= 1:
            return {
                "skipped": True,
                "reason": f"auto-detected single-slot server (slots={detected_slots})",
                "elapsed_s": 0.0,
                "concurrency": 1,
                "ok_streams": 0,
                "failed_streams": 0,
                "aggregate_decode_tps": None,
                "per_stream_decode_tps": {},
                "update_p50_ms": None,
                "update_p99_ms": None,
                "ttft_p50_ms": None,
                "records": [],
            }, []
        n_streams = min(8, detected_slots)
    else:
        n_streams = max(1, int(concurrency_spec))
        if detected_slots > 0 and n_streams > detected_slots:
            # CAT5-B3: Hard-fail instead of silently serializing C streams onto N < C slots!
            err_msg = (
                f"Server started with --parallel {detected_slots} but benchmark requires concurrency {n_streams}"
            )
            return {
                "skipped": False,
                "passed": False,
                "reason": err_msg,
                "error": err_msg,
                "elapsed_s": 0.0,
                "concurrency": n_streams,
                "detected_slots": detected_slots,
                "ok_streams": 0,
                "failed_streams": n_streams,
                "aggregate_decode_tps": None,
                "per_stream_decode_tps": {},
                "update_p50_ms": None,
                "update_p99_ms": None,
                "ttft_p50_ms": None,
                "records": [],
            }, [err_msg]

    if on_phase_change:
        on_phase_change("phase3_concurrency")

    t0 = time.perf_counter()
    barrier = threading.Barrier(n_streams)
    errors: List[str] = []

    # Shared system prefix warmed once ahead of the N-stream burst (matches BetterBench / G1C
    # multi-stream serving methodology: all N concurrent users share the system+template prefix
    # while running distinct user prompts so interleaved prefill does not artificially stagger
    # decode start by 4 slices/stream).
    phase3_nonce = make_nonce()
    shared_sys = (
        f"You are a systems architecture engineer participating in a concurrent serving benchmark "
        f"[p3_session={phase3_nonce}]. Write thorough, well-structured technical explanations "
        f"covering design trade-offs, failure modes, and concrete implementation details."
    )
    warm_payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Acknowledge readiness in one word."},
        ],
        "max_tokens": 8,
        "temperature": temperature,
        "seed": int(seed),
        "stream": True,
        "cache_prompt": True,
    }
    warm_rec = client.post_chat_stream(warm_payload, burst_threshold_ms=burst_threshold_ms)
    warmup_ok = bool(warm_rec.get("ok"))

    def _worker(idx: int) -> Dict[str, Any]:
        nonce = make_nonce()
        prompt = CONCURRENCY_PROMPTS[idx % len(CONCURRENCY_PROMPTS)]
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": f"[stream={idx}:{nonce[:8]}] {prompt}"},
            ],
            "max_tokens": 256,
            "temperature": temperature,
            "seed": int(seed + idx),
            "stream": True,
            "cache_prompt": True,
        }
        try:
            barrier.wait(timeout=10.0)
        except threading.BrokenBarrierError:
            pass
        rec = client.post_chat_stream(payload, burst_threshold_ms=burst_threshold_ms)
        rec["stream_index"] = idx
        rec["nonce"] = nonce
        return rec

    t_burst_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_streams) as pool:
        futs = [pool.submit(_worker, i) for i in range(n_streams)]
        records = [f.result() for f in futs]
    t_burst_end = time.perf_counter()

    ok_recs = [r for r in records if r["ok"]]
    failed_recs = [r for r in records if not r["ok"]]
    for r in failed_recs:
        errors.append(f"Phase 3 stream[{r.get('stream_index')}] failed: {r.get('error')}")

    total_ctok = sum(int(r.get("completion_tokens") or 0) for r in ok_recs)
    first_ts = [float(r["t_first"]) for r in ok_recs if r.get("t_first") is not None]
    last_ts = [float(r["t_last"]) for r in ok_recs if r.get("t_last") is not None]
    wall_total_s = max(1e-6, t_burst_end - t_burst_start)
    if first_ts and last_ts and max(last_ts) > min(first_ts):
        wall_decode_s = max(last_ts) - min(first_ts)
    else:
        wall_decode_s = wall_total_s

    agg_decode_tps = round(total_ctok / wall_decode_s, 4) if total_ctok > 0 else 0.0
    agg_e2e_tps = round(total_ctok / wall_total_s, 4) if total_ctok > 0 else 0.0

    per_stream_tps = [float(r["decode_tps"]) for r in ok_recs if float(r.get("decode_tps", 0.0)) > 0.0]
    ttfts = [float(r["ttft_ms"]) for r in ok_recs]
    all_gaps: List[float] = []
    all_fallback_gaps: List[float] = []
    for r in ok_recs:
        all_gaps.extend(float(g) for g in r.get("collapsed_gaps_ms", []))
        all_fallback_gaps.extend(float(g) for g in r.get("update_gaps_ms", []))
    gap_pool = all_gaps if all_gaps else all_fallback_gaps

    elapsed_s = round(time.perf_counter() - t0, 3)
    compact_recs = [
        {
            "stream_index": r.get("stream_index"),
            "ok": r["ok"],
            "http_status": r["http_status"],
            "error": r.get("error"),
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
            "cached_tokens": r["cached_tokens"],
            "ttft_ms": r["ttft_ms"],
            "decode_tps": r["decode_tps"],
            "update_p50_ms": r["update_p50_ms"],
            "update_p99_ms": r["update_p99_ms"],
            "wall_ms": r["wall_ms"],
        }
        for r in records
    ]

    return {
        "skipped": False,
        "reason": "",
        "elapsed_s": elapsed_s,
        "concurrency": n_streams,
        "max_tokens": 256,
        "warmup_ok": warmup_ok,
        "ok_streams": len(ok_recs),
        "failed_streams": len(failed_recs),
        "total_completion_tokens": total_ctok,
        "wall_total_s": round(wall_total_s, 4),
        "wall_decode_s": round(wall_decode_s, 4),
        "aggregate_decode_tps": agg_decode_tps,
        "aggregate_end_to_end_tps": agg_e2e_tps,
        "per_stream_decode_tps": {
            "min": round(min(per_stream_tps), 4) if per_stream_tps else 0.0,
            "median": round(statistics.median(per_stream_tps), 4) if per_stream_tps else 0.0,
            "max": round(max(per_stream_tps), 4) if per_stream_tps else 0.0,
        },
        "update_p50_ms": round(percentile(gap_pool, 50.0), 4) if gap_pool else 0.0,
        "update_p99_ms": round(percentile(gap_pool, 99.0), 4) if gap_pool else 0.0,
        "ttft_p50_ms": round(statistics.median(ttfts), 4) if ttfts else 0.0,
        "records": compact_recs,
    }, errors


def run_phase4a_hermes_cache(
    client: HttpClient,
    model: str,
    max_model_len: int,
    target_prefix_tokens: int,
    chars_per_token: float,
    seed: int,
    burst_threshold_ms: float,
    active_draft_n_max: int,
    greedy_tokens_per_update: float,
    cache_disk_dir: Optional[pathlib.Path] = None,
    learned_prefixes_path: Optional[pathlib.Path] = None,
    strict_hardening: bool = False,
    is_full_telemetry_server: bool = True,
    on_phase_change: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], int, List[str]]:
    """Phase 4A: 6-turn Hermes growing multi-turn cache torture (temp=0.7) + >SWA resilience."""
    if on_phase_change:
        on_phase_change("phase4a_hermes")

    t0 = time.perf_counter()
    errors: List[str] = []
    warnings: List[str] = []
    completed_ok = 0

    eff_prefix_tokens = max(128, int(target_prefix_tokens))
    if max_model_len > 0:
        if max_model_len >= 16384:
            max_safe_prefix = max(128, int((max_model_len - 1536) * 0.50))
            eff_prefix_tokens = min(eff_prefix_tokens, max_safe_prefix)
            avail_growth = max(128, max_model_len - eff_prefix_tokens - 1400)
            growth_t3 = min(max(64, int(round(eff_prefix_tokens * 0.42))), int(avail_growth * 0.46))
            growth_t5 = min(max(64, int(round(eff_prefix_tokens * 0.50))), int(avail_growth * 0.50))
        else:
            max_safe_prefix = max(128, int((max_model_len - 768) * 0.45))
            eff_prefix_tokens = min(eff_prefix_tokens, max_safe_prefix)
            avail_growth = max(96, max_model_len - eff_prefix_tokens - 900)
            growth_t3 = min(max(48, int(round(eff_prefix_tokens * 0.42))), max(48, int(avail_growth * 0.45)))
            growth_t5 = min(max(48, int(round(eff_prefix_tokens * 0.50))), max(48, int(avail_growth * 0.45)))
    else:
        growth_t3 = max(64, int(round(eff_prefix_tokens * 0.42)))
        growth_t5 = max(64, int(round(eff_prefix_tokens * 0.50)))

    # Resolve learned-prefixes.json path (explicit flag, with auto-fallback beside --cache-disk-dir)
    def _resolve_lp_path(explicit: Optional[pathlib.Path], disk_dir: Optional[pathlib.Path]) -> Optional[pathlib.Path]:
        if explicit is not None and explicit.is_file():
            return explicit
        if disk_dir is not None:
            for cand in (
                disk_dir / "learned-prefixes.json",
                disk_dir.parent / "learned-prefixes.json",
            ):
                if cand.is_file():
                    return cand
        return explicit

    eff_lp_path = _resolve_lp_path(learned_prefixes_path, cache_disk_dir)

    # Capture BEFORE Turn 1 state
    before_counters = _read_server_cache_counters(client)
    before_disk = snapshot_cache_disk_dir(cache_disk_dir)
    before_lp = inspect_learned_prefixes_file(eff_lp_path)

    session_nonce = make_nonce()
    shared_prefix = build_synthetic_document(
        nonce=session_nonce,
        target_tokens=eff_prefix_tokens,
        chars_per_token=chars_per_token,
        salt="p4-shared",
    )

    t3_tool_doc = build_synthetic_document(
        nonce=session_nonce,
        target_tokens=growth_t3,
        chars_per_token=chars_per_token,
        salt="p4-hermes-t3",
    )
    t5_tool_doc = build_synthetic_document(
        nonce=session_nonce,
        target_tokens=growth_t5,
        chars_per_token=chars_per_token,
        salt="p4-hermes-t5",
    )

    turn_prompts: List[Tuple[int, str, Optional[int], bool]] = [
        (
            1,
            "Based on Section 1 of the reference manual above, state two key invariants in two short sentences.",
            96,
            False,
        ),
        (
            2,
            "Now based on Section 2 of the reference manual above, summarize the failure recovery check in two short sentences.",
            96,
            True,
        ),
        (
            3,
            f"Tool output [audit_log_batch_1]:\n{t3_tool_doc}\n\nIdentify the primary subsystem bottleneck reported in this log batch in two concise sentences.",
            96,
            False,
        ),
        (
            4,
            (
                "Using the manual and audit log above, write a concise 3-part technical overview "
                "(280 to 340 words total, strictly under 400 words) of paged KV caches and "
                "sliding-window attention: (1) block tables, (2) radix prefix reuse, and "
                "(3) bounded physical block reference counting. End immediately with a single "
                "sentence starting with 'Conclusion:'."
            ),
            None,  # INTENTIONALLY OMIT max_tokens on Turn 4!
            True,
        ),
        (
            5,
            f"Tool output [audit_log_batch_2]:\n{t5_tool_doc}\n\nList two concrete remediation steps implied by this second log batch in two concise sentences.",
            96,
            False,
        ),
        (
            6,
            "Provide a final one-sentence confirmation summarizing the overall readiness status across both audit batches.",
            96,
            True,
        ),
    ]

    messages: List[Dict[str, Any]] = [{"role": "system", "content": shared_prefix}]
    turns: List[Dict[str, Any]] = []
    lp_history: List[Dict[str, Any]] = [{"turn": 0, **before_lp}]
    disk_turn_events: List[Dict[str, Any]] = []

    prev_disk_files = dict(before_disk.get("files", {}))
    prev_pinned = before_counters.get("learned_prefixes_pinned")
    prev_disk_write_bytes = before_counters.get("cache_disk_writes_bytes_total")

    for turn_num, user_content, max_tok, is_short_warm in turn_prompts:
        messages.append({"role": "user", "content": user_content})
        # CAT5-R2-H2: Turns 1..5 are fed back into subsequent turns' chat history, so use
        # greedy temperature=0.0 to avoid artificial stochastic BPE non-canonical split gaps.
        # Turn 6 (final turn, not fed back) + SWA branch probes 3a/3b/3c run at real-world
        # temperature=0.7, top_p=0.95 to validate non-greedy speculative acceptance sanity!
        is_final_turn = (turn_num == len(turn_prompts))
        turn_temp = 0.7 if is_final_turn else 0.0
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [dict(m) for m in messages],
            "temperature": turn_temp,
            "seed": int(seed + 100 + turn_num),
            "stream": True,
            "cache_prompt": True,
        }
        if turn_temp > 0.0:
            payload["top_p"] = 0.95
        if max_tok is not None:
            payload["max_tokens"] = int(max_tok)

        rec = client.post_chat_stream(payload, burst_threshold_ms=burst_threshold_ms, include_text=True)
        content_txt = str(rec.pop("content_text", "") or "")
        reasoning_txt = str(rec.pop("reasoning_text", "") or "")
        commentary_txt = str(rec.pop("commentary_text", "") or "")
        if rec["ok"]:
            completed_ok += 1

        # Append faithful assistant response for next turn's growing conversation
        asst_msg: Dict[str, Any] = {
            "role": "assistant",
            "content": content_txt if content_txt else ("Acknowledged." if not (reasoning_txt or commentary_txt) else ""),
        }
        if reasoning_txt:
            asst_msg["reasoning_content"] = reasoning_txt
        if commentary_txt:
            asst_msg["commentary"] = commentary_txt
        messages.append(asst_msg)

        # Observe learned-prefixes.json & disk cache state after each turn
        eff_lp_path = _resolve_lp_path(eff_lp_path, cache_disk_dir)
        cur_lp = inspect_learned_prefixes_file(eff_lp_path)
        lp_history.append({"turn": turn_num, **cur_lp})

        cur_disk = snapshot_cache_disk_dir(cache_disk_dir)
        cur_counters = _read_server_cache_counters(client) if (cache_disk_dir is not None or before_counters["snapshot_ok"] or before_counters["metrics_ok"]) else {}
        cur_files = cur_disk.get("files", {})
        changed_files: List[str] = []
        changed_bytes = 0
        for fname, meta in cur_files.items():
            old_meta = prev_disk_files.get(fname)
            if old_meta is None or old_meta["size_bytes"] != meta["size_bytes"] or old_meta["mtime_ns"] != meta["mtime_ns"]:
                changed_files.append(fname)
                changed_bytes += int(meta["size_bytes"])
        cur_pinned = cur_counters.get("learned_prefixes_pinned") if cur_counters else None
        pinned_step_delta = (
            max(0, int(cur_pinned) - int(prev_pinned))
            if (cur_pinned is not None and prev_pinned is not None)
            else 0
        )
        cur_dw = cur_counters.get("cache_disk_writes_bytes_total") if cur_counters else None
        dw_step_delta = (
            max(0, int(cur_dw) - int(prev_disk_write_bytes))
            if (cur_dw is not None and prev_disk_write_bytes is not None)
            else 0
        )
        disk_turn_events.append(
            {
                "turn": turn_num,
                "changed_valkv_files": changed_files,
                "changed_valkv_bytes": changed_bytes,
                "pinned_delta": pinned_step_delta,
                "server_disk_write_bytes_delta": dw_step_delta,
            }
        )
        prev_disk_files = dict(cur_files)
        if cur_pinned is not None:
            prev_pinned = cur_pinned
        if cur_dw is not None:
            prev_disk_write_bytes = cur_dw

        turns.append(
            {
                "turn": turn_num,
                "is_short_warm": is_short_warm,
                "temperature": turn_temp,
                "max_tokens_omitted": max_tok is None,
                "ok": bool(rec["ok"]),
                "http_status": int(rec["http_status"]),
                "prompt_tokens": int(rec["prompt_tokens"]),
                "cached_tokens": int(rec["cached_tokens"]),
                "completion_tokens": int(rec["completion_tokens"]),
                "finish_reason": rec.get("finish_reason"),
                "ttft_ms": float(rec["ttft_ms"]),
                "wall_ms": float(rec["wall_ms"]),
                "decode_tps": float(rec["decode_tps"]),
                "update_p50_ms": float(rec["update_p50_ms"]),
                "tokens_per_update": float(rec["tokens_per_update"]),
                "error": rec.get("error"),
                "content_chars": len(content_txt),
                "reasoning_chars": len(reasoning_txt),
                "learned_prefixes_mtime_ns": cur_lp.get("mtime_ns"),
                "learned_prefixes_sha256": cur_lp.get("sha256_prefix"),
            }
        )

    # Capture AFTER Turn 6 state (before divergent SWA branch probes!)
    after_chat_counters = _read_server_cache_counters(client)
    after_chat_disk = snapshot_cache_disk_dir(cache_disk_dir)
    after_chat_lp = inspect_learned_prefixes_file(eff_lp_path)

    # Run >SWA Ancestor / Continuation / Divergent resilience probes (backward compatible with Phase 4 SWA checks!)
    def _swa_branch_payload(sys_text: str, user_text: str, max_tok: int, req_seed: int) -> Dict[str, Any]:
        return {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": user_text},
            ],
            "temperature": 0.7,
            "top_p": 0.95,
            "max_tokens": int(max_tok),
            "seed": int(req_seed),
            "stream": True,
            "cache_prompt": True,
        }

    # 3a. Ancestor sub-prefix
    ancestor_len = max(128, len(shared_prefix) // 3)
    cut_nl = shared_prefix.rfind("\n", 0, ancestor_len)
    ancestor_prefix = shared_prefix[: cut_nl + 1] if cut_nl > 64 else shared_prefix[:ancestor_len]
    r3a = client.post_chat_stream(
        _swa_branch_payload(ancestor_prefix, "State the primary goal of Section 1 in one sentence.", 32, seed + 120),
        burst_threshold_ms=burst_threshold_ms,
    )
    if r3a["ok"]:
        completed_ok += 1
    t3a_ok = bool(r3a["ok"] and r3a["http_status"] == 200)

    # 3b. Continuation past SWA window
    cont_extra_tokens = max(64, eff_prefix_tokens // 4)
    cont_addendum = build_synthetic_document(
        nonce=session_nonce,
        target_tokens=cont_extra_tokens,
        chars_per_token=chars_per_token,
        salt="p4-cont",
    )
    r3b = client.post_chat_stream(
        _swa_branch_payload(
            f"{shared_prefix}\n{cont_addendum}",
            "Confirm that the appended addendum was processed in one short sentence.",
            32,
            seed + 121,
        ),
        burst_threshold_ms=burst_threshold_ms,
    )
    if r3b["ok"]:
        completed_ok += 1
    t3b_ok = bool(r3b["ok"] and r3b["http_status"] == 200)

    # 3c. Divergent branch past SWA window
    head_len = max(64, len(shared_prefix) // 12)
    head_cut = shared_prefix.rfind("\n", 0, head_len)
    shared_head = shared_prefix[: head_cut + 1] if head_cut > 32 else shared_prefix[:head_len]
    div_body = build_synthetic_document(
        nonce=make_nonce(),
        target_tokens=max(96, int(eff_prefix_tokens * 0.75)),
        chars_per_token=chars_per_token,
        salt="p4-divergent",
    )
    r3c = client.post_chat_stream(
        _swa_branch_payload(
            f"{shared_head}\n{div_body}",
            "Confirm that the divergent document branch was processed in one short sentence.",
            32,
            seed + 122,
        ),
        burst_threshold_ms=burst_threshold_ms,
    )
    if r3c["ok"]:
        completed_ok += 1
    t3c_ok = bool(r3c["ok"] and r3c["http_status"] == 200)

    # -----------------------------------------------------------------------
    # Evaluate all 6 Phase 4A Hard Invariants
    # -----------------------------------------------------------------------
    invariants: Dict[str, Dict[str, Any]] = {}

    # Invariant 1: Prefix-tree continuity across Turns 2..6 (<= 32 tok tolerance)
    server_accumulates_turns = all(
        turns[i]["prompt_tokens"] >= (turns[i - 1]["prompt_tokens"] + turns[i - 1]["completion_tokens"] - 16)
        for i in range(1, len(turns))
        if turns[i]["ok"] and turns[i - 1]["ok"]
    )
    legacy_single_turn_mock = (
        (not strict_hardening) and (not is_full_telemetry_server) and (not server_accumulates_turns)
    )
    cont_details: List[Dict[str, Any]] = []
    cont_failures: List[str] = []
    max_gap = 0
    for i in range(1, len(turns)):
        prev_t = turns[i - 1]
        cur_t = turns[i]
        prev_total = prev_t["prompt_tokens"] + prev_t["completion_tokens"]
        actual_cached = cur_t["cached_tokens"]
        gap = prev_total - actual_cached
        if legacy_single_turn_mock:
            t_ok = bool(cur_t["ok"] and cur_t["http_status"] == 200 and actual_cached > 0)
        else:
            t_ok = bool(
                cur_t["ok"]
                and cur_t["http_status"] == 200
                and actual_cached > 0
                and (gap <= 32 if prev_total > 32 else True)
            )
            max_gap = max(max_gap, gap)
        cont_details.append(
            {
                "turn": cur_t["turn"],
                "prev_total_tokens": prev_total,
                "cached_tokens": actual_cached,
                "gap_tokens": gap,
                "passed": t_ok,
            }
        )
        if not t_ok:
            if not cur_t["ok"]:
                cont_failures.append(f"Turn {cur_t['turn']} failed: {cur_t.get('error')}")
            elif actual_cached <= 0:
                cont_failures.append(f"Turn {cur_t['turn']} cached_tokens=0 (expected >= {max(1, prev_total - 32)})")
            else:
                cont_failures.append(
                    f"Turn {cur_t['turn']} cached_tokens={actual_cached} < prev_total({prev_total}) - 32 (gap={gap})"
                )
    inv1_ok = len(cont_failures) == 0
    invariants["prefix_tree_continuity"] = {
        "pass": inv1_ok,
        "passed": inv1_ok,
        "tolerance_tokens": 32,
        "max_gap_tokens": max_gap,
        "legacy_single_turn_mock": legacy_single_turn_mock,
        "per_turn": cont_details,
        "detail": (
            f"PASS (Turns 2-6 continuous prefix hits, max_gap={max_gap} tok <= 32)"
            if inv1_ok
            else f"FAIL: {'; '.join(cont_failures[:4])}"
        ),
    }
    if not inv1_ok:
        errors.append(f"Phase 4A prefix_tree_continuity failed: {'; '.join(cont_failures[:3])}")

    # Invariant 2: Zero SSD write storm during active chat (Turns 1..6)
    before_files_map = before_disk.get("files", {})
    after_files_map = after_chat_disk.get("files", {})
    new_or_mod_files: List[str] = []
    new_or_mod_bytes = 0
    for fname, meta in after_files_map.items():
        old_meta = before_files_map.get(fname)
        if old_meta is None or old_meta["size_bytes"] != meta["size_bytes"] or old_meta["mtime_ns"] != meta["mtime_ns"]:
            new_or_mod_files.append(fname)
            new_or_mod_bytes += int(meta["size_bytes"])

    b_pin = before_counters.get("learned_prefixes_pinned")
    a_pin = after_chat_counters.get("learned_prefixes_pinned")
    pinned_delta = max(0, int(a_pin) - int(b_pin)) if (b_pin is not None and a_pin is not None) else 0
    allowed_pinned_writes = min(1, pinned_delta)

    b_dw = before_counters.get("cache_disk_writes_bytes_total")
    a_dw = after_chat_counters.get("cache_disk_writes_bytes_total")
    server_dw_delta = max(0, int(a_dw) - int(b_dw)) if (b_dw is not None and a_dw is not None) else 0

    b_unpin_dw = before_counters.get("cache_disk_unpinned_writes_bytes_total")
    a_unpin_dw = after_chat_counters.get("cache_disk_unpinned_writes_bytes_total")
    has_split_disk_counters = (b_unpin_dw is not None and a_unpin_dw is not None)
    server_unpinned_dw_delta = max(0, int(a_unpin_dw) - int(b_unpin_dw)) if has_split_disk_counters else None

    b_pin_dw = before_counters.get("cache_disk_pinned_writes_bytes_total")
    a_pin_dw = after_chat_counters.get("cache_disk_pinned_writes_bytes_total")
    server_pinned_dw_delta = (
        max(0, int(a_pin_dw) - int(b_pin_dw)) if (b_pin_dw is not None and a_pin_dw is not None) else None
    )

    # CAT5-H1: Cumulative pinned-write credits across turns so Turn 2's async pinned
    # .valkv flush landing during Turn 3 consumes Turn 2's 1 credit cleanly, while any
    # unpinned write or excess write still hard-fails immediately!
    unpinned_file_writes = 0
    unpinned_server_write_turns = 0
    file_pin_credits = 0
    server_pin_credits = 0
    file_pin_used_total = 0
    server_pin_used_total = 0
    for ev in disk_turn_events:
        n_files = len(ev["changed_valkv_files"])
        dw_b = int(ev["server_disk_write_bytes_delta"])
        ev_pin = int(ev["pinned_delta"])
        if ev_pin > 0:
            add_f = max(0, min(ev_pin, allowed_pinned_writes - (file_pin_used_total + file_pin_credits)))
            add_s = max(0, min(ev_pin, allowed_pinned_writes - (server_pin_used_total + server_pin_credits)))
            file_pin_credits += add_f
            server_pin_credits += add_s
        if n_files > 0:
            used_pin = min(n_files, file_pin_credits)
            file_pin_credits -= used_pin
            file_pin_used_total += used_pin
            if n_files > used_pin:
                unpinned_file_writes += n_files - used_pin
        if dw_b > 0:
            if server_pin_credits > 0:
                server_pin_credits -= 1
                server_pin_used_total += 1
            else:
                unpinned_server_write_turns += 1

    ssd_failures: List[str] = []
    if len(new_or_mod_files) > allowed_pinned_writes or unpinned_file_writes > 0:
        ssd_failures.append(
            f"active-turn .valkv writes in --cache-disk-dir: {len(new_or_mod_files)} file(s) "
            f"({new_or_mod_bytes} B, unpinned_events={unpinned_file_writes}, allowed_pinned={allowed_pinned_writes}): "
            f"{new_or_mod_files[:4]}"
        )
    if has_split_disk_counters:
        if server_unpinned_dw_delta is not None and server_unpinned_dw_delta > 0:
            ssd_failures.append(
                f"server cache_disk_unpinned_writes_bytes_total increased by {server_unpinned_dw_delta} B across active turns (must be 0)"
            )
        if server_pinned_dw_delta is not None:
            max_pinned_bytes = max(1, allowed_pinned_writes) * 512 * 1024 * 1024
            if allowed_pinned_writes == 0 and server_pinned_dw_delta > 0:
                ssd_failures.append(
                    f"server cache_disk_pinned_writes_bytes_total increased by {server_pinned_dw_delta} B with pinned_delta=0"
                )
            elif server_pinned_dw_delta > max_pinned_bytes:
                ssd_failures.append(
                    f"server cache_disk_pinned_writes_bytes_total ({server_pinned_dw_delta} B) exceeded bound ({max_pinned_bytes} B)"
                )
    elif (allowed_pinned_writes == 0 and server_dw_delta > 0) or unpinned_server_write_turns > 0:
        ssd_failures.append(
            f"server cache_disk_writes_bytes_total increased by {server_dw_delta} B across active turns "
            f"(unpinned_write_turns={unpinned_server_write_turns}, pinned_delta={pinned_delta})"
        )
    inv2_ok = len(ssd_failures) == 0
    invariants["zero_ssd_write_storm"] = {
        "pass": inv2_ok,
        "passed": inv2_ok,
        "cache_disk_dir_configured": cache_disk_dir is not None,
        "new_or_modified_valkv_files": new_or_mod_files,
        "new_or_modified_valkv_count": len(new_or_mod_files),
        "new_or_modified_valkv_bytes": new_or_mod_bytes,
        "server_disk_writes_bytes_delta": server_dw_delta,
        "server_disk_pinned_writes_bytes_delta": server_pinned_dw_delta,
        "server_disk_unpinned_writes_bytes_delta": server_unpinned_dw_delta,
        "pinned_delta": pinned_delta,
        "allowed_pinned_writes": allowed_pinned_writes,
        "detail": (
            f"PASS (0 unpinned .valkv writes; total_files_delta={len(new_or_mod_files)}, "
            f"server_disk_writes_delta={server_dw_delta} B, unpinned_bytes_delta={server_unpinned_dw_delta}, "
            f"pinned_delta={pinned_delta})"
            if inv2_ok
            else f"FAIL: {'; '.join(ssd_failures)}"
        ),
    }
    if not inv2_ok:
        errors.append(f"Phase 4A zero_ssd_write_storm failed: {'; '.join(ssd_failures)}")

    # Invariant 3: Zero unnecessary RAM->VRAM re-uploads & warm Turn 2+ TTFT < 150 ms
    b_ram = before_counters.get("cache_ram_hits_total")
    a_ram = after_chat_counters.get("cache_ram_hits_total")
    ram_hits_delta = max(0, int(a_ram) - int(b_ram)) if (b_ram is not None and a_ram is not None) else 0
    short_warm_ttfts = [t["ttft_ms"] for t in turns[1:] if t["ok"] and t.get("is_short_warm")]
    if not short_warm_ttfts:
        short_warm_ttfts = [t["ttft_ms"] for t in turns[1:] if t["ok"]]
    warm_ttft_p50 = round(statistics.median(short_warm_ttfts), 4) if short_warm_ttfts else None
    warm_ttft_max = round(max(short_warm_ttfts), 4) if short_warm_ttfts else None

    ram_failures: List[str] = []
    if ram_hits_delta > 0:
        ram_failures.append(f"cache_ram_hits_total increased by {ram_hits_delta} during in-VRAM single-user chat (required 0)")
    if warm_ttft_p50 is None:
        ram_failures.append("no successful warm turns to measure TTFT")
    elif warm_ttft_p50 >= 150.0:
        ram_failures.append(f"warm Turn 2+ TTFT p50={warm_ttft_p50:.2f} ms >= 150.0 ms limit (max={warm_ttft_max:.2f} ms)")
    inv3_ok = len(ram_failures) == 0
    invariants["zero_redundant_ram_reupload"] = {
        "pass": inv3_ok,
        "passed": inv3_ok,
        "cache_ram_hits_delta": ram_hits_delta,
        "warm_ttft_p50_ms": warm_ttft_p50,
        "warm_ttft_max_ms": warm_ttft_max,
        "short_warm_ttfts_ms": [round(x, 2) for x in short_warm_ttfts],
        "target_ms": 150.0,
        "limit_ms": 150.0,
        "detail": (
            f"PASS (cache_ram_hits_delta={ram_hits_delta}, warm_ttft_p50={warm_ttft_p50:.2f} ms < 150 ms)"
            if (inv3_ok and warm_ttft_p50 is not None)
            else f"FAIL: {'; '.join(ram_failures)}"
        ),
    }
    if not inv3_ok:
        errors.append(f"Phase 4A zero_redundant_ram_reupload failed: {'; '.join(ram_failures)}")

    # Invariant 4: No TTFT learned-prefixes.json write stall or pretty-print bloat (CAT5-H1)
    lp_failures: List[str] = []
    lp_present = any(bool(obs.get("exists")) for obs in lp_history)
    after_pinned_total = int(a_pin) if a_pin is not None else 0
    lp_warm_advances = 0
    lp_unpinned_warm_advances = 0
    if not lp_present and after_pinned_total > 0 and (learned_prefixes_path is not None or cache_disk_dir is not None):
        lp_failures.append(
            f"learned_prefixes_pinned={after_pinned_total} > 0 but learned-prefixes.json is missing or unreadable "
            f"(checked path={eff_lp_path}, cache_disk_dir={cache_disk_dir})"
        )
    if lp_present:
        latest_lp = after_chat_lp if after_chat_lp.get("exists") else next(
            (o for o in reversed(lp_history) if o.get("exists")), {}
        )
        lc = int(latest_lp.get("line_count") or 0)
        pretty = bool(latest_lp.get("has_pretty_indent"))
        valid_j = bool(latest_lp.get("valid_json", True))
        if not valid_j:
            lp_failures.append("learned-prefixes.json is invalid JSON")
        if lc > 3 or pretty:
            lp_failures.append(
                f"learned-prefixes.json is not compact JSON (line_count={lc} > 3 or pretty_indent={pretty})"
            )

        # Count how many warm turns (Turns 2..6) modified learned-prefixes.json
        for idx in range(2, len(lp_history)):
            prev_o = lp_history[idx - 1]
            cur_o = lp_history[idx]
            if not cur_o.get("exists"):
                continue
            changed = (
                (not prev_o.get("exists"))
                or (cur_o.get("mtime_ns") != prev_o.get("mtime_ns"))
                or (cur_o.get("size_bytes") != prev_o.get("size_bytes"))
                or (cur_o.get("sha256_prefix") != prev_o.get("sha256_prefix"))
            )
            if changed:
                lp_warm_advances += 1
                ev_idx = idx - 1  # disk_turn_events is 0-indexed for turn 1..6
                ev_pin = int(disk_turn_events[ev_idx]["pinned_delta"]) if 0 <= ev_idx < len(disk_turn_events) else 0
                if prev_o.get("exists") and ev_pin == 0:
                    lp_unpinned_warm_advances += 1

        if lp_warm_advances > max(1, allowed_pinned_writes) or (before_lp.get("exists") and lp_unpinned_warm_advances >= 2):
            lp_failures.append(
                f"learned-prefixes.json modified on {lp_warm_advances} warm turns "
                f"(unpinned_warm_rewrites={lp_unpinned_warm_advances}; must not rewrite on every cache hit)"
            )
        elif before_lp.get("exists") and lp_unpinned_warm_advances >= 1 and pinned_delta == 0:
            lp_failures.append(
                f"learned-prefixes.json modified on warm cache-hit turn with pinned_delta=0 "
                f"(warm_advances={lp_warm_advances})"
            )

    inv4_ok = len(lp_failures) == 0
    invariants["no_learned_prefixes_stall"] = {
        "pass": inv4_ok,
        "passed": inv4_ok,
        "path": str(eff_lp_path) if eff_lp_path is not None else None,
        "file_present": lp_present,
        "line_count": after_chat_lp.get("line_count") if after_chat_lp.get("exists") else None,
        "size_bytes": after_chat_lp.get("size_bytes") if after_chat_lp.get("exists") else None,
        "warm_turn_mtime_advances": lp_warm_advances,
        "unpinned_warm_advances": lp_unpinned_warm_advances,
        "detail": (
            (
                f"PASS (compact JSON line_count={after_chat_lp.get('line_count')}, "
                f"warm_advances={lp_warm_advances})"
                if lp_present
                else "PASS (no learned-prefixes.json present)"
            )
            if inv4_ok
            else f"FAIL: {'; '.join(lp_failures)}"
        ),
    }
    if not inv4_ok:
        errors.append(f"Phase 4A no_learned_prefixes_stall failed: {'; '.join(lp_failures)}")

    # Invariant 5: Real-world temp=0.7 acceptance sanity (>= 2.0 when drafter active)
    # Measured strictly on temperature > 0.0 chat turns (Turn 6) so greedy turns never mask collapse!
    tpu_vals = [
        float(t["tokens_per_update"])
        for t in turns
        if t["ok"] and float(t.get("temperature") or 0.0) > 0.0 and float(t.get("tokens_per_update") or 0.0) > 0.0
    ]
    if not tpu_vals:
        tpu_vals = [float(t["tokens_per_update"]) for t in turns if t["ok"] and float(t.get("tokens_per_update") or 0.0) > 0.0]
    temp07_tpu = round(statistics.median(tpu_vals), 4) if tpu_vals else 0.0
    drafter_active = (active_draft_n_max > 0) or (greedy_tokens_per_update > 1.3)
    ratio_vs_greedy = (
        round(temp07_tpu / greedy_tokens_per_update, 4)
        if (greedy_tokens_per_update > 0.0 and temp07_tpu > 0.0)
        else None
    )
    inv5_ok = (not drafter_active) or (temp07_tpu >= 2.0)
    invariants["temp07_acceptance_sanity"] = {
        "pass": inv5_ok,
        "passed": inv5_ok,
        "drafter_active": drafter_active,
        "temp07_tokens_per_update_median": temp07_tpu,
        "greedy_phase1_tokens_per_update_median": round(greedy_tokens_per_update, 4),
        "ratio_vs_greedy": ratio_vs_greedy,
        "min_required_when_drafter_active": 2.0,
        "detail": (
            f"PASS (temp=0.7 tok/upd={temp07_tpu:.2f} >= 2.0, greedy={greedy_tokens_per_update:.2f}, ratio={ratio_vs_greedy})"
            if (inv5_ok and drafter_active)
            else (
                "PASS (no speculative drafter active)"
                if inv5_ok
                else f"FAIL (drafter active: temp=0.7 tok/upd={temp07_tpu:.2f} < 2.0; greedy={greedy_tokens_per_update:.2f})"
            )
        ),
    }
    if not inv5_ok:
        errors.append(f"Phase 4A temp07_acceptance_sanity failed: {invariants['temp07_acceptance_sanity']['detail']}")

    # Invariant 6: Unlimited max_tokens (Turn 4) & zero SWA pool-exhaustion errors across all turns
    t4 = turns[3]
    t4_ctok = int(t4["completion_tokens"])
    t4_fr = t4.get("finish_reason")
    t4_ok = bool(t4["ok"] and t4["http_status"] == 200 and t4_ctok > 256 and t4_fr == "stop")

    all_turn_statuses = [
        (f"hermes_turn_{t['turn']}", t["ok"], t["http_status"], t.get("error")) for t in turns
    ] + [
        ("swa_ancestor", t3a_ok, r3a["http_status"], r3a.get("error")),
        ("swa_continuation", t3b_ok, r3b["http_status"], r3b.get("error")),
        ("swa_divergent", t3c_ok, r3c["http_status"], r3c.get("error")),
    ]
    swa_pool_errors = [
        f"{name}(HTTP {st}, {err})"
        for name, ok_f, st, err in all_turn_statuses
        if (not ok_f) or st in (500, 503)
    ]
    inv6_ok = t4_ok and (len(swa_pool_errors) == 0)
    invariants["unlimited_max_tokens_and_swa_resilience"] = {
        "pass": inv6_ok,
        "passed": inv6_ok,
        "turn4_http_status": t4["http_status"],
        "turn4_completion_tokens": t4_ctok,
        "turn4_finish_reason": t4_fr,
        "swa_pool_error_count": len(swa_pool_errors),
        "swa_pool_errors": swa_pool_errors,
        "detail": (
            f"PASS (Turn 4 HTTP {t4['http_status']} out={t4_ctok}t finish={t4_fr!r}; 0 SWA/5xx errors)"
            if inv6_ok
            else f"FAIL (Turn 4 ok={t4_ok} out={t4_ctok}t finish={t4_fr!r}; errors={swa_pool_errors[:4]})"
        ),
    }
    if not t4_ok:
        reason = t4.get("error") or f"completion_tokens={t4_ctok}, finish_reason={t4_fr!r}"
        errors.append(f"Phase 4A turn4_unlimited_max_tokens failed (256-tok truncation guard): {reason}")
    if not t3a_ok:
        errors.append(f"Phase 4A turn3a_ancestor_subprefix failed (SWA/radix guard): {r3a.get('error')}")
    if not t3b_ok:
        errors.append(f"Phase 4A turn3b_continuation_prefix failed (SWA/radix guard): {r3b.get('error')}")
    if not t3c_ok:
        errors.append(f"Phase 4A turn3c_divergent_prefix failed (SWA/radix guard): {r3c.get('error')}")

    # Build backward-compatible Phase 4 check dictionary (exact keys expected by check_roofline_gate & legacy tests!)
    t1 = turns[0]
    t2 = turns[1]
    t1_ok = bool(t1["ok"] and t1["http_status"] == 200)
    t2_hit_ok = bool(t2["ok"] and t2["http_status"] == 200 and t2["cached_tokens"] > 0 and cont_details[0]["passed"])
    speedup = (
        round(t1["ttft_ms"] / t2["ttft_ms"], 2)
        if (t1["ttft_ms"] > 0.0 and t2["ttft_ms"] > 0.0)
        else 0.0
    )
    legacy_checks: Dict[str, Dict[str, Any]] = {
        "turn1_cold_prefix": {
            "passed": t1_ok,
            "http_status": t1["http_status"],
            "prompt_tokens": t1["prompt_tokens"],
            "cached_tokens": t1["cached_tokens"],
            "completion_tokens": t1["completion_tokens"],
            "ttft_ms": t1["ttft_ms"],
            "error": t1.get("error"),
            "detail": (
                f"HTTP {t1['http_status']}, prompt={t1['prompt_tokens']} tok, "
                f"cached={t1['cached_tokens']}, cold_ttft={t1['ttft_ms']:.2f} ms"
                + (f" ({t1['error']})" if t1.get("error") else "")
            ),
        },
        "turn2_warm_prefix_cache": {
            "passed": t2_hit_ok,
            "http_status": t2["http_status"],
            "prompt_tokens": t2["prompt_tokens"],
            "cached_tokens": t2["cached_tokens"],
            "completion_tokens": t2["completion_tokens"],
            "ttft_ms": t2["ttft_ms"],
            "ttft_speedup_x": speedup,
            "error": t2.get("error"),
            "detail": (
                f"HTTP {t2['http_status']}, prompt={t2['prompt_tokens']} tok, "
                f"cached={t2['cached_tokens']} (required > 0), warm_ttft={t2['ttft_ms']:.2f} ms ({speedup:.2f}x vs cold)"
                + (f" ({t2['error']})" if t2.get("error") else "")
            ),
        },
        "turn3a_ancestor_subprefix": {
            "passed": t3a_ok,
            "http_status": r3a["http_status"],
            "prompt_tokens": r3a["prompt_tokens"],
            "cached_tokens": r3a["cached_tokens"],
            "ttft_ms": r3a["ttft_ms"],
            "error": r3a.get("error"),
            "detail": (
                f"HTTP {r3a['http_status']}, prompt={r3a['prompt_tokens']} tok, "
                f"cached={r3a['cached_tokens']}, ttft={r3a['ttft_ms']:.2f} ms"
                + (f" ({r3a['error']})" if r3a.get("error") else "")
            ),
        },
        "turn3b_continuation_prefix": {
            "passed": t3b_ok,
            "http_status": r3b["http_status"],
            "prompt_tokens": r3b["prompt_tokens"],
            "cached_tokens": r3b["cached_tokens"],
            "ttft_ms": r3b["ttft_ms"],
            "error": r3b.get("error"),
            "detail": (
                f"HTTP {r3b['http_status']}, prompt={r3b['prompt_tokens']} tok, "
                f"cached={r3b['cached_tokens']}, ttft={r3b['ttft_ms']:.2f} ms"
                + (f" ({r3b['error']})" if r3b.get("error") else "")
            ),
        },
        "turn3c_divergent_prefix": {
            "passed": t3c_ok,
            "http_status": r3c["http_status"],
            "prompt_tokens": r3c["prompt_tokens"],
            "cached_tokens": r3c["cached_tokens"],
            "ttft_ms": r3c["ttft_ms"],
            "error": r3c.get("error"),
            "detail": (
                f"HTTP {r3c['http_status']}, prompt={r3c['prompt_tokens']} tok, "
                f"cached={r3c['cached_tokens']}, ttft={r3c['ttft_ms']:.2f} ms"
                + (f" ({r3c['error']})" if r3c.get("error") else "")
            ),
        },
        "turn4_unlimited_max_tokens": {
            "passed": t4_ok,
            "http_status": t4["http_status"],
            "prompt_tokens": t4["prompt_tokens"],
            "completion_tokens": t4_ctok,
            "finish_reason": t4_fr,
            "ttft_ms": t4["ttft_ms"],
            "wall_ms": t4["wall_ms"],
            "error": t4.get("error"),
            "detail": (
                f"HTTP {t4['http_status']}, completion_tokens={t4_ctok} (required > 256), "
                f"finish_reason={t4_fr!r} (required 'stop')"
                + (f" ({t4['error']})" if t4.get("error") else "")
            ),
        },
    }

    p4a_passed = all(bool(inv["pass"]) for inv in invariants.values()) and t1_ok and t3a_ok and t3b_ok and t3c_ok
    elapsed_s = round(time.perf_counter() - t0, 3)

    phase4a: Dict[str, Any] = {
        "skipped": False,
        "elapsed_s": elapsed_s,
        "pass": p4a_passed,
        "passed": p4a_passed,
        "temperature": 0.7,
        "top_p": 0.95,
        "target_prefix_tokens": eff_prefix_tokens,
        "actual_prefix_tokens": t1["prompt_tokens"],
        "peak_turn_prompt_tokens": max((t["prompt_tokens"] for t in turns), default=0),
        "cold_ttft_ms": t1["ttft_ms"],
        "warm_ttft_ms": t2["ttft_ms"] if t2_hit_ok else None,
        "warm_ttft_p50_ms": warm_ttft_p50,
        "temp07_tokens_per_update_median": temp07_tpu,
        "greedy_tokens_per_update_median": round(greedy_tokens_per_update, 4),
        "temp07_vs_greedy_ratio": ratio_vs_greedy,
        "swa_pool_errors": len(swa_pool_errors),
        "turns": turns,
        "swa_branch_checks": {
            "ancestor": legacy_checks["turn3a_ancestor_subprefix"],
            "continuation": legacy_checks["turn3b_continuation_prefix"],
            "divergent": legacy_checks["turn3c_divergent_prefix"],
        },
        "invariants": invariants,
        "before_counters": before_counters,
        "after_counters": after_chat_counters,
        "disk_dir_audit": {
            "before": {"file_count": before_disk["file_count"], "total_bytes": before_disk["total_bytes"]},
            "after": {"file_count": after_chat_disk["file_count"], "total_bytes": after_chat_disk["total_bytes"]},
            "new_or_modified_files": new_or_mod_files,
            "new_or_modified_bytes": new_or_mod_bytes,
            "per_turn_events": disk_turn_events,
        },
        "learned_prefixes_audit": {
            "path": str(eff_lp_path) if eff_lp_path is not None else None,
            "before": before_lp,
            "after": after_chat_lp,
            "warm_turn_mtime_advances": lp_warm_advances,
            "unpinned_warm_advances": lp_unpinned_warm_advances,
        },
        "warnings": warnings,
        "detail": (
            f"PASS (6-turn Hermes temp=0.7, peak={max((t['prompt_tokens'] for t in turns), default=0)}t, "
            f"warm_ttft={warm_ttft_p50 if warm_ttft_p50 is not None else 0.0:.1f} ms, "
            f"tok/upd={temp07_tpu:.2f}, ssd_writes={len(new_or_mod_files)}, ram_hits={ram_hits_delta})"
            if p4a_passed
            else f"FAIL ({', '.join(k for k, v in invariants.items() if not v['pass'])})"
        ),
    }
    return phase4a, legacy_checks, completed_ok, errors


def run_phase4b_long_ctx_decode(
    client: HttpClient,
    model: str,
    arch: str,
    world_size: int,
    max_ctx: int,
    chars_per_token: float,
    seed: int,
    burst_threshold_ms: float,
    skip_phase4b: bool,
    calibrated_read_gbps: float,
    kv_bytes_per_tok_override: float,
    kv_k_dtype: str = "q8",
    kv_v_dtype: str = "q4",
    peak_wmma_tflops: float = 0.0,
    strict_hardening: bool = False,
    on_phase_change: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], int, List[str]]:
    """Phase 4B: Long-context decode scaling curve (512 -> 8K -> 16K -> 32K [-> 48K])."""
    if skip_phase4b:
        return {
            "skipped": True,
            "reason": "--skip-phase4b",
            "elapsed_s": 0.0,
            "pass": True,
            "passed": True,
            "curve": [],
            "detail": "skipped (--skip-phase4b)",
        }, 0, []

    if on_phase_change:
        on_phase_change("phase4b_long_ctx")

    t0 = time.perf_counter()
    errors: List[str] = []
    completed_ok = 0

    candidate_lengths = [512, 8192, 16384, 32768]
    if max_ctx >= 65536:
        candidate_lengths.append(48000)

    usable_lengths = [L for L in candidate_lengths if not (max_ctx > 0 and L > max_ctx - 512)]
    if len(usable_lengths) < 2:
        elapsed_s = round(time.perf_counter() - t0, 3)
        if strict_hardening:
            msg = f"Phase 4B long-ctx decode requires >= 2 depths within n_ctx-512 (max_ctx={max_ctx})"
            errors.append(msg)
            return {
                "skipped": False,
                "elapsed_s": elapsed_s,
                "pass": False,
                "passed": False,
                "max_ctx": max_ctx,
                "curve": [],
                "detail": msg,
            }, 0, errors
        return {
            "skipped": True,
            "reason": f"max_ctx={max_ctx} fits < 2 Phase 4B depths",
            "elapsed_s": elapsed_s,
            "pass": True,
            "passed": True,
            "max_ctx": max_ctx,
            "curve": [],
            "detail": f"skipped (max_ctx={max_ctx} fits < 2 Phase 4B depths)",
        }, 0, []

    kv_bpt, swa_bpt = estimate_kv_bytes_per_tok(
        arch=arch,
        kv_k=kv_k_dtype,
        kv_v=kv_v_dtype,
        world_size=world_size,
        override_bpt=kv_bytes_per_tok_override,
    )

    curve: List[Dict[str, Any]] = []
    for idx, target_len in enumerate(candidate_lengths):
        if max_ctx > 0 and target_len > max_ctx - 512:
            curve.append(
                {
                    "target_kv_tokens": target_len,
                    "skipped": True,
                    "reason": f"exceeds max_ctx {max_ctx} - 512",
                }
            )
            continue

        nonce = make_nonce()
        wrapper_overhead = 115 if target_len >= 512 else 48
        body_text = build_synthetic_document(
            nonce=nonce,
            target_tokens=max(64, target_len - wrapper_overhead),
            chars_per_token=chars_per_token,
            salt=f"p4b-lctx-{target_len}",
        )
        user_prompt = (
            f"{body_text}\n\n"
            "Write a clear 4-sentence technical summary of the subsystem invariants described above."
        )
        payload = _make_cold_chat_payload(
            model=model,
            nonce=nonce,
            user_text=user_prompt,
            max_tokens=64,
            temperature=0.0,
            seed=seed + 200 + idx,
        )
        rec = client.post_chat_stream(payload, burst_threshold_ms=burst_threshold_ms)
        if rec["ok"]:
            completed_ok += 1
        else:
            errors.append(f"Phase 4B long-ctx depth={target_len} failed: {rec.get('error')}")

        dec_tps = float(rec.get("decode_tps") or 0.0)
        ms_per_tok = round(1000.0 / dec_tps, 4) if dec_tps > 0.0 else 0.0
        upd_p50 = float(rec.get("update_p50_ms") or 0.0)
        step_p50 = upd_p50 if upd_p50 > 0.0 else ms_per_tok

        curve.append(
            {
                "target_kv_tokens": target_len,
                "kv_tokens": int(rec.get("prompt_tokens") or 0),
                "skipped": False,
                "ok": bool(rec["ok"]),
                "http_status": int(rec["http_status"]),
                "completion_tokens": int(rec.get("completion_tokens") or 0),
                "ttft_ms": float(rec["ttft_ms"]),
                "decode_tps": dec_tps,
                "ms_per_tok": ms_per_tok,
                "update_p50_ms": upd_p50,
                "step_p50_ms": round(step_p50, 4),
                "update_p99_ms": float(rec.get("update_p99_ms") or 0.0),
                "tokens_per_update": float(rec.get("tokens_per_update") or 0.0),
                "error": rec.get("error"),
            }
        )

    attn_fpt, swa_fpt = estimate_attn_flops_per_kv_tok(arch=arch, spec_tokens=16)
    eval_res = evaluate_long_ctx_decode_scaling(
        curve=curve,
        calibrated_read_gbps=calibrated_read_gbps,
        kv_bytes_per_tok=kv_bpt,
        swa_ramp_bytes_per_tok=swa_bpt,
        peak_wmma_tflops=peak_wmma_tflops,
        attn_flops_per_kv_tok=attn_fpt,
        swa_ramp_flops_per_kv_tok=swa_fpt,
    )
    if not eval_res["pass"]:
        errors.append(f"Phase 4B long-context decode scaling failed: {eval_res['detail']}")

    elapsed_s = round(time.perf_counter() - t0, 3)
    phase4b: Dict[str, Any] = {
        "skipped": False,
        "elapsed_s": elapsed_s,
        "max_ctx": max_ctx,
        "calibrated_read_gbps": round(calibrated_read_gbps, 2),
        "kv_bytes_per_tok": kv_bpt,
        "swa_ramp_bytes_per_tok": swa_bpt,
        "curve": curve,
        **eval_res,
    }
    return phase4b, completed_ok, errors


def run_phase4c_telemetry(
    client: HttpClient,
    expected_completed_requests: int,
    cold_prefill_peak_tps: float,
    strict_hardening: bool = False,
    on_phase_change: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Phase 4C: Live semantic telemetry contract on /api/snapshot?history=1, /api/requests, /api/summary."""
    if on_phase_change:
        on_phase_change("phase4c_telemetry")

    t0 = time.perf_counter()
    errors: List[str] = []

    st_snap, snap_doc, _ = client.get_json("/api/snapshot?history=1", timeout=10.0)
    if st_snap != 200 or not isinstance(snap_doc, dict):
        st_snap, snap_doc, _ = client.get_json("/api/snapshot", timeout=10.0)
    snapshot = snap_doc if (st_snap == 200 and isinstance(snap_doc, dict)) else {}

    st_req, req_raw, _ = client.get_json("/api/requests?limit=50", timeout=10.0)
    requests_rows = _unwrap_json_list(req_raw) if st_req == 200 else None

    st_sum, sum_doc, _ = client.get_json("/api/summary", timeout=10.0)
    summary_doc = sum_doc if (st_sum == 200 and isinstance(sum_doc, dict)) else None

    res = evaluate_phase4c_telemetry(
        snapshot=snapshot,
        requests_rows=requests_rows,
        summary_doc=summary_doc,
        expected_completed_requests=expected_completed_requests,
        cold_prefill_peak_tps=cold_prefill_peak_tps,
        strict_hardening=strict_hardening,
    )
    res["elapsed_s"] = round(time.perf_counter() - t0, 3)
    res["http_statuses"] = {
        "snapshot": st_snap,
        "requests": st_req,
        "summary": st_sum,
    }
    if not res["pass"]:
        for k, inv in res.get("invariants", {}).items():
            if not inv.get("pass", True):
                errors.append(f"Phase 4C {k} failed: {inv.get('detail')}")
        if not errors:
            errors.append(f"Phase 4C telemetry failed: {res.get('detail')}")
    return res, errors


def run_phase4_guards(
    client: HttpClient,
    model: str,
    max_model_len: int,
    target_prefix_tokens: int,
    chars_per_token: float,
    temperature: float,
    seed: int,
    burst_threshold_ms: float,
    no_phase4: bool,
    on_phase_change: Optional[Callable[[str], None]] = None,
    *,
    arch: str = "unknown",
    world_size: int = 1,
    active_draft_n_max: int = 0,
    greedy_tokens_per_update: float = 0.0,
    cache_disk_dir: Optional[pathlib.Path] = None,
    learned_prefixes_path: Optional[pathlib.Path] = None,
    max_ctx_override: int = 0,
    skip_phase4b: bool = False,
    calibrated_read_gbps: float = 0.0,
    peak_wmma_tflops: float = 0.0,
    kv_bytes_per_tok: float = 0.0,
    kv_k_dtype: str = "q8",
    kv_v_dtype: str = "q4",
    strict_hardening: bool = False,
    prior_completed_requests: int = 0,
    cold_prefill_peak_tps: float = 0.0,
    is_full_telemetry_server: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], List[str]]:
    """Orchestrate upgraded Phase 4 (4A Hermes Cache + 4B Long-Ctx Decode + 4C Live Telemetry)."""
    _ = temperature
    if no_phase4:
        skipped_p4a: Dict[str, Any] = {
            "skipped": True,
            "elapsed_s": 0.0,
            "pass": True,
            "passed": True,
            "invariants": {},
            "detail": "skipped (--no-phase4)",
        }
        skipped_p4b: Dict[str, Any] = {
            "skipped": True,
            "elapsed_s": 0.0,
            "pass": True,
            "passed": True,
            "curve": [],
            "detail": "skipped (--no-phase4)",
        }
        skipped_p4c: Dict[str, Any] = {
            "skipped": True,
            "endpoints_available": False,
            "elapsed_s": 0.0,
            "pass": True,
            "passed": True,
            "invariants": {},
            "detail": "skipped (--no-phase4)",
        }
        skipped_legacy: Dict[str, Any] = {
            "skipped": True,
            "elapsed_s": 0.0,
            "passed": True,
            "warm_ttft_ms": None,
            "checks": {},
        }
        return skipped_legacy, skipped_p4a, skipped_p4b, skipped_p4c, []

    t0 = time.perf_counter()
    eff_max_ctx = max_ctx_override if max_ctx_override > 0 else max_model_len

    phase4a, legacy_checks, p4a_ok_reqs, p4a_errs = run_phase4a_hermes_cache(
        client=client,
        model=model,
        max_model_len=eff_max_ctx,
        target_prefix_tokens=target_prefix_tokens,
        chars_per_token=chars_per_token,
        seed=seed,
        burst_threshold_ms=burst_threshold_ms,
        active_draft_n_max=active_draft_n_max,
        greedy_tokens_per_update=greedy_tokens_per_update,
        cache_disk_dir=cache_disk_dir,
        learned_prefixes_path=learned_prefixes_path,
        strict_hardening=strict_hardening,
        is_full_telemetry_server=is_full_telemetry_server,
        on_phase_change=on_phase_change,
    )

    eff_bw = calibrated_read_gbps
    if eff_bw <= 0.0:
        eff_bw = (615.86 if sys.platform == "win32" else 782.64) * max(1, world_size)
    eff_tflops = peak_wmma_tflops
    if eff_tflops <= 0.0:
        eff_tflops = (195.0 if sys.platform == "win32" else 87.09) * max(1, world_size)

    phase4b, p4b_ok_reqs, p4b_errs = run_phase4b_long_ctx_decode(
        client=client,
        model=model,
        arch=arch,
        world_size=world_size,
        max_ctx=eff_max_ctx,
        chars_per_token=chars_per_token,
        seed=seed,
        burst_threshold_ms=burst_threshold_ms,
        skip_phase4b=skip_phase4b,
        calibrated_read_gbps=eff_bw,
        kv_bytes_per_tok_override=kv_bytes_per_tok,
        kv_k_dtype=kv_k_dtype,
        kv_v_dtype=kv_v_dtype,
        peak_wmma_tflops=eff_tflops,
        strict_hardening=strict_hardening,
        on_phase_change=on_phase_change,
    )

    total_expected_reqs = prior_completed_requests + p4a_ok_reqs + p4b_ok_reqs
    phase4c, p4c_errs = run_phase4c_telemetry(
        client=client,
        expected_completed_requests=total_expected_reqs,
        cold_prefill_peak_tps=cold_prefill_peak_tps,
        strict_hardening=strict_hardening,
        on_phase_change=on_phase_change,
    )

    checks = dict(legacy_checks)
    checks["phase4a_hermes_cache"] = {
        "passed": bool(phase4a["pass"]),
        "detail": phase4a.get("detail", ""),
    }
    checks["phase4b_long_ctx_decode"] = {
        "passed": bool(phase4b["pass"]),
        "detail": phase4b.get("detail", ""),
    }
    checks["phase4c_telemetry"] = {
        "passed": bool(phase4c["pass"]),
        "detail": phase4c.get("detail", ""),
    }

    all_passed = bool(phase4a["pass"] and phase4b["pass"] and phase4c["pass"])
    elapsed_s = round(time.perf_counter() - t0, 3)
    phase4_legacy: Dict[str, Any] = {
        "skipped": False,
        "elapsed_s": elapsed_s,
        "target_prefix_tokens": phase4a.get("target_prefix_tokens"),
        "actual_prefix_tokens": phase4a.get("actual_prefix_tokens", 0),
        "cold_ttft_ms": phase4a.get("cold_ttft_ms"),
        "warm_ttft_ms": phase4a.get("warm_ttft_ms"),
        "passed": all_passed,
        "pass": all_passed,
        "checks": checks,
    }
    return phase4_legacy, phase4a, phase4b, phase4c, (p4a_errs + p4b_errs + p4c_errs)


# ---------------------------------------------------------------------------
# Baseline Comparison & Regression Gate Evaluator
# ---------------------------------------------------------------------------


def _extract_baseline_summary(doc: Dict[str, Any]) -> Dict[str, float]:
    """Extract comparable headline numeric metrics from a baseline JSON artifact."""
    out: Dict[str, float] = {}
    src = doc.get("summary")
    if not isinstance(src, dict):
        src = doc.get("betterbench_summary")
    if not isinstance(src, dict):
        src = doc

    alias_map = {
        "weighted_decode_tps": ("weighted_decode_tps", "weighted_decode_tps_median", "decode_tps"),
        "update_p50_ms": ("update_p50_ms", "weighted_update_p50_ms", "p50_ms"),
        "update_p99_ms": ("update_p99_ms", "weighted_update_p99_ms", "p99_ms"),
        "cold_ttft_p50_ms": ("cold_ttft_p50_ms", "weighted_ttft_p50_ms", "ttft_cold_ms", "ttft_ms"),
        "warm_ttft_p50_ms": ("warm_ttft_p50_ms", "warm_autopilot_ttft_p50_ms", "autopilot_ttft_p50_ms"),
        "prefill_2k_tps": ("prefill_2k_tps", "prefill_2k"),
        "prefill_8k_tps": ("prefill_8k_tps", "prefill_8k"),
        "prefill_16k_tps": ("prefill_16k_tps", "prefill_16k"),
        "prefill_32k_tps": ("prefill_32k_tps", "prefill_32k"),
    }
    for canon, aliases in alias_map.items():
        for k in aliases:
            if k in src and src[k] is not None:
                try:
                    out[canon] = float(src[k])
                    break
                except (TypeError, ValueError):
                    pass

    # Pick up any additional prefill_<N>k_tps keys dynamically
    for k, v in src.items():
        if re.match(r"^prefill_\d+k_tps$", str(k)) and v is not None and k not in out:
            try:
                out[k] = float(v)
            except (TypeError, ValueError):
                pass
    return out


def compare_against_baseline(
    measured_summary: Dict[str, Any],
    baseline_doc: Dict[str, Any],
    baseline_path: str,
    max_regress_pct: float = 2.0,
    max_decode_regress_pct: float = 3.0,
    max_ttft_regress_pct: float = 5.0,
    max_ttft_regress_ms: float = 5.0,
    current_weight_profile: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Evaluate Section 4.3 regression thresholds against a baseline JSON (with ADR-0012 profile guard)."""
    base_wp = infer_doc_weight_profile(baseline_doc)
    cur_wp = current_weight_profile or (
        str(measured_summary.get("weight_profile")).strip()
        if isinstance(measured_summary.get("weight_profile"), str) and measured_summary.get("weight_profile")
        else None
    )
    if base_wp and cur_wp and base_wp != cur_wp:
        hint = (
            "Pass --legacy to compare against legacy_bb6 baselines."
            if base_wp == WEIGHT_PROFILE_LEGACY
            else f"Omit --legacy or provide a '{cur_wp}' baseline JSON."
        )
        msg = (
            f"Baseline weight_profile mismatch ({baseline_path}): baseline uses '{base_wp}' "
            f"but current run uses '{cur_wp}'. Cannot compare weighted decode metrics across profiles. {hint}"
        )
        return {
            "baseline_path": baseline_path,
            "baseline_weight_profile": base_wp,
            "current_weight_profile": cur_wp,
            "profile_mismatch": True,
            "checked_metrics": 0,
            "passed": False,
            "deltas": [],
            "error": msg,
        }, [msg]

    base = _extract_baseline_summary(baseline_doc)
    deltas: List[Dict[str, Any]] = []
    failures: List[str] = []

    def _check(metric: str, lower_is_better: bool, tol_pct: float, abs_guard_ms: float = 0.0) -> None:
        m_raw = measured_summary.get(metric)
        b_raw = base.get(metric)
        if m_raw is None or b_raw is None:
            return
        m_val = float(m_raw)
        b_val = float(b_raw)
        if b_val <= 0.0 or m_val <= 0.0:
            return
        delta_abs = m_val - b_val
        delta_pct = (delta_abs / b_val) * 100.0

        if lower_is_better:
            regressed_pct = delta_pct > tol_pct + 1e-9
            regressed_abs = (abs_guard_ms <= 0.0) or (delta_abs > abs_guard_ms + 1e-9)
            passed = not (regressed_pct and regressed_abs)
            rule = f"<= +{tol_pct:.1f}%" + (f" OR <= +{abs_guard_ms:.1f} ms" if abs_guard_ms > 0.0 else "")
        else:
            passed = delta_pct >= -(tol_pct + 1e-9)
            rule = f">= -{tol_pct:.1f}%"

        detail = f"{m_val:.2f} vs base {b_val:.2f} ({delta_pct:+.2f}%, {delta_abs:+.2f}; rule {rule})"
        deltas.append(
            {
                "metric": metric,
                "measured": round(m_val, 4),
                "baseline": round(b_val, 4),
                "delta_abs": round(delta_abs, 4),
                "delta_pct": round(delta_pct, 2),
                "lower_is_better": lower_is_better,
                "rule": rule,
                "passed": passed,
                "detail": detail,
            }
        )
        if not passed:
            failures.append(f"Baseline regression on {metric}: {detail}")

    _check("update_p50_ms", lower_is_better=True, tol_pct=max_regress_pct)
    _check("weighted_decode_tps", lower_is_better=False, tol_pct=max_decode_regress_pct)
    _check("cold_ttft_p50_ms", lower_is_better=True, tol_pct=max_ttft_regress_pct, abs_guard_ms=max_ttft_regress_ms)
    _check("warm_ttft_p50_ms", lower_is_better=True, tol_pct=max_ttft_regress_pct, abs_guard_ms=max_ttft_regress_ms)

    prefill_keys = sorted(
        {k for k in measured_summary if re.match(r"^prefill_\d+k_tps$", str(k))}
        & set(base.keys()),
        key=lambda x: int(re.findall(r"\d+", x)[0]),
    )
    for pk in prefill_keys:
        _check(pk, lower_is_better=False, tol_pct=max_regress_pct)

    passed = len(failures) == 0
    return {
        "baseline_path": baseline_path,
        "baseline_weight_profile": base_wp,
        "current_weight_profile": cur_wp,
        "profile_mismatch": False,
        "checked_metrics": len(deltas),
        "passed": passed,
        "deltas": deltas,
    }, failures


# ---------------------------------------------------------------------------
# Terminal & Markdown Reporting
# ---------------------------------------------------------------------------


def format_terminal_summary(report: Dict[str, Any]) -> str:
    s = report["summary"]
    p0 = report["phase0_preflight"]
    p0_drift = report.get("phase0_autopilot_drift", {})
    p1 = report["phase1_decode"]
    p2 = report["phase2_prefill"]
    p3 = report["phase3_concurrency"]
    p4 = report["phase4_guards"]
    p4a = report.get("phase4a_hermes_cache", {})
    p4b = report.get("phase4b_long_ctx_decode", {})
    p4c = report.get("phase4c_telemetry", {})
    vram = report["os_vram_telemetry"]

    lines: List[str] = []
    lines.append("=" * 78)
    lines.append(
        f"Valinor Native Tier 2 Dev Server Proxy [{report['verdict']}] "
        f"| {p0['model']} ({p0['arch']}, TP={p0['world_size']}, ctx={p0['max_model_len']}) "
        f"| wall={report['wall_time_s']:.1f}s"
    )
    lines.append("=" * 78)
    if isinstance(p0_drift, dict) and not p0_drift.get("skipped", True):
        lines.append(f"  Phase 0 Autopilot Drift: {p0_drift.get('detail', '')}")

    wp = report.get("weight_profile") or p1.get("weight_profile") or WEIGHT_PROFILE_AGENTIC
    max_tok_disp = p1.get("max_tokens") or report.get("config", {}).get("max_tokens")
    chat_w_ttft = p1.get("chat_warm_ttft_p50_ms")
    chat_w_str = f" | chat_warm_ttft={chat_w_ttft:.1f} ms" if chat_w_ttft is not None else ""
    lines.append(
        f"  Decode (Phase 1, {p1['elapsed_s']:.1f}s, profile={wp}, max_tokens={max_tok_disp}): "
        f"weighted={s['weighted_decode_tps']:.2f} t/s | "
        f"upd_p50={s['update_p50_ms']:.2f} ms | upd_p99={s['update_p99_ms']:.2f} ms | "
        f"tok/upd={s['tokens_per_update_median']:.2f} | cold_ttft={s['cold_ttft_p50_ms']:.1f} ms{chat_w_str}"
    )
    ce_guard = p1.get("content_emission_guard")
    if isinstance(ce_guard, dict) and ce_guard.get("enforced"):
        lines.append(f"    Content Emission Guard: {ce_guard.get('detail', '')}")

    if p2.get("skipped"):
        lines.append(f"  Prefill (Phase 2): SKIPPED ({p2.get('reason', '--skip-prefill')})")
    else:
        pf_parts: List[str] = []
        for entry in report["prefill"]:
            if entry.get("skipped"):
                pf_parts.append(f"{entry['label']}=SKIP")
            else:
                pf_parts.append(
                    f"{entry['label']}({int(round(entry.get('prompt_tokens_median', 0)))}t)={entry.get('pp_tps_median', 0.0):.1f} t/s"
                )
        lines.append(f"  Prefill (Phase 2, {p2['elapsed_s']:.1f}s): " + " | ".join(pf_parts))

    if p3.get("skipped"):
        lines.append(f"  Concurrency (Phase 3): SKIPPED ({p3.get('reason', '')})")
    elif p3.get("aggregate_decode_tps") is None or not p3.get("passed", True):
        err_txt = p3.get("error") or p3.get("reason") or "failed"
        lines.append(
            f"  Concurrency (Phase 3, {p3.get('elapsed_s', 0.0):.1f}s, N={p3.get('concurrency', 0)}): "
            f"FAIL ({err_txt})"
        )
    else:
        ps = p3.get("per_stream_decode_tps") or {}
        agg_v = p3.get("aggregate_decode_tps")
        p99_v = p3.get("update_p99_ms")
        agg_str = f"{agg_v:.1f} t/s" if agg_v is not None else "n/a"
        p99_str = f"{p99_v:.2f} ms" if p99_v is not None else "n/a"
        lines.append(
            f"  Concurrency (Phase 3, {p3.get('elapsed_s', 0.0):.1f}s, N={p3.get('concurrency', 0)}): "
            f"agg={agg_str} | "
            f"stream min/med/max={ps.get('min', 0.0):.1f}/{ps.get('median', 0.0):.1f}/{ps.get('max', 0.0):.1f} t/s | "
            f"upd_p99={p99_str}"
        )

    if p4.get("skipped"):
        lines.append("  Guards (Phase 4): SKIPPED (--no-phase4)")
    else:
        w_ttft = s.get("warm_ttft_p50_ms")
        w_str = f"{w_ttft:.1f} ms" if w_ttft is not None else "n/a"
        c4 = p4.get("checks", {})
        t2_cached = c4.get("turn2_warm_prefix_cache", {}).get("cached_tokens", 0)
        t4_ctok = c4.get("turn4_unlimited_max_tokens", {}).get("completion_tokens", 0)
        t4_fr = c4.get("turn4_unlimited_max_tokens", {}).get("finish_reason")
        lines.append(
            f"  Guards (Phase 4, {p4['elapsed_s']:.1f}s): "
            f"{'PASS' if p4['passed'] else 'FAIL'} | warm_ttft={w_str} (cached={t2_cached}t) | "
            f"unlimited_out={t4_ctok}t ({t4_fr})"
        )
        if isinstance(p4a, dict) and not p4a.get("skipped"):
            lines.append(f"    Phase 4A Hermes Cache ({p4a.get('elapsed_s', 0.0):.1f}s): {p4a.get('detail', '')}")
        if isinstance(p4b, dict):
            if p4b.get("skipped"):
                lines.append(f"    Phase 4B Long-Ctx Decode: SKIPPED ({p4b.get('reason', '')})")
            else:
                lines.append(
                    f"    Phase 4B Long-Ctx Decode ({p4b.get('elapsed_s', 0.0):.1f}s): "
                    f"{'PASS' if p4b.get('pass') else 'FAIL'} | {p4b.get('detail', '')}"
                )
        if isinstance(p4c, dict):
            if p4c.get("skipped"):
                lines.append(f"    Phase 4C Live Telemetry: SKIPPED ({p4c.get('reason', '')})")
            else:
                lines.append(f"    Phase 4C Live Telemetry: {p4c.get('detail', '')}")

    spill = vram.get("wddm_shared_spill_mib")
    spill_str = f"{spill:.3f} MiB" if spill is not None else "n/a"
    loc = vram.get("peak_local_mib")
    bud = vram.get("dxgi_local_budget_mib")
    loc_str = f"{loc:.1f}" if loc is not None else "n/a"
    bud_str = f"{bud:.1f}" if bud is not None else "n/a"
    lines.append(
        f"  OS/VRAM ({vram['observer_method']}): "
        f"{'PASS' if vram['passed'] else 'FAIL'} | wddm_spill={spill_str} | "
        f"peak_local={loc_str} / budget={bud_str} MiB | cold_cache_violations={s['cold_cache_violations']}"
    )

    bc = report.get("baseline_comparison")
    if isinstance(bc, dict) and (bc.get("deltas") or bc.get("profile_mismatch")):
        lines.append("-" * 78)
        lines.append(f"  Baseline Comparison ({bc['baseline_path']}) -> {'PASS' if bc['passed'] else 'FAIL'}:")
        if bc.get("profile_mismatch"):
            lines.append(f"    [FAIL] weight_profile        : {bc.get('error', 'mismatch')}")
        for d in bc.get("deltas", []):
            mark = "PASS" if d["passed"] else "FAIL"
            lines.append(f"    [{mark}] {d['metric']:<22s}: {d['detail']}")

    if report.get("failures"):
        lines.append("-" * 78)
        lines.append(f"  FAILURES ({len(report['failures'])}):")
        for fmsg in report["failures"]:
            lines.append(f"    - {fmsg}")
    lines.append("=" * 78)
    return "\n".join(lines)


def format_markdown_summary(report: Dict[str, Any]) -> str:
    s = report["summary"]
    p0 = report["phase0_preflight"]
    p0_drift = report.get("phase0_autopilot_drift", {})
    p1 = report["phase1_decode"]
    p3 = report["phase3_concurrency"]
    p4 = report["phase4_guards"]
    p4a = report.get("phase4a_hermes_cache", {})
    p4b = report.get("phase4b_long_ctx_decode", {})
    p4c = report.get("phase4c_telemetry", {})
    vram = report["os_vram_telemetry"]

    wp = report.get("weight_profile") or p1.get("weight_profile") or WEIGHT_PROFILE_AGENTIC
    weights_map = report.get("weights") or p1.get("weights") or {}
    weights_inline = ", ".join(f"`{k}`={v:.2f}" for k, v in weights_map.items())
    md: List[str] = [
        f"# Valinor Native Tier 2 Dev Server Proxy Report (`{report['verdict']}`)",
        "",
        f"- **Provenance Tier:** `{report['provenance_tier']}` (schema v{report['schema_version']})",
        f"- **Weight Profile:** `{wp}`" + (f" ({weights_inline})" if weights_inline else ""),
        f"- **Model:** `{p0['model']}` (`{p0['arch']}`, `TP={p0['world_size']}`, `ctx={p0['max_model_len']}`)",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **Total Wall Time:** `{report['wall_time_s']:.2f} s`",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Weighted Decode (`{wp}`, `max_tokens={report['config']['max_tokens']}`, `temp={report['config']['temperature']}`) | `{s['weighted_decode_tps']:.2f} tok/s` |",
        f"| Update Latency `p50` / `p99` | `{s['update_p50_ms']:.2f} ms` / `{s['update_p99_ms']:.2f} ms` |",
        f"| Tokens per Update (median) | `{s['tokens_per_update_median']:.2f}` |",
        f"| Cold TTFT `p50` | `{s['cold_ttft_p50_ms']:.2f} ms` |",
        f"| Chat Warm TTFT `p50` (Turns 2-4) | `{s['chat_warm_ttft_p50_ms']:.2f} ms` |" if s.get("chat_warm_ttft_p50_ms") is not None else "| Chat Warm TTFT `p50` (Turns 2-4) | `n/a` |",
        f"| Warm Prefix TTFT (Phase 4) | `{s['warm_ttft_p50_ms']:.2f} ms` |" if s.get("warm_ttft_p50_ms") is not None else "| Warm Prefix TTFT (Phase 4) | `n/a` |",
    ]
    for entry in report["prefill"]:
        if not entry.get("skipped"):
            md.append(
                f"| Cold Prefill `{entry['label']}` (`~{int(round(entry.get('prompt_tokens_median', 0)))}` tok) | `{entry.get('pp_tps_median', 0.0):.2f} tok/s` |"
            )
    if not p3.get("skipped"):
        agg_v = p3.get("aggregate_decode_tps")
        if agg_v is not None:
            md.append(f"| Concurrency (`N={p3['concurrency']}`) Aggregate Decode | `{agg_v:.2f} tok/s` |")
        else:
            md.append(f"| Concurrency (`N={p3['concurrency']}`) Aggregate Decode | `FAIL ({p3.get('error', 'n/a')})` |")
    if vram.get("wddm_shared_spill_mib") is not None:
        md.append(f"| WDDM Shared Spill | `{vram['wddm_shared_spill_mib']:.3f} MiB` |")
    if isinstance(p0_drift, dict) and not p0_drift.get("skipped", True):
        md.append(f"| Phase 0 Autopilot VRAM Drift | `{'PASS' if p0_drift.get('pass') else 'FAIL'}` (`{p0_drift.get('drift_mib')} MiB` / `{p0_drift.get('drift_pct')}%`) |")
    md.append(f"| Cold Cache Violations | `{s['cold_cache_violations']}` |")
    md.append(f"| Phase 4 SWA/Cache/Protocol Guard | `{'PASS' if p4.get('passed') else 'FAIL'}` |")
    if isinstance(p4a, dict) and not p4a.get("skipped"):
        md.append(f"| Phase 4A Hermes Multi-Turn Cache | `{'PASS' if p4a.get('pass') else 'FAIL'}` |")
    if isinstance(p4b, dict) and not p4b.get("skipped"):
        md.append(f"| Phase 4B Long-Ctx Decode Scaling | `{'PASS' if p4b.get('pass') else 'FAIL'}` (`delta={p4b.get('delta_ms')} ms`) |")
    if isinstance(p4c, dict) and not p4c.get("skipped"):
        md.append(f"| Phase 4C Live Semantic Telemetry | `{'PASS' if p4c.get('pass') else 'FAIL'}` |")

    ce_guard = p1.get("content_emission_guard")
    if isinstance(ce_guard, dict) and ce_guard.get("enforced"):
        md.append(f"| Agentic Content Emission Guard (`content_chars > 0`) | `{'PASS' if ce_guard.get('passed') else 'FAIL'}` |")

    md.extend([
        "",
        "## Phase 1 Per-Category Breakdown",
        "",
        "| Category | Weight | Decode tok/s | Update p50 ms | Update p99 ms | tok/upd | Cold TTFT ms | Content Chars | Reasoning Chars | Finish |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for cat, cm in p1["categories"].items():
        frs = ",".join(str(x or "?") for x in cm.get("finish_reasons", [])) or "-"
        md.append(
            f"| `{cat}` | {cm['weight']:.2f} | {cm['decode_tps_median']:.2f} | {cm['update_p50_ms']:.2f} | "
            f"{cm['update_p99_ms']:.2f} | {cm['tokens_per_update_median']:.2f} | {cm['ttft_p50_ms']:.2f} | "
            f"{int(cm.get('content_chars', 0))} | {int(cm.get('reasoning_chars', 0))} | `{frs}` |"
        )

    bc = report.get("baseline_comparison")
    if isinstance(bc, dict) and (bc.get("deltas") or bc.get("profile_mismatch")):
        md.extend(["", f"## Baseline Comparison (`{bc['baseline_path']}`)", ""])
        if bc.get("profile_mismatch"):
            md.append(f"- **FAIL (Weight Profile Mismatch):** {bc.get('error', '')}")
        if bc.get("deltas"):
            md.extend(["| Metric | Measured | Baseline | Delta % | Status |", "|---|---:|---:|---:|:---:|"])
            for d in bc["deltas"]:
                md.append(
                    f"| `{d['metric']}` | {d['measured']:.2f} | {d['baseline']:.2f} | {d['delta_pct']:+.2f}% | {'PASS' if d['passed'] else 'FAIL'} |"
                )

    if report.get("failures"):
        md.extend(["", "## Failures", ""])
        for fmsg in report["failures"]:
            md.append(f"- {fmsg}")
    md.append("")
    return "\n".join(md)


# ---------------------------------------------------------------------------
# Orchestrator & CLI
# ---------------------------------------------------------------------------


def parse_prefill_depths(raw: str) -> List[int]:
    out: List[int] = []
    for tok in raw.split(","):
        s = tok.strip()
        if not s:
            continue
        v = int(s)
        if v < 32:
            raise ValueError(f"Invalid prefill depth {v} (must be >= 32)")
        out.append(v)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Valinor Native Tier 2 Fast Real-Server Proxy Benchmark & Regression Guard"
    )
    p.add_argument("--url", default="http://127.0.0.1:9931", help="Target valinor-server base URL")
    p.add_argument("--api-key", default="", help="Optional Bearer API key")
    p.add_argument(
        "--model",
        default="",
        help="Optional model ID override OR model GGUF path for Phase 0 --valinor-auto-dry-run",
    )
    p.add_argument("--out", type=pathlib.Path, default=None, help="Output JSON report path")
    p.add_argument("--markdown-out", type=pathlib.Path, default=None, help="Optional Markdown summary path")
    p.add_argument("--baseline", type=pathlib.Path, default=None, help="Optional baseline JSON for regression gate")
    p.add_argument(
        "--server-exe",
        "--server-bin",
        dest="server_exe",
        type=pathlib.Path,
        default=None,
        help="Optional valinor-server binary for SHA-256 & Phase 0 dry-run VRAM drift check",
    )
    p.add_argument("--model-path", type=pathlib.Path, default=None, help="Optional model GGUF path for --valinor-auto-dry-run --json")
    p.add_argument(
        "--draft-path",
        "--draft",
        dest="draft_path",
        type=pathlib.Path,
        default=None,
        help="Optional draft GGUF path for --valinor-auto-dry-run --json",
    )
    p.add_argument("--mmproj", type=pathlib.Path, default=None, help="Optional vision mmproj GGUF path for Phase 0 dry-run")
    p.add_argument("--dry-run-json", type=pathlib.Path, default=None, help="Optional pre-generated --valinor-auto-dry-run --json file for Phase 0 drift check")
    p.add_argument("--skip-phase0", action="store_true", help="Skip Phase 0 Autopilot-vs-Actual VRAM drift check")
    p.add_argument("--kv-k", default="", help="Optional KV K dtype passthrough for Phase 0 dry-run & Phase 4B KV byte estimation")
    p.add_argument("--kv-v", default="", help="Optional KV V dtype passthrough for Phase 0 dry-run & Phase 4B KV byte estimation")
    p.add_argument("--tp", type=int, default=0, help="Optional TP world-size override for Phase 0 --valinor-auto-dry-run")
    p.add_argument("--cache-ram", type=int, default=None, help="Optional --cache-ram MiB passthrough for Phase 0 dry-run")
    p.add_argument("--cache-disk", type=int, default=None, help="Optional --cache-disk MiB passthrough for Phase 0 dry-run")

    p.add_argument("--passes", type=int, default=2, help="Measured passes per Phase 1 category (default: 2)")
    p.add_argument("--warmup", type=int, default=1, help="Short warmup requests before Phase 1 (default: 1)")
    p.add_argument(
        "--legacy",
        action="store_true",
        help="Use exact 6-category legacy_bb6 corpus & weights (ADR-0012) for Gate G1C/G1D historical baseline comparison",
    )
    p.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (default: 0.0 greedy)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    p.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Max completion tokens for Phase 1 decode (default: 2048 for agentic_v1; 192 for --legacy)",
    )
    p.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        help="Optional Phase 1 reasoning_effort override (default: 'medium' for agentic_v1, server default for --legacy; pass 'server' to omit)",
    )
    p.add_argument("--burst-threshold-ms", type=float, default=2.0, help="SSE speculative burst-collapse threshold in ms (default: 2.0)")

    p.add_argument("--prefill-depths", default="1656,6024,11984,23648", help="Comma-separated Phase 2 prefill token depths")
    p.add_argument("--prefill-runs", type=int, default=2, help="Measured cold runs per prefill depth (default: 2)")
    p.add_argument("--prefill-warmup", type=int, default=1, help="Warmup runs at first prefill depth (default: 1)")
    p.add_argument("--skip-prefill", action="store_true", help="Skip Phase 2 cold prefill sweep")

    p.add_argument("--concurrency", default="auto", help="Phase 3 concurrent stream count or 'auto' (default: auto = min(8, detected_slots))")
    p.add_argument("--no-concurrency", "--skip-concurrency", dest="no_concurrency", action="store_true", help="Skip Phase 3 concurrency burst")
    p.add_argument("--no-phase4", "--skip-phase4", dest="no_phase4", action="store_true", help="Skip Phase 4 (4A/4B/4C) cache, long-ctx & telemetry guards")
    p.add_argument("--phase4-prefix-tokens", type=int, default=6000, help="Phase 4A shared prefix token target (default: 6000)")
    p.add_argument("--cache-disk-dir", type=pathlib.Path, default=None, help="Server .valkv disk cache directory for Phase 4A SSD write-storm audit")
    p.add_argument("--learned-prefixes-path", type=pathlib.Path, default=None, help="Server learned-prefixes.json path for Phase 4A compactness & stall audit")
    p.add_argument("--max-ctx", type=int, default=0, help="Optional server context cap override for Phase 0 dry-run & Phase 4B depths")
    p.add_argument("--skip-phase4b", action="store_true", help="Skip Phase 4B long-context decode scaling curve")
    p.add_argument("--calibrated-read-gbps", type=float, default=0.0, help="Calibrated sustained VRAM read BW (GB/s) for Phase 4B physical KV read model")
    p.add_argument("--kv-bytes-per-tok", type=float, default=0.0, help="Override full-attention KV bytes per token for Phase 4B physical KV read model")
    p.add_argument("--strict-hardening", action="store_true", help="Fail if telemetry endpoints or multi-turn/long-ctx capabilities are absent")

    p.add_argument("--check-wddm-spill", action="store_true", help="Enforce Windows WDDM Shared spill <= 0.1 MiB & DXGI LocalBudget")
    p.add_argument("--server-pid", type=int, default=None, help="Optional Windows valinor-server PID override")
    p.add_argument("--observer-interval", type=float, default=0.5, help="Background OS/VRAM poll interval in seconds (default: 0.5)")
    p.add_argument("--no-observer", action="store_true", help="Disable background OS/VRAM observer thread")

    p.add_argument("--max-regress-pct", type=float, default=2.0, help="Max allowed regression %% for update_p50_ms & prefill (default: 2.0)")
    p.add_argument("--max-decode-regress-pct", type=float, default=3.0, help="Max allowed regression %% for weighted_decode_tps (default: 3.0)")
    p.add_argument("--max-ttft-regress-pct", type=float, default=5.0, help="Max allowed regression %% for TTFT (default: 5.0)")
    p.add_argument("--max-ttft-regress-ms", type=float, default=5.0, help="Absolute ms guard paired with TTFT %% regression (default: 5.0)")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP socket timeout in seconds (default: 120.0)")
    return p


def run_benchmark(args: argparse.Namespace) -> Tuple[int, Dict[str, Any]]:
    t_total_start = time.perf_counter()
    depths = parse_prefill_depths(args.prefill_depths)
    client = HttpClient(args.url, api_key=args.api_key, timeout=args.timeout)

    all_failures: List[str] = []
    model_id_override, resolved_model_path = _resolve_model_args(args.model, args.model_path)

    # Phase 0: Pre-flight, Provenance & Autopilot-vs-Actual VRAM Drift Check
    phase0, phase0_drift, p0_errs = run_phase0_preflight(
        client=client,
        model_override=model_id_override,
        server_exe=args.server_exe,
        model_path=resolved_model_path,
        draft_path=args.draft_path,
        mmproj_path=args.mmproj,
        dry_run_json_path=args.dry_run_json,
        skip_phase0=bool(args.skip_phase0),
        max_ctx_override=int(args.max_ctx or 0),
        kv_k_override=str(args.kv_k or "").strip(),
        kv_v_override=str(args.kv_v or "").strip(),
        tp_override=int(getattr(args, "tp", 0) or 0),
        cache_ram_override=getattr(args, "cache_ram", None),
        cache_disk_override=getattr(args, "cache_disk", None),
    )
    all_failures.extend(p0_errs)

    # Detect whether server exposes full Valinor telemetry endpoints (/api/requests or rich /api/snapshot)
    preflight_snap = phase0.get("snapshot") if isinstance(phase0.get("snapshot"), dict) else {}
    req_probe_st, _, _ = client.get_json("/api/requests?limit=1", timeout=5.0)
    is_full_telemetry_server = (req_probe_st == 200) or any(
        k in preflight_snap for k in ("history", "metrics", "last")
    )

    # Start background OS/VRAM observer after Phase 0 confirms server is up
    observer = OsVramObserver(
        client=client,
        check_wddm_spill=bool(args.check_wddm_spill),
        server_pid=args.server_pid,
        world_size=int(phase0.get("world_size") or 1),
        interval_s=args.observer_interval,
        enabled=(not args.no_observer),
    )
    observer.start()

    model_id = phase0["model"]
    max_model_len = int(phase0.get("max_model_len") or 0)
    detected_slots = int(phase0.get("slot_count") or 1)
    dry_run_plan = phase0.get("autopilot_dry_run") if isinstance(phase0.get("autopilot_dry_run"), dict) else {}

    live_ws = max(1, int(phase0.get("world_size") or 1))
    eff_read_gbps = float(args.calibrated_read_gbps or 0.0)
    eff_wmma_tflops = 0.0
    if isinstance(dry_run_plan.get("ranks"), list) and dry_run_plan["ranks"]:
        # F-AUTO-03 / CAT5-B2(c): Clamp ranks[:live_ws] so 1x runs NEVER sum 2 GPUs' bandwidth or compute!
        active_ranks = [r for r in dry_run_plan["ranks"][:live_ws] if isinstance(r, dict)]
        if eff_read_gbps <= 0.0:
            bw_sum = sum(float(_finite_float(r.get("bandwidth_gbps")) or 0.0) for r in active_ranks)
            if bw_sum > 0.0:
                eff_read_gbps = bw_sum
        tf_sum = 0.0
        for r in active_ranks:
            tf = _finite_float(r.get("wmma_fp16_tflops") or r.get("wmma_tflops"))
            if tf is not None and tf > 0.0:
                tf_sum += float(tf)
            else:
                g_arch = str(r.get("gfx_arch") or r.get("arch") or "").lower()
                if "gfx12" in g_arch or "rdna4" in g_arch:
                    tf_sum += 195.0
                elif "gfx11" in g_arch or "rdna3" in g_arch:
                    tf_sum += 87.09
        if tf_sum > 0.0:
            eff_wmma_tflops = tf_sum

    eff_kv_k = str(args.kv_k or "").strip() or str(dry_run_plan.get("kv_k_dtype") or "q8")
    eff_kv_v = str(args.kv_v or "").strip() or str(dry_run_plan.get("kv_v_dtype") or "q4")

    legacy_weights = bool(getattr(args, "legacy", False))
    weight_profile, active_weights, _ = resolve_weight_profile_spec(legacy_weights)
    eff_max_tokens = resolve_phase1_max_tokens(getattr(args, "max_tokens", None), legacy_weights)
    eff_reasoning_effort = resolve_phase1_reasoning_effort(getattr(args, "reasoning_effort", None), legacy_weights)
    skip_prefill = bool(getattr(args, "skip_prefill", False))

    try:
        # Phase 1: Single-Stream HTTP/SSE Decode
        phase1, single_stream, p1_errs = run_phase1_decode(
            client=client,
            model=model_id,
            passes=args.passes,
            warmup=args.warmup,
            temperature=args.temp,
            seed=args.seed,
            max_tokens=eff_max_tokens,
            burst_threshold_ms=args.burst_threshold_ms,
            on_phase_change=observer.set_phase,
            legacy_weights=legacy_weights,
            reasoning_effort=eff_reasoning_effort,
        )
        all_failures.extend(p1_errs)

        # Phase 2: Fast Cold Prefill Sweep
        phase2, prefill_list, calibrated_cpt, p2_errs = run_phase2_prefill(
            client=client,
            model=model_id,
            depths=depths,
            max_model_len=max_model_len,
            prefill_runs=args.prefill_runs,
            prefill_warmup=args.prefill_warmup,
            temperature=args.temp,
            seed=args.seed,
            burst_threshold_ms=args.burst_threshold_ms,
            on_phase_change=observer.set_phase,
            skip_prefill=skip_prefill,
        )
        all_failures.extend(p2_errs)

        # Phase 3: Concurrency Burst
        phase3, p3_errs = run_phase3_concurrency(
            client=client,
            model=model_id,
            concurrency_spec=str(args.concurrency),
            no_concurrency=bool(args.no_concurrency),
            detected_slots=detected_slots,
            temperature=args.temp,
            seed=args.seed,
            burst_threshold_ms=args.burst_threshold_ms,
            on_phase_change=observer.set_phase,
        )
        all_failures.extend(p3_errs)

        # Count completed requests & cold prefill peak ahead of Phase 4C
        # Multi-turn chat passes send N sequential HTTP turns; count each completed turn!
        p1_ok_count = sum(1 for r in phase1.get("warmup_records", []) if r.get("ok")) + sum(
            (int(r.get("completed_turns") or 0) if r.get("multi_turn") else (1 if r.get("ok") else 0))
            for recs in single_stream.values()
            for r in recs
        )
        p2_ok_count = (1 if (phase2.get("warmup") and int(phase2["warmup"].get("prompt_tokens") or 0) > 0) else 0) + sum(
            int(e.get("runs") or 0) for e in prefill_list if not e.get("skipped")
        )
        p3_ok_count = (
            (int(phase3.get("ok_streams") or 0) + (1 if phase3.get("warmup_ok") else 0))
            if not phase3.get("skipped")
            else 0
        )

        cold_pf_candidates: List[float] = []
        for entry in prefill_list:
            if entry.get("skipped"):
                continue
            for v in entry.get("pp_tps", []):
                fv = _finite_float(v)
                if fv is not None and fv > 0.0:
                    cold_pf_candidates.append(fv)
            for v in entry.get("server_prompt_per_second", []):
                fv = _finite_float(v)
                if fv is not None and fv > 0.0:
                    cold_pf_candidates.append(fv)
        if not cold_pf_candidates:
            for recs in single_stream.values():
                for r in recs:
                    if r.get("ok"):
                        for k in ("server_pp_tps", "pp_tps"):
                            fv = _finite_float(r.get(k))
                            if fv is not None and fv > 0.0:
                                cold_pf_candidates.append(fv)
        cold_prefill_peak_tps = max(cold_pf_candidates) if cold_pf_candidates else 0.0

        # Phase 4: 4A (Hermes Multi-Turn Cache) + 4B (Long-Ctx Decode) + 4C (Live Telemetry)
        phase4, phase4a, phase4b, phase4c, p4_errs = run_phase4_guards(
            client=client,
            model=model_id,
            max_model_len=max_model_len,
            target_prefix_tokens=args.phase4_prefix_tokens,
            chars_per_token=calibrated_cpt,
            temperature=args.temp,
            seed=args.seed,
            burst_threshold_ms=args.burst_threshold_ms,
            no_phase4=bool(args.no_phase4),
            on_phase_change=observer.set_phase,
            arch=str(phase0.get("arch") or "unknown"),
            world_size=int(phase0.get("world_size") or 1),
            active_draft_n_max=int(phase0.get("active_draft_n_max") or 0),
            greedy_tokens_per_update=float(phase1.get("tokens_per_update_median") or 0.0),
            cache_disk_dir=args.cache_disk_dir,
            learned_prefixes_path=args.learned_prefixes_path,
            max_ctx_override=int(args.max_ctx or 0),
            skip_phase4b=bool(args.skip_phase4b),
            calibrated_read_gbps=eff_read_gbps,
            peak_wmma_tflops=eff_wmma_tflops,
            kv_bytes_per_tok=float(args.kv_bytes_per_tok or 0.0),
            kv_k_dtype=eff_kv_k,
            kv_v_dtype=eff_kv_v,
            strict_hardening=bool(args.strict_hardening),
            prior_completed_requests=(p1_ok_count + p2_ok_count + p3_ok_count),
            cold_prefill_peak_tps=cold_prefill_peak_tps,
            is_full_telemetry_server=is_full_telemetry_server,
        )
        all_failures.extend(p4_errs)
    finally:
        os_vram = observer.stop_and_summarize(preflight_snapshot=phase0.get("snapshot"))

    if not os_vram["passed"]:
        all_failures.append(f"OS/VRAM guard failed: {os_vram['detail']}")

    total_cold_cache_violations = int(phase1.get("cold_cache_violations", 0)) + int(
        phase2.get("cold_cache_violations", 0)
    )

    hardening_gates = {
        "phase0_autopilot_drift": bool(phase0_drift.get("pass", True)),
        "phase4a_hermes_cache": bool(phase4a.get("pass", True)),
        "phase4b_long_ctx_decode": bool(phase4b.get("pass", True)),
        "phase4c_telemetry": bool(phase4c.get("pass", True)),
    }
    failed_hardening_gates = [k for k, ok in hardening_gates.items() if not ok]
    hardening_summary: Dict[str, Any] = {
        "strict_hardening": bool(args.strict_hardening),
        "phase0_autopilot_drift_passed": hardening_gates["phase0_autopilot_drift"],
        "phase4a_hermes_cache_passed": hardening_gates["phase4a_hermes_cache"],
        "phase4b_long_ctx_decode_passed": hardening_gates["phase4b_long_ctx_decode"],
        "phase4c_telemetry_passed": hardening_gates["phase4c_telemetry"],
        "all_hardening_passed": len(failed_hardening_gates) == 0,
        "failed_gates": failed_hardening_gates,
    }

    phase4_agentic: Dict[str, Any] = {
        "skipped": bool(phase4.get("skipped", False)),
        "pass": bool(phase4.get("passed", True)),
        "passed": bool(phase4.get("passed", True)),
        "warm_ttft_ms": phase4.get("warm_ttft_ms"),
        "phase4a_passed": bool(phase4a.get("pass", True)),
        "phase4b_passed": bool(phase4b.get("pass", True)),
        "phase4c_passed": bool(phase4c.get("pass", True)),
        "checks": phase4.get("checks", {}),
    }

    content_guard = phase1.get("content_emission_guard", {"enforced": False, "passed": True, "detail": "not evaluated"})
    summary: Dict[str, Any] = {
        "weight_profile": weight_profile,
        "max_tokens": eff_max_tokens,
        "weighted_decode_tps": phase1["weighted_decode_tps"],
        "update_p50_ms": phase1["update_p50_ms"],
        "update_p99_ms": phase1["update_p99_ms"],
        "tokens_per_update_median": phase1["tokens_per_update_median"],
        "cold_ttft_p50_ms": phase1["cold_ttft_p50_ms"],
        "chat_warm_ttft_p50_ms": phase1.get("chat_warm_ttft_p50_ms"),
        "warm_ttft_p50_ms": phase4.get("warm_ttft_ms"),
        "agentic_content_emission_passed": bool(content_guard.get("passed", True)),
        "concurrency_aggregate_decode_tps": phase3.get("aggregate_decode_tps"),
        "concurrency_streams": phase3.get("concurrency", 0) if not phase3.get("skipped") else 0,
        "wddm_shared_spill_mib": os_vram.get("wddm_shared_spill_mib"),
        "peak_local_mib": os_vram.get("peak_local_mib"),
        "dxgi_local_budget_mib": os_vram.get("dxgi_local_budget_mib"),
        "cold_cache_violations": total_cold_cache_violations,
        "phase4_passed": bool(phase4.get("passed", True)),
        "phase0_autopilot_drift_passed": bool(phase0_drift.get("pass", True)),
        "autopilot_vram_drift_mib": phase0_drift.get("drift_mib"),
        "phase4a_passed": bool(phase4a.get("pass", True)),
        "phase4b_passed": bool(phase4b.get("pass", True)),
        "long_ctx_decode_delta_ms": phase4b.get("delta_ms"),
        "phase4c_passed": bool(phase4c.get("pass", True)),
        "hardening_passed": hardening_summary["all_hardening_passed"],
    }
    for entry in prefill_list:
        if not entry.get("skipped") and entry.get("summary_key"):
            summary[entry["summary_key"]] = entry.get("pp_tps_median", 0.0)

    baseline_cmp: Optional[Dict[str, Any]] = None
    if args.baseline is not None:
        if not args.baseline.is_file():
            all_failures.append(f"--baseline file not found: {args.baseline}")
        else:
            bdoc = json.loads(args.baseline.read_text(encoding="utf-8"))
            baseline_cmp, b_errs = compare_against_baseline(
                measured_summary=summary,
                baseline_doc=bdoc,
                baseline_path=str(args.baseline),
                max_regress_pct=args.max_regress_pct,
                max_decode_regress_pct=args.max_decode_regress_pct,
                max_ttft_regress_pct=args.max_ttft_regress_pct,
                max_ttft_regress_ms=args.max_ttft_regress_ms,
                current_weight_profile=weight_profile,
            )
            all_failures.extend(b_errs)

    guards: List[Dict[str, Any]] = [
        {
            "name": "preflight_health",
            "passed": len(p0_errs) == 0,
            "detail": "ok" if not p0_errs else "; ".join(p0_errs),
        },
        {
            "name": "phase0_autopilot_drift",
            "passed": bool(phase0_drift.get("pass", True)),
            "detail": phase0_drift.get("detail") or phase0_drift.get("reason", "skipped"),
        },
        {
            "name": "cold_cache_hygiene",
            "passed": total_cold_cache_violations == 0,
            "detail": f"cold_cache_violations={total_cold_cache_violations} (required 0)",
        },
        {
            "name": "agentic_content_emission",
            "passed": bool(content_guard.get("passed", True)),
            "detail": str(content_guard.get("detail", "")),
        },
        {
            "name": "phase4_swa_cache_protocol",
            "passed": bool(phase4.get("passed", True)),
            "detail": "skipped" if phase4.get("skipped") else ("PASS" if phase4.get("passed") else "; ".join(p4_errs)),
        },
        {
            "name": "phase4a_hermes_cache",
            "passed": bool(phase4a.get("pass", True)),
            "detail": phase4a.get("detail", ""),
        },
        {
            "name": "phase4b_long_ctx_decode",
            "passed": bool(phase4b.get("pass", True)),
            "detail": phase4b.get("detail", ""),
        },
        {
            "name": "phase4c_telemetry",
            "passed": bool(phase4c.get("pass", True)),
            "detail": phase4c.get("detail", ""),
        },
        {
            "name": "os_vram_wddm_spill",
            "passed": bool(os_vram["passed"]),
            "detail": os_vram["detail"],
        },
    ]
    if baseline_cmp is not None:
        guards.append(
            {
                "name": "baseline_regression_gate",
                "passed": bool(baseline_cmp["passed"]),
                "detail": f"{baseline_cmp['checked_metrics']} metrics checked",
            }
        )

    wall_time_s = round(time.perf_counter() - t_total_start, 3)
    overall_pass = len(all_failures) == 0
    exit_code = 0 if overall_pass else 1

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "provenance_tier": PROVENANCE_TIER,
        "tool": TOOL_NAME,
        "weight_profile": weight_profile,
        "weights": dict(active_weights),
        "timestamp_utc": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
        "host": {
            "hostname": platform.node(),
            "os": platform.platform(),
            "python": platform.python_version(),
        },
        "wall_time_s": wall_time_s,
        "verdict": "PASS" if overall_pass else "FAIL",
        "exit_code": exit_code,
        "config": {
            "url": args.url,
            "model": model_id,
            "passes": args.passes,
            "warmup": args.warmup,
            "temperature": args.temp,
            "seed": args.seed,
            "max_tokens": eff_max_tokens,
            "reasoning_effort": eff_reasoning_effort,
            "unique_nonce": True,
            "burst_threshold_ms": args.burst_threshold_ms,
            "prefill_depths": depths,
            "prefill_skipped": skip_prefill,
            "prefill_runs": args.prefill_runs,
            "prefill_warmup": args.prefill_warmup,
            "concurrency": args.concurrency,
            "concurrency_skipped": bool(phase3.get("skipped")),
            "phase4_enabled": not args.no_phase4,
            "phase4b_enabled": (not args.no_phase4) and (not args.skip_phase4b),
            "strict_hardening": bool(args.strict_hardening),
            "cache_disk_dir": str(args.cache_disk_dir) if args.cache_disk_dir is not None else None,
            "learned_prefixes_path": str(args.learned_prefixes_path) if args.learned_prefixes_path is not None else None,
            "check_wddm_spill": bool(args.check_wddm_spill),
            "weight_profile": weight_profile,
            "legacy_weights": legacy_weights,
            "weights": dict(active_weights),
            "thresholds": {
                "max_regress_pct": args.max_regress_pct,
                "max_decode_regress_pct": args.max_decode_regress_pct,
                "max_ttft_regress_pct": args.max_ttft_regress_pct,
                "max_ttft_regress_ms": args.max_ttft_regress_ms,
                "max_wddm_shared_spill_mib": 0.1,
            },
        },
        "phase0_preflight": phase0,
        "phase0_autopilot_drift": phase0_drift,
        "summary": summary,
        "single_stream": single_stream,
        "phase1_decode": phase1,
        "prefill": prefill_list,
        "phase2_prefill": phase2,
        "phase3_concurrency": phase3,
        "phase4_guards": phase4,
        "phase4_agentic": phase4_agentic,
        "phase4a_hermes_cache": phase4a,
        "phase4b_long_ctx_decode": phase4b,
        "phase4c_telemetry": phase4c,
        "hardening_summary": hardening_summary,
        "os_vram_telemetry": os_vram,
        "guards": guards,
        "baseline_comparison": baseline_cmp,
        "failures": all_failures,
    }
    return exit_code, report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
        parse_prefill_depths(args.prefill_depths)
        if str(args.concurrency).strip().lower() != "auto":
            if int(args.concurrency) < 1:
                raise ValueError("--concurrency must be >= 1 or 'auto'")
    except (SystemExit, ValueError) as exc:
        if isinstance(exc, SystemExit):
            raise
        print(f"[dev_server_bench] argument error: {exc}", file=sys.stderr)
        return 2

    rc, report = run_benchmark(args)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(format_markdown_summary(report), encoding="utf-8")

    print(format_terminal_summary(report))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
