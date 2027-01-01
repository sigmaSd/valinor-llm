#!/usr/bin/env python3
"""Comprehensive mock-HTTP self-test suite for Valinor Native dev_server_bench.py.

Verifies WP-H1 Phase 0 live Autopilot-vs-Actual VRAM drift check and WP-H4
Phase 4A (Hermes 6-turn cache torture), Phase 4B (long-context decode scaling),
and Phase 4C (live semantic telemetry contract) across both positive PASS paths
and red-team negative FAIL paths.

Clean-room, 100% Python 3 standard library only; runs completely offline in < 5s.
"""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import os
import pathlib
import socketserver
import stat
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple


SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import dev_server_bench as dsb  # noqa: E402


# ---------------------------------------------------------------------------
# Full-Featured Localhost Mock Valinor Native Server (Multi-Turn + Telemetry)
# ---------------------------------------------------------------------------


class _HardeningMockConfig:
    def __init__(self) -> None:
        self.model_id = "mock-muse-glimmer-1.5-30b"
        self.arch = "muse-glimmer"
        self.world_size = 1
        self.max_model_len = 65536
        self.slot_count = 4
        self.active_draft_n_max = 15

        # VRAM telemetry (MiB)
        self.actual_vram_mib = 14920.0
        self.vram_total_mib = 16384.0
        self.use_gpu_list_vram = True  # gpus[0].vram_used vs metrics.memory.GPU0

        # Timing knobs (fast for < 5s suite while staying strictly > 2.0 ms burst threshold)
        self.base_burst_delay_s = 0.0025  # 2.5 ms per burst
        self.bursts_per_request = 2
        self.tokens_per_burst = 4
        self.cold_prefill_tps = 2600.0

        # Synthetic cache filesystem paths
        self.cache_disk_dir: Optional[pathlib.Path] = None
        self.learned_prefixes_path: Optional[pathlib.Path] = None

        # Red-team fault injection knobs
        self.inject_drop_prefix_continuity_turn2 = False
        self.inject_ssd_write_storm_files = 0  # write N unpinned .valkv files during Turns 2..5
        self.inject_one_pinned_promotion = False  # healthy single pinned promotion on Turn 2
        self.inject_async_pinned_promotion_turn2_to_turn3 = False  # CAT5-H1: pin Turn 2, .valkv lands Turn 3
        self.inject_skip_learned_prefixes_write = False  # CAT5-H1: pin > 0 with missing learned-prefixes.json
        self.inject_ram_reupload_hits = 0
        self.inject_warm_ttft_stall_s = 0.0
        self.inject_pretty_learned_prefixes = False
        self.inject_rewrite_learned_prefixes_each_warm_turn = False
        self.inject_temp07_acceptance_collapse = False
        self.inject_turn4_truncate_256 = False
        self.inject_swa_503_on_divergent = False
        self.inject_long_ctx_32k_extra_delay_s = 0.0  # e.g. 0.0052s (+5.2 ms)
        self.inject_bad_draft_acceptance: Optional[float] = None  # e.g. 4.2
        self.inject_bad_draft_mean_len: Optional[float] = None  # e.g. 0.5
        self.inject_zero_prefill_history = False
        self.inject_inflated_warm_prefill_tps: Optional[float] = None  # e.g. 50000.0
        self.inject_truncate_request_log = False
        self.inject_reasoning_only_substring: Optional[str] = None  # emits reasoning_content ONLY (content_chars=0)
        self.recorded_post_bodies: List[Dict[str, Any]] = []

        # Live mutable server state
        self.lock = threading.Lock()
        self.cached_conversations: List[Tuple[str, int]] = []  # (rendered_prefix_text, total_tokens)
        self.hermes_turn_counter = 0
        self.cache_ram_hits_total = 0
        self.cache_disk_writes_bytes_total = 0
        self.cache_disk_pinned_writes_bytes_total = 0
        self.cache_disk_unpinned_writes_bytes_total = 0
        self.cache_disk_entries = 0
        self.learned_prefixes_pinned = 0
        self.learned_prefix_hits_total = 0
        self.spec_steps_total = 0
        self.spec_accepted_tokens_total = 0
        self.spec_drafted_tokens_total = 0
        self.spec_accepted_draft_tokens_total = 0
        self.prefill_history: List[float] = [0.0, 0.0, 0.0]
        self.decode_history: List[float] = [0.0, 0.0, 0.0]
        self.requests_log: List[Dict[str, Any]] = []


class _ThreadingHardeningServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: Tuple[str, int], cfg: _HardeningMockConfig) -> None:
        self.cfg = cfg
        super().__init__(server_address, _HardeningMockHandler)


def _render_messages_canonical(messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = str(m.get("content", ""))
        reasoning = str(m.get("reasoning_content", ""))
        parts.append(f"<|{role}|>{reasoning}{content}<|end|>")
    return "".join(parts)


def _approx_tokens(text: str) -> int:
    return max(1, int(round(len(text) / 4.0)))


def _sleep_precise(seconds: float) -> None:
    """Short wait that always releases the GIL so the loopback client thread can read each SSE chunk."""
    if seconds <= 0.0:
        return
    deadline = time.perf_counter() + seconds
    time.sleep(seconds)
    while time.perf_counter() < deadline:
        time.sleep(0)


class _HardeningMockHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, code: int, text: str) -> None:
        body = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _write_chunk(self, payload: bytes) -> None:
        if not payload:
            return
        self.wfile.write(f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n")
        self.wfile.flush()

    def _finish_chunked(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def do_GET(self) -> None:  # noqa: N802
        cfg: _HardeningMockConfig = self.server.cfg  # type: ignore[attr-defined]
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "engine": "valinor-native",
                    "model_loaded": True,
                    "model": cfg.model_id,
                    "arch": cfg.arch,
                    "world_size": cfg.world_size,
                },
            )
            return

        if path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": cfg.model_id,
                            "object": "model",
                            "max_model_len": cfg.max_model_len,
                            "meta": {
                                "architecture": cfg.arch,
                                "context_length": cfg.max_model_len,
                            },
                        }
                    ],
                },
            )
            return

        if path == "/metrics":
            with cfg.lock:
                lines = [
                    "# TYPE valinor_cache_ram_hits_total counter",
                    f"valinor_cache_ram_hits_total {cfg.cache_ram_hits_total}",
                    "# TYPE valinor_cache_disk_writes_bytes_total counter",
                    f"valinor_cache_disk_writes_bytes_total {cfg.cache_disk_writes_bytes_total}",
                    "# TYPE valinor_cache_disk_pinned_writes_bytes_total counter",
                    f"valinor_cache_disk_pinned_writes_bytes_total {cfg.cache_disk_pinned_writes_bytes_total}",
                    "# TYPE valinor_cache_disk_unpinned_writes_bytes_total counter",
                    f"valinor_cache_disk_unpinned_writes_bytes_total {cfg.cache_disk_unpinned_writes_bytes_total}",
                    "# TYPE valinor_cache_disk_entries gauge",
                    f"valinor_cache_disk_entries {cfg.cache_disk_entries}",
                    "# TYPE valinor_learned_prefixes_pinned gauge",
                    f"valinor_learned_prefixes_pinned {cfg.learned_prefixes_pinned}",
                    "# TYPE valinor_learned_prefix_hits_total counter",
                    f"valinor_learned_prefix_hits_total {cfg.learned_prefix_hits_total}",
                    "# TYPE valinor:spec_steps_total counter",
                    f"valinor:spec_steps_total {cfg.spec_steps_total}",
                    "# TYPE valinor:spec_accepted_tokens_total counter",
                    f"valinor:spec_accepted_tokens_total {cfg.spec_accepted_tokens_total}",
                ]
            self._send_text(200, "\n".join(lines) + "\n")
            return

        if path == "/api/requests":
            limit = int(qs.get("limit", ["50"])[0])
            with cfg.lock:
                rows = list(reversed(cfg.requests_log))[:limit]
                if cfg.inject_truncate_request_log and len(rows) > 2:
                    rows = rows[:2]
            self._send_json(200, rows)
            return

        if path == "/api/summary":
            with cfg.lock:
                acc = (
                    cfg.inject_bad_draft_acceptance
                    if cfg.inject_bad_draft_acceptance is not None
                    else (
                        round(cfg.spec_accepted_draft_tokens_total / cfg.spec_drafted_tokens_total, 4)
                        if cfg.spec_drafted_tokens_total > 0
                        else None
                    )
                )
                n_reqs = len(cfg.requests_log)
            blk = {
                "requests": n_reqs,
                "decode_tps": 195.0 if n_reqs > 0 else None,
                "prefill_tps": cfg.cold_prefill_tps if n_reqs > 0 else None,
                "reused_tokens": 0,
                "draft_acceptance": acc,
            }
            self._send_json(200, {"since_restart": blk, "all": blk})
            return

        if path == "/api/snapshot":
            mib = 1024 * 1024
            used_b = int(round(cfg.actual_vram_mib * mib))
            tot_b = int(round(cfg.vram_total_mib * mib))
            with cfg.lock:
                acc_val = (
                    cfg.inject_bad_draft_acceptance
                    if cfg.inject_bad_draft_acceptance is not None
                    else (
                        round(cfg.spec_accepted_draft_tokens_total / cfg.spec_drafted_tokens_total, 4)
                        if cfg.spec_drafted_tokens_total > 0
                        else None
                    )
                )
                mean_len = (
                    cfg.inject_bad_draft_mean_len
                    if cfg.inject_bad_draft_mean_len is not None
                    else (
                        round(cfg.spec_accepted_tokens_total / cfg.spec_steps_total, 2)
                        if cfg.spec_steps_total > 0
                        else None
                    )
                )
                last_row = dict(cfg.requests_log[-1]) if cfg.requests_log else None
                hist_pf = [0.0, 0.0, 0.0] if cfg.inject_zero_prefill_history else list(cfg.prefill_history)
                hist_dec = list(cfg.decode_history)
                snap: Dict[str, Any] = {
                    "engine": "valinor-native",
                    "loaded": True,
                    "model_loaded": True,
                    "model": cfg.model_id,
                    "arch": cfg.arch,
                    "world_size": cfg.world_size,
                    "server": {"status": "up", "model": cfg.model_id, "n_ctx": cfg.max_model_len, "n_parallel": cfg.slot_count},
                    "context": {"n_ctx": cfg.max_model_len, "used": 256},
                    "active_draft_n_max": cfg.active_draft_n_max,
                    "kv_blocks_total": 4096,
                    "kv_blocks_used": 64,
                    "vram_used_bytes": used_b,
                    "vram_total_bytes": tot_b,
                    "os_vram_used_bytes": used_b,
                    "os_vram_total_bytes": tot_b,
                    "wddm_shared_spill_mib": 0.0,
                    "peak_local_mib": cfg.actual_vram_mib,
                    "dxgi_local_budget_mib": cfg.vram_total_mib,
                    "cache_ram_hits_total": cfg.cache_ram_hits_total,
                    "cache_disk_writes_bytes_total": cfg.cache_disk_writes_bytes_total,
                    "cache_disk_pinned_writes_bytes_total": cfg.cache_disk_pinned_writes_bytes_total,
                    "cache_disk_unpinned_writes_bytes_total": cfg.cache_disk_unpinned_writes_bytes_total,
                    "cache_disk_entries": cfg.cache_disk_entries,
                    "learned_prefixes_pinned": cfg.learned_prefixes_pinned,
                    "learned_prefix_hits_total": cfg.learned_prefix_hits_total,
                    "slots": [{"slot_id": i, "state": "idle"} for i in range(cfg.slot_count)],
                    "last": last_row,
                    "metrics": {
                        "cache": {
                            "cache_disk_writes_bytes_total": cfg.cache_disk_writes_bytes_total,
                            "cache_disk_pinned_writes_bytes_total": cfg.cache_disk_pinned_writes_bytes_total,
                            "cache_disk_unpinned_writes_bytes_total": cfg.cache_disk_unpinned_writes_bytes_total,
                        },
                        "memory": {
                            "GPU0": {
                                "device_total": tot_b,
                                "device_free": max(0, tot_b - used_b),
                            }
                        },
                        "spec": {
                            "drafted": cfg.spec_drafted_tokens_total,
                            "accepted": cfg.spec_accepted_draft_tokens_total,
                            "acceptance": acc_val,
                            "steps": cfg.spec_steps_total,
                            "mean_len": mean_len,
                        },
                    },
                }
                if cfg.use_gpu_list_vram:
                    snap["gpus"] = [
                        {
                            "label": "GPU0",
                            "name": "Mock RX 9070 XT",
                            "vram_used": used_b,
                            "vram_total": tot_b,
                        }
                    ]
                if "history" in qs:
                    snap["history"] = {"prefill": hist_pf, "decode": hist_dec, "step_s": 1}
            self._send_json(200, snap)
            return

        self._send_json(404, {"error": {"type": "not_found", "message": self.path}})

    def do_POST(self) -> None:  # noqa: N802
        cfg: _HardeningMockConfig = self.server.cfg  # type: ignore[attr-defined]
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": {"type": "not_found", "message": self.path}})
            return

        t_req_start = time.time()
        clen = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(clen).decode("utf-8"))
        with cfg.lock:
            cfg.recorded_post_bodies.append(body)
        messages = body.get("messages", [])
        sys_text = next((str(m.get("content", "")) for m in messages if m.get("role") == "system"), "")
        last_user = next((str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"), "")

        cache_prompt = bool(body.get("cache_prompt", True))
        max_tokens_present = any(k in body for k in ("max_tokens", "max_completion_tokens", "n_predict"))
        req_max_tokens = int(body.get("max_tokens", 0)) if max_tokens_present else 0
        req_temp = float(body.get("temperature", 0.0))

        is_p4_shared = "[corpus=p4-shared]" in sys_text
        is_p4_div = "[corpus=p4-divergent]" in sys_text
        is_p4_cont = "[corpus=p4-cont]" in sys_text
        is_p4_hermes_chat = is_p4_shared and (not is_p4_div) and (not is_p4_cont) and cache_prompt
        is_p4b_long_ctx = "[corpus=p4b-lctx-" in last_user

        if is_p4_div and cfg.inject_swa_503_on_divergent:
            self._send_json(503, {"error": {"type": "out_of_memory", "message": "SWA block pool exhausted"}})
            return

        canonical_prompt = _render_messages_canonical(messages)
        prompt_tokens = _approx_tokens(canonical_prompt)

        cached_tokens = 0
        turn_num = 0
        with cfg.lock:
            if is_p4_hermes_chat:
                cfg.hermes_turn_counter += 1
                turn_num = cfg.hermes_turn_counter

            if cache_prompt and cfg.cached_conversations:
                best_lcp_tokens = 0
                for prev_text, prev_toks in cfg.cached_conversations:
                    lim = min(len(prev_text), len(canonical_prompt))
                    lcp = 0
                    while lcp < lim and prev_text[lcp] == canonical_prompt[lcp]:
                        lcp += 1
                    if lcp > 64:
                        matched_toks = min(prev_toks, _approx_tokens(prev_text[:lcp]))
                        best_lcp_tokens = max(best_lcp_tokens, matched_toks)
                if best_lcp_tokens > 16:
                    # KV block alignment (16-token blocks, leaving >= 1 trailing token)
                    cached_tokens = min(prompt_tokens - 16, (best_lcp_tokens // 16) * 16)
                    cached_tokens = max(0, cached_tokens)

            # Red-team: simulate missing prefix_tree_.insert_prefix() on Turn 2
            if is_p4_hermes_chat and turn_num == 2 and cfg.inject_drop_prefix_continuity_turn2:
                cached_tokens = 0

            # Red-team / healthy side-effects during Hermes Turns 2..6
            if is_p4_hermes_chat and turn_num >= 2:
                if cfg.inject_ram_reupload_hits > 0 and turn_num == 2:
                    cfg.cache_ram_hits_total += cfg.inject_ram_reupload_hits

                if cfg.inject_one_pinned_promotion and turn_num == 2:
                    cfg.learned_prefixes_pinned += 1
                    cfg.cache_disk_entries += 1
                    cfg.cache_disk_writes_bytes_total += 4096
                    cfg.cache_disk_pinned_writes_bytes_total += 4096
                    if cfg.cache_disk_dir is not None:
                        cfg.cache_disk_dir.mkdir(parents=True, exist_ok=True)
                        (cfg.cache_disk_dir / "pinned_sys.valkv").write_bytes(b"VALKV" + b"\x00" * 4091)
                        if not cfg.inject_skip_learned_prefixes_write:
                            lp_dst = cfg.learned_prefixes_path or (cfg.cache_disk_dir / "learned-prefixes.json")
                            lp_dst.parent.mkdir(parents=True, exist_ok=True)
                            lp_dst.write_text('{"prefixes":[{"hash":"sys","hits":2}]}', encoding="utf-8")

                if cfg.inject_async_pinned_promotion_turn2_to_turn3:
                    if turn_num == 2:
                        cfg.learned_prefixes_pinned += 1
                        if cfg.cache_disk_dir is not None and not cfg.inject_skip_learned_prefixes_write:
                            cfg.cache_disk_dir.mkdir(parents=True, exist_ok=True)
                            (cfg.cache_disk_dir / "learned-prefixes.json").write_text(
                                '{"prefixes":[{"hash":"sys_async","hits":2}]}', encoding="utf-8"
                            )
                    elif turn_num == 3:
                        cfg.cache_disk_entries += 1
                        cfg.cache_disk_writes_bytes_total += 4096
                        cfg.cache_disk_pinned_writes_bytes_total += 4096
                        if cfg.cache_disk_dir is not None:
                            cfg.cache_disk_dir.mkdir(parents=True, exist_ok=True)
                            (cfg.cache_disk_dir / "pinned_sys_async.valkv").write_bytes(b"VALKV" + b"\x02" * 4091)

                if cfg.inject_ssd_write_storm_files > 0 and (turn_num - 2) < cfg.inject_ssd_write_storm_files:
                    idx = turn_num - 1
                    cfg.cache_disk_entries += 1
                    cfg.cache_disk_writes_bytes_total += 8192
                    cfg.cache_disk_unpinned_writes_bytes_total += 8192
                    if cfg.cache_disk_dir is not None:
                        cfg.cache_disk_dir.mkdir(parents=True, exist_ok=True)
                        (cfg.cache_disk_dir / f"active_turn_{idx}.valkv").write_bytes(b"VALKV" + b"\x01" * 8187)

                if cfg.learned_prefixes_path is not None:
                    if cfg.inject_pretty_learned_prefixes and turn_num == 2:
                        cfg.learned_prefixes_path.parent.mkdir(parents=True, exist_ok=True)
                        cfg.learned_prefixes_path.write_text(
                            json.dumps({"prefixes": [{"hash": "abc", "hits": turn_num}]}, indent=2) + "\n",
                            encoding="utf-8",
                        )
                    elif cfg.inject_rewrite_learned_prefixes_each_warm_turn:
                        cfg.learned_prefixes_path.parent.mkdir(parents=True, exist_ok=True)
                        cfg.learned_prefixes_path.write_text(
                            json.dumps({"prefixes": [{"hash": "abc", "hits": turn_num}]}, separators=(",", ":")),
                            encoding="utf-8",
                        )
                        # Advance mtime deterministically so even coarse filesystems observe it
                        now_ns = time.time_ns() + turn_num * 10_000_000
                        os.utime(cfg.learned_prefixes_path, ns=(now_ns, now_ns))

        # Decide burst timing & tokens per burst
        burst_delay = cfg.base_burst_delay_s
        if is_p4b_long_ctx and prompt_tokens >= 20000 and cfg.inject_long_ctx_32k_extra_delay_s > 0.0:
            burst_delay += cfg.inject_long_ctx_32k_extra_delay_s

        if is_p4_hermes_chat and req_temp > 0.0 and cfg.inject_temp07_acceptance_collapse:
            toks_per_burst = 1
            n_bursts = 5
            burst_delay = max(burst_delay, 0.008)
        else:
            toks_per_burst = cfg.tokens_per_burst
            n_bursts = cfg.bursts_per_request

        if not max_tokens_present:
            if cfg.inject_turn4_truncate_256:
                completion_tokens = 256
                finish_reason = "length"
            else:
                completion_tokens = 320
                finish_reason = "stop"
        else:
            finish_reason = "stop" if req_max_tokens >= 64 else "length"
            completion_tokens = n_bursts * toks_per_burst

        # Simulate warm TTFT stall if injected
        if is_p4_hermes_chat and turn_num >= 2 and cfg.inject_warm_ttft_stall_s > 0.0:
            _sleep_precise(cfg.inject_warm_ttft_stall_s)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit_sse(obj: Dict[str, Any]) -> None:
            self._write_chunk(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))

        # Role header chunk (does not trigger TTFT)
        emit_sse(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "model": cfg.model_id,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
        )

        # Build exact response text matching ~4 chars/token so Turn N+1 prompt_tokens matches P_{N-1} + C_{N-1}
        emitted_pieces: List[str] = []
        if not max_tokens_present:
            # Emit 2 bursts whose total text length is 4 * completion_tokens chars so next turn's tokenizer matches!
            n_b = 2
            chars_per_chunk = max(4, int((completion_tokens * 4) / (n_b * toks_per_burst)))
            for b in range(n_b):
                if b > 0:
                    _sleep_precise(burst_delay)
                for t in range(toks_per_burst):
                    piece = f"w{b}{t}_" + ("a" * max(0, chars_per_chunk - 4))
                    emitted_pieces.append(piece)
                    emit_sse(
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "model": cfg.model_id,
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                        }
                    )
        else:
            emit_reasoning_only = bool(
                cfg.inject_reasoning_only_substring
                and cfg.inject_reasoning_only_substring in last_user
            )
            delta_field = "reasoning_content" if emit_reasoning_only else "content"
            for b in range(n_bursts):
                if b > 0:
                    _sleep_precise(burst_delay)
                for t in range(toks_per_burst):
                    piece = f"t{b}_{t}"  # 4 chars == 1 token in our 4 chars/tok mock
                    emitted_pieces.append(piece)
                    emit_sse(
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "model": cfg.model_id,
                            "choices": [{"index": 0, "delta": {delta_field: piece}, "finish_reason": None}],
                        }
                    )

        asst_text = "".join(emitted_pieces)
        uncached_prompt = max(1, prompt_tokens - cached_tokens)
        prompt_ms = (uncached_prompt * 1000.0) / cfg.cold_prefill_tps
        prompt_tps = round(uncached_prompt * 1000.0 / prompt_ms, 1)
        if cached_tokens > 2000 and uncached_prompt < 400 and cfg.inject_inflated_warm_prefill_tps is not None:
            prompt_tps = float(cfg.inject_inflated_warm_prefill_tps)

        gen_ms = max(1.0, n_bursts * burst_delay * 1000.0)
        decode_tps = round(completion_tokens * 1000.0 / gen_ms, 2)

        draft_steps = max(1, completion_tokens // max(1, toks_per_burst))
        draft_generated = draft_steps * 5
        draft_accepted = min(draft_generated, max(0, completion_tokens - draft_steps))
        draft_acc = (
            cfg.inject_bad_draft_acceptance
            if cfg.inject_bad_draft_acceptance is not None
            else round(draft_accepted / draft_generated, 4)
        )
        draft_ml = (
            cfg.inject_bad_draft_mean_len
            if cfg.inject_bad_draft_mean_len is not None
            else round(completion_tokens / draft_steps, 2)
        )

        # Save conversation prefix (prompt + assistant reply) into prefix tree for Turn N+1
        full_with_reply = _render_messages_canonical(
            list(messages) + [{"role": "assistant", "content": asst_text}]
        )
        with cfg.lock:
            if cache_prompt:
                cfg.cached_conversations.append((full_with_reply, prompt_tokens + completion_tokens))
            cfg.spec_steps_total += draft_steps
            cfg.spec_accepted_tokens_total += completion_tokens
            cfg.spec_drafted_tokens_total += draft_generated
            cfg.spec_accepted_draft_tokens_total += draft_accepted
            if not cfg.inject_zero_prefill_history:
                cfg.prefill_history.append(prompt_tps)
            cfg.decode_history.append(decode_tps)
            t_req_end = max(t_req_start + 0.001, time.time())
            cfg.requests_log.append(
                {
                    "t_start": round(t_req_start, 3),
                    "t_end": round(t_req_end, 3),
                    "prompt_total": prompt_tokens,
                    "reused": cached_tokens,
                    "prompt_n": uncached_prompt,
                    "prompt_ms": round(prompt_ms, 2),
                    "gen_n": completion_tokens,
                    "gen_ms": round(gen_ms, 2),
                    "draft_generated": draft_generated,
                    "draft_accepted": draft_accepted,
                    "draft_steps": draft_steps,
                    "draft_mean_len": draft_ml,
                    "draft_acceptance": draft_acc,
                    "prefill_tps": prompt_tps,
                    "decode_tps": decode_tps,
                }
            )

        final_chunk = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "model": cfg.model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
            "timings": {
                "cache_n": cached_tokens,
                "prompt_n": uncached_prompt,
                "prompt_ms": round(prompt_ms, 3),
                "prompt_per_second": prompt_tps,
                "predicted_n": completion_tokens,
                "predicted_ms": round(gen_ms, 3),
                "predicted_per_second": decode_tps,
            },
        }
        emit_sse(final_chunk)
        self._write_chunk(b"data: [DONE]\n\n")
        self._finish_chunked()


class _MockServerCtx:
    def __init__(self, cfg: _HardeningMockConfig) -> None:
        self.cfg = cfg
        self.httpd = _ThreadingHardeningServer(("127.0.0.1", 0), cfg)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=lambda: self.httpd.serve_forever(poll_interval=0.01),
            daemon=True,
        )

    def __enter__(self) -> "_MockServerCtx":
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2.0)


def _write_fake_server_bin(td: pathlib.Path, dry_run_payload: Dict[str, Any]) -> pathlib.Path:
    """Create a tiny runnable fake --server-bin emitting dry-run JSON on stdout."""
    json_path = td / "fake_plan.json"
    json_path.write_text(json.dumps(dry_run_payload), encoding="utf-8")
    py_helper = td / "fake_server_helper.py"
    py_helper.write_text(
        "import pathlib, sys\n"
        "assert '--valinor-auto-dry-run' in sys.argv\n"
        "assert '--json' in sys.argv\n"
        "assert '--ignore-busy' in sys.argv\n"
        f"print(pathlib.Path({str(json_path)!r}).read_text(encoding='utf-8'))\n",
        encoding="utf-8",
    )
    if sys.platform == "win32":
        wrapper = td / "fake_valinor_server.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{py_helper}" %*\r\n', encoding="utf-8")
        return wrapper
    wrapper = td / "fake_valinor_server.sh"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{py_helper}" "$@"\n', encoding="utf-8")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    return wrapper


# ---------------------------------------------------------------------------
# Unit & End-to-End Mock-HTTP Test Suite
# ---------------------------------------------------------------------------


class TestDevServerBenchHardening(unittest.TestCase):
    def _base_argv(self, url: str, extra: Optional[List[str]] = None) -> List[str]:
        argv = [
            "--url", url,
            "--passes", "1",
            "--warmup", "0",
            "--max-tokens", "64",
            "--prefill-depths", "512",
            "--prefill-runs", "1",
            "--prefill-warmup", "0",
            "--no-concurrency",
            "--no-observer",
            "--phase4-prefix-tokens", "5200",
            "--calibrated-read-gbps", "800.0",
            "--kv-bytes-per-tok", "16000.0",
            "--strict-hardening",
            "--timeout", "15.0",
        ]
        if extra:
            argv.extend(extra)
        return argv

    def _run_bench(self, argv: List[str]) -> Tuple[int, Dict[str, Any]]:
        args = dsb.build_arg_parser().parse_args(argv)
        return dsb.run_benchmark(args)

    def _healthy_dry_run_plan(self, planned_total_mib: float = 14800.0) -> Dict[str, Any]:
        return {
            "engine": "valinor-native",
            "supported": True,
            "world_size": 1,
            "n_ctx": 65536,
            "kv_k_dtype": "q8",
            "kv_v_dtype": "q4",
            "planned_static_weights_mib": planned_total_mib - 2000.0,
            "planned_state_kv_mib": 1200.0,
            "planned_scratch_mib": 300.0,
            "planned_dynamic_pool_mib": 500.0,
            "planned_vision_extra_mib": 0.0,
            "planned_total_vram_mib": planned_total_mib,
            "planned_vram_budget_mib": 15419.0,
            "planned_vram_total_mib": 16384.0,
            "ranks": [{"rank": 0, "bandwidth_gbps": 800.0}],
        }

    # 1. Positive PASS path: Phase 0 + Phase 4A + Phase 4B (512..48K) + Phase 4C all PASS
    def test_positive_full_hardening_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            disk_dir = root / "kv-cache"
            disk_dir.mkdir()
            lp_path = root / "learned-prefixes.json"
            lp_path.write_text('{"prefixes":[]}', encoding="utf-8")
            dry_run_path = root / "dry_run.json"
            dry_run_path.write_text(json.dumps(self._healthy_dry_run_plan(14800.0)), encoding="utf-8")
            out_json = root / "report.json"
            out_md = root / "report.md"

            cfg = _HardeningMockConfig()
            cfg.actual_vram_mib = 14950.0  # +150 MiB (+1.01%) -> PASS
            cfg.cache_disk_dir = disk_dir
            cfg.learned_prefixes_path = lp_path

            with _MockServerCtx(cfg) as srv:
                buf = io.StringIO()
                argv = self._base_argv(
                    srv.url,
                    [
                        "--dry-run-json", str(dry_run_path),
                        "--cache-disk-dir", str(disk_dir),
                        "--learned-prefixes-path", str(lp_path),
                        "--out", str(out_json),
                        "--markdown-out", str(out_md),
                    ],
                )
                with contextlib.redirect_stdout(buf):
                    rc = dsb.main(argv)

                self.assertEqual(rc, 0, f"Expected full PASS, output:\n{buf.getvalue()}")
                rep = json.loads(out_json.read_text(encoding="utf-8"))

                # Phase 0 Autopilot drift
                p0d = rep["phase0_autopilot_drift"]
                self.assertFalse(p0d["skipped"])
                self.assertTrue(p0d["pass"])
                self.assertAlmostEqual(p0d["drift_mib"], 150.0, places=1)
                self.assertEqual(p0d["actual_vram_source"], "gpus[0].vram_used")

                # Phase 4A Hermes 6-turn cache torture
                p4a = rep["phase4a_hermes_cache"]
                self.assertTrue(p4a["pass"], p4a)
                self.assertEqual(len(p4a["turns"]), 6)
                self.assertGreaterEqual(p4a["peak_turn_prompt_tokens"], 10000)
                self.assertEqual(set(p4a["invariants"].keys()), {
                    "prefix_tree_continuity",
                    "zero_ssd_write_storm",
                    "zero_redundant_ram_reupload",
                    "no_learned_prefixes_stall",
                    "temp07_acceptance_sanity",
                    "unlimited_max_tokens_and_swa_resilience",
                })
                for name, inv in p4a["invariants"].items():
                    self.assertTrue(inv["pass"], f"4A invariant {name} failed: {inv}")
                self.assertGreater(p4a["turns"][3]["completion_tokens"], 256)
                self.assertEqual(p4a["turns"][3]["finish_reason"], "stop")

                # Phase 4B Long-context decode scaling (512 -> 8K -> 16K -> 32K -> 48K)
                p4b = rep["phase4b_long_ctx_decode"]
                self.assertFalse(p4b["skipped"])
                self.assertTrue(p4b["pass"], p4b)
                measured_targets = [e["target_kv_tokens"] for e in p4b["curve"] if not e.get("skipped")]
                self.assertEqual(measured_targets, [512, 8192, 16384, 32768, 48000])

                # Phase 4C Live semantic telemetry (5/5 invariants)
                p4c = rep["phase4c_telemetry"]
                self.assertFalse(p4c["skipped"])
                self.assertTrue(p4c["pass"], p4c)
                self.assertEqual(len(p4c["invariants"]), 5)
                for name, inv in p4c["invariants"].items():
                    self.assertTrue(inv["pass"], f"4C invariant {name} failed: {inv}")

                # Backward-compatible & summary keys
                self.assertTrue(rep["phase4_guards"]["passed"])
                self.assertTrue(rep["phase4_agentic"]["pass"])
                self.assertTrue(rep["hardening_summary"]["all_hardening_passed"])
                self.assertEqual(rep["hardening_summary"]["failed_gates"], [])
                md_text = out_md.read_text(encoding="utf-8")
                self.assertIn("Phase 0 Autopilot VRAM Drift", md_text)
                self.assertIn("Phase 4A Hermes Multi-Turn Cache", md_text)
                self.assertIn("Phase 4B Long-Ctx Decode Scaling", md_text)
                self.assertIn("Phase 4C Live Semantic Telemetry", md_text)

    # 2. Phase 0 via --server-bin + --model + --draft + --mmproj AND graceful skip when omitted
    def test_phase0_server_bin_subprocess_and_graceful_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            fake_bin = _write_fake_server_bin(root, self._healthy_dry_run_plan(14800.0))
            fake_model = root / "muse.gguf"
            fake_draft = root / "dflash2.gguf"
            fake_mmproj = root / "mmproj.gguf"
            fake_model.write_bytes(b"GGUF")
            fake_draft.write_bytes(b"GGUF")
            fake_mmproj.write_bytes(b"GGUF")

            cfg = _HardeningMockConfig()
            cfg.actual_vram_mib = 14900.0
            cfg.use_gpu_list_vram = False  # Exercise metrics.memory.GPU0 fallback path!

            with _MockServerCtx(cfg) as srv:
                rc, rep = self._run_bench(
                    self._base_argv(
                        srv.url,
                        [
                            "--server-bin", str(fake_bin),
                            "--model", str(fake_model),
                            "--draft", str(fake_draft),
                            "--mmproj", str(fake_mmproj),
                            "--skip-phase4b",
                        ],
                    )
                )
                self.assertEqual(rc, 0, rep["failures"])
                self.assertFalse(rep["phase0_autopilot_drift"]["skipped"])
                self.assertTrue(rep["phase0_autopilot_drift"]["pass"])
                self.assertEqual(rep["phase0_autopilot_drift"]["actual_vram_source"], "metrics.memory.GPU0")
                self.assertTrue(rep["phase4b_long_ctx_decode"]["skipped"])

                # Omitting --server-bin / --dry-run-json gracefully skips Phase 0 drift
                rc_skip, rep_skip = self._run_bench(
                    self._base_argv(srv.url, ["--skip-phase4b"])
                )
                self.assertEqual(rc_skip, 0, rep_skip["failures"])
                self.assertTrue(rep_skip["phase0_autopilot_drift"]["skipped"])
                self.assertTrue(rep_skip["phase0_autopilot_drift"]["pass"])

    # 3. Red-Team #1: Phase 0 catches under-estimate (12000 vs 15500 -> FAIL) AND over-estimate (16000 vs 12000 -> FAIL)
    def test_redteam_phase0_vram_drift_under_and_over_estimate_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)

            # 1a: Under-estimate (planned=12000 vs actual=15500 -> +3500 MiB / +29.17% -> FAIL)
            dr_under = root / "under.json"
            dr_under.write_text(json.dumps(self._healthy_dry_run_plan(12000.0)), encoding="utf-8")
            cfg = _HardeningMockConfig()
            cfg.actual_vram_mib = 15500.0
            with _MockServerCtx(cfg) as srv:
                rc, rep = self._run_bench(
                    self._base_argv(srv.url, ["--dry-run-json", str(dr_under), "--skip-phase4b"])
                )
                self.assertEqual(rc, 1)
                p0d = rep["phase0_autopilot_drift"]
                self.assertFalse(p0d["pass"])
                self.assertTrue(p0d["under_estimate_fail"])
                self.assertFalse(p0d["over_estimate_fail"])
                self.assertAlmostEqual(p0d["drift_mib"], 3500.0, places=1)
                self.assertIn("phase0_autopilot_drift", rep["hardening_summary"]["failed_gates"])

            # 1b: Over-estimate (planned=16000 vs actual=12000 -> -4000 MiB / -25.0% -> FAIL)
            dr_over = root / "over.json"
            dr_over.write_text(json.dumps(self._healthy_dry_run_plan(16000.0)), encoding="utf-8")
            cfg2 = _HardeningMockConfig()
            cfg2.actual_vram_mib = 12000.0
            with _MockServerCtx(cfg2) as srv2:
                rc2, rep2 = self._run_bench(
                    self._base_argv(srv2.url, ["--dry-run-json", str(dr_over), "--skip-phase4b"])
                )
                self.assertEqual(rc2, 1)
                self.assertFalse(rep2["phase0_autopilot_drift"]["pass"])
                self.assertTrue(rep2["phase0_autopilot_drift"]["over_estimate_fail"])

    # 4. Red-Team #2: Phase 4A catches missing prefix_tree_ continuity (cached_tokens drops on Turn 2 -> FAIL)
    def test_redteam_phase4a_prefix_continuity_drop_fails(self) -> None:
        cfg = _HardeningMockConfig()
        cfg.inject_drop_prefix_continuity_turn2 = True
        with _MockServerCtx(cfg) as srv:
            rc, rep = self._run_bench(self._base_argv(srv.url, ["--skip-phase4b"]))
            self.assertEqual(rc, 1)
            self.assertFalse(rep["phase4a_hermes_cache"]["pass"])
            self.assertFalse(rep["phase4a_hermes_cache"]["invariants"]["prefix_tree_continuity"]["pass"])
            self.assertFalse(rep["phase4_guards"]["passed"])

    # 5. Red-Team #3: Phase 4A catches active-turn SSD write storm (2 new .valkv files -> FAIL),
    #    while permitting 1 one-time pinned system prompt promotion!
    def test_redteam_phase4a_ssd_write_storm_fails_and_single_pinned_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)

            # 3a: 2 new unpinned .valkv files written during Turns 2..3 -> FAIL
            bad_dir = root / "bad-kv"
            bad_dir.mkdir()
            cfg_bad = _HardeningMockConfig()
            cfg_bad.cache_disk_dir = bad_dir
            cfg_bad.inject_ssd_write_storm_files = 2
            with _MockServerCtx(cfg_bad) as srv:
                rc, rep = self._run_bench(
                    self._base_argv(srv.url, ["--cache-disk-dir", str(bad_dir), "--skip-phase4b"])
                )
                self.assertEqual(rc, 1)
                inv = rep["phase4a_hermes_cache"]["invariants"]["zero_ssd_write_storm"]
                self.assertFalse(inv["pass"])
                self.assertEqual(inv["new_or_modified_valkv_count"], 2)

            # 3b: Single one-time pinned promotion on Turn 2 (pinned_delta == 1, 1 file) -> PASS
            ok_dir = root / "ok-pinned-kv"
            ok_dir.mkdir()
            cfg_ok = _HardeningMockConfig()
            cfg_ok.cache_disk_dir = ok_dir
            cfg_ok.inject_one_pinned_promotion = True
            with _MockServerCtx(cfg_ok) as srv_ok:
                rc_ok, rep_ok = self._run_bench(
                    self._base_argv(srv_ok.url, ["--cache-disk-dir", str(ok_dir), "--skip-phase4b"])
                )
                self.assertEqual(rc_ok, 0, rep_ok["failures"])
                inv_ok = rep_ok["phase4a_hermes_cache"]["invariants"]["zero_ssd_write_storm"]
                self.assertTrue(inv_ok["pass"])
                self.assertEqual(inv_ok["pinned_delta"], 1)

    # 6. Red-Team #4: Phase 4A catches redundant cache_ram_hits > 0 during in-VRAM single-user chat -> FAIL
    def test_redteam_phase4a_redundant_ram_reupload_fails(self) -> None:
        cfg = _HardeningMockConfig()
        cfg.inject_ram_reupload_hits = 1
        with _MockServerCtx(cfg) as srv:
            rc, rep = self._run_bench(self._base_argv(srv.url, ["--skip-phase4b"]))
            self.assertEqual(rc, 1)
            inv = rep["phase4a_hermes_cache"]["invariants"]["zero_redundant_ram_reupload"]
            self.assertFalse(inv["pass"])
            self.assertEqual(inv["cache_ram_hits_delta"], 1)

    # 7. Red-Team #5: Phase 4A catches pretty-printed learned-prefixes.json bloat AND per-turn mtime rewrite -> FAIL
    def test_redteam_phase4a_learned_prefixes_bloat_and_per_turn_rewrite_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)

            # 5a: Pretty-printed dump(2) multi-line bloat (> 3 lines) -> FAIL
            lp_pretty = root / "pretty.json"
            cfg_pretty = _HardeningMockConfig()
            cfg_pretty.learned_prefixes_path = lp_pretty
            cfg_pretty.inject_pretty_learned_prefixes = True
            with _MockServerCtx(cfg_pretty) as srv:
                rc, rep = self._run_bench(
                    self._base_argv(srv.url, ["--learned-prefixes-path", str(lp_pretty), "--skip-phase4b"])
                )
                self.assertEqual(rc, 1)
                inv = rep["phase4a_hermes_cache"]["invariants"]["no_learned_prefixes_stall"]
                self.assertFalse(inv["pass"])
                self.assertGreater(inv["line_count"], 3)

            # 5b: Compact JSON rewritten with advancing mtime on every warm cache-hit turn -> FAIL
            lp_churn = root / "churn.json"
            lp_churn.write_text('{"prefixes":[{"hash":"abc","hits":1}]}', encoding="utf-8")
            cfg_churn = _HardeningMockConfig()
            cfg_churn.learned_prefixes_path = lp_churn
            cfg_churn.inject_rewrite_learned_prefixes_each_warm_turn = True
            with _MockServerCtx(cfg_churn) as srv2:
                rc2, rep2 = self._run_bench(
                    self._base_argv(srv2.url, ["--learned-prefixes-path", str(lp_churn), "--skip-phase4b"])
                )
                self.assertEqual(rc2, 1)
                inv2 = rep2["phase4a_hermes_cache"]["invariants"]["no_learned_prefixes_stall"]
                self.assertFalse(inv2["pass"])
                self.assertGreaterEqual(inv2["warm_turn_mtime_advances"], 2)

    # 8. Red-Team #5c: Phase 4A catches temp=0.7 acceptance collapse & Turn 4 truncation & SWA 503
    def test_redteam_phase4a_temp07_collapse_and_turn4_truncation_fail(self) -> None:
        cfg_t07 = _HardeningMockConfig()
        cfg_t07.inject_temp07_acceptance_collapse = True
        with _MockServerCtx(cfg_t07) as srv:
            rc, rep = self._run_bench(self._base_argv(srv.url, ["--skip-phase4b"]))
            self.assertEqual(rc, 1)
            self.assertFalse(rep["phase4a_hermes_cache"]["invariants"]["temp07_acceptance_sanity"]["pass"])

        cfg_trunc = _HardeningMockConfig()
        cfg_trunc.inject_turn4_truncate_256 = True
        with _MockServerCtx(cfg_trunc) as srv2:
            rc2, rep2 = self._run_bench(self._base_argv(srv2.url, ["--skip-phase4b"]))
            self.assertEqual(rc2, 1)
            self.assertFalse(
                rep2["phase4a_hermes_cache"]["invariants"]["unlimited_max_tokens_and_swa_resilience"]["pass"]
            )

    # 9. Red-Team #6: Phase 4B catches 32K decode regression (+5.2 ms vs ~0.65 ms physical KV read -> FAIL)
    def test_redteam_phase4b_32k_decode_regression_fails(self) -> None:
        # Pure evaluator check matching exact +5.2 ms vs 0.65 ms physical KV read
        synthetic_curve = [
            {"target_kv_tokens": 512, "kv_tokens": 512, "skipped": False, "ok": True, "step_p50_ms": 20.0},
            {"target_kv_tokens": 8192, "kv_tokens": 8192, "skipped": False, "ok": True, "step_p50_ms": 21.1},
            {"target_kv_tokens": 16384, "kv_tokens": 16384, "skipped": False, "ok": True, "step_p50_ms": 22.8},
            {"target_kv_tokens": 32768, "kv_tokens": 32768, "skipped": False, "ok": True, "step_p50_ms": 25.2},
        ]
        eval_bad = dsb.evaluate_long_ctx_decode_scaling(
            curve=synthetic_curve,
            calibrated_read_gbps=800.0,
            kv_bytes_per_tok=16120.0,  # ~520 MB / 800 GB/s = 0.65 ms -> limit 1.625 ms
        )
        self.assertFalse(eval_bad["pass"])
        self.assertAlmostEqual(eval_bad["delta_ms"], 5.2, places=2)
        self.assertAlmostEqual(eval_bad["physical_kv_read_ms"], 0.65, places=2)

        # End-to-end live mock HTTP 32K decode regression (+15 ms extra burst gap at >= 20K KV -> FAIL; immune to OS scheduler jitter)
        cfg = _HardeningMockConfig()
        cfg.max_model_len = 40960  # runs 512, 8192, 16384, 32768 (skips 48000)
        cfg.inject_long_ctx_32k_extra_delay_s = 0.015  # +15 ms (> limit ~1.61 ms even under heavy parallel build load)
        with _MockServerCtx(cfg) as srv:
            rc, rep = self._run_bench(self._base_argv(srv.url))
            self.assertEqual(rc, 1)
            p4b = rep["phase4b_long_ctx_decode"]
            self.assertFalse(p4b["pass"])
            self.assertGreater(p4b["delta_ms"], p4b["limit_ms"])
            self.assertIn("phase4b_long_ctx_decode", rep["hardening_summary"]["failed_gates"])

    # 10. Red-Team #7a: Phase 4C catches draft_acceptance = 4.2 (> 1.0 -> FAIL)
    def test_redteam_phase4c_draft_acceptance_over_1_fails(self) -> None:
        cfg = _HardeningMockConfig()
        cfg.inject_bad_draft_acceptance = 4.2
        with _MockServerCtx(cfg) as srv:
            rc, rep = self._run_bench(self._base_argv(srv.url, ["--skip-phase4b"]))
            self.assertEqual(rc, 1)
            p4c = rep["phase4c_telemetry"]
            self.assertFalse(p4c["pass"])
            self.assertFalse(p4c["invariants"]["draft_acceptance_bounds"]["pass"])
            self.assertIn("phase4c_telemetry", rep["hardening_summary"]["failed_gates"])

    # 11. Red-Team #7b: Phase 4C catches history.prefill = [0, 0, 0] (max == 0 -> FAIL)
    def test_redteam_phase4c_zero_prefill_history_fails(self) -> None:
        cfg = _HardeningMockConfig()
        cfg.inject_zero_prefill_history = True
        with _MockServerCtx(cfg) as srv:
            rc, rep = self._run_bench(self._base_argv(srv.url, ["--skip-phase4b"]))
            self.assertEqual(rc, 1)
            p4c = rep["phase4c_telemetry"]
            self.assertFalse(p4c["pass"])
            self.assertFalse(p4c["invariants"]["prefill_history_alive"]["pass"])
            self.assertEqual(p4c["invariants"]["prefill_history_alive"]["history_prefill_max"], 0.0)

    # 12. Red-Team #7c: Phase 4C catches inflated warm cached prefill_tps = 50000 (> 1.5x cold peak -> FAIL)
    def test_redteam_phase4c_inflated_cached_prefill_tps_fails(self) -> None:
        cfg = _HardeningMockConfig()
        cfg.inject_inflated_warm_prefill_tps = 50000.0
        with _MockServerCtx(cfg) as srv:
            rc, rep = self._run_bench(self._base_argv(srv.url, ["--skip-phase4b"]))
            self.assertEqual(rc, 1)
            p4c = rep["phase4c_telemetry"]
            self.assertFalse(p4c["pass"])
            inv = p4c["invariants"]["honest_uncached_prefill_speed"]
            self.assertFalse(inv["pass"])
            self.assertGreaterEqual(inv["max_warm_prefill_tps"], 50000.0)

    # 13. Red-Team #7d: Phase 4C catches draft_mean_len < 1.0 AND truncated /api/requests log -> FAIL
    def test_redteam_phase4c_bad_mean_len_and_incomplete_request_log_fail(self) -> None:
        cfg = _HardeningMockConfig()
        cfg.inject_bad_draft_mean_len = 0.5
        cfg.inject_truncate_request_log = True
        with _MockServerCtx(cfg) as srv:
            rc, rep = self._run_bench(self._base_argv(srv.url, ["--skip-phase4b"]))
            self.assertEqual(rc, 1)
            p4c = rep["phase4c_telemetry"]
            self.assertFalse(p4c["pass"])
            self.assertFalse(p4c["invariants"]["draft_mean_len_valid"]["pass"])
            self.assertFalse(p4c["invariants"]["request_log_completeness"]["pass"])

    # 14. CAT5-H1 / CAT5-M2 regression: Turn-2 pin finishing async .valkv write on Turn 3 passes,
    #     auto-discovers learned-prefixes.json in cache_disk_dir even when explicit path misses,
    #     and FAILS if pinned > 0 with missing learned-prefixes.json!
    def test_cat5_h1_async_pin_turn2_to_turn3_and_missing_lp_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)

            # 14a: Async pin on Turn 2 -> .valkv lands on Turn 3 -> PASS (no false SSD-storm FAIL!)
            async_dir = root / "async-kv"
            async_dir.mkdir()
            wrong_cfg_lp = root / "cfg" / "learned-prefixes.json"
            cfg_async = _HardeningMockConfig()
            cfg_async.cache_disk_dir = async_dir
            cfg_async.inject_async_pinned_promotion_turn2_to_turn3 = True
            with _MockServerCtx(cfg_async) as srv_a:
                rc_a, rep_a = self._run_bench(
                    self._base_argv(
                        srv_a.url,
                        [
                            "--cache-disk-dir",
                            str(async_dir),
                            "--learned-prefixes-path",
                            str(wrong_cfg_lp),
                            "--skip-phase4b",
                        ],
                    )
                )
                self.assertEqual(rc_a, 0, rep_a["failures"])
                inv_ssd = rep_a["phase4a_hermes_cache"]["invariants"]["zero_ssd_write_storm"]
                inv_lp = rep_a["phase4a_hermes_cache"]["invariants"]["no_learned_prefixes_stall"]
                self.assertTrue(inv_ssd["pass"])
                self.assertEqual(inv_ssd["server_disk_unpinned_writes_bytes_delta"], 0)
                self.assertEqual(inv_ssd["server_disk_pinned_writes_bytes_delta"], 4096)
                self.assertTrue(inv_lp["pass"])
                self.assertTrue(inv_lp["file_present"])

            # 14b: pinned > 0 yet learned-prefixes.json missing everywhere -> MUST FAIL!
            miss_dir = root / "miss-lp-kv"
            miss_dir.mkdir()
            cfg_miss = _HardeningMockConfig()
            cfg_miss.cache_disk_dir = miss_dir
            cfg_miss.inject_async_pinned_promotion_turn2_to_turn3 = True
            cfg_miss.inject_skip_learned_prefixes_write = True
            with _MockServerCtx(cfg_miss) as srv_m:
                rc_m, rep_m = self._run_bench(
                    self._base_argv(srv_m.url, ["--cache-disk-dir", str(miss_dir), "--skip-phase4b"])
                )
                self.assertEqual(rc_m, 1)
                inv_lp_m = rep_m["phase4a_hermes_cache"]["invariants"]["no_learned_prefixes_stall"]
                self.assertFalse(inv_lp_m["pass"])
                self.assertFalse(inv_lp_m["file_present"])

    # 15. CAT5-B3 regression: concurrency > detected_slots MUST hard-fail instead of serializing!
    def test_cat5_b3_concurrency_exceeds_parallel_slots_fails(self) -> None:
        cfg = _HardeningMockConfig()
        cfg.slot_count = 1
        with _MockServerCtx(cfg) as srv:
            argv = [
                "--url",
                srv.url,
                "--passes",
                "1",
                "--warmup",
                "0",
                "--max-tokens",
                "12",
                "--prefill-depths",
                "64",
                "--prefill-runs",
                "1",
                "--prefill-warmup",
                "0",
                "--concurrency",
                "8",
                "--no-phase4",
                "--skip-phase0",
                "--no-observer",
            ]
            rc, rep = self._run_bench(argv)
            self.assertEqual(rc, 1)
            self.assertFalse(rep["phase3_concurrency"]["passed"])
            self.assertIn("--parallel 1", rep["phase3_concurrency"]["error"])
            self.assertIn("concurrency 8", rep["phase3_concurrency"]["error"])
            # CAT1-R2-MED-1 / CAT4-R2-07: format_terminal_summary & format_markdown_summary
            # MUST handle None aggregate_decode_tps / update_p99_ms cleanly without TypeError!
            term_summary = dsb.format_terminal_summary(rep)
            md_summary = dsb.format_markdown_summary(rep)
            self.assertIn("Concurrency (Phase 3", term_summary)
            self.assertIn("FAIL", term_summary)
            self.assertIn("FAIL", md_summary)

            # CAT5-R2-B4: --concurrency auto cleanly skips on 1-slot tight-VRAM server!
            argv_auto = list(argv)
            idx_c = argv_auto.index("--concurrency")
            argv_auto[idx_c + 1] = "auto"
            rc_auto, rep_auto = self._run_bench(argv_auto)
            self.assertEqual(rc_auto, 0, rep_auto["failures"])
            self.assertTrue(rep_auto["phase3_concurrency"]["skipped"])
            self.assertIn("SKIPPED", dsb.format_terminal_summary(rep_auto))

    # 16. F-MEM-01 & CAT5-B2(c) unit regressions: per-GPU VRAM summary + combined BW & WMMA floor
    def test_f_mem_01_and_cat5_b2_physics_regressions(self) -> None:
        samples = [
            {
                "phase": "phase1_decode",
                "linux_drm": {
                    "vram_used_mib": 12299.0,
                    "vram_total_mib": 20464.0,
                    "aggregate_vram_used_mib": 24398.0,
                    "aggregate_vram_total_mib": 40928.0,
                    "gpu_count": 2.0,
                    "max_temp_c": 68.0,
                },
                "snapshot": {"os_vram_total_mib": 20464.0, "os_vram_used_mib": 12299.0},
            }
        ]
        os_sum = dsb.summarize_os_vram_samples(
            samples=samples,
            platform_name="linux",
            observer_method="linux_drm_sysfs + snapshot",
            server_pid=None,
            check_wddm_spill=False,
        )
        self.assertEqual(os_sum["peak_local_mib"], 12299.0)
        self.assertEqual(os_sum["peak_aggregate_vram_mib"], 24398.0)
        self.assertGreater(os_sum["local_headroom_mib"], 8000.0)

        snap_2x = {
            "gpus": [
                {"label": "GPU0", "vram_used": 12099 * 1024 * 1024},
                {"label": "GPU1", "vram_used": 12299 * 1024 * 1024},
            ]
        }
        v_mib, v_src = dsb.extract_actual_vram_mib(snap_2x)
        self.assertAlmostEqual(v_mib or 0.0, 12299.0, places=1)
        self.assertEqual(v_src, "max(gpus[].vram_used)")

        f_fpt, swa_fpt = dsb.estimate_attn_flops_per_kv_tok("muse-glimmer", spec_tokens=16)
        curve_ok = [
            {"target_kv_tokens": 512, "kv_tokens": 512, "skipped": False, "ok": True, "step_p50_ms": 20.0},
            {"target_kv_tokens": 48000, "kv_tokens": 48000, "skipped": False, "ok": True, "step_p50_ms": 22.0},
        ]
        ev_ok = dsb.evaluate_long_ctx_decode_scaling(
            curve=curve_ok,
            calibrated_read_gbps=1565.0,
            kv_bytes_per_tok=14592.0,
            swa_ramp_bytes_per_tok=0.0,
            peak_wmma_tflops=174.18,
            attn_flops_per_kv_tok=f_fpt,
            swa_ramp_flops_per_kv_tok=swa_fpt,
        )
        self.assertTrue(ev_ok["pass"])
        self.assertGreater(ev_ok["physical_attn_compute_ms"], 0.9)
        self.assertGreater(ev_ok["physical_floor_ms"], ev_ok["physical_kv_read_ms"])

        curve_bad = [
            {"target_kv_tokens": 512, "kv_tokens": 512, "skipped": False, "ok": True, "step_p50_ms": 20.48},
            {"target_kv_tokens": 48000, "kv_tokens": 48000, "skipped": False, "ok": True, "step_p50_ms": 24.39},
        ]
        ev_bad = dsb.evaluate_long_ctx_decode_scaling(
            curve=curve_bad,
            calibrated_read_gbps=1565.0,
            kv_bytes_per_tok=14592.0,
            swa_ramp_bytes_per_tok=0.0,
            peak_wmma_tflops=174.18,
            attn_flops_per_kv_tok=f_fpt,
            swa_ramp_flops_per_kv_tok=swa_fpt,
        )
        self.assertFalse(ev_bad["pass"])

    # 17. F-R2-AUTO-01 & CAT5-R2-B4 regression: Phase 0 dry-run forwards --parallel <slots>
    #     and --concurrency auto defaults to min(8, detected_slots)!
    def test_f_r2_auto_01_parallel_dry_run_and_phase3_auto_cap(self) -> None:
        from unittest import mock

        captured_cmds: List[List[str]] = []

        def _fake_run(cmd: List[str], **_kwargs: Any) -> Any:
            captured_cmds.append(list(cmd))

            class _Proc:
                returncode = 0
                stderr = ""
                stdout = json.dumps(
                    {
                        "world_size": 2,
                        "parallel_slots": 8,
                        "max_ctx": 8192,
                        "planned_total_vram_mib": 15200.0,
                        "ranks": [{"bandwidth_gbps": 782.0}, {"bandwidth_gbps": 782.0}],
                    }
                )

            return _Proc()

        cfg = _HardeningMockConfig()
        cfg.slot_count = 8
        cfg.world_size = 2
        with _MockServerCtx(cfg) as srv, tempfile.TemporaryDirectory() as td:
            fake_exe = pathlib.Path(td) / "valinor-server"
            fake_exe.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_model = pathlib.Path(td) / "mock.gguf"
            fake_model.write_bytes(b"GGUF")
            client = dsb.HttpClient(srv.url, timeout=10.0)
            with mock.patch.object(dsb.subprocess, "run", side_effect=_fake_run):
                p0, _drift, errs = dsb.run_phase0_preflight(
                    client=client,
                    model_override=None,
                    server_exe=fake_exe,
                    model_path=fake_model,
                    draft_path=None,
                    mmproj_path=None,
                    dry_run_json_path=None,
                    skip_phase0=False,
                )
            self.assertEqual(p0["slot_count"], 8)
            self.assertEqual(len(captured_cmds), 1)
            cmd = captured_cmds[0]
            self.assertIn("--parallel", cmd)
            self.assertEqual(cmd[cmd.index("--parallel") + 1], "8")
            self.assertIn("--monitor-data-dir", cmd)
            self.assertEqual(cmd[cmd.index("--monitor-data-dir") + 1], "none")
            self.assertEqual(errs, [])

            # Default CLI --concurrency is "auto"
            parsed = dsb.build_arg_parser().parse_args(["--url", srv.url])
            self.assertEqual(parsed.concurrency, "auto")
            self.assertFalse(parsed.legacy)

    # 18. ADR-0012: Default `agentic_v1` (8 categories), `--legacy` `legacy_bb6` (exact 6 categories),
    #     JSON/Markdown/terminal `weight_profile` + `weights`, and `--baseline` cross-profile rejection!
    def test_adr0012_agentic_v1_legacy_bb6_and_baseline_mismatch(self) -> None:
        self.assertEqual(
            set(dsb.AGENTIC_CATEGORY_WEIGHTS.keys()),
            {"chat", "thinking", "code", "prose", "file_edit", "summarization", "math", "json"},
        )
        self.assertAlmostEqual(sum(dsb.AGENTIC_CATEGORY_WEIGHTS.values()), 1.0, places=6)
        self.assertEqual(
            set(dsb.LEGACY_CATEGORY_WEIGHTS.keys()),
            {"code", "reasoning", "prose", "json", "file_edit", "summarization"},
        )
        self.assertAlmostEqual(sum(dsb.LEGACY_CATEGORY_WEIGHTS.values()), 1.0, places=6)
        for cat in dsb.AGENTIC_CATEGORY_WEIGHTS:
            self.assertEqual(len(dsb.AGENTIC_CATEGORY_PROMPTS[cat]), 2)
        for cat in dsb.LEGACY_CATEGORY_WEIGHTS:
            self.assertEqual(len(dsb.LEGACY_CATEGORY_PROMPTS[cat]), 2)

        # Verify ADR-0012 Rev 2 prompt structure & word counts
        for _pid, turns in dsb.AGENTIC_CATEGORY_PROMPTS["chat"]:
            self.assertIsInstance(turns, list)
            self.assertEqual(len(turns), 4)
            for turn_txt in turns:
                wc = len(turn_txt.split())
                self.assertGreaterEqual(wc, 10, turn_txt)
                self.assertLessEqual(wc, 25, turn_txt)
        for _pid, think_txt in dsb.AGENTIC_CATEGORY_PROMPTS["thinking"]:
            self.assertIsInstance(think_txt, str)
            twc = len(think_txt.split())
            self.assertGreaterEqual(twc, 40, think_txt)
            self.assertLessEqual(twc, 65, think_txt)
        for cat, plist in dsb.LEGACY_CATEGORY_PROMPTS.items():
            for _pid, ptxt in plist:
                self.assertIsInstance(ptxt, str, f"legacy {cat} must stay single-turn")

        # Verify default max_tokens resolution: 2048 in agentic_v1, 192 in --legacy, explicit override wins
        self.assertEqual(dsb.resolve_phase1_max_tokens(None, False), 2048)
        self.assertEqual(dsb.resolve_phase1_max_tokens(None, True), 192)
        self.assertEqual(dsb.resolve_phase1_max_tokens(512, False), 512)
        self.assertEqual(dsb.resolve_phase1_max_tokens(512, True), 512)

        cfg = _HardeningMockConfig()
        with _MockServerCtx(cfg) as srv, tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            ag_json = tdp / "agentic_v1.json"
            ag_md = tdp / "agentic_v1.md"
            leg_json = tdp / "legacy_bb6.json"
            leg_md = tdp / "legacy_bb6.md"

            # 18a. Default run (NO --max-tokens) -> agentic_v1 (8 categories, max_tokens=2048, 4-turn chat, content guard PASS!)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_ag = dsb.main([
                    "--url", srv.url,
                    "--passes", "1", "--warmup", "0",
                    "--skip-prefill", "--skip-concurrency", "--skip-phase4",
                    "--no-observer", "--skip-phase0",
                    "--out", str(ag_json), "--markdown-out", str(ag_md),
                ])
            term_ag = buf.getvalue()
            self.assertEqual(rc_ag, 0, term_ag)
            ag_doc = json.loads(ag_json.read_text(encoding="utf-8"))
            self.assertEqual(ag_doc["weight_profile"], "agentic_v1")
            self.assertEqual(ag_doc["weights"], dsb.AGENTIC_CATEGORY_WEIGHTS)
            self.assertEqual(ag_doc["config"]["weight_profile"], "agentic_v1")
            self.assertEqual(ag_doc["config"]["max_tokens"], 2048)
            self.assertTrue(ag_doc["config"]["prefill_skipped"])
            self.assertFalse(ag_doc["config"]["legacy_weights"])
            self.assertEqual(ag_doc["phase1_decode"]["weight_profile"], "agentic_v1")
            self.assertEqual(ag_doc["phase1_decode"]["max_tokens"], 2048)
            self.assertTrue(ag_doc["phase1_decode"]["content_emission_guard"]["enforced"])
            self.assertTrue(ag_doc["phase1_decode"]["content_emission_guard"]["passed"])
            self.assertIsNotNone(ag_doc["phase1_decode"]["chat_warm_ttft_p50_ms"])
            self.assertIsNotNone(ag_doc["summary"]["chat_warm_ttft_p50_ms"])
            self.assertEqual(set(ag_doc["single_stream"].keys()), set(dsb.AGENTIC_CATEGORY_WEIGHTS.keys()))
            self.assertIn("profile=agentic_v1", term_ag)
            self.assertIn("max_tokens=2048", term_ag)
            self.assertIn("`agentic_v1`", ag_md.read_text(encoding="utf-8"))

            # Verify 4-turn chat execution: Turn 1 cold (cached=0), Turns 2-4 warm reuse + growing messages + 4-turn decode agg
            chat_rec = ag_doc["single_stream"]["chat"][0]
            self.assertTrue(chat_rec["multi_turn"])
            self.assertEqual(chat_rec["turn_count"], 4)
            self.assertEqual(chat_rec["completed_turns"], 4)
            self.assertEqual(chat_rec["cached_tokens"], 0)
            self.assertEqual(len(chat_rec["turns"]), 4)
            self.assertEqual(chat_rec["turns"][0]["cached_tokens"], 0)
            self.assertEqual(chat_rec["ttft_ms"], chat_rec["turns"][0]["ttft_ms"])
            self.assertGreater(chat_rec["turns"][1]["cached_tokens"], 0)
            self.assertGreater(chat_rec["turns"][2]["cached_tokens"], chat_rec["turns"][1]["cached_tokens"])
            self.assertGreater(chat_rec["turns"][3]["cached_tokens"], chat_rec["turns"][2]["cached_tokens"])
            self.assertEqual(chat_rec["completion_tokens"], sum(t["completion_tokens"] for t in chat_rec["turns"]))
            self.assertEqual(chat_rec["num_collapsed_updates"], sum(t["num_collapsed_updates"] for t in chat_rec["turns"]))
            # Verify server actually received growing 2 -> 4 -> 6 -> 8 messages (unique system nonce + user/assistant turns) & max_tokens=2048
            chat_posts = [b for b in cfg.recorded_post_bodies[:4]]
            self.assertEqual([len(b["messages"]) for b in chat_posts], [2, 4, 6, 8])
            self.assertTrue(all(b["max_tokens"] == 2048 for b in chat_posts))
            self.assertTrue(all(b["cache_prompt"] is True for b in chat_posts))
            self.assertEqual(chat_posts[0]["messages"][0]["role"], "system")
            self.assertEqual(chat_posts[1]["messages"][2]["role"], "assistant")
            self.assertTrue(len(chat_posts[1]["messages"][2]["content"]) > 0)

            # 18b. --legacy run (NO --max-tokens) -> legacy_bb6 (exact 6 categories, max_tokens=192, content guard NOT enforced)
            cfg.recorded_post_bodies.clear()
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc_leg = dsb.main([
                    "--url", srv.url, "--legacy",
                    "--passes", "1", "--warmup", "0",
                    "--prefill-depths", "256", "--prefill-runs", "1", "--prefill-warmup", "0",
                    "--no-concurrency", "--no-phase4", "--no-observer", "--skip-phase0",
                    "--out", str(leg_json), "--markdown-out", str(leg_md),
                ])
            term_leg = buf2.getvalue()
            self.assertEqual(rc_leg, 0, term_leg)
            leg_doc = json.loads(leg_json.read_text(encoding="utf-8"))
            self.assertEqual(leg_doc["weight_profile"], "legacy_bb6")
            self.assertEqual(leg_doc["weights"], dsb.LEGACY_CATEGORY_WEIGHTS)
            self.assertEqual(leg_doc["config"]["weight_profile"], "legacy_bb6")
            self.assertEqual(leg_doc["config"]["max_tokens"], 192)
            self.assertTrue(leg_doc["config"]["legacy_weights"])
            self.assertEqual(leg_doc["phase1_decode"]["weight_profile"], "legacy_bb6")
            self.assertFalse(leg_doc["phase1_decode"]["content_emission_guard"]["enforced"])
            self.assertTrue(leg_doc["phase1_decode"]["content_emission_guard"]["passed"])
            self.assertEqual(set(leg_doc["single_stream"].keys()), set(dsb.LEGACY_CATEGORY_WEIGHTS.keys()))
            self.assertTrue(all(b["max_tokens"] == 192 for b in cfg.recorded_post_bodies[:6]))
            self.assertIn("profile=legacy_bb6", term_leg)
            self.assertIn("max_tokens=192", term_leg)
            self.assertIn("`legacy_bb6`", leg_md.read_text(encoding="utf-8"))

            # 18b-2. Red-team content_chars == 0 guard: FAILS in agentic_v1 (max_tokens=2048), NOT enforced in --legacy!
            cfg_zero = _HardeningMockConfig()
            cfg_zero.inject_reasoning_only_substring = "Output ONLY valid JSON"
            with _MockServerCtx(cfg_zero) as srv_z:
                rc_z_ag, rep_z_ag = self._run_bench([
                    "--url", srv_z.url,
                    "--passes", "1", "--warmup", "0",
                    "--skip-prefill", "--skip-concurrency", "--skip-phase4",
                    "--no-observer", "--skip-phase0",
                ])
                self.assertEqual(rc_z_ag, 1)
                ce_g = rep_z_ag["phase1_decode"]["content_emission_guard"]
                self.assertTrue(ce_g["enforced"])
                self.assertFalse(ce_g["passed"])
                self.assertIn("json", ce_g["zero_content_categories"])
                self.assertEqual(rep_z_ag["phase1_decode"]["categories"]["json"]["content_chars"], 0)
                self.assertGreater(rep_z_ag["phase1_decode"]["categories"]["json"]["reasoning_chars"], 0)
                self.assertTrue(any("agentic_content_emission" in f for f in rep_z_ag["failures"]))

                # Same reasoning-only JSON response in --legacy (max_tokens=192) MUST PASS (guard not enforced)!
                rc_z_leg, rep_z_leg = self._run_bench([
                    "--url", srv_z.url, "--legacy",
                    "--passes", "1", "--warmup", "0",
                    "--skip-prefill", "--skip-concurrency", "--skip-phase4",
                    "--no-observer", "--skip-phase0",
                ])
                self.assertEqual(rc_z_leg, 0, rep_z_leg["failures"])
                self.assertFalse(rep_z_leg["phase1_decode"]["content_emission_guard"]["enforced"])
                self.assertTrue(rep_z_leg["phase1_decode"]["content_emission_guard"]["passed"])

            # 18c. Cross-profile --baseline mismatch MUST FAIL loudly in BOTH directions!
            mismatch_out = tdp / "mismatch.json"
            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3):
                rc_mis1 = dsb.main([
                    "--url", srv.url,
                    "--passes", "1", "--warmup", "0", "--max-tokens", "32",
                    "--prefill-depths", "256", "--prefill-runs", "1", "--prefill-warmup", "0",
                    "--no-concurrency", "--no-phase4", "--no-observer", "--skip-phase0",
                    "--baseline", str(leg_json),
                    "--out", str(mismatch_out),
                ])
            self.assertEqual(rc_mis1, 1)
            mis_doc = json.loads(mismatch_out.read_text(encoding="utf-8"))
            self.assertTrue(mis_doc["baseline_comparison"]["profile_mismatch"])
            self.assertFalse(mis_doc["baseline_comparison"]["passed"])
            self.assertTrue(any("weight_profile mismatch" in f for f in mis_doc["failures"]))
            self.assertIn("--legacy", buf3.getvalue())

            # Reverse direction: --legacy run compared against agentic_v1 baseline -> rc=1!
            cmp_rev, errs_rev = dsb.compare_against_baseline(
                measured_summary=leg_doc["summary"],
                baseline_doc=ag_doc,
                baseline_path=str(ag_json),
                current_weight_profile="legacy_bb6",
            )
            self.assertFalse(cmp_rev["passed"])
            self.assertTrue(cmp_rev["profile_mismatch"])
            self.assertTrue(any("weight_profile mismatch" in e for e in errs_rev))

            # Pre-ADR-0012 untagged legacy JSON (weights has "reasoning") rejected against agentic_v1!
            pre_adr_legacy = {
                "config": {"weights": dict(dsb.LEGACY_CATEGORY_WEIGHTS)},
                "summary": {"weighted_decode_tps": 200.0},
            }
            cmp_old, errs_old = dsb.compare_against_baseline(
                measured_summary=ag_doc["summary"],
                baseline_doc=pre_adr_legacy,
                baseline_path="pre_adr_legacy.json",
                current_weight_profile="agentic_v1",
            )
            self.assertFalse(cmp_old["passed"])
            self.assertTrue(cmp_old["profile_mismatch"])
            self.assertEqual(cmp_old["baseline_weight_profile"], "legacy_bb6")
            self.assertTrue(any("--legacy" in e for e in errs_old))

    def test_19_sse_commentary_channel_and_cold_payload_hygiene(self) -> None:
        """F-R3-BENCH-01 / CAT5-R3-B2: SSE commentary deltas parsed & cold payload stays concise."""
        payload = dsb._make_cold_chat_payload(
            model="muse", nonce="abcdef0123456789", user_text="Hello world.",
            max_tokens=64, temperature=0.0, seed=42,
        )
        self.assertEqual(len(payload["messages"]), 1)
        self.assertEqual(payload["messages"][0]["role"], "user")
        self.assertIn("[abcdef01]", payload["messages"][0]["content"])
        self.assertFalse(payload["cache_prompt"])
        self.assertNotIn("reasoning_effort", payload)

        # ADR-0012 Rev 2 reasoning_effort resolution: 'medium' default in agentic_v1, omitted in --legacy or 'server'
        self.assertEqual(dsb.resolve_phase1_reasoning_effort(None, legacy_weights=False), "medium")
        self.assertIsNone(dsb.resolve_phase1_reasoning_effort(None, legacy_weights=True))
        self.assertIsNone(dsb.resolve_phase1_reasoning_effort("server", legacy_weights=False))
        self.assertEqual(dsb.resolve_phase1_reasoning_effort("high", legacy_weights=False), "high")
        payload_med = dsb._make_cold_chat_payload(
            model="muse", nonce="abcdef0123456789", user_text="Hello world.",
            max_tokens=2048, temperature=0.0, seed=42, reasoning_effort="medium",
        )
        self.assertEqual(payload_med["reasoning_effort"], "medium")

        # Verify HttpClient.post_chat_stream captures delta["commentary"] alongside content/reasoning
        class _CommentaryHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return
            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                if n > 0:
                    _ = self.rfile.read(n)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                chunks = [
                    {"choices": [{"delta": {"reasoning_content": "plan"}}]},
                    {"choices": [{"delta": {"commentary": "Checking files."}}]},
                    {"choices": [{"delta": {"content": "Done!"}}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 16, "completion_tokens": 3}},
                ]
                for c in chunks:
                    data = f"data: {json.dumps(c)}\n\n".encode("utf-8")
                    self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
                done = b"data: [DONE]\n\n"
                self.wfile.write(f"{len(done):x}\r\n".encode("ascii") + done + b"\r\n0\r\n\r\n")
                self.wfile.flush()

        srv = socketserver.TCPServer(("127.0.0.1", 0), _CommentaryHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            cli = dsb.HttpClient(f"http://127.0.0.1:{port}", timeout=5.0)
            rec = cli.post_chat_stream({"model": "m", "messages": [], "stream": True}, include_text=True)
            self.assertTrue(rec["ok"])
            self.assertEqual(rec["reasoning_text"], "plan")
            self.assertEqual(rec["commentary_text"], "Checking files.")
            self.assertEqual(rec["content_text"], "Done!")
            self.assertEqual(rec["commentary_chars"], len("Checking files."))
            self.assertEqual(rec["delta_chunks"], 3)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)

    def test_20_phase4c_single_token_null_decode_tps(self) -> None:
        """Single-token (gen_n == 1) rows legitimately have decode_tps=None while gen_n > 1 requires finite decode_tps."""
        snap = {
            "history": {"prefill": [0.0, 2500.0], "decode": [0.0, 120.0]},
            "metrics": {"spec": {"drafted": 10, "accepted": 8, "acceptance": 0.8, "steps": 2, "mean_len": 4.0}},
        }
        summary = {"since_restart": {"requests": 2, "decode_tps": 120.0, "prefill_tps": 2500.0, "draft_acceptance": 0.8}}
        rows_ok = [
            {"t_start": 100.0, "t_end": 100.4, "prompt_n": 1024, "prefill_tps": 2560.0, "gen_n": 1, "decode_tps": None},
            {"t_start": 101.0, "t_end": 102.0, "prompt_n": 512, "prefill_tps": 2400.0, "gen_n": 20, "decode_tps": 120.0},
        ]
        res_ok = dsb.evaluate_phase4c_telemetry(
            snapshot=snap, requests_rows=rows_ok, summary_doc=summary,
            expected_completed_requests=2, cold_prefill_peak_tps=2560.0, strict_hardening=True,
        )
        self.assertTrue(res_ok["pass"], res_ok["detail"])

        rows_bad = [
            {"t_start": 100.0, "t_end": 101.0, "prompt_n": 512, "prefill_tps": 2400.0, "gen_n": 10, "decode_tps": None},
        ]
        res_bad = dsb.evaluate_phase4c_telemetry(
            snapshot=snap, requests_rows=rows_bad, summary_doc=summary,
            expected_completed_requests=1, cold_prefill_peak_tps=2560.0, strict_hardening=True,
        )
        self.assertFalse(res_bad["pass"])
        self.assertFalse(res_bad["invariants"]["request_log_completeness"]["pass"])

    def test_21_multiturn_chat_unique_system_nonce_per_pass(self) -> None:
        """M7-2: Every pass of _run_multiturn_chat_pass must prepend a unique system nonce on Turn 1,
        request KV isolation (POST /dev/reconfigure {"clear_kv": true}) before Pass 1+ Turn 1,
        and strictly enforce cached_tokens == 0 on Turn 1 for ALL passes (p_idx >= 0)."""
        seen_turn1_sys: List[str] = []
        call_log: List[Tuple[str, Any]] = []

        class _FakeClient:
            def __init__(self, reconf_status: int = 200) -> None:
                self._reconf_status = reconf_status

            def post_json(
                self, path: str, payload: Dict[str, Any], timeout: Optional[float] = None
            ) -> Tuple[int, Optional[Dict[str, Any]], str]:
                _ = timeout
                call_log.append(("post_json", (path, dict(payload))))
                return self._reconf_status, {"status": "ok"} if self._reconf_status == 200 else None, ""

            def post_chat_stream(self, payload: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
                msgs = payload["messages"]
                call_log.append(("post_chat_stream", len(msgs)))
                if len(msgs) == 2:
                    self.assert_turn1(msgs)
                    seen_turn1_sys.append(msgs[0]["content"])
                return {
                    "ok": True,
                    "http_status": 200,
                    "prompt_tokens": 64,
                    "cached_tokens": 0 if len(msgs) == 2 else 64,
                    "completion_tokens": 12,
                    "ttft_ms": 20.0,
                    "wall_ms": 100.0,
                    "decode_tps": 120.0,
                    "client_pp_tps": 1000.0,
                    "server_pp_tps": 1000.0,
                    "pp_tps": 1000.0,
                    "update_p50_ms": 10.0,
                    "tokens_per_update": 1.0,
                    "content_text": "Sure, here is the answer.",
                    "reasoning_text": "",
                    "commentary_text": "",
                }

            @staticmethod
            def assert_turn1(msgs: List[Dict[str, Any]]) -> None:
                assert msgs[0]["role"] == "system" and msgs[0]["content"].startswith("Session ")
                assert msgs[1]["role"] == "user"

        cli = _FakeClient(reconf_status=200)
        rec0, violations0, errs0 = dsb._run_multiturn_chat_pass(
            client=cli,  # type: ignore[arg-type]
            model="test",
            cat="chat",
            pid="chat-1",
            p_idx=0,
            turns=["First question", "Second follow-up"],
            max_tokens=64,
            temperature=0.0,
            seed=42,
            burst_threshold_ms=2.0,
        )
        self.assertEqual(violations0, 0)
        self.assertEqual(errs0, [])
        self.assertFalse(rec0["kv_clear_attempted"])
        self.assertIsNone(rec0["kv_clear_http_status"])
        # Pass 0 MUST NOT call POST /dev/reconfigure
        self.assertEqual([c[0] for c in call_log], ["post_chat_stream", "post_chat_stream"])

        call_log.clear()
        rec1, violations1, errs1 = dsb._run_multiturn_chat_pass(
            client=cli,  # type: ignore[arg-type]
            model="test",
            cat="chat",
            pid="chat-1",
            p_idx=1,
            turns=["First question", "Second follow-up"],
            max_tokens=64,
            temperature=0.0,
            seed=42,
            burst_threshold_ms=2.0,
        )
        self.assertEqual(violations1, 0)
        self.assertEqual(errs1, [])
        self.assertTrue(rec1["kv_clear_attempted"])
        self.assertEqual(rec1["kv_clear_http_status"], 200)
        self.assertTrue(rec1["kv_clear_ok"])
        # Pass 1 MUST call POST /dev/reconfigure {"clear_kv": True} strictly BEFORE Turn 1!
        self.assertEqual(call_log[0], ("post_json", ("/dev/reconfigure", {"clear_kv": True})))
        self.assertEqual(call_log[1], ("post_chat_stream", 2))
        self.assertEqual(call_log[2], ("post_chat_stream", 4))
        self.assertEqual(len(seen_turn1_sys), 2)
        self.assertNotEqual(seen_turn1_sys[0], seen_turn1_sys[1])

        # Graceful fallback when targeting an external server without --enable-dev-reconfigure (403/404):
        # Pass 1 still succeeds cleanly when Turn 1 returns cached_tokens == 0.
        for status_code in (403, 404):
            rec_ext, v_ext, e_ext = dsb._run_multiturn_chat_pass(
                client=_FakeClient(reconf_status=status_code),  # type: ignore[arg-type]
                model="test", cat="chat", pid="chat-1", p_idx=1,
                turns=["Q1", "Q2"], max_tokens=64, temperature=0.0, seed=42, burst_threshold_ms=2.0,
            )
            self.assertEqual(v_ext, 0)
            self.assertEqual(e_ext, [])
            self.assertTrue(rec_ext["kv_clear_attempted"])
            self.assertEqual(rec_ext["kv_clear_http_status"], status_code)
            self.assertFalse(rec_ext["kv_clear_ok"])

        # Strict 0 cold-cache enforcement on Turn 1 for ALL passes (p_idx == 0 AND p_idx >= 1):
        #   - p_idx=0 with cached_tokens=32 -> FAIL
        #   - p_idx=1 with cached_tokens=32 -> NOW STRICTLY FAILS (no silent <=32 preamble carve-out!)
        #   - p_idx=1 with cached_tokens=1 -> FAIL
        class _LeakingClient(_FakeClient):
            def __init__(self, t1_cached: int, reconf_status: int = 200) -> None:
                super().__init__(reconf_status=reconf_status)
                self._t1_cached = t1_cached

            def post_chat_stream(self, payload: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
                rec = super().post_chat_stream(payload, **_kw)
                if len(payload["messages"]) == 2:
                    rec["cached_tokens"] = self._t1_cached
                return rec

        _, v0, e0 = dsb._run_multiturn_chat_pass(
            client=_LeakingClient(32),  # type: ignore[arg-type]
            model="test", cat="chat", pid="chat-1", p_idx=0,
            turns=["Q1"], max_tokens=64, temperature=0.0, seed=42, burst_threshold_ms=2.0,
        )
        self.assertEqual(v0, 1)
        self.assertTrue(any("cold-cache violation" in x and "> 0" in x for x in e0))

        _, v1_32, e1_32 = dsb._run_multiturn_chat_pass(
            client=_LeakingClient(32, reconf_status=200),  # type: ignore[arg-type]
            model="test", cat="chat", pid="chat-1", p_idx=1,
            turns=["Q1"], max_tokens=64, temperature=0.0, seed=42, burst_threshold_ms=2.0,
        )
        self.assertEqual(v1_32, 1)
        self.assertTrue(any("cold-cache violation" in x and "cached_tokens=32 > 0" in x for x in e1_32))

        _, v1_403, e1_403 = dsb._run_multiturn_chat_pass(
            client=_LeakingClient(32, reconf_status=403),  # type: ignore[arg-type]
            model="test", cat="chat", pid="chat-1", p_idx=1,
            turns=["Q1"], max_tokens=64, temperature=0.0, seed=42, burst_threshold_ms=2.0,
        )
        self.assertEqual(v1_403, 1)
        self.assertTrue(any("--enable-dev-reconfigure" in x and "HTTP 403" in x for x in e1_403))

        _, v1_1, e1_1 = dsb._run_multiturn_chat_pass(
            client=_LeakingClient(1, reconf_status=200),  # type: ignore[arg-type]
            model="test", cat="chat", pid="chat-1", p_idx=1,
            turns=["Q1"], max_tokens=64, temperature=0.0, seed=42, burst_threshold_ms=2.0,
        )
        self.assertEqual(v1_1, 1)
        self.assertTrue(any("cached_tokens=1 > 0" in x for x in e1_1))

    def test_22_http_client_post_json_real_loopback(self) -> None:
        """Verify HttpClient.post_json handles 200, 403, and 404 JSON responses cleanly."""
        import http.server
        import threading

        received: List[Tuple[str, Dict[str, Any]]] = []

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                _ = (fmt, args)

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                received.append((self.path, body))
                if self.path == "/dev/reconfigure":
                    code = 200 if body.get("clear_kv") else 403
                    resp = {"status": "ok"} if code == 200 else {"error": "feature_disabled"}
                else:
                    code = 404
                    resp = {"error": "not_found"}
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            host, port = srv.server_address
            cli = dsb.HttpClient(f"http://{host}:{port}", timeout=5.0)
            st200, d200, err200 = cli.post_json("/dev/reconfigure", {"clear_kv": True})
            self.assertEqual(st200, 200)
            self.assertEqual(d200, {"status": "ok"})
            self.assertEqual(err200, "")

            st403, d403, _ = cli.post_json("/dev/reconfigure", {"clear_kv": False})
            self.assertEqual(st403, 403)
            self.assertEqual(d403, {"error": "feature_disabled"})

            st404, d404, _ = cli.post_json("/missing", {"x": 1})
            self.assertEqual(st404, 404)
            self.assertEqual(d404, {"error": "not_found"})
            self.assertEqual(received[0], ("/dev/reconfigure", {"clear_kv": True}))
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
