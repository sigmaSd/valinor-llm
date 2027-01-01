#!/usr/bin/env python3
"""Unit & localhost mock SSE integration tests for valinor/scripts/dev_server_bench.py.

Runs completely offline in < 3s using only Python 3 standard library.
"""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import pathlib
import socketserver
import sys
import tempfile
import threading
import time
import unittest
from typing import Any, Dict, List, Optional, Tuple


SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent.parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import dev_server_bench as dsb  # noqa: E402


# ---------------------------------------------------------------------------
# Lightweight Localhost Mock OpenAI / Valinor HTTP SSE Server
# ---------------------------------------------------------------------------


class _MockServerConfig:
    def __init__(self) -> None:
        self.model_id = "mock-muse-glimmer-30b"
        self.arch = "muse_glimmer"
        self.world_size = 1
        self.max_model_len = 8192
        self.slot_count = 4
        self.api_key = ""

        # Fault / regression injection knobs
        self.inject_cold_cache_hit_phase1 = False
        self.inject_cold_cache_hit_phase2 = False
        self.inject_phase4_warm_miss = False
        self.inject_phase4_swa_503 = False
        self.inject_phase4_swa_sse_error = False
        self.inject_phase4_truncate_256 = False
        self.inject_reasoning_only_substring: Optional[str] = None
        self.inject_wddm_spill_mib: Optional[float] = 0.0
        self.peak_local_mib: float = 14800.0
        self.dxgi_local_budget_mib: float = 15419.46

        # Timing knobs (fast for < 3s unit suite, real chunked SSE bursts)
        self.burst_delay_s = 0.004  # 4 ms (> 2.0 ms threshold)
        self.bursts_per_request = 3
        self.tokens_per_burst = 4
        self.server_prompt_per_second: float = 2650.0

        # Request tracking
        self.lock = threading.Lock()
        self.seen_system_prefixes: Dict[str, int] = {}
        self.seen_chat_first_msgs: Dict[str, int] = {}
        self.recorded_posts: List[Dict[str, Any]] = []
        self.request_count = 0


class _ThreadingMockHttpServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: Tuple[str, int], cfg: _MockServerConfig) -> None:
        self.cfg = cfg
        super().__init__(server_address, _MockValinorHandler)


class _MockValinorHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # quiet during unit tests

    def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self) -> bool:
        cfg: _MockServerConfig = self.server.cfg  # type: ignore[attr-defined]
        if not cfg.api_key:
            return True
        auth = self.headers.get("Authorization", "")
        if auth != f"Bearer {cfg.api_key}":
            self._send_json(401, {"error": {"type": "authentication_error", "message": "invalid api key"}})
            return False
        return True

    def _write_chunk(self, payload_bytes: bytes) -> None:
        if not payload_bytes:
            return
        header = f"{len(payload_bytes):x}\r\n".encode("ascii")
        self.wfile.write(header + payload_bytes + b"\r\n")
        self.wfile.flush()

    def _finish_chunked(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def do_GET(self) -> None:  # noqa: N802
        cfg: _MockServerConfig = self.server.cfg  # type: ignore[attr-defined]
        if self.path == "/health":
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

        if not self._check_auth():
            return

        if self.path == "/v1/models":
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

        if self.path == "/api/snapshot":
            mib = 1024 * 1024
            slots = [{"slot_id": i, "state": "idle"} for i in range(cfg.slot_count)]
            snap: Dict[str, Any] = {
                "engine": "valinor-native",
                "loaded": True,
                "model_loaded": True,
                "model": cfg.model_id,
                "arch": cfg.arch,
                "world_size": cfg.world_size,
                "active_draft_n_max": 15,
                "kv_blocks_total": 512,
                "kv_blocks_used": 16,
                "vram_used_bytes": int(cfg.peak_local_mib * mib),
                "vram_total_bytes": int(16191.47 * mib),
                "os_vram_used_bytes": int(cfg.peak_local_mib * mib),
                "os_vram_total_bytes": int(cfg.dxgi_local_budget_mib * mib),
                "vram_pressure_ratio": 0.0,
                "max_temp_c": 61.0,
                "throttle_state": "normal",
                "thermal_throttle_active": False,
                "slots": slots,
            }
            if cfg.inject_wddm_spill_mib is not None:
                snap["wddm_shared_spill_mib"] = cfg.inject_wddm_spill_mib
                snap["peak_local_mib"] = cfg.peak_local_mib
                snap["dxgi_local_budget_mib"] = cfg.dxgi_local_budget_mib
            self._send_json(200, snap)
            return

        self._send_json(404, {"error": {"type": "not_found", "message": self.path}})

    def do_POST(self) -> None:  # noqa: N802
        cfg: _MockServerConfig = self.server.cfg  # type: ignore[attr-defined]
        if not self._check_auth():
            return
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": {"type": "not_found", "message": self.path}})
            return

        clen = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(clen)
        body = json.loads(raw_body.decode("utf-8"))
        messages = body.get("messages", [])
        sys_text = ""
        user_text = ""
        for m in messages:
            if m.get("role") == "system":
                sys_text = str(m.get("content", ""))
            elif m.get("role") == "user":
                user_text = str(m.get("content", ""))

        # Approximate tokenizer: 4 chars/token
        est_prompt_tokens = max(16, int(round((len(sys_text) + len(user_text)) / 4.0)) + 12)
        cache_prompt = bool(body.get("cache_prompt", True))
        max_tokens_present = any(k in body for k in ("max_tokens", "max_completion_tokens", "n_predict"))
        req_max_tokens = int(body.get("max_tokens", 0)) if max_tokens_present else 0

        is_prefill_sweep = "[corpus=pf-" in user_text
        is_p4_shared = "[corpus=p4-shared]" in sys_text
        is_p4_cont = "[corpus=p4-cont]" in sys_text
        is_p4_div = "[corpus=p4-divergent]" in sys_text

        with cfg.lock:
            cfg.request_count += 1
            cfg.recorded_posts.append(body)
            cached_tokens = 0
            if cache_prompt and is_p4_shared and not is_p4_div:
                prev = cfg.seen_system_prefixes.get(sys_text, 0)
                if prev > 0 and not cfg.inject_phase4_warm_miss:
                    cached_tokens = max(16, int(len(sys_text) / 4.0) - 16)
                cfg.seen_system_prefixes[sys_text] = prev + 1
            elif cache_prompt and messages and messages[0].get("role") in ("system", "user"):
                first_m = str(messages[0].get("content", ""))
                prev_c = cfg.seen_chat_first_msgs.get(first_m, 0)
                if prev_c > 0:
                    cached_tokens = max(16, est_prompt_tokens - 16)
                cfg.seen_chat_first_msgs[first_m] = prev_c + 1

        if not cache_prompt:
            if is_prefill_sweep and cfg.inject_cold_cache_hit_phase2:
                cached_tokens = 128
            elif (not is_prefill_sweep) and max_tokens_present and req_max_tokens >= 64 and cfg.inject_cold_cache_hit_phase1:
                cached_tokens = 64
        elif (
            (len(messages) == 1 or (len(messages) == 2 and messages[0].get("role") == "system"))
            and (not is_p4_shared)
            and max_tokens_present
            and req_max_tokens >= 64
            and cfg.inject_cold_cache_hit_phase1
        ):
            cached_tokens = 64

        # Synthetic SWA HTTP 503 failure on Phase 4 continuation
        if is_p4_cont and cfg.inject_phase4_swa_503:
            self._send_json(
                503,
                {"error": {"type": "out_of_memory", "message": "SWA physical block pool exhausted"}},
            )
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def emit_sse(obj: Dict[str, Any]) -> None:
            self._write_chunk(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))

        # Initial role-only frame (must NOT trigger TTFT!)
        emit_sse(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "model": cfg.model_id,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
        )

        # Synthetic in-band SSE error on Phase 4 divergent branch
        if is_p4_div and cfg.inject_phase4_swa_sse_error:
            emit_sse({"error": {"type": "out_of_memory", "message": "SWA physical block pool exhausted"}})
            self._write_chunk(b"data: [DONE]\n\n")
            self._finish_chunked()
            return

        # Small prefill simulation delay (faster when cached!)
        if cached_tokens > 0:
            time.sleep(0.001)
        else:
            time.sleep(0.003 if is_prefill_sweep else 0.001)

        # Determine output tokens and finish_reason
        if not max_tokens_present:
            if cfg.inject_phase4_truncate_256:
                completion_tokens = 256
                finish_reason = "length"
            else:
                completion_tokens = 320
                finish_reason = "stop"
            # Emit compact bursts rapidly for Turn 4
            for b in range(2):
                if b > 0:
                    time.sleep(0.004)
                for _ in range(4):
                    emit_sse(
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "model": cfg.model_id,
                            "choices": [{"index": 0, "delta": {"content": "word "}, "finish_reason": None}],
                        }
                    )
        else:
            finish_reason = "length" if req_max_tokens <= 64 else "stop"
            n_bursts = 2 if (is_prefill_sweep or req_max_tokens <= 64) else cfg.bursts_per_request
            toks_per_burst = cfg.tokens_per_burst
            completion_tokens = n_bursts * toks_per_burst
            emit_reasoning_only = bool(
                cfg.inject_reasoning_only_substring
                and cfg.inject_reasoning_only_substring in user_text
            )
            for b in range(n_bursts):
                if b > 0:
                    time.sleep(cfg.burst_delay_s)
                for t in range(toks_per_burst):
                    # First burst emits reasoning_content on token 0 to verify both delta fields work
                    if emit_reasoning_only:
                        delta_key = "reasoning_content"
                    else:
                        delta_key = "reasoning_content" if (b == 0 and t == 0) else "content"
                    emit_sse(
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "model": cfg.model_id,
                            "choices": [{"index": 0, "delta": {delta_key: f"tok{b}_{t} "}, "finish_reason": None}],
                        }
                    )

        prompt_ms = (est_prompt_tokens * 1000.0 / cfg.server_prompt_per_second) if cfg.server_prompt_per_second > 0 else 5.0
        final_chunk = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "model": cfg.model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": est_prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": est_prompt_tokens + completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
            "timings": {
                "cache_n": cached_tokens,
                "prompt_n": est_prompt_tokens,
                "prompt_ms": prompt_ms,
                "prompt_per_second": cfg.server_prompt_per_second,
                "predicted_n": completion_tokens,
                "predicted_ms": 20.0,
                "predicted_per_second": completion_tokens * 50.0,
            },
        }
        emit_sse(final_chunk)
        self._write_chunk(b"data: [DONE]\n\n")
        self._finish_chunked()


class _MockServerContext:
    def __init__(self, cfg: _MockServerConfig) -> None:
        self.cfg = cfg
        self.httpd = _ThreadingMockHttpServer(("127.0.0.1", 0), cfg)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=lambda: self.httpd.serve_forever(poll_interval=0.02),
            daemon=True,
        )

    def __enter__(self) -> "_MockServerContext":
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------


class TestDevServerBench(unittest.TestCase):
    def _fast_argv(self, url: str, extra: Optional[List[str]] = None) -> List[str]:
        argv = [
            "--url", url,
            "--passes", "1",
            "--warmup", "1",
            "--max-tokens", "64",
            "--prefill-depths", "256,3500,10000",  # 10000 auto-skipped since max_model_len=8192
            "--prefill-runs", "1",
            "--prefill-warmup", "1",
            "--concurrency", "2",
            "--phase4-prefix-tokens", "400",
            "--server-pid", "0",
            "--observer-interval", "0.05",
            "--timeout", "15.0",
        ]
        if extra:
            argv.extend(extra)
        return argv

    def _run_main_quiet(self, argv: List[str]) -> Tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = dsb.main(argv)
        return rc, buf.getvalue()

    # 1. Exact burst-collapse (< 2.0 ms coalescing) unit math
    def test_burst_collapse_exact_math(self) -> None:
        # 4 bursts of 4 tokens each (16 tokens total):
        # Burst 0 at 100.0 ms: [100.0, 100.1, 100.2, 100.3]
        # Burst 1 at 135.0 ms: [135.0, 135.05, 135.10, 135.15]  -> gap = 35.0 ms
        # Burst 2 at 171.0 ms: [171.0, 171.05, 171.10, 171.15]  -> gap = 36.0 ms
        # Burst 3 at 212.0 ms: [212.0, 212.05, 212.10, 212.15]  -> gap = 41.0 ms
        t_sent = 0.0
        deltas_ms = [
            100.0, 100.1, 100.2, 100.3,
            135.0, 135.05, 135.10, 135.15,
            171.0, 171.05, 171.10, 171.15,
            212.0, 212.05, 212.10, 212.15,
        ]
        deltas_s = [x / 1000.0 for x in deltas_ms]
        t_end = 0.213

        m = dsb.compute_sse_timing_metrics(
            t_sent=t_sent,
            t_end=t_end,
            delta_timestamps=deltas_s,
            prompt_tokens=200,
            completion_tokens=16,
            burst_threshold_ms=2.0,
        )
        self.assertAlmostEqual(m["ttft_ms"], 100.0, places=3)
        self.assertEqual(m["num_collapsed_updates"], 4)
        self.assertEqual(len(m["collapsed_gaps_ms"]), 3)
        self.assertAlmostEqual(m["collapsed_gaps_ms"][0], 35.0, places=3)
        self.assertAlmostEqual(m["collapsed_gaps_ms"][1], 36.0, places=3)
        self.assertAlmostEqual(m["collapsed_gaps_ms"][2], 41.0, places=3)
        self.assertAlmostEqual(m["update_p50_ms"], 36.0, places=3)
        self.assertAlmostEqual(m["update_p99_ms"], 40.9, places=2)
        self.assertAlmostEqual(m["tokens_per_update"], 4.0, places=4)
        # decode_tps = (16 - 1) / ((212.15 - 100.0) / 1000) = 15 / 0.11215 = 133.7494...
        self.assertAlmostEqual(m["decode_tps"], 15.0 / 0.11215, places=2)

        # Single burst (all sub-threshold gaps) -> 1 collapsed update
        collapsed, n_upd = dsb.collapse_update_gaps([0.1, 0.2, 0.05], burst_threshold_ms=2.0)
        self.assertEqual(collapsed, [])
        self.assertEqual(n_upd, 1)

    # 2. Full end-to-end happy path + JSON schema + Markdown + API key + auto-skip depth
    def test_end_to_end_happy_path_and_schema(self) -> None:
        cfg = _MockServerConfig()
        cfg.api_key = "test-secret-token"
        with _MockServerContext(cfg) as srv, tempfile.TemporaryDirectory() as td:
            out_json = pathlib.Path(td) / "tier2_out.json"
            out_md = pathlib.Path(td) / "tier2_out.md"
            argv = self._fast_argv(
                srv.url,
                [
                    "--api-key", "test-secret-token",
                    "--concurrency", "auto",
                    "--check-wddm-spill",
                    "--out", str(out_json),
                    "--markdown-out", str(out_md),
                ],
            )
            rc, term_out = self._run_main_quiet(argv)
            self.assertEqual(rc, 0)
            self.assertIn("Valinor Native Tier 2 Dev Server Proxy [PASS]", term_out)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())

            doc = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(doc["provenance_tier"], "tier2_dev_proxy")
            self.assertEqual(doc["schema_version"], 1)
            self.assertEqual(doc["verdict"], "PASS")
            self.assertEqual(doc["exit_code"], 0)
            self.assertEqual(doc["phase0_preflight"]["model"], cfg.model_id)
            self.assertEqual(doc["phase0_preflight"]["slot_count"], 4)
            # 6 BetterBench categories present
            self.assertEqual(set(doc["single_stream"].keys()), set(dsb.CATEGORY_WEIGHTS.keys()))
            self.assertGreater(doc["summary"]["weighted_decode_tps"], 0.0)
            self.assertGreater(doc["summary"]["update_p50_ms"], 2.0)
            self.assertGreater(doc["summary"]["tokens_per_update_median"], 1.0)
            self.assertEqual(doc["summary"]["cold_cache_violations"], 0)
            # Prefill auto-skipped depth 10000 > max_model_len(8192) - 256
            skipped_entries = [e for e in doc["prefill"] if e.get("skipped")]
            self.assertEqual(len(skipped_entries), 1)
            self.assertEqual(skipped_entries[0]["target_depth"], 10000)
            # Concurrency auto-detected 4 slots
            self.assertFalse(doc["phase3_concurrency"]["skipped"])
            self.assertEqual(doc["phase3_concurrency"]["concurrency"], 4)
            self.assertEqual(doc["phase3_concurrency"]["ok_streams"], 4)
            # Phase 4 passed all 6 checks
            self.assertTrue(doc["phase4_guards"]["passed"])
            self.assertGreater(doc["phase4_guards"]["checks"]["turn2_warm_prefix_cache"]["cached_tokens"], 0)
            self.assertGreater(doc["phase4_guards"]["checks"]["turn4_unlimited_max_tokens"]["completion_tokens"], 256)
            self.assertEqual(doc["phase4_guards"]["checks"]["turn4_unlimited_max_tokens"]["finish_reason"], "stop")
            # OS/VRAM guard passed with 0.0 MiB spill
            self.assertTrue(doc["os_vram_telemetry"]["passed"])
            self.assertEqual(doc["summary"]["wddm_shared_spill_mib"], 0.0)
            # Markdown rendered cleanly
            md_txt = out_md.read_text(encoding="utf-8")
            self.assertIn("tier2_dev_proxy", md_txt)
            self.assertIn("Phase 1 Per-Category Breakdown", md_txt)

    # 3. Cold-cache violation detection (Phase 1 and Phase 2 -> exit 1)
    def test_cold_cache_violation_phase1_and_phase2_fail(self) -> None:
        # Phase 1 violation
        cfg1 = _MockServerConfig()
        cfg1.inject_cold_cache_hit_phase1 = True
        with _MockServerContext(cfg1) as srv:
            parser = dsb.build_arg_parser()
            args = parser.parse_args(self._fast_argv(srv.url, ["--no-concurrency", "--no-phase4", "--no-observer"]))
            rc, rep = dsb.run_benchmark(args)
            self.assertEqual(rc, 1)
            self.assertGreater(rep["summary"]["cold_cache_violations"], 0)
            self.assertTrue(any("Phase 1 cold-cache violation" in f for f in rep["failures"]))

        # Phase 2 violation
        cfg2 = _MockServerConfig()
        cfg2.inject_cold_cache_hit_phase2 = True
        with _MockServerContext(cfg2) as srv:
            parser = dsb.build_arg_parser()
            args = parser.parse_args(self._fast_argv(srv.url, ["--no-concurrency", "--no-phase4", "--no-observer"]))
            rc, rep = dsb.run_benchmark(args)
            self.assertEqual(rc, 1)
            self.assertGreater(rep["summary"]["cold_cache_violations"], 0)
            self.assertTrue(any("Phase 2 cold-cache violation" in f for f in rep["failures"]))

    # 4. Phase 4 synthetic failure detection: SWA HTTP 503, SWA SSE error, 256-tok truncation, warm miss
    def test_phase4_swa_and_truncation_guards_catch_failures(self) -> None:
        # 4a: SWA HTTP 503 error on Turn 3b continuation
        cfg_503 = _MockServerConfig()
        cfg_503.inject_phase4_swa_503 = True
        with _MockServerContext(cfg_503) as srv:
            args = dsb.build_arg_parser().parse_args(self._fast_argv(srv.url, ["--no-concurrency", "--no-observer"]))
            rc, rep = dsb.run_benchmark(args)
            self.assertEqual(rc, 1)
            self.assertFalse(rep["phase4_guards"]["passed"])
            self.assertFalse(rep["phase4_guards"]["checks"]["turn3b_continuation_prefix"]["passed"])
            self.assertEqual(rep["phase4_guards"]["checks"]["turn3b_continuation_prefix"]["http_status"], 503)

        # 4b: In-band SSE error on Turn 3c divergent branch
        cfg_sse = _MockServerConfig()
        cfg_sse.inject_phase4_swa_sse_error = True
        with _MockServerContext(cfg_sse) as srv:
            args = dsb.build_arg_parser().parse_args(self._fast_argv(srv.url, ["--no-concurrency", "--no-observer"]))
            rc, rep = dsb.run_benchmark(args)
            self.assertEqual(rc, 1)
            self.assertFalse(rep["phase4_guards"]["passed"])
            self.assertFalse(rep["phase4_guards"]["checks"]["turn3c_divergent_prefix"]["passed"])
            self.assertIn("SWA physical block pool exhausted", str(rep["phase4_guards"]["checks"]["turn3c_divergent_prefix"]["error"]))

        # 4c: 256-token "length" truncation on max_tokens-omitted Turn 4
        cfg_trunc = _MockServerConfig()
        cfg_trunc.inject_phase4_truncate_256 = True
        with _MockServerContext(cfg_trunc) as srv:
            args = dsb.build_arg_parser().parse_args(self._fast_argv(srv.url, ["--no-concurrency", "--no-observer"]))
            rc, rep = dsb.run_benchmark(args)
            self.assertEqual(rc, 1)
            self.assertFalse(rep["phase4_guards"]["passed"])
            c4 = rep["phase4_guards"]["checks"]["turn4_unlimited_max_tokens"]
            self.assertFalse(c4["passed"])
            self.assertEqual(c4["completion_tokens"], 256)
            self.assertEqual(c4["finish_reason"], "length")

        # 4d: Warm prefix cache miss on Turn 2
        cfg_miss = _MockServerConfig()
        cfg_miss.inject_phase4_warm_miss = True
        with _MockServerContext(cfg_miss) as srv:
            args = dsb.build_arg_parser().parse_args(self._fast_argv(srv.url, ["--no-concurrency", "--no-observer"]))
            rc, rep = dsb.run_benchmark(args)
            self.assertEqual(rc, 1)
            self.assertFalse(rep["phase4_guards"]["checks"]["turn2_warm_prefix_cache"]["passed"])

    # 5. Baseline regression pass (<= 2%) AND fail (> 2% p50/prefill, > 3% decode, > 5%+5ms TTFT) + WDDM spill > 0.1 MiB
    def test_baseline_regression_and_wddm_spill_gates(self) -> None:
        baseline = {
            "schema_version": 1,
            "provenance_tier": "tier2_dev_proxy",
            "summary": {
                "weighted_decode_tps": 155.0,
                "update_p50_ms": 35.7,
                "cold_ttft_p50_ms": 126.0,
                "warm_ttft_p50_ms": 113.0,
                "prefill_2k_tps": 2736.0,
                "prefill_8k_tps": 2744.0,
                "prefill_16k_tps": 2687.0,
                "prefill_32k_tps": 2563.0,
            },
        }

        # 5a: Within tolerances (<= 2% p50/prefill, <= 3% decode, <= 5% TTFT) -> PASS
        ok_summary = {
            "weighted_decode_tps": 151.0,    # -2.58% (within -3.0%)
            "update_p50_ms": 36.35,          # +1.82% (within +2.0%)
            "cold_ttft_p50_ms": 131.0,       # +3.97% (within +5.0%)
            "warm_ttft_p50_ms": 117.5,       # +3.98% and +4.5ms (within +5% / +5ms)
            "prefill_2k_tps": 2690.0,        # -1.68% (within -2.0%)
            "prefill_8k_tps": 2700.0,        # -1.60%
            "prefill_16k_tps": 2645.0,       # -1.56%
            "prefill_32k_tps": 2520.0,       # -1.68%
        }
        cmp_ok, errs_ok = dsb.compare_against_baseline(ok_summary, baseline, "base.json")
        self.assertTrue(cmp_ok["passed"], f"Expected pass, got {errs_ok}")
        self.assertEqual(errs_ok, [])

        # 5b: > 2% update_p50_ms regression -> FAIL
        bad_p50 = dict(ok_summary, update_p50_ms=36.8)  # +3.08%
        cmp_p50, errs_p50 = dsb.compare_against_baseline(bad_p50, baseline, "base.json")
        self.assertFalse(cmp_p50["passed"])
        self.assertTrue(any("update_p50_ms" in e for e in errs_p50))

        # 5c: > 2% prefill regression -> FAIL
        bad_pf = dict(ok_summary, prefill_32k_tps=2490.0)  # -2.85%
        cmp_pf, errs_pf = dsb.compare_against_baseline(bad_pf, baseline, "base.json")
        self.assertFalse(cmp_pf["passed"])
        self.assertTrue(any("prefill_32k_tps" in e for e in errs_pf))

        # 5d: > 3% decode regression -> FAIL
        bad_dec = dict(ok_summary, weighted_decode_tps=149.0)  # -3.87%
        cmp_dec, errs_dec = dsb.compare_against_baseline(bad_dec, baseline, "base.json")
        self.assertFalse(cmp_dec["passed"])
        self.assertTrue(any("weighted_decode_tps" in e for e in errs_dec))

        # 5e: > 5% AND > 5 ms TTFT regression -> FAIL; > 5% on tiny 40ms baseline (+3ms <= 5ms) -> PASS
        bad_ttft = dict(ok_summary, warm_ttft_p50_ms=122.0)  # +7.96% and +9.0ms
        cmp_ttft, errs_ttft = dsb.compare_against_baseline(bad_ttft, baseline, "base.json")
        self.assertFalse(cmp_ttft["passed"])
        self.assertTrue(any("warm_ttft_p50_ms" in e for e in errs_ttft))

        small_ttft_base = {"summary": {"warm_ttft_p50_ms": 40.0}}
        cmp_small, _ = dsb.compare_against_baseline({"warm_ttft_p50_ms": 43.0}, small_ttft_base, "small.json")
        self.assertTrue(cmp_small["passed"])  # +7.5% but only +3.0 ms <= 5.0 ms guard

        # 5f: End-to-end --baseline CLI pass + fail against live mock server
        cfg = _MockServerConfig()
        cfg.server_prompt_per_second = 2500.0
        with _MockServerContext(cfg) as srv, tempfile.TemporaryDirectory() as td:
            base_ok_path = pathlib.Path(td) / "base_ok.json"
            base_ok_path.write_text(json.dumps({"summary": {"prefill_2k_tps": 2500.0}}), encoding="utf-8")
            rc_ok, _ = self._run_main_quiet(self._fast_argv(srv.url, ["--no-concurrency", "--no-phase4", "--no-observer", "--baseline", str(base_ok_path)]))
            self.assertEqual(rc_ok, 0)

            # Inject > 2% prefill regression vs baseline 2700 t/s (measured 2500 = -7.4%) -> exit 1
            base_hi_path = pathlib.Path(td) / "base_hi.json"
            base_hi_path.write_text(json.dumps({"summary": {"prefill_2k_tps": 2700.0}}), encoding="utf-8")
            rc_fail, _ = self._run_main_quiet(self._fast_argv(srv.url, ["--no-concurrency", "--no-phase4", "--no-observer", "--baseline", str(base_hi_path)]))
            self.assertEqual(rc_fail, 1)

        # 5g: WDDM Shared spill > 0.1 MiB -> exit 1 (both direct PDH math AND end-to-end mock server)
        pdh_spill_samples = [
            {"phase": "warmup", "win_pdh": {"dedicated_mib": 15300.0, "local_mib": 15300.0, "shared_mib": 3996.0}},
            {"phase": "phase1_decode", "win_pdh": {"dedicated_mib": 15300.0, "local_mib": 15300.0, "shared_mib": 3998.0}},
            {"phase": "phase2_prefill", "win_pdh": {"dedicated_mib": 15300.0, "local_mib": 15280.0, "shared_mib": 4018.0}},
        ]
        vram_res = dsb.summarize_os_vram_samples(
            samples=pdh_spill_samples,
            platform_name="win32",
            observer_method="windows_pdh_ctypes + snapshot",
            server_pid=1234,
            check_wddm_spill=True,
        )
        self.assertFalse(vram_res["passed"])
        self.assertGreater(vram_res["wddm_shared_spill_mib"], 0.1)

        cfg_spill = _MockServerConfig()
        cfg_spill.inject_wddm_spill_mib = 12.5
        with _MockServerContext(cfg_spill) as srv:
            rc_spill, _ = self._run_main_quiet(self._fast_argv(srv.url, ["--no-concurrency", "--no-phase4", "--check-wddm-spill"]))
            self.assertEqual(rc_spill, 1)

    # 6. Verify Windows multi-LUID PDH selection excludes iGPU UMA Local double-counting
    def test_windows_pdh_primary_luid_selection(self) -> None:
        per_luid = {
            "luid_0x00000000_0x0000eba4_phys_0": {
                "dedicated_mib": 15172.0,
                "local_mib": 15172.0,
                "non_local_mib": 4026.0,
                "shared_mib": 4026.0,
            },
            "luid_0x00000000_0x0000eb66_phys_0": {
                "dedicated_mib": 251.0,
                "local_mib": 4306.0,
                "non_local_mib": 0.0,
                "shared_mib": 4026.0,
            },
        }
        sel = dsb.select_primary_luid_metrics(per_luid, world_size=1)
        self.assertEqual(sel["primary_luids"], ["luid_0x00000000_0x0000eba4_phys_0"])
        self.assertAlmostEqual(sel["dedicated_mib"], 15172.0, places=2)
        self.assertAlmostEqual(sel["local_mib"], 15172.0, places=2)
        self.assertAlmostEqual(sel["shared_mib"], 4026.0, places=2)
        self.assertAlmostEqual(sel["demotion_mib"], 0.0, places=4)

        # Verify summary passes DXGI budget check cleanly with zero spill
        samples = [
            {"phase": "warmup", "win_pdh": sel, "snapshot": {"os_vram_total_mib": 15419.46}},
            {"phase": "phase1_decode", "win_pdh": sel, "snapshot": {"os_vram_total_mib": 15419.46}},
            {"phase": "phase2_prefill", "win_pdh": sel, "snapshot": {"os_vram_total_mib": 15419.46}},
        ]
        res = dsb.summarize_os_vram_samples(
            samples=samples,
            platform_name="win32",
            observer_method="windows_pdh_ctypes + snapshot",
            server_pid=1234,
            check_wddm_spill=True,
        )
        self.assertTrue(res["passed"])
        self.assertAlmostEqual(res["peak_local_mib"], 15172.0, places=2)
        self.assertAlmostEqual(res["wddm_shared_spill_mib"], 0.0, places=4)
        self.assertGreater(res["local_headroom_mib"], 200.0)

    # 7. Verify betterbench_dev_fast.json exact preset schema
    def test_betterbench_dev_fast_preset_json(self) -> None:
        preset_path = SCRIPTS_DIR / "betterbench_dev_fast.json"
        self.assertTrue(preset_path.is_file())
        data = json.loads(preset_path.read_text(encoding="utf-8"))
        self.assertEqual(
            data,
            {
                "greedy": True,
                "seed": 42,
                "warmup": 1,
                "runs_per_category": 2,
                "prefill_warmup": 1,
                "prefill_runs": 2,
                "run_concurrency": False,
            },
        )

    # 8. ADR-0012 Rev 2: multi-turn 4-turn chat, default max_tokens=2048 vs --legacy 192, content_chars > 0 guard
    def test_adr0012_rev2_multiturn_chat_max_tokens_and_content_guard(self) -> None:
        cfg = _MockServerConfig()
        with _MockServerContext(cfg) as srv:
            # 8a. Default agentic_v1 (no --max-tokens) -> 2048, 4-turn chat with warm Turns 2-4, content guard PASS
            args_ag = dsb.build_arg_parser().parse_args([
                "--url", srv.url, "--passes", "1", "--warmup", "0",
                "--skip-prefill", "--skip-concurrency", "--skip-phase4",
                "--no-observer", "--skip-phase0", "--timeout", "15.0",
            ])
            rc_ag, rep_ag = dsb.run_benchmark(args_ag)
            self.assertEqual(rc_ag, 0, rep_ag["failures"])
            self.assertEqual(rep_ag["weight_profile"], "agentic_v1")
            self.assertEqual(rep_ag["config"]["max_tokens"], 2048)
            self.assertTrue(rep_ag["phase1_decode"]["content_emission_guard"]["enforced"])
            self.assertTrue(rep_ag["phase1_decode"]["content_emission_guard"]["passed"])
            chat_rec = rep_ag["single_stream"]["chat"][0]
            self.assertTrue(chat_rec["multi_turn"])
            self.assertEqual(chat_rec["turn_count"], 4)
            self.assertEqual(chat_rec["cached_tokens"], 0)
            self.assertEqual(chat_rec["turns"][0]["cached_tokens"], 0)
            self.assertTrue(all(t["cached_tokens"] > 0 for t in chat_rec["turns"][1:]))
            self.assertIsNotNone(rep_ag["summary"]["chat_warm_ttft_p50_ms"])
            self.assertEqual([len(p["messages"]) for p in cfg.recorded_posts[:4]], [2, 4, 6, 8])
            self.assertEqual(cfg.recorded_posts[0]["messages"][0]["role"], "system")
            self.assertTrue(all(p["max_tokens"] == 2048 for p in cfg.recorded_posts))

            # 8b. --legacy (no --max-tokens) -> 192, 6 single-turn categories, guard NOT enforced
            cfg.recorded_posts.clear()
            args_leg = dsb.build_arg_parser().parse_args([
                "--url", srv.url, "--legacy", "--passes", "1", "--warmup", "0",
                "--skip-prefill", "--skip-concurrency", "--skip-phase4",
                "--no-observer", "--skip-phase0", "--timeout", "15.0",
            ])
            rc_leg, rep_leg = dsb.run_benchmark(args_leg)
            self.assertEqual(rc_leg, 0, rep_leg["failures"])
            self.assertEqual(rep_leg["weight_profile"], "legacy_bb6")
            self.assertEqual(rep_leg["config"]["max_tokens"], 192)
            self.assertEqual(len(cfg.recorded_posts), 6)
            self.assertTrue(all(p["max_tokens"] == 192 for p in cfg.recorded_posts))
            self.assertFalse(rep_leg["phase1_decode"]["content_emission_guard"]["enforced"])

            # 8c. Reasoning-only zero-content output -> FAIL in agentic_v1 (2048), PASS in --legacy (192)
            cfg.inject_reasoning_only_substring = "Output ONLY valid JSON"
            rc_fail, rep_fail = dsb.run_benchmark(args_ag)
            self.assertEqual(rc_fail, 1)
            self.assertFalse(rep_fail["phase1_decode"]["content_emission_guard"]["passed"])
            self.assertIn("json", rep_fail["phase1_decode"]["content_emission_guard"]["zero_content_categories"])

            rc_leg_ok, rep_leg_ok = dsb.run_benchmark(args_leg)
            self.assertEqual(rc_leg_ok, 0, rep_leg_ok["failures"])
            self.assertTrue(rep_leg_ok["phase1_decode"]["content_emission_guard"]["passed"])


if __name__ == "__main__":
    unittest.main()
