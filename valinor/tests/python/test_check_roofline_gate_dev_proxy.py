#!/usr/bin/env python3
"""Unit tests for check_roofline_gate.py --dev-proxy mode & Tier 1/2/3 provenance separation.

Runs completely offline in < 2s using only Python 3 standard library.
"""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Tuple


SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent.parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_roofline_gate as crg  # noqa: E402


def _make_synthetic_dev_proxy_json(
    path: pathlib.Path,
    *,
    decode_tps: float = 193.0,
    step_ms: float = 35.5,
    ttft_ms: float = 128.0,
    prefill_by_depth: Optional[Dict[int, float]] = None,
    cached_tokens_phase1: int = 0,
    cached_tokens_phase2: int = 0,
    phase4_passed: bool = True,
    phase4_skipped: bool = False,
    phase4_subcheck_fail: Optional[str] = None,
    wddm_spill_mib: Optional[float] = 0.0,
    peak_local_mib: float = 15330.0,
    dxgi_budget_mib: float = 15419.46,
    os_vram_passed: Optional[bool] = None,
    schema_version: Any = 1,
    provenance_tier: Any = "tier2_dev_proxy",
    unique_nonce: bool = True,
    tamper_summary_decode: Optional[float] = None,
    concurrency_n: int = 0,
    concurrency_agg_tps: Optional[float] = None,
    world_size: int = 1,
) -> None:
    if prefill_by_depth is None:
        prefill_by_depth = {
            1656: 2840.0,
            6024: 2800.0,
            11984: 2720.0,
            23648: 2580.0,
        }

    ctok = 192
    total_decode_ms = (ctok - 1) * 1000.0 / decode_tps
    n_bursts = max(8, int(round(total_decode_ms / step_ms)))
    burst_gap = total_decode_ms / n_bursts
    raw_gaps: List[float] = []
    collapsed_gaps: List[float] = []
    for _ in range(n_bursts):
        raw_gaps.append(burst_gap - 0.04)
        raw_gaps.extend([0.01, 0.01, 0.01, 0.01])
        collapsed_gaps.append(burst_gap)

    ss: Dict[str, List[Dict[str, Any]]] = {}
    for cat in crg.DEFAULT_BB_WEIGHTS:
        ptok = 220
        client_pp = ptok / (ttft_ms / 1000.0)
        rec = {
            "ok": True,
            "http_status": 200,
            "error": None,
            "category": cat,
            "prompt_id": f"{cat}-0",
            "ttft_ms": ttft_ms,
            "wall_ms": ttft_ms + total_decode_ms,
            "prompt_tokens": ptok,
            "completion_tokens": ctok,
            "cached_tokens": cached_tokens_phase1,
            "update_gaps_ms": raw_gaps,
            "collapsed_gaps_ms": collapsed_gaps,
            "update_p50_ms": burst_gap,
            "update_p99_ms": burst_gap,
            "tokens_per_update": ctok / float(n_bursts + 1),
            "decode_tps": decode_tps,
            "client_pp_tps": client_pp,
            "server_pp_tps": client_pp,
            "pp_tps": client_pp,
        }
        ss[cat] = [rec]

    prefill_list: List[Dict[str, Any]] = []
    summary_prefill: Dict[str, float] = {}
    bucket_map = [
        (3000, "2k", 2000, "prefill_2k_tps"),
        (9000, "8k", 8000, "prefill_8k_tps"),
        (18000, "16k", 16000, "prefill_16k_tps"),
        (36000, "32k", 32000, "prefill_32k_tps"),
    ]
    for depth, pp_tps in prefill_by_depth.items():
        label, bucket, skey = "32k", 32000, "prefill_32k_tps"
        for cap, lbl, bkt, sk in bucket_map:
            if depth <= cap:
                label, bucket, skey = lbl, bkt, sk
                break
        t_ms = depth * 1000.0 / pp_tps
        prefill_list.append(
            {
                "label": label,
                "summary_key": skey,
                "target_depth": depth,
                "bucket_depth": bucket,
                "skipped": False,
                "runs": 2,
                "prompt_tokens": [depth, depth],
                "ttft_ms": [t_ms, t_ms],
                "pp_tps": [pp_tps, pp_tps],
                "server_prompt_per_second": [pp_tps, pp_tps],
                "client_pp_tps": [pp_tps, pp_tps],
                "pp_tps_median": pp_tps,
                "cached_tokens": [cached_tokens_phase2, cached_tokens_phase2],
                "cold_cache_violations": 2 if cached_tokens_phase2 > 0 else 0,
            }
        )
        summary_prefill[skey] = pp_tps

    p4_checks: Dict[str, Dict[str, Any]] = {
        "turn1_cold_prefix": {"passed": True, "http_status": 200},
        "turn2_warm_prefix_cache": {"passed": True, "http_status": 200, "cached_tokens": 5800},
        "turn3a_ancestor_subprefix": {"passed": True, "http_status": 200},
        "turn3b_continuation_prefix": {"passed": True, "http_status": 200},
        "turn3c_divergent_prefix": {"passed": True, "http_status": 200},
        "turn4_unlimited_max_tokens": {"passed": True, "http_status": 200, "completion_tokens": 340, "finish_reason": "stop"},
    }
    if phase4_subcheck_fail and phase4_subcheck_fail in p4_checks:
        p4_checks[phase4_subcheck_fail]["passed"] = False
        p4_checks[phase4_subcheck_fail]["detail"] = f"injected failure on {phase4_subcheck_fail}"

    vram_ok = (
        os_vram_passed
        if os_vram_passed is not None
        else ((wddm_spill_mib is None or wddm_spill_mib <= 0.1) and (peak_local_mib < dxgi_budget_mib))
    )

    cold_viol = (len(ss) if cached_tokens_phase1 > 0 else 0) + (
        2 * len(prefill_list) if cached_tokens_phase2 > 0 else 0
    )

    summary_blk: Dict[str, Any] = {
        "weighted_decode_tps": tamper_summary_decode if tamper_summary_decode is not None else decode_tps,
        "update_p50_ms": burst_gap,
        "update_p99_ms": burst_gap,
        "cold_ttft_p50_ms": ttft_ms,
        "warm_ttft_p50_ms": 180.0,
        "wddm_shared_spill_mib": wddm_spill_mib,
        "peak_local_mib": peak_local_mib,
        "dxgi_local_budget_mib": dxgi_budget_mib,
        "cold_cache_violations": cold_viol,
        "phase4_passed": phase4_passed and (phase4_subcheck_fail is None) and (not phase4_skipped),
        **summary_prefill,
    }

    p3_blk: Dict[str, Any]
    if concurrency_n > 0 and concurrency_agg_tps is not None:
        p3_blk = {
            "skipped": False,
            "concurrency": concurrency_n,
            "ok_streams": concurrency_n,
            "failed_streams": 0,
            "aggregate_decode_tps": concurrency_agg_tps,
        }
    else:
        p3_blk = {"skipped": True, "reason": "--no-concurrency", "concurrency": 0, "ok_streams": 0, "failed_streams": 0}

    doc: Dict[str, Any] = {
        "schema_version": schema_version,
        "provenance_tier": provenance_tier,
        "tool": "valinor_dev_server_bench",
        "verdict": "PASS" if (phase4_passed and vram_ok and cold_viol == 0) else "FAIL",
        "exit_code": 0 if (phase4_passed and vram_ok and cold_viol == 0) else 1,
        "config": {
            "unique_nonce": unique_nonce,
            "burst_threshold_ms": 2.0,
            "weights": crg.DEFAULT_BB_WEIGHTS,
        },
        "phase0_preflight": {
            "health": {"status": "ok", "model_loaded": True, "world_size": world_size},
            "autopilot_consistency": {"checked": True, "passed": True, "mismatches": []},
        },
        "summary": summary_blk,
        "single_stream": ss,
        "prefill": prefill_list,
        "phase3_concurrency": p3_blk,
        "phase4_guards": {
            "skipped": phase4_skipped,
            "passed": phase4_passed and (phase4_subcheck_fail is None),
            "checks": {} if phase4_skipped else p4_checks,
        },
        "os_vram_telemetry": {
            "wddm_shared_spill_mib": wddm_spill_mib,
            "peak_local_mib": peak_local_mib,
            "dxgi_local_budget_mib": dxgi_budget_mib,
            "passed": vram_ok,
            "detail": f"wddm_shared_spill={wddm_spill_mib} MiB; peak_local={peak_local_mib} / budget={dxgi_budget_mib} MiB",
        },
        "failures": [],
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _make_synthetic_tier1_json(
    path: pathlib.Path,
    *,
    world_size: int = 1,
    update_p50_ms: float = 28.5,
    weighted_decode_tok_s: float = 210.0,
    calibrated_read_gbps: float = 775.56,
    calibrated_pcie_h2d_gbps: float = 51.61,
    offloaded_layers: int = 0,
    in_engine_h2d_gbps: Optional[float] = None,
    fc_bytes_per_step: int = 124_600_320,
    prefill_2k: float = 1460.0,
) -> None:
    total_updates = 42
    per_layer_bytes = 224_280_576
    doc: Dict[str, Any] = {
        "architecture": "muse-glimmer",
        "world_size": world_size,
        "bench_wall_ms": 18500.0,
        "calibrated_read_gbps": calibrated_read_gbps,
        "calibrated_pcie_h2d_gbps": calibrated_pcie_h2d_gbps,
        "summary": {
            "weighted_decode_tok_s": weighted_decode_tok_s,
            "update_p50_ms": update_p50_ms,
            "update_p99_ms": update_p50_ms + 2.0,
            "mean_ttft_ms": 110.0,
            "total_updates": total_updates,
        },
        "prefill": [
            {"prompt_tokens": 1656, "prefill_tok_s": prefill_2k, "elapsed_ms": 1656000.0 / prefill_2k},
        ],
    }
    if offloaded_layers > 0 or in_engine_h2d_gbps is not None:
        h2d_val = in_engine_h2d_gbps if in_engine_h2d_gbps is not None else 50.0
        ffn_bytes = offloaded_layers * per_layer_bytes * total_updates
        fc_bytes = fc_bytes_per_step * total_updates if fc_bytes_per_step > 0 else 0
        doc["in_engine_h2d_transfer_gbps"] = h2d_val
        doc["in_engine_h2d"] = {
            "transfers": (offloaded_layers + (1 if fc_bytes > 0 else 0)) * total_updates,
            "ffn_transfers": offloaded_layers * total_updates,
            "fc_transfers": total_updates if fc_bytes > 0 else 0,
            "ffn_bytes": ffn_bytes,
            "fc_bytes": fc_bytes,
            "total_bytes": ffn_bytes + fc_bytes,
            "in_engine_h2d_transfer_gbps": h2d_val,
        }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


class TestCheckRooflineGateDevProxy(unittest.TestCase):
    def _run_cli(self, argv: List[str]) -> Tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc = crg.main(argv)
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def test_standard_mode_rejects_tier2_dev_proxy_json(self) -> None:
        """Standard Tier 3 mode MUST reject a Tier 2 dev-proxy JSON (strict separation)."""
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            t2_win = p / "tier2_win.json"
            out_json = p / "report_std.json"
            _make_synthetic_dev_proxy_json(t2_win)

            rc, _, _ = self._run_cli(
                [
                    "--preset", "muse-g1c",
                    "--bb-win-1x", str(t2_win),
                    "--json-out", str(out_json),
                ]
            )
            self.assertEqual(rc, 1)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["provenance_tier"], "tier3_official_betterbench")
            failed = {c["name"] for c in rep["checks"] if not c["passed"]}
            self.assertIn("win_1x.tier3_provenance", failed)
            self.assertIn("win_1x.bb_version", failed)

    def test_dev_proxy_rejects_tier3_betterbench_json(self) -> None:
        """--dev-proxy mode MUST reject a Tier 3 BetterBench JSON lacking tier2 provenance/schema."""
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            bb_win = p / "bb_win.json"
            crg._make_synthetic_bb_json(
                bb_win, 158.0, 35.5, 145.0, {2000: 2740.0, 8000: 2620.0, 16000: 2520.0, 32000: 2350.0}
            )
            rc, rep = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(bb_win)})
            self.assertEqual(rc, 1)
            self.assertEqual(rep["provenance_tier"], "tier2_dev_proxy")
            failed = {c["name"] for c in rep["checks"] if not c["passed"]}
            self.assertIn("win_1x.dev_proxy_provenance", failed)

    def test_dev_proxy_single_rig_and_full_3_topology_pass(self) -> None:
        """--dev-proxy supports single-rig partial runs AND full 3-topology + Tier 1 runs cleanly."""
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            t2_win = p / "t2_win.json"
            t1_win = p / "t1_win.json"
            t2_l1 = p / "t2_l1.json"
            t1_l1 = p / "t1_l1.json"
            t2_l2 = p / "t2_l2.json"
            t1_l2 = p / "t1_l2.json"
            ttft_probe = p / "ttft_probe.json"
            out_json = p / "dev_proxy_report.json"

            _make_synthetic_dev_proxy_json(
                t2_win,
                decode_tps=193.0,
                step_ms=35.5,
                ttft_ms=130.0,
                prefill_by_depth={1656: 2840.0, 6024: 2800.0, 11984: 2720.0, 23648: 2580.0},
                wddm_spill_mib=0.0,
                peak_local_mib=15331.24,
                dxgi_budget_mib=15419.46,
            )
            _make_synthetic_tier1_json(
                t1_win,
                world_size=1,
                update_p50_ms=35.97,
                weighted_decode_tok_s=250.6,
                calibrated_read_gbps=622.22,
                calibrated_pcie_h2d_gbps=51.61,
                offloaded_layers=6,
                in_engine_h2d_gbps=50.27,
                prefill_2k=2620.0,
            )
            _make_synthetic_dev_proxy_json(
                t2_l1,
                decode_tps=218.0,
                step_ms=29.8,
                ttft_ms=185.0,
                prefill_by_depth={1656: 1445.0, 6024: 1405.0, 11984: 1380.0, 23648: 1340.0},
                wddm_spill_mib=None,
                peak_local_mib=18200.0,
                dxgi_budget_mib=20464.0,
            )
            _make_synthetic_tier1_json(
                t1_l1,
                world_size=1,
                update_p50_ms=28.50,
                weighted_decode_tok_s=225.0,
                calibrated_read_gbps=775.56,
                calibrated_pcie_h2d_gbps=14.10,
                offloaded_layers=0,
                prefill_2k=1450.0,
            )
            _make_synthetic_dev_proxy_json(
                t2_l2,
                decode_tps=325.0,
                step_ms=19.9,
                ttft_ms=110.0,
                prefill_by_depth={1656: 2450.0, 6024: 2410.0, 11984: 2355.0, 23648: 2275.0},
                wddm_spill_mib=None,
                peak_local_mib=10200.0,
                dxgi_budget_mib=20464.0,
                concurrency_n=8,
                concurrency_agg_tps=372.0,
                world_size=2,
            )
            _make_synthetic_tier1_json(
                t1_l2,
                world_size=2,
                update_p50_ms=18.80,
                weighted_decode_tok_s=340.0,
                calibrated_read_gbps=1525.61,
                calibrated_pcie_h2d_gbps=14.10,
                offloaded_layers=0,
                prefill_2k=2470.0,
            )
            ttft_probe.write_text(
                json.dumps({"linux_1x": {"ttft_p50_ms": 100.5}, "linux_2x": {"ttft_p50_ms": 65.0}}),
                encoding="utf-8",
            )

            # 1. Partial single-rig Windows run (no --win-perfmon, extracts WDDM from os_vram_telemetry!)
            rc_w, rep_w = crg.run_gate(
                {"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_win), "tier1_win": str(t1_win)}
            )
            self.assertEqual(rc_w, 0, f"Single-rig Win dev-proxy failed: {[c for c in rep_w['checks'] if not c['passed']]}")
            self.assertEqual(rep_w["provenance_tier"], "tier2_dev_proxy")
            self.assertEqual(rep_w["roofline"]["win_1x_dense_host_stream"]["wddm_shared_spill_mib"], 0.0)
            self.assertEqual(rep_w["roofline"]["win_1x_dense_host_stream"]["offloaded_ffn_layers"], 6)

            # 2. Full 3-topology CLI run with --bb-linux-2x-tp & --tier1-* flags
            rc_all, _, _ = self._run_cli(
                [
                    "--preset", "muse-g1c",
                    "--dev-proxy",
                    "--bb-win-1x", str(t2_win),
                    "--tier1-win", str(t1_win),
                    "--bb-linux-1x", str(t2_l1),
                    "--tier1-linux-1x", str(t1_l1),
                    "--bb-linux-2x-tp", str(t2_l2),
                    "--tier1-linux-2x-tp", str(t1_l2),
                    "--ttft-probe-json", str(ttft_probe),
                    "--json-out", str(out_json),
                ]
            )
            self.assertEqual(rc_all, 0)
            rep_all = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep_all["provenance_tier"], "tier2_dev_proxy")
            self.assertEqual(rep_all["verdict"], "PASS")
            self.assertEqual(rep_all["failed_checks"], 0)
            self.assertGreaterEqual(rep_all["roofline"]["linux_1x_decode_read_pct"], 75.0)
            self.assertGreaterEqual(rep_all["roofline"]["win_1x_dense_host_stream"]["pcie_eff_pct"], 80.0)
            self.assertIn("tier1", rep_all)
            self.assertEqual(rep_all["metrics"]["linux_2x"]["np8_tps"], 372.0)

    def test_dev_proxy_fails_on_wddm_spill_and_dxgi_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            t2_spill = p / "t2_spill.json"
            _make_synthetic_dev_proxy_json(t2_spill, wddm_spill_mib=14.2)
            rc, rep = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_spill)})
            self.assertEqual(rc, 1)
            failed = {c["name"] for c in rep["checks"] if not c["passed"]}
            self.assertIn("win_1x.wddm_shared_spill", failed)
            self.assertIn("win_1x.os_vram_telemetry", failed)

            t2_over = p / "t2_over_budget.json"
            _make_synthetic_dev_proxy_json(t2_over, wddm_spill_mib=0.0, peak_local_mib=15500.0, dxgi_budget_mib=15419.46)
            rc2, rep2 = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_over)})
            self.assertEqual(rc2, 1)
            failed2 = {c["name"] for c in rep2["checks"] if not c["passed"]}
            self.assertIn("win_1x.dxgi_local_budget", failed2)

    def test_dev_proxy_fails_on_phase4_guard_failure_or_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            t2_p4_fail = p / "t2_p4_fail.json"
            _make_synthetic_dev_proxy_json(t2_p4_fail, phase4_passed=False, phase4_subcheck_fail="turn4_unlimited_max_tokens")
            rc, rep = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_p4_fail)})
            self.assertEqual(rc, 1)
            failed = {c["name"] for c in rep["checks"] if not c["passed"]}
            self.assertIn("win_1x.phase4_swa_cache_protocol", failed)

            t2_p4_skip = p / "t2_p4_skip.json"
            _make_synthetic_dev_proxy_json(t2_p4_skip, phase4_skipped=True)
            rc2, rep2 = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_p4_skip)})
            self.assertEqual(rc2, 1)
            failed2 = {c["name"] for c in rep2["checks"] if not c["passed"]}
            self.assertIn("win_1x.phase4_swa_cache_protocol", failed2)

    def test_dev_proxy_fails_on_cold_cache_violation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            t2_c1 = p / "t2_c1.json"
            _make_synthetic_dev_proxy_json(t2_c1, cached_tokens_phase1=64)
            rc1, rep1 = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_c1)})
            self.assertEqual(rc1, 1)
            self.assertIn("win_1x.cold_cache_hygiene", {c["name"] for c in rep1["checks"] if not c["passed"]})

            t2_c2 = p / "t2_c2.json"
            _make_synthetic_dev_proxy_json(t2_c2, cached_tokens_phase2=256)
            rc2, rep2 = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_c2)})
            self.assertEqual(rc2, 1)
            self.assertIn("win_1x.cold_cache_hygiene", {c["name"] for c in rep2["checks"] if not c["passed"]})

    def test_dev_proxy_fails_on_prefill_regression_and_roofline_floors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)

            # 1. Prefill > 2% regression vs self/legacy (on Linux 2x TP: 1820 < 1889.44 legacy -2%)
            t2_pf_reg = p / "t2_pf_reg.json"
            _make_synthetic_dev_proxy_json(
                t2_pf_reg,
                decode_tps=310.0,
                step_ms=19.9,
                ttft_ms=65.0,
                prefill_by_depth={1656: 1820.0, 6024: 2400.0, 11984: 2350.0, 23648: 2270.0},
                wddm_spill_mib=None,
                world_size=2,
            )
            rc_pf, rep_pf = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_linux_2x": str(t2_pf_reg)})
            self.assertEqual(rc_pf, 1)
            failed_pf = {c["name"] for c in rep_pf["checks"] if not c["passed"]}
            self.assertIn("legacy.linux_2x.prefill_2k", failed_pf)
            self.assertIn("target.linux_2x.prefill_2k", failed_pf)

            # 2. Windows update_p50_ms slowdown -> fails win_1x.dense_host_stream_roofline (< 80% PCIe floor!)
            t2_win_slow = p / "t2_win_slow.json"
            t1_win_ok = p / "t1_win_ok.json"
            _make_synthetic_dev_proxy_json(t2_win_slow, step_ms=39.0)  # 28.49 / 39.0 = 73.0% < 80%
            _make_synthetic_tier1_json(
                t1_win_ok,
                update_p50_ms=39.0,
                calibrated_read_gbps=622.22,
                calibrated_pcie_h2d_gbps=51.61,
                offloaded_layers=6,
                in_engine_h2d_gbps=50.0,
            )
            rc_ws, rep_ws = crg.run_gate(
                {"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_win_slow), "tier1_win": str(t1_win_ok)}
            )
            self.assertEqual(rc_ws, 1)
            self.assertIn("win_1x.dense_host_stream_roofline", {c["name"] for c in rep_ws["checks"] if not c["passed"]})

            # 3. Linux 1x slow engine update_p50_ms -> fails linux_1x.roofline_decode_vram_read (< 75% read floor!)
            t2_l1_ok = p / "t2_l1_ok.json"
            t1_l1_slow = p / "t1_l1_slow.json"
            _make_synthetic_dev_proxy_json(
                t2_l1_ok,
                decode_tps=205.0,
                step_ms=29.8,
                ttft_ms=100.0,
                prefill_by_depth={1656: 1440.0, 6024: 1400.0, 11984: 1380.0, 23648: 1340.0},
                wddm_spill_mib=None,
            )
            _make_synthetic_tier1_json(t1_l1_slow, update_p50_ms=31.0, calibrated_read_gbps=775.56)
            rc_l1, rep_l1 = crg.run_gate(
                {"preset": "muse-g1c", "dev_proxy": True, "bb_linux_1x": str(t2_l1_ok), "tier1_linux_1x": str(t1_l1_slow)}
            )
            self.assertEqual(rc_l1, 1)
            self.assertIn("linux_1x.roofline_decode_vram_read", {c["name"] for c in rep_l1["checks"] if not c["passed"]})

            # 4. Low in-engine H2D transfer BW (< 80% of calibrated PCIe) -> fails win_1x.h2d_transfer_bw_floor
            t2_win_ok = p / "t2_win_ok.json"
            t1_win_low_h2d = p / "t1_win_low_h2d.json"
            _make_synthetic_dev_proxy_json(t2_win_ok, step_ms=35.5)
            _make_synthetic_tier1_json(
                t1_win_low_h2d,
                update_p50_ms=35.5,
                calibrated_read_gbps=622.22,
                calibrated_pcie_h2d_gbps=51.61,
                offloaded_layers=6,
                in_engine_h2d_gbps=35.0,
            )
            rc_h2d, rep_h2d = crg.run_gate(
                {"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_win_ok), "tier1_win": str(t1_win_low_h2d)}
            )
            self.assertEqual(rc_h2d, 1)
            self.assertIn("win_1x.h2d_transfer_bw_floor", {c["name"] for c in rep_h2d["checks"] if not c["passed"]})

            # 5. Tampered summary in Tier 2 JSON -> fails metric_recomputation_consistency
            t2_tamp = p / "t2_tamp.json"
            _make_synthetic_dev_proxy_json(t2_tamp, decode_tps=193.0, tamper_summary_decode=280.0)
            rc_tm, rep_tm = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_tamp)})
            self.assertEqual(rc_tm, 1)
            self.assertIn("win_1x.metric_recomputation_consistency", {c["name"] for c in rep_tm["checks"] if not c["passed"]})


def _attach_hardening_sections(
    path: pathlib.Path,
    *,
    p0_skipped: bool = False,
    p0_passed: bool = True,
    p0_planned_mib: float = 15200.0,
    p0_actual_mib: float = 15280.0,
    p4a_passed: bool = True,
    p4a_ssd_files: int = 0,
    p4a_ssd_bytes: int = 0,
    p4a_ram_hits: int = 0,
    p4a_skipped: bool = False,
    p4b_passed: bool = True,
    p4b_delta_ms: float = 0.65,
    p4b_limit_ms: float = 1.5,
    p4b_phys_ms: float = 0.45,
    p4b_thrash: int = 0,
    p4b_skipped: bool = False,
    p4c_passed: bool = True,
    p4c_draft_acc_bad: bool = False,
    p4c_skipped: bool = False,
) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    drift_mib = round(p0_actual_mib - p0_planned_mib, 2)
    drift_pct = round((drift_mib / p0_planned_mib) * 100.0, 2) if p0_planned_mib > 0 else 0.0
    under_fail = (not p0_skipped) and (p0_actual_mib > p0_planned_mib * 1.05) and ((p0_actual_mib - p0_planned_mib) > 256.0)
    over_fail = (not p0_skipped) and (p0_planned_mib > p0_actual_mib * 1.15) and ((p0_planned_mib - p0_actual_mib) > 512.0)
    eff_p0_pass = p0_passed and (not under_fail) and (not over_fail)
    doc["phase0_autopilot_drift"] = {
        "skipped": p0_skipped,
        "pass": True if p0_skipped else eff_p0_pass,
        "passed": True if p0_skipped else eff_p0_pass,
        "planned_total_vram_mib": p0_planned_mib,
        "actual_vram_mib": p0_actual_mib,
        "drift_mib": drift_mib,
        "drift_pct": drift_pct,
        "under_estimate_fail": under_fail,
        "over_estimate_fail": over_fail,
        "detail": "PASS" if (p0_skipped or eff_p0_pass) else f"FAIL drift {drift_mib:+.1f} MiB ({drift_pct:+.2f}%)",
    }

    ssd_ok = p4a_passed and p4a_ssd_files == 0 and p4a_ssd_bytes == 0
    ram_ok = p4a_ram_hits == 0
    eff_4a = (not p4a_skipped) and p4a_passed and ssd_ok and ram_ok
    doc["phase4a_hermes_cache"] = {
        "skipped": p4a_skipped,
        "pass": eff_4a,
        "passed": eff_4a,
        "invariants": {
            "prefix_tree_continuity": {"pass": True, "passed": True, "detail": "PASS"},
            "zero_ssd_write_storm": {
                "pass": ssd_ok,
                "passed": ssd_ok,
                "new_or_modified_valkv_count": p4a_ssd_files,
                "server_disk_writes_bytes_delta": p4a_ssd_bytes,
                "allowed_pinned_writes": 0,
                "detail": "PASS" if ssd_ok else f"FAIL: {p4a_ssd_files} .valkv files / {p4a_ssd_bytes} B written",
            },
            "zero_redundant_ram_reupload": {
                "pass": ram_ok,
                "passed": ram_ok,
                "cache_ram_hits_delta": p4a_ram_hits,
                "warm_ttft_p50_ms": 62.0,
                "detail": "PASS" if ram_ok else f"FAIL: cache_ram_hits_delta={p4a_ram_hits}",
            },
            "no_learned_prefixes_stall": {"pass": True, "passed": True, "detail": "PASS"},
            "temp07_acceptance_sanity": {"pass": True, "passed": True, "detail": "PASS"},
            "unlimited_max_tokens_and_swa_resilience": {
                "pass": True,
                "passed": True,
                "swa_pool_error_count": 0,
                "detail": "PASS",
            },
        },
        "detail": "PASS" if eff_4a else "FAIL phase4a",
    }

    eff_4b = (not p4b_skipped) and p4b_passed and (p4b_delta_ms <= p4b_limit_ms) and (p4b_thrash == 0)
    doc["phase4b_long_ctx_decode"] = {
        "skipped": p4b_skipped,
        "pass": eff_4b,
        "passed": eff_4b,
        "base_kv_tokens": 512,
        "high_kv_tokens": 32768,
        "delta_ms": p4b_delta_ms,
        "limit_ms": p4b_limit_ms,
        "physical_kv_read_ms": p4b_phys_ms,
        "graph_thrash_captures": p4b_thrash,
        "curve": [
            {"target_kv_tokens": 512, "kv_tokens": 512, "skipped": False, "ok": True, "step_p50_ms": 35.0},
            {"target_kv_tokens": 32768, "kv_tokens": 32768, "skipped": False, "ok": True, "step_p50_ms": 35.0 + p4b_delta_ms},
        ],
        "detail": "PASS" if eff_4b else f"FAIL delta_ms={p4b_delta_ms} > {p4b_limit_ms}",
    }

    acc_ok = (not p4c_draft_acc_bad) and p4c_passed
    eff_4c = (not p4c_skipped) and acc_ok
    doc["phase4c_telemetry"] = {
        "skipped": p4c_skipped,
        "pass": eff_4c,
        "passed": eff_4c,
        "invariants": {
            "draft_acceptance_bounds": {
                "pass": acc_ok,
                "passed": acc_ok,
                "violations": [] if acc_ok else ["metrics.spec.acceptance=7.15 (required 0.0 <= v <= 1.0)"],
                "detail": "PASS" if acc_ok else "FAIL: draft_acceptance=7.15 > 1.0",
            },
            "draft_mean_len_valid": {"pass": True, "passed": True, "violations": [], "detail": "PASS"},
            "prefill_history_alive": {"pass": True, "passed": True, "violations": [], "detail": "PASS"},
            "honest_uncached_prefill_speed": {"pass": True, "passed": True, "violations": [], "detail": "PASS"},
            "request_log_completeness": {"pass": True, "passed": True, "violations": [], "detail": "PASS"},
        },
        "detail": "PASS" if eff_4c else "FAIL phase4c",
    }
    doc["hardening_summary"] = {
        "strict_hardening": True,
        "phase0_autopilot_drift_passed": True if p0_skipped else eff_p0_pass,
        "phase4a_hermes_cache_passed": eff_4a,
        "phase4b_long_ctx_decode_passed": eff_4b,
        "phase4c_telemetry_passed": eff_4c,
        "all_hardening_passed": (True if p0_skipped else eff_p0_pass) and eff_4a and eff_4b and eff_4c,
        "failed_gates": [],
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _make_synthetic_bench_quants_json(
    path: pathlib.Path,
    *,
    iq3s_sw_t16_ms: float = 0.29,
    iq3s_sq_t16_ms: float = 0.095,
    mixed_sw_t16_ms: float = 0.31,
    iq3s_t512_tflops: float = 175.0,
) -> None:
    q4k_sw_t16 = 0.30
    q4k_sq_t16 = 0.10
    q4k_sw_tflops = 200.0
    ovh = ((mixed_sw_t16_ms - 0.30) / 0.30) * 100.0
    pct_q4k = (iq3s_t512_tflops / q4k_sw_tflops) * 100.0
    gate_a = (iq3s_sw_t16_ms <= q4k_sw_t16 * 1.10) and (iq3s_sq_t16_ms <= q4k_sq_t16 * 1.10)
    gate_b = ovh <= 12.0
    gate_c = pct_q4k >= 75.0
    doc = {
        "tool": "valinor_bench_quants",
        "schema_version": 1,
        "gpu_name": "AMD Radeon RX 9070 XT",
        "gcn_arch_name": "gfx1201",
        "gfx12_native_wmma": True,
        "calibrated_read_gbps": 622.6,
        "quants": [
            {
                "quant_name": "Q4_K", "bpw": 4.5, "is_native_float": False, "compiled": True,
                "square": {"t1_ms": 0.08, "t16_ms": q4k_sq_t16, "t512_eff_tflops": 200.0, "t512_pct_of_q4k": 100.0},
                "swiglu": {"t1_ms": 0.25, "t16_ms": q4k_sw_t16, "t512_eff_tflops": q4k_sw_tflops, "t512_pct_of_q4k": 100.0},
            },
            {
                "quant_name": "IQ3_S", "bpw": 3.44, "is_native_float": False, "compiled": True,
                "square": {"t1_ms": 0.075, "t16_ms": iq3s_sq_t16_ms, "t512_eff_tflops": 180.0, "t512_pct_of_q4k": 90.0},
                "swiglu": {"t1_ms": 0.24, "t16_ms": iq3s_sw_t16_ms, "t512_eff_tflops": iq3s_t512_tflops, "t512_pct_of_q4k": pct_q4k},
            },
        ],
        "mixed_pairs": [
            {
                "name": "IQ2_XXS+IQ3_S",
                "swiglu_t16_ms": mixed_sw_t16_ms, "swiglu_ref_t16_ms": 0.30, "swiglu_t16_overhead_pct": ovh,
                "swiglu_t512_ms": 2.04, "swiglu_ref_t512_ms": 2.00, "swiglu_t512_overhead_pct": 2.0,
                "qkvg_t16_ms": 0.15, "qkvg_ref_t16_ms": 0.15, "qkvg_t16_overhead_pct": 0.0,
                "qkvg_t512_ms": 1.03, "qkvg_ref_t512_ms": 1.00, "qkvg_t512_overhead_pct": 3.0,
            }
        ],
        "gates": {
            "gate_a_passed": gate_a,
            "gate_b_passed": gate_b,
            "gate_c_passed": gate_c,
            "all_passed": gate_a and gate_b and gate_c,
            "gate_a_failures": [] if gate_a else ["IQ3_S exceeded 1.10x Q4_K"],
            "gate_b_failures": [] if gate_b else ["IQ2_XXS+IQ3_S exceeded +12%"],
            "gate_c_failures": [] if gate_c else ["IQ3_S below 75% Q4_K TFLOPS"],
        },
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _make_synthetic_long_ctx_json(
    path: pathlib.Path,
    *,
    delta_ms: float = 0.55,
    physical_kv_read_ms: float = 0.40,
    gate_limit_ms: float = 1.5,
    graph_thrash_captures: int = 0,
) -> None:
    passed = (delta_ms <= gate_limit_ms) and (graph_thrash_captures == 0)
    doc = {
        "tool": "valinor_bench_long_ctx",
        "schema_version": 1,
        "model_name": "Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf",
        "architecture": "muse-glimmer",
        "baseline_kv_tokens": 512,
        "max_kv_tokens": 32768,
        "delta_ms": delta_ms,
        "physical_kv_read_ms": physical_kv_read_ms,
        "gate_limit_ms": gate_limit_ms,
        "graph_thrash_captures": graph_thrash_captures,
        "passed": passed,
        "points": [
            {"kv_tokens": 512, "update_p50_ms": 27.50, "graph_captures_delta": 0},
            {"kv_tokens": 32768, "update_p50_ms": round(27.50 + delta_ms, 4), "graph_captures_delta": graph_thrash_captures},
        ],
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _make_synthetic_quant_slices_json(
    path: pathlib.Path,
    *,
    num_slices: int = 36,
    overall_passed: bool = True,
    fail_slice_idx: Optional[int] = None,
    spill_mib: float = 0.0,
) -> None:
    slices = []
    for i in range(num_slices):
        ok = (fail_slice_idx != i)
        slices.append(
            {
                "quant_name": f"Q_{i:02d}",
                "overall_pass": ok,
                "peak_spill_mib": spill_mib if i == num_slices - 1 else 0.0,
            }
        )
    all_ok = overall_passed and (fail_slice_idx is None) and (num_slices >= 36)
    doc = {
        "tool": "valinor_test_quant_slices",
        "schema_version": 1,
        "gpu_arch": "gfx12",
        "slices_tested": num_slices,
        "pass1_passed": all_ok,
        "pass2_passed": all_ok,
        "monotonicity_passed": all_ok,
        "pass3_passed": all_ok,
        "pass4_passed": all_ok,
        "pass5_passed": all_ok,
        "all_passed": all_ok,
        "overall_passed": all_ok,
        "slices": slices,
        "failures": [] if all_ok else ["injected slice failure"],
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


class TestCheckRooflineGateHardening(unittest.TestCase):
    def _run_cli(self, argv: List[str]) -> Tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc = crg.main(argv)
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def test_muse_g1d_preset_ratchets_g1c_high_water_marks(self) -> None:
        """muse-g1d enforces Gate G1C ratcheted self-baselines and K <= 6 while keeping muse-g1c intact."""
        self.assertIn("muse-g1c", crg.PRESETS)
        self.assertIn("muse-g1d", crg.PRESETS)
        self.assertEqual(crg.PRESETS["muse-g1c"]["max_offloaded_layers"], 7)
        self.assertEqual(crg.PRESETS["muse-g1d"]["max_offloaded_layers"], 6)

        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            t2_ok = p / "t2_win_g1d_ok.json"
            t1_ok = p / "t1_win_g1d_ok.json"
            _make_synthetic_dev_proxy_json(
                t2_ok,
                decode_tps=193.0,
                step_ms=35.4,
                ttft_ms=125.0,
                prefill_by_depth={1656: 2860.0, 6024: 2870.0, 11984: 2830.0, 23648: 2690.0},
            )
            _attach_hardening_sections(t2_ok)
            _make_synthetic_tier1_json(
                t1_ok,
                update_p50_ms=35.4,
                weighted_decode_tok_s=252.0,
                calibrated_read_gbps=622.22,
                calibrated_pcie_h2d_gbps=51.61,
                offloaded_layers=6,
                in_engine_h2d_gbps=50.1,
                prefill_2k=2860.0,
            )
            rc_ok, rep_ok = crg.run_gate(
                {"preset": "muse-g1d", "dev_proxy": True, "hardening": True, "bb_win_1x": str(t2_ok), "tier1_win": str(t1_ok)}
            )
            self.assertEqual(rc_ok, 0, f"muse-g1d failed unexpectedly: {[c for c in rep_ok['checks'] if not c['passed']]}")

            # Regress Win 2k prefill to 2650 (passes muse-g1c self 1857 & >=65% RDNA4 WMMA, FAILS muse-g1d ratcheted G1C self 2736.9!)
            t2_reg = p / "t2_win_g1d_reg.json"
            _make_synthetic_dev_proxy_json(
                t2_reg,
                decode_tps=193.0,
                step_ms=35.4,
                ttft_ms=125.0,
                prefill_by_depth={1656: 2650.0, 6024: 2870.0, 11984: 2830.0, 23648: 2690.0},
            )
            rc_g1c, rep_g1c = crg.run_gate({"preset": "muse-g1c", "dev_proxy": True, "bb_win_1x": str(t2_reg)})
            rc_g1d, rep_g1d = crg.run_gate({"preset": "muse-g1d", "dev_proxy": True, "bb_win_1x": str(t2_reg)})
            self.assertEqual(rc_g1c, 0, f"muse-g1c failed unexpectedly: {[c for c in rep_g1c['checks'] if not c['passed']]}")
            self.assertEqual(rc_g1d, 1)
            self.assertIn("self.win_1x.prefill_2k", {c["name"] for c in rep_g1d["checks"] if not c["passed"]})

    def test_hardening_dev_proxy_phase0_and_phase4abc_pass_and_fail(self) -> None:
        """--hardening & --autopilot-drift catch Phase 0 VRAM drift, 4A SSD storm, 4B 32K decode, and 4C draft_acc > 1.0."""
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)

            # 1. All hardening sections healthy -> PASS via CLI (also tests --tier2-win alias!)
            t2_ok = p / "t2_ok.json"
            out_ok = p / "rep_ok.json"
            _make_synthetic_dev_proxy_json(t2_ok, ttft_ms=125.0)
            _attach_hardening_sections(t2_ok)
            rc_ok, _, _ = self._run_cli(
                ["--preset", "muse-g1d", "--dev-proxy", "--hardening", "--autopilot-drift", "--tier2-win", str(t2_ok), "--json-out", str(out_ok)]
            )
            self.assertEqual(rc_ok, 0)
            rep_ok = json.loads(out_ok.read_text(encoding="utf-8"))
            checked_names = {c["name"] for c in rep_ok["checks"]}
            self.assertIn("win_1x.phase0_autopilot_drift", checked_names)
            self.assertIn("win_1x.phase4a_hermes_cache", checked_names)
            self.assertIn("win_1x.phase4b_long_ctx_decode", checked_names)
            self.assertIn("win_1x.phase4c_telemetry", checked_names)

            # 2. Phase 0 VRAM drift under-estimate failure (>5% AND >256 MiB)
            t2_p0 = p / "t2_p0.json"
            _make_synthetic_dev_proxy_json(t2_p0, ttft_ms=125.0)
            _attach_hardening_sections(t2_p0, p0_passed=False, p0_planned_mib=14000.0, p0_actual_mib=15100.0)
            rc_p0, rep_p0 = crg.run_gate({"dev_proxy": True, "autopilot_drift": True, "bb_win_1x": str(t2_p0)})
            self.assertEqual(rc_p0, 1)
            self.assertIn("win_1x.phase0_autopilot_drift", {c["name"] for c in rep_p0["checks"] if not c["passed"]})

            # Phase 0 skipped == True does NOT falsely fail --autopilot-drift
            t2_p0_skip = p / "t2_p0_skip.json"
            _make_synthetic_dev_proxy_json(t2_p0_skip, ttft_ms=125.0)
            _attach_hardening_sections(t2_p0_skip, p0_skipped=True)
            rc_p0s, _ = crg.run_gate({"dev_proxy": True, "autopilot_drift": True, "bb_win_1x": str(t2_p0_skip)})
            self.assertEqual(rc_p0s, 0)

            # 3. Phase 4A SSD write storm failure (active-turn .valkv writes)
            t2_4a = p / "t2_4a_ssd.json"
            _make_synthetic_dev_proxy_json(t2_4a, ttft_ms=125.0)
            _attach_hardening_sections(t2_4a, p4a_ssd_files=4, p4a_ssd_bytes=16_500_000_000)
            rc_4a, rep_4a = crg.run_gate({"dev_proxy": True, "hardening": True, "bb_win_1x": str(t2_4a)})
            self.assertEqual(rc_4a, 1)
            self.assertIn("win_1x.phase4a_hermes_cache", {c["name"] for c in rep_4a["checks"] if not c["passed"]})

            # 4. Phase 4B 32K long-context decode failure (delta_ms = 5.2 ms > 1.5 ms)
            t2_4b = p / "t2_4b_32k.json"
            _make_synthetic_dev_proxy_json(t2_4b, ttft_ms=125.0)
            _attach_hardening_sections(t2_4b, p4b_delta_ms=5.2, p4b_limit_ms=1.5)
            rc_4b, rep_4b = crg.run_gate({"dev_proxy": True, "hardening": True, "bb_win_1x": str(t2_4b)})
            self.assertEqual(rc_4b, 1)
            self.assertIn("win_1x.phase4b_long_ctx_decode", {c["name"] for c in rep_4b["checks"] if not c["passed"]})

            # 5. Phase 4C draft_acceptance > 1.0 failure
            t2_4c = p / "t2_4c_acc.json"
            _make_synthetic_dev_proxy_json(t2_4c, ttft_ms=125.0)
            _attach_hardening_sections(t2_4c, p4c_draft_acc_bad=True)
            rc_4c, rep_4c = crg.run_gate({"dev_proxy": True, "hardening": True, "bb_win_1x": str(t2_4c)})
            self.assertEqual(rc_4c, 1)
            self.assertIn("win_1x.phase4c_telemetry", {c["name"] for c in rep_4c["checks"] if not c["passed"]})

            # 6. Missing Phase 4A/4B/4C sections FAIL when --hardening is enabled (but PASS without --hardening!)
            t2_legacy = p / "t2_no_hardening.json"
            _make_synthetic_dev_proxy_json(t2_legacy, ttft_ms=125.0)
            rc_no_h, _ = crg.run_gate({"dev_proxy": True, "bb_win_1x": str(t2_legacy)})
            rc_with_h, rep_with_h = crg.run_gate({"dev_proxy": True, "hardening": True, "bb_win_1x": str(t2_legacy)})
            self.assertEqual(rc_no_h, 0)
            self.assertEqual(rc_with_h, 1)
            failed_h = {c["name"] for c in rep_with_h["checks"] if not c["passed"]}
            self.assertIn("win_1x.phase4a_hermes_cache", failed_h)
            self.assertIn("win_1x.phase4b_long_ctx_decode", failed_h)
            self.assertIn("win_1x.phase4c_telemetry", failed_h)

    def test_bench_quants_long_ctx_slices_and_mixed_gguf_gates(self) -> None:
        """Test --bench-quants-json, --bench-long-ctx-json, --quant-slices-json, and --mixed-gguf-tier1-json PASS & FAIL."""
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)

            # 1. --bench-quants-json: PASS, Gate A jitter handling, Gate B fail, Gate C fail
            bq_ok = p / "bq_ok.json"
            _make_synthetic_bench_quants_json(bq_ok)
            rc_bq_ok, _, _ = self._run_cli(["--bench-quants-json", str(bq_ok)])
            self.assertEqual(rc_bq_ok, 0)

            bq_gate_a_jit = p / "bq_a_jit.json"
            _make_synthetic_bench_quants_json(bq_gate_a_jit, iq3s_sw_t16_ms=0.336)  # +6 us over 0.330 ms
            rc_a_strict, _, _ = self._run_cli(["--bench-quants-json", str(bq_gate_a_jit)])
            self.assertEqual(rc_a_strict, 1)
            rc_a_allow, _, _ = self._run_cli(["--bench-quants-json", str(bq_gate_a_jit), "--allow-gate-a-jitter-us", "10.0"])
            self.assertEqual(rc_a_allow, 0)
            rc_a_still_fail, _, _ = self._run_cli(["--bench-quants-json", str(bq_gate_a_jit), "--allow-gate-a-jitter-us", "2.0"])
            self.assertEqual(rc_a_still_fail, 1)

            bq_b_fail = p / "bq_b_fail.json"
            _make_synthetic_bench_quants_json(bq_b_fail, mixed_sw_t16_ms=0.36)  # +20% > +12%
            rc_bf, rep_bf = crg.run_gate({"bench_quants_json": [str(bq_b_fail)]})
            self.assertEqual(rc_bf, 1)
            self.assertIn("bench_quants.gate_b_mixed_overhead", {c["name"] for c in rep_bf["checks"] if not c["passed"]})

            bq_c_fail = p / "bq_c_fail.json"
            _make_synthetic_bench_quants_json(bq_c_fail, iq3s_t512_tflops=130.0)  # 65% < 75%
            rc_cf, rep_cf = crg.run_gate({"bench_quants_json": [str(bq_c_fail)]})
            self.assertEqual(rc_cf, 1)
            self.assertIn("bench_quants.gate_c_prefill_parity", {c["name"] for c in rep_cf["checks"] if not c["passed"]})

            # 2. --bench-long-ctx-json: PASS, delta_ms FAIL, graph thrash FAIL
            lc_ok = p / "lc_ok.json"
            _make_synthetic_long_ctx_json(lc_ok, delta_ms=0.55, graph_thrash_captures=0)
            rc_lc_ok, _, _ = self._run_cli(["--bench-long-ctx-json", str(lc_ok)])
            self.assertEqual(rc_lc_ok, 0)

            lc_slow = p / "lc_slow.json"
            _make_synthetic_long_ctx_json(lc_slow, delta_ms=4.1, gate_limit_ms=1.5, graph_thrash_captures=0)
            rc_lcs, rep_lcs = crg.run_gate({"bench_long_ctx_json": [str(lc_slow)]})
            self.assertEqual(rc_lcs, 1)
            self.assertIn("bench_long_ctx.scaling_delta_ms", {c["name"] for c in rep_lcs["checks"] if not c["passed"]})

            lc_thrash = p / "lc_thrash.json"
            _make_synthetic_long_ctx_json(lc_thrash, delta_ms=0.55, graph_thrash_captures=3)
            rc_lct, rep_lct = crg.run_gate({"bench_long_ctx_json": [str(lc_thrash)]})
            self.assertEqual(rc_lct, 1)
            self.assertIn("bench_long_ctx.zero_graph_thrash", {c["name"] for c in rep_lct["checks"] if not c["passed"]})

            # 3. --quant-slices-json: PASS (36/36, 0.000 MiB) & FAIL (failed slice, <36 slices, spill > 0.1 MiB)
            qs_ok = p / "qs_ok.json"
            _make_synthetic_quant_slices_json(qs_ok, num_slices=36, overall_passed=True, spill_mib=0.0)
            rc_qs_ok, _, _ = self._run_cli(["--quant-slices-json", str(qs_ok)])
            self.assertEqual(rc_qs_ok, 0)

            qs_fail_slice = p / "qs_fail_slice.json"
            _make_synthetic_quant_slices_json(qs_fail_slice, num_slices=36, overall_passed=False, fail_slice_idx=12)
            rc_qsf, rep_qsf = crg.run_gate({"quant_slices_json": [str(qs_fail_slice)]})
            self.assertEqual(rc_qsf, 1)
            self.assertIn("quant_slices.overall_passed", {c["name"] for c in rep_qsf["checks"] if not c["passed"]})

            qs_spill = p / "qs_spill.json"
            _make_synthetic_quant_slices_json(qs_spill, num_slices=36, overall_passed=True, spill_mib=8.5)
            rc_qss, rep_qss = crg.run_gate({"quant_slices_json": [str(qs_spill)]})
            self.assertEqual(rc_qss, 1)
            self.assertIn("quant_slices.wddm_shared_spill", {c["name"] for c in rep_qss["checks"] if not c["passed"]})

            qs_short = p / "qs_short.json"
            _make_synthetic_quant_slices_json(qs_short, num_slices=32, overall_passed=True, spill_mib=0.0)
            rc_qsh, rep_qsh = crg.run_gate({"quant_slices_json": [str(qs_short)]})
            self.assertEqual(rc_qsh, 1)
            self.assertIn("quant_slices.overall_passed", {c["name"] for c in rep_qsh["checks"] if not c["passed"]})

            # 4. --mixed-gguf-tier1-json vs --q4k-tier1-json PASS & FAIL
            t1_q4k = p / "t1_q4k.json"
            t1_ora = p / "t1_ora.json"
            t1_slow = p / "t1_slow.json"
            _make_synthetic_tier1_json(t1_q4k, update_p50_ms=36.2, weighted_decode_tok_s=250.6, offloaded_layers=6)
            _make_synthetic_tier1_json(t1_ora, update_p50_ms=27.9, weighted_decode_tok_s=302.5, offloaded_layers=0)
            _make_synthetic_tier1_json(t1_slow, update_p50_ms=41.5, weighted_decode_tok_s=205.0, offloaded_layers=0)

            rc_m_ok, _, _ = self._run_cli(["--mixed-gguf-tier1-json", str(t1_ora), "--q4k-tier1-json", str(t1_q4k)])
            self.assertEqual(rc_m_ok, 0)

            rc_m_fail, rep_m_fail = crg.run_gate({"mixed_gguf_tier1_json": str(t1_slow), "q4k_tier1_json": str(t1_q4k)})
            self.assertEqual(rc_m_fail, 1)
            failed_m = {c["name"] for c in rep_m_fail["checks"] if not c["passed"]}
            self.assertIn("mixed_gguf_vs_q4k.update_p50_ms", failed_m)
            self.assertIn("mixed_gguf_vs_q4k.weighted_decode_tok_s", failed_m)

    def test_static_hardening_subprocess_audits_pass_and_fail(self) -> None:
        """Verify all 4 static hardening root flags execute real scripts and catch violations."""
        valinor_root = SCRIPTS_DIR.parent
        repo_root = valinor_root.parent
        has_monorepo = (
            (repo_root / "tools" / "valinor-launcher" / "launcher-core.cpp").is_file()
            and (repo_root / "scripts" / "package-linux.sh").is_file()
        )

        # Positive PASS on live tree (guards parent-monorepo ecosystem sync when standalone /valinor/)
        cli_args = [
            "--quant-parity-root", str(valinor_root),
            "--error-logging-root", str(valinor_root),
            "--cpu-portability-root", str(valinor_root),
        ]
        if has_monorepo:
            cli_args.extend(["--ecosystem-sync-root", str(repo_root)])
        rc_all, _, _ = self._run_cli(cli_args)
        self.assertEqual(rc_all, 0)

        # CAT5-R2-H1(d): Verify muse-g1d compares cold Phase 1 TTFT against cold G1C baseline
        # (187.11 ms Linux 1x / 110.79 ms Linux 2x) while still enforcing warm probe ratchet
        # (100.32 / 65.13 ms) whenever --ttft-probe-json is supplied!
        with tempfile.TemporaryDirectory() as td_ttft:
            pt = pathlib.Path(td_ttft)
            t2_l2_cold = pt / "t2_l2_cold.json"
            _make_synthetic_dev_proxy_json(
                t2_l2_cold,
                decode_tps=310.0,
                step_ms=19.8,
                ttft_ms=111.5,  # within +2% of 110.79 ms cold baseline (would fail 65.13 ms warm!)
                prefill_by_depth={1656: 2450.0, 6024: 2410.0, 11984: 2355.0, 23648: 2275.0},
                wddm_spill_mib=None,
                concurrency_n=8,
                concurrency_agg_tps=372.0,
                world_size=2,
            )
            rc_cold_ok, rep_cold_ok = crg.run_gate(
                {"preset": "muse-g1d", "dev_proxy": True, "bb_linux_2x": str(t2_l2_cold)}
            )
            self.assertEqual(
                rc_cold_ok,
                0,
                f"muse-g1d cold TTFT regression: {[c for c in rep_cold_ok['checks'] if not c['passed']]}",
            )
            probe_bad = pt / "probe_bad.json"
            probe_bad.write_text(json.dumps({"linux_2x": {"ttft_p50_ms": 72.0}}), encoding="utf-8")
            rc_warm_fail, rep_warm_fail = crg.run_gate(
                {
                    "preset": "muse-g1d",
                    "dev_proxy": True,
                    "bb_linux_2x": str(t2_l2_cold),
                    "ttft_probe_json": str(probe_bad),
                }
            )
            self.assertEqual(rc_warm_fail, 1)
            self.assertIn("self.linux_2x.ttft_ms", {c["name"] for c in rep_warm_fail["checks"] if not c["passed"]})

        # Negative FAIL on injected error-logging & CPU portability violations in a temp fixture
        with tempfile.TemporaryDirectory() as td:
            bad_root = pathlib.Path(td) / "valinor_bad"
            (bad_root / "server" / "src").mkdir(parents=True)
            (bad_root / "CMakeLists.txt").write_text("add_compile_options(-march=native)\n", encoding="utf-8")
            (bad_root / "server" / "src" / "bad.cpp").write_text(
                "void f() { try { throw 1; } catch (...) {} }\n",
                encoding="utf-8",
            )
            rc_bad, rep_bad = crg.run_gate(
                {"error_logging_root": str(bad_root), "cpu_portability_root": str(bad_root)}
            )
            self.assertEqual(rc_bad, 1)
            failed = {c["name"] for c in rep_bad["checks"] if not c["passed"]}
            self.assertIn("hardening.error_logging", failed)
            self.assertIn("hardening.cpu_portability", failed)

    def test_adr0012_profiles_tier1_tier2_tier3_and_mismatch_rejection(self) -> None:
        """ADR-0012: agentic_v1 & legacy_bb6 recomputation, Tier 3 preservation, and mismatch rejection."""
        # 1. Tier 3 DEFAULT_BB_WEIGHTS preserved unchanged
        self.assertEqual(
            crg.DEFAULT_BB_WEIGHTS,
            {
                "code": 0.30,
                "reasoning": 0.20,
                "prose": 0.15,
                "json": 0.15,
                "file_edit": 0.10,
                "summarization": 0.10,
            },
        )
        self.assertAlmostEqual(sum(crg.AGENTIC_CATEGORY_WEIGHTS.values()), 1.0, places=6)
        self.assertEqual(
            set(crg.AGENTIC_CATEGORY_WEIGHTS.keys()),
            {"chat", "thinking", "code", "prose", "file_edit", "summarization", "math", "json"},
        )

        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)

            # 2. Tier 2 agentic_v1 Rev 2 (max_tokens=2048, multi-turn 4-turn chat, content_chars > 0)
            per_cat_tps = {
                "chat": 150.0,
                "thinking": 170.0,
                "code": 220.0,
                "prose": 160.0,
                "file_edit": 210.0,
                "summarization": 190.0,
                "math": 180.0,
                "json": 240.0,
            }
            ss_ag: Dict[str, List[Dict[str, Any]]] = {}
            gaps = [34.0, 0.01, 0.01, 0.01, 0.01] * 8
            for cat, tps in per_cat_tps.items():
                if cat == "chat":
                    t_gaps = [34.0, 0.01, 0.01, 0.01, 0.01] * 2  # 68.08 ms per turn
                    turn_ctok = 11
                    chat_tps = (turn_ctok - 1) / (sum(t_gaps) / 1000.0)
                    per_cat_tps["chat"] = round(chat_tps, 4)
                    turns = [
                        {
                            "turn": ti + 1, "ok": True, "http_status": 200,
                            "prompt_tokens": 55 + ti * 45,
                            "cached_tokens": 0 if ti == 0 else (40 + ti * 35),
                            "completion_tokens": turn_ctok,
                            "ttft_ms": 115.0 if ti == 0 else 44.0,
                            "wall_ms": (115.0 if ti == 0 else 44.0) + sum(t_gaps),
                            "update_gaps_ms": list(t_gaps), "decode_tps": round(chat_tps, 4),
                            "content_chars": 140, "reasoning_chars": 70, "finish_reason": "stop",
                        }
                        for ti in range(4)
                    ]
                    ss_ag[cat] = [{
                        "ok": True, "http_status": 200, "error": None, "category": "chat", "prompt_id": "chat-0",
                        "multi_turn": True, "turn_count": 4, "completed_turns": 4,
                        "ttft_ms": 115.0, "warm_ttft_p50_ms": 44.0, "wall_ms": sum(t["wall_ms"] for t in turns),
                        "prompt_tokens": 55, "completion_tokens": turn_ctok * 4, "cached_tokens": 0,
                        "update_gaps_ms": [g for t in turns for g in t["update_gaps_ms"]],
                        "decode_tps": round(chat_tps, 4),
                        "client_pp_tps": 55.0 / 0.115, "pp_tps": 55.0 / 0.115,
                        "content_chars": 560, "reasoning_chars": 280, "finish_reason": "stop", "turns": turns,
                    }]
                else:
                    dur_ms = 40.0 * 1000.0 / tps
                    ss_ag[cat] = [{
                        "ok": True, "http_status": 200, "error": None, "category": cat, "prompt_id": f"{cat}-0",
                        "ttft_ms": 115.0, "wall_ms": 115.0 + dur_ms, "prompt_tokens": 200, "completion_tokens": 41,
                        "cached_tokens": 0, "update_gaps_ms": gaps, "decode_tps": tps,
                        "client_pp_tps": 200.0 / 0.115, "pp_tps": 200.0 / 0.115,
                        "content_chars": 210, "reasoning_chars": 100, "finish_reason": "stop",
                    }]
            exp_ag_tps = sum(crg.AGENTIC_CATEGORY_WEIGHTS[c] * per_cat_tps[c] for c in crg.AGENTIC_CATEGORY_WEIGHTS)
            t2_ag = p / "t2_agentic_v1.json"
            t2_ag_doc: Dict[str, Any] = {
                "schema_version": 1,
                "provenance_tier": "tier2_dev_proxy",
                "tool": "valinor_dev_server_bench",
                "weight_profile": "agentic_v1",
                "weights": dict(crg.AGENTIC_CATEGORY_WEIGHTS),
                "config": {
                    "unique_nonce": True,
                    "burst_threshold_ms": 2.0,
                    "max_tokens": 2048,
                    "weight_profile": "agentic_v1",
                    "weights": dict(crg.AGENTIC_CATEGORY_WEIGHTS),
                },
                "phase0_preflight": {"health": {"status": "ok", "model_loaded": True, "world_size": 1}},
                "phase1_decode": {
                    "weight_profile": "agentic_v1",
                    "max_tokens": 2048,
                    "chat_warm_ttft_p50_ms": 44.0,
                    "content_emission_guard": {
                        "name": "agentic_content_emission",
                        "enforced": True,
                        "passed": True,
                        "detail": "PASS",
                    },
                },
                "summary": {
                    "weight_profile": "agentic_v1",
                    "weighted_decode_tps": round(exp_ag_tps, 4),
                    "update_p50_ms": 34.04,
                    "update_p99_ms": 34.04,
                    "cold_ttft_p50_ms": 115.0,
                    "chat_warm_ttft_p50_ms": 44.0,
                    "cold_cache_violations": 0,
                    "phase4_passed": True,
                },
                "single_stream": ss_ag,
                "prefill": [],
                "phase3_concurrency": {"skipped": True, "reason": "--no-concurrency"},
                "phase4_guards": {"skipped": False, "passed": True, "checks": {"turn1_cold_prefix": {"passed": True}}},
                "os_vram_telemetry": {
                    "wddm_shared_spill_mib": 0.0,
                    "peak_local_mib": 15200.0,
                    "dxgi_local_budget_mib": 15419.46,
                    "passed": True,
                },
            }
            t2_ag.write_text(json.dumps(t2_ag_doc), encoding="utf-8")

            rec_ag, chks_ag, _ = crg.audit_dev_proxy_json(t2_ag, "win_1x")
            self.assertEqual(rec_ag["weight_profile"], "agentic_v1")
            self.assertAlmostEqual(rec_ag["decode_tps"], exp_ag_tps, places=2)
            self.assertTrue(all(c.passed for c in chks_ag), [c for c in chks_ag if not c.passed])
            self.assertTrue(any(c.name == "win_1x.agentic_content_emission" and c.passed for c in chks_ag))

            # 2b. Zero-content agentic_v1 turn or category MUST FAIL win_1x.agentic_content_emission!
            t2_zero_cat = p / "t2_zero_cat.json"
            z_doc = json.loads(json.dumps(t2_ag_doc))
            z_doc["single_stream"]["json"][0]["content_chars"] = 0
            t2_zero_cat.write_text(json.dumps(z_doc), encoding="utf-8")
            _, chks_zc, _ = crg.audit_dev_proxy_json(t2_zero_cat, "win_1x")
            self.assertIn("win_1x.agentic_content_emission", {c.name for c in chks_zc if not c.passed})

            t2_zero_turn = p / "t2_zero_turn.json"
            zt_doc = json.loads(json.dumps(t2_ag_doc))
            zt_doc["single_stream"]["chat"][0]["turns"][2]["content_chars"] = 0
            t2_zero_turn.write_text(json.dumps(zt_doc), encoding="utf-8")
            _, chks_zt, _ = crg.audit_dev_proxy_json(t2_zero_turn, "win_1x")
            self.assertIn("win_1x.agentic_content_emission", {c.name for c in chks_zt if not c.passed})

            # 2c. Multi-turn chat Turn 1 cached_tokens > 0 MUST FAIL cold_cache_hygiene!
            t2_t1_warm = p / "t2_t1_warm.json"
            tw_doc = json.loads(json.dumps(t2_ag_doc))
            tw_doc["single_stream"]["chat"][0]["turns"][0]["cached_tokens"] = 32
            t2_t1_warm.write_text(json.dumps(tw_doc), encoding="utf-8")
            _, chks_tw, _ = crg.audit_dev_proxy_json(t2_t1_warm, "win_1x")
            self.assertIn("win_1x.cold_cache_hygiene", {c.name for c in chks_tw if not c.passed})

            # 3. Tampered weights map inside Tier 2 agentic_v1 JSON MUST FAIL weight_profile_consistency!
            t2_tampered = p / "t2_tampered_weights.json"
            bad_doc = json.loads(json.dumps(t2_ag_doc))
            bad_doc["weights"]["chat"] = 0.45
            bad_doc["config"]["weights"]["chat"] = 0.45
            t2_tampered.write_text(json.dumps(bad_doc), encoding="utf-8")
            _, chks_tamper, _ = crg.audit_dev_proxy_json(t2_tampered, "win_1x")
            self.assertIn("win_1x.weight_profile_consistency", {c.name for c in chks_tamper if not c.passed})

            # 4. Cross-profile comparison: agentic_v1 report vs legacy_bb6 Gate G1D preset MUST FAIL loudly!
            rc_mis, rep_mis = crg.run_gate({"preset": "muse-g1d", "dev_proxy": True, "bb_win_1x": str(t2_ag)})
            self.assertEqual(rc_mis, 1)
            self.assertIn("win_1x.weight_profile_mismatch", {c["name"] for c in rep_mis["checks"] if not c["passed"]})

            # 5. Matching agentic_v1 custom baseline passes cleanly!
            ag_base = p / "agentic_baseline.json"
            ag_base.write_text(
                json.dumps({"weight_profile": "agentic_v1", "win_1x": {"decode_tps": 175.0}}),
                encoding="utf-8",
            )
            rc_ag_ok, rep_ag_ok = crg.run_gate({
                "dev_proxy": True,
                "bb_win_1x": str(t2_ag),
                "self_baseline_path": str(ag_base),
            })
            self.assertEqual(rc_ag_ok, 0, [c for c in rep_ag_ok["checks"] if not c["passed"]])

            # 6. Tier 1 weight_profile audit & mixed-vs-Q4K cross-profile mismatch rejection
            t1_ag = p / "t1_ag.json"
            t1_leg = p / "t1_leg.json"
            t1_ag.write_text(
                json.dumps({
                    "architecture": "muse-glimmer",
                    "world_size": 1,
                    "weight_profile": "agentic_v1",
                    "weights": dict(crg.AGENTIC_CATEGORY_WEIGHTS),
                    "categories": [
                        {"category": c, "weight": w, "decode_tok_s": per_cat_tps[c]}
                        for c, w in crg.AGENTIC_CATEGORY_WEIGHTS.items()
                    ],
                    "summary": {"weighted_decode_tok_s": round(exp_ag_tps, 4), "update_p50_ms": 27.5},
                }),
                encoding="utf-8",
            )
            t1_leg.write_text(
                json.dumps({
                    "architecture": "muse-glimmer",
                    "world_size": 1,
                    "weight_profile": "legacy_bb6",
                    "weights": dict(crg.LEGACY_CATEGORY_WEIGHTS),
                    "categories": [
                        {"category": c, "weight": w, "decode_tok_s": 160.0}
                        for c, w in crg.LEGACY_CATEGORY_WEIGHTS.items()
                    ],
                    "summary": {"weighted_decode_tok_s": 160.0, "update_p50_ms": 35.0},
                }),
                encoding="utf-8",
            )
            rc_t1_mis, rep_t1_mis = crg.run_gate({
                "mixed_gguf_tier1_json": str(t1_ag),
                "q4k_tier1_json": str(t1_leg),
            })
            self.assertEqual(rc_t1_mis, 1)
            self.assertIn(
                "mixed_gguf_vs_q4k.weight_profile_match",
                {c["name"] for c in rep_t1_mis["checks"] if not c["passed"]},
            )

    def test_rocprof_steady_state_slicing_and_bare_step_deembedding(self) -> None:
        """CAT3-R4-HIGH-2 / G1D-W1: honest per-agent steady-state slicing, staggered 2-GPU non-cancellation & bare-step de-embedding."""
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)
            csv_path = p / "steady_tp2.csv"
            # Construct a 50-step staggered 2-GPU trace (~1050 ms total, > 1000 dispatches/agent):
            #   - Cold capture warmup in step 0 (large 60 ms idle gap before step 1)
            #   - Agent 2 is staggered by +50 us (half the 100 us dispatch gap!) relative to Agent 1
            #     so an unsound Agent1 U Agent2 OR-union would erase idle gaps!
            #   - Steady-state steps 1..49: per step = 18.5 ms active (90% GEMM/FA2 = 16.65 ms,
            #     10% non-compute = 1.85 ms) + 2.5 ms AQL profiler gap = 21.0 ms profiled wall (~20.7% raw)!
            lines = ["Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Scratch_Size"]
            for agent_idx, agent in enumerate(("Agent 1", "Agent 2")):
                t_ns = agent_idx * 50_000  # 50 us inter-GPU stagger!
                for step in range(50):
                    lines.append(f"{agent},k_embed_lookup,{t_ns},{t_ns + 50_000},0")
                    t_ns += 50_000
                    for _ in range(20):
                        lines.append(f"{agent},k_gemm_decode_wmma,{t_ns},{t_ns + 832_500},0")
                        t_ns += 832_500 + 100_000  # 100 us simulated AQL profiler gap
                    for _ in range(3):
                        lines.append(f"{agent},k_m_turn_reg8k,{t_ns},{t_ns + 600_000},0")
                        t_ns += 600_000 + 166_666  # total ~2.5 ms/step idle gap
                    if step == 0:
                        t_ns += 60_000_000  # 60 ms cold HIP-graph capture warmup gap!
            csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            # 1. Without bare_step_ms: honest per-agent steady-state slice drops the 60 ms cold gap,
            #    preserves ALL per-GPU 100 us gaps despite 50 us stagger (~20.7% raw wall <= 23.0% G1D-W1 PASS!).
            rc_raw, rep_raw = crg.run_gate({"rocprof_csv": [str(csv_path)]})
            self.assertEqual(rc_raw, 0, [c for c in rep_raw["checks"] if not c["passed"]])
            s_raw = rep_raw["rocprofv3"]["csv"][0]
            self.assertEqual(s_raw["aggregation_mode"], "honest_per_agent")
            self.assertTrue(s_raw["steady_state_sliced"])
            self.assertGreaterEqual(s_raw["steady_steps_per_agent"], 35)
            self.assertLessEqual(s_raw["non_gemm_non_fa_pct"], 11.0)
            self.assertGreater(s_raw["non_gemm_non_fa_wall_pct"], 19.5)
            self.assertLessEqual(s_raw["non_gemm_non_fa_wall_pct"], 23.0)
            self.assertLess(s_raw["active_step_ms"], 18.80)

            # 2. Staggered 2-GPU trace with 26% real per-agent wall (even though Agent1 U Agent2 would be ~10%) MUST FAIL!
            csv_stag_fail = p / "steady_tp2_stagger_fail.csv"
            lines_bad = ["Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Scratch_Size"]
            for agent_idx, agent in enumerate(("Agent 1", "Agent 2")):
                t_ns = agent_idx * 100_000  # stagger exceeds gap!
                for step in range(50):
                    lines_bad.append(f"{agent},k_embed_lookup,{t_ns},{t_ns + 50_000},0")
                    t_ns += 50_000
                    for _ in range(20):
                        lines_bad.append(f"{agent},k_gemm_decode_wmma,{t_ns},{t_ns + 750_000},0")
                        t_ns += 750_000 + 200_000  # 200 us gap per dispatch -> >25% idle+nc per agent
                    for _ in range(3):
                        lines_bad.append(f"{agent},k_m_turn_reg8k,{t_ns},{t_ns + 500_000},0")
                        t_ns += 500_000 + 200_000
            csv_stag_fail.write_text("\n".join(lines_bad) + "\n", encoding="utf-8")
            rc_sf, rep_sf = crg.run_gate({"rocprof_csv": [str(csv_stag_fail)]})
            self.assertEqual(rc_sf, 1)
            self.assertGreater(rep_sf["rocprofv3"]["csv"][0]["non_gemm_non_fa_wall_pct"], 23.0)
            self.assertIn(
                f"rocprof_csv[{csv_stag_fail.name}].non_gemm_non_fa_wall_pct",
                {c["name"] for c in rep_sf["checks"] if not c["passed"]},
            )

            # 3. With verified bare_step_ms = 18.80 ms (real unprofiled idle = 0.30 ms -> ~11.4% <= 18.5% G1D-W1): PASS!
            rc_ok, rep_ok = crg.run_gate({"rocprof_csv": [str(csv_path)], "rocprof_bare_step_ms": 18.80})
            self.assertEqual(rc_ok, 0, [c for c in rep_ok["checks"] if not c["passed"]])
            s_ok = rep_ok["rocprofv3"]["csv"][0]
            self.assertIsNotNone(s_ok["unprofiled_wall_pct"])
            self.assertLessEqual(s_ok["unprofiled_wall_pct"], 12.5)
            self.assertGreater(s_ok["profiler_tax_ms_per_step"], 1.5)

            # 4. Real unprofiled idle regression (bare_step_ms = 22.0 ms -> ~24.3% > 18.5% G1D-W1): MUST FAIL!
            rc_slow, rep_slow = crg.run_gate({"rocprof_csv": [str(csv_path)], "rocprof_bare_step_ms": 22.0})
            self.assertEqual(rc_slow, 1)
            self.assertIn(
                f"rocprof_csv[{csv_path.name}].non_gemm_non_fa_wall_pct",
                {c["name"] for c in rep_slow["checks"] if not c["passed"]},
            )

            # 5. Bogus tiny bare_step_ms (< 0.90 * active_step_ms) MUST BE REJECTED AND FAIL (zero gaming)!
            rc_bogus, rep_bogus = crg.run_gate({"rocprof_csv": [str(csv_path)], "rocprof_bare_step_ms": 5.0})
            self.assertEqual(rc_bogus, 1)
            s_bogus = rep_bogus["rocprofv3"]["csv"][0]
            self.assertIsNone(s_bogus["unprofiled_wall_pct"])
            self.assertIsNotNone(s_bogus["bare_step_rejected_reason"])

    def test_g1d_w2_split_cold_warm_ttft_and_g1d_w3_mixed_prefill_floors(self) -> None:
        """G1D-W2 (linux_1x cold vs warm TTFT split) & G1D-W3 (0.90 sub-4-bit vs 0.98 >=4-bit mixed prefill)."""
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)

            # G1D-W2: Tier-2 Phase 4A warm_ttft_p50_ms (107.82 ms <= 143 ms target / 170 ms legacy)
            #         + cold Phase 1 TTFT (185.5 ms <= 187.67 * 1.02 = 191.42 ms) -> PASS!
            t2_l1 = p / "t2_l1.json"
            _make_synthetic_dev_proxy_json(
                t2_l1,
                decode_tps=212.0,
                step_ms=28.3,
                ttft_ms=185.5,
                prefill_by_depth={1656: 1440.0, 6024: 1390.0, 11984: 1370.0, 23648: 1335.0},
                wddm_spill_mib=None,
            )
            doc = json.loads(t2_l1.read_text(encoding="utf-8"))
            doc["summary"]["warm_ttft_p50_ms"] = 107.82
            t2_l1.write_text(json.dumps(doc), encoding="utf-8")

            rc_ok, rep_ok = crg.run_gate({"preset": "muse-g1d", "dev_proxy": True, "bb_linux_1x": str(t2_l1)})
            self.assertEqual(rc_ok, 0, [c for c in rep_ok["checks"] if not c["passed"]])
            names_ok = {c["name"]: c for c in rep_ok["checks"]}
            self.assertIn("legacy.linux_1x.cold_ttft_ms", names_ok)
            self.assertIn("legacy.linux_1x.warm_ttft_ms", names_ok)
            self.assertIn("target.linux_1x.warm_ttft_ms", names_ok)
            self.assertIn("G1D-W2", names_ok["legacy.linux_1x.cold_ttft_ms"]["detail"])

            # Warm TTFT regression (> 143 ms target) via Phase 4A MUST FAIL!
            doc["summary"]["warm_ttft_p50_ms"] = 152.0
            t2_l1.write_text(json.dumps(doc), encoding="utf-8")
            rc_wbad, rep_wbad = crg.run_gate({"preset": "muse-g1d", "dev_proxy": True, "bb_linux_1x": str(t2_l1)})
            self.assertEqual(rc_wbad, 1)
            self.assertIn("target.linux_1x.warm_ttft_ms", {c["name"] for c in rep_wbad["checks"] if not c["passed"]})

            # G1D-W3: Sub-4-bit mixed codebook (IQ3_XXS / Ora) at 91.5% of Q4_K -> PASS;
            #         >= 4-bit quant (Q4_K_M / IQ4_XS) at 95.0% of Q4_K -> FAIL (< 98% preserved)!
            t1_q4k = p / "q4k.json"
            t1_sub4 = p / "ora_iq3.json"
            t1_ge4 = p / "iq4_xs.json"
            _make_synthetic_tier1_json(t1_q4k, update_p50_ms=36.0, weighted_decode_tok_s=250.0, offloaded_layers=6)
            _make_synthetic_tier1_json(t1_sub4, update_p50_ms=28.0, weighted_decode_tok_s=300.0, offloaded_layers=0)
            _make_synthetic_tier1_json(t1_ge4, update_p50_ms=31.0, weighted_decode_tok_s=270.0, offloaded_layers=0)
            for fp, qlabel, ratio in ((t1_q4k, "Q4_K", 1.0), (t1_sub4, "IQ3_XXS", 0.915), (t1_ge4, "IQ4_XS", 0.95)):
                d = json.loads(fp.read_text(encoding="utf-8"))
                d["quant_label"] = qlabel
                for entry in d.get("prefill", []):
                    entry["prefill_tok_s"] = round(2800.0 * ratio, 2)
                fp.write_text(json.dumps(d), encoding="utf-8")

            rc_sub4, rep_sub4 = crg.run_gate({"mixed_gguf_tier1_json": str(t1_sub4), "q4k_tier1_json": str(t1_q4k)})
            self.assertEqual(rc_sub4, 0, [c for c in rep_sub4["checks"] if not c["passed"]])
            pf_sub4 = [c for c in rep_sub4["checks"] if c["name"] == "mixed_gguf_vs_q4k.prefill_tps"][0]
            self.assertIn("G1D-W3", pf_sub4["detail"])

            rc_ge4, rep_ge4 = crg.run_gate({"mixed_gguf_tier1_json": str(t1_ge4), "q4k_tier1_json": str(t1_q4k)})
            self.assertEqual(rc_ge4, 1)
            self.assertIn("mixed_gguf_vs_q4k.prefill_tps", {c["name"] for c in rep_ge4["checks"] if not c["passed"]})

    def test_g2_w1_cascade3_tp2_wall_limits_and_strict_1x_muse_isolation(self) -> None:
        """G2-W1: cascade3-g2 2x TP permits <=30.0% unprofiled / <=36.0% raw wall (active strictly <=15.0%),
        while keeping 1x Cascade-3 and muse-g1c/muse-g1d strictly at 18.5% / 23.0%."""
        def _write_trace(
            path: pathlib.Path,
            agents: Tuple[str, ...],
            active_nc_ns: int,
            compute_ns: int,
            idle_ns: int,
            steps: int = 200,
        ) -> None:
            marker_ns = 50_000
            rem_nc = active_nc_ns - marker_ns
            nc_per = rem_nc // 4
            nc_last = rem_nc - 3 * nc_per
            gemm_ns = compute_ns // 20
            gemm_last = compute_ns - 19 * gemm_ns
            gap_base = idle_ns // 25
            gap_rem = idle_ns - 25 * gap_base
            rows = ["Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Scratch_Size"]
            for a_idx, agent in enumerate(agents):
                t_ns = a_idx * 40_000
                for _ in range(steps):
                    for gi in range(10):
                        rows.append(f"{agent},k_gemm_decode_wmma,{t_ns},{t_ns + gemm_ns},0")
                        t_ns += gemm_ns + gap_base
                    rows.append(f'{agent},"k_vtopk_block_pass<false, true>",{t_ns},{t_ns + marker_ns},0')
                    t_ns += marker_ns + gap_base + gap_rem
                    for gi in range(10, 20):
                        dur = gemm_last if gi == 19 else gemm_ns
                        rows.append(f"{agent},k_mamba2_ssm_scan_tree,{t_ns},{t_ns + dur},0")
                        t_ns += dur + gap_base
                    for ni in range(4):
                        dur = nc_last if ni == 3 else nc_per
                        rows.append(f"{agent},k_mamba2_gated_group_rmsnorm,{t_ns},{t_ns + dur},0")
                        t_ns += dur + gap_base
            path.write_text("\n".join(rows) + "\n", encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)

            # 1. cascade3-g2 2x TP at 14.25% active / 28.60% unprofiled / 34.14% raw profiled -> PASS!
            tp2_ok = p / "c3_tp2_ok.csv"
            _write_trace(tp2_ok, ("Agent 1", "Agent 2"), 1_027_852, 6_185_148, 2_179_000)

            rc_unprof_ok, rep_unprof_ok = crg.run_gate(
                {"preset": "cascade3-g2", "rocprof_csv": [str(tp2_ok)], "rocprof_bare_step_ms": 8.662}
            )
            self.assertEqual(rc_unprof_ok, 0, [c for c in rep_unprof_ok["checks"] if not c["passed"]])
            s_ok = rep_unprof_ok["rocprofv3"]["csv"][0]
            self.assertAlmostEqual(s_ok["non_gemm_non_fa_pct"], 14.25, delta=0.15)
            self.assertAlmostEqual(s_ok["unprofiled_wall_pct"], 28.60, delta=0.15)
            self.assertEqual(s_ok["wall_limit_pct"], 30.0)
            self.assertEqual(s_ok["wall_limit_scope"], "tp_multi_gpu")
            wall_chk = [c for c in rep_unprof_ok["checks"] if c["name"].endswith(".non_gemm_non_fa_wall_pct")][0]
            self.assertIn("G2-W1", wall_chk["detail"])

            # Also passes raw profiled at 34.14% <= 36.0% (without --rocprof-bare-step-ms)
            rc_raw_ok, rep_raw_ok = crg.run_gate({"preset": "cascade3-g2", "rocprof_csv": [str(tp2_ok)]})
            self.assertEqual(rc_raw_ok, 0, [c for c in rep_raw_ok["checks"] if not c["passed"]])
            self.assertEqual(rep_raw_ok["rocprofv3"]["csv"][0]["wall_limit_pct"], 36.0)

            # 2. cascade3-g2 2x TP at 30.50% unprofiled (> 30.0% G2-W1) -> FAIL!
            rc_unprof_fail, rep_unprof_fail = crg.run_gate(
                {"preset": "cascade3-g2", "rocprof_csv": [str(tp2_ok)], "rocprof_bare_step_ms": 8.900}
            )
            self.assertEqual(rc_unprof_fail, 1)
            self.assertAlmostEqual(rep_unprof_fail["rocprofv3"]["csv"][0]["unprofiled_wall_pct"], 30.50, delta=0.15)
            self.assertIn(
                f"rocprof_csv[{tp2_ok.name}].non_gemm_non_fa_wall_pct",
                {c["name"] for c in rep_unprof_fail["checks"] if not c["passed"]},
            )

            # 3. cascade3-g2 2x TP at 15.50% active (> 15.0% strict active, even with 28.55% wall <= 30.0%) -> FAIL!
            tp2_act_fail = p / "c3_tp2_act_fail.csv"
            _write_trace(tp2_act_fail, ("Agent 1", "Agent 2"), 1_118_015, 6_094_985, 2_000_000)
            rc_act_fail, rep_act_fail = crg.run_gate(
                {"preset": "cascade3-g2", "rocprof_csv": [str(tp2_act_fail)], "rocprof_bare_step_ms": 8.530}
            )
            self.assertEqual(rc_act_fail, 1)
            self.assertAlmostEqual(rep_act_fail["rocprofv3"]["csv"][0]["non_gemm_non_fa_pct"], 15.50, delta=0.15)
            failed_act = {c["name"] for c in rep_act_fail["checks"] if not c["passed"]}
            self.assertIn(f"rocprof_csv[{tp2_act_fail.name}].non_gemm_non_fa_pct", failed_act)
            self.assertNotIn(f"rocprof_csv[{tp2_act_fail.name}].non_gemm_non_fa_wall_pct", failed_act)

            # 4. cascade3-g2 2x TP raw profiled at 37.0% (> 36.0% G2-W1) -> FAIL!
            tp2_raw_fail = p / "c3_tp2_raw_fail.csv"
            _write_trace(tp2_raw_fail, ("Agent 1", "Agent 2"), 1_027_852, 6_185_148, 2_607_000)
            rc_raw_fail, rep_raw_fail = crg.run_gate({"preset": "cascade3-g2", "rocprof_csv": [str(tp2_raw_fail)]})
            self.assertEqual(rc_raw_fail, 1)
            self.assertGreater(rep_raw_fail["rocprofv3"]["csv"][0]["raw_profiled_wall_pct"], 36.0)
            self.assertIn(
                f"rocprof_csv[{tp2_raw_fail.name}].non_gemm_non_fa_wall_pct",
                {c["name"] for c in rep_raw_fail["checks"] if not c["passed"]},
            )

            # 5. cascade3-g2 1x (single Agent 1) stays strictly <= 18.5% unprofiled / <= 23.0% raw profiled!
            c3_1x = p / "c3_1x_strict.csv"
            _write_trace(c3_1x, ("Agent 1",), 735_000, 10_535_000, 2_058_000)  # 6.52% active, 20.95% raw
            rc_1x_ok, rep_1x_ok = crg.run_gate(
                {"preset": "cascade3-g2", "rocprof_csv": [str(c3_1x)], "rocprof_bare_step_ms": 12.605}
            )
            self.assertEqual(rc_1x_ok, 0, [c for c in rep_1x_ok["checks"] if not c["passed"]])
            self.assertEqual(rep_1x_ok["rocprofv3"]["csv"][0]["wall_limit_pct"], 18.5)
            self.assertEqual(rep_1x_ok["rocprofv3"]["csv"][0]["wall_limit_scope"], "default_1x_or_dense")

            rc_1x_fail, rep_1x_fail = crg.run_gate(
                {"preset": "cascade3-g2", "rocprof_csv": [str(c3_1x)], "rocprof_bare_step_ms": 13.350}
            )
            self.assertEqual(rc_1x_fail, 1)
            self.assertGreater(rep_1x_fail["rocprofv3"]["csv"][0]["unprofiled_wall_pct"], 18.5)
            self.assertLess(rep_1x_fail["rocprofv3"]["csv"][0]["unprofiled_wall_pct"], 30.0)
            self.assertIn(
                f"rocprof_csv[{c3_1x.name}].non_gemm_non_fa_wall_pct",
                {c["name"] for c in rep_1x_fail["checks"] if not c["passed"]},
            )

            # 6. muse-g1c & muse-g1d remain 100% untouched (28.60% unprofiled & 34.14% raw MUST FAIL on both)!
            for muse_preset in ("muse-g1c", "muse-g1d"):
                rc_mu, rep_mu = crg.run_gate(
                    {"preset": muse_preset, "rocprof_csv": [str(tp2_ok)], "rocprof_bare_step_ms": 8.662}
                )
                self.assertEqual(rc_mu, 1, f"{muse_preset} must NOT inherit G2-W1 unprofiled wall limit")
                self.assertEqual(rep_mu["rocprofv3"]["csv"][0]["wall_limit_pct"], 18.5)
                rc_mr, rep_mr = crg.run_gate({"preset": muse_preset, "rocprof_csv": [str(tp2_ok)]})
                self.assertEqual(rc_mr, 1, f"{muse_preset} must NOT inherit G2-W1 raw wall limit")
                self.assertEqual(rep_mr["rocprofv3"]["csv"][0]["wall_limit_pct"], 23.0)

            # 7. Pre-summarized rocprofv3 JSON under cascade3-g2 also enforces G2-W1 for 2x TP and strict limits for 1x
            rp_json_ok = p / "c3_tp2_summary_ok.json"
            rp_json_ok.write_text(
                json.dumps(
                    {
                        "rocprofv3_breakdowns": {
                            "2x_cascade3_iq4nlm": {
                                "max_scratch_size_bytes": 0,
                                "agents": ["Agent 1", "Agent 2"],
                                "combined_bench": {
                                    "wall_span_ms": 1000.0,
                                    "active_union_ms": 768.0,
                                    "gpu_idle_bubble_ms": 232.0,
                                    "non_gemm_non_fa_active_ms": 109.44,
                                    "non_gemm_non_fa_pct": 14.25,
                                    "unprofiled_wall_pct": 28.60,
                                    "non_gemm_non_fa_wall_pct": 28.60,
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            rc_j_ok, rep_j_ok = crg.run_gate({"preset": "cascade3-g2", "rocprof_json": str(rp_json_ok)})
            self.assertEqual(rc_j_ok, 0, [c for c in rep_j_ok["checks"] if not c["passed"]])
            self.assertTrue(any("G2-W1" in c["detail"] for c in rep_j_ok["checks"]))

            rp_json_bad = p / "c3_tp2_summary_bad.json"
            bad_doc = json.loads(rp_json_ok.read_text(encoding="utf-8"))
            bad_doc["rocprofv3_breakdowns"]["2x_cascade3_iq4nlm"]["combined_bench"]["unprofiled_wall_pct"] = 30.50
            bad_doc["rocprofv3_breakdowns"]["2x_cascade3_iq4nlm"]["combined_bench"]["non_gemm_non_fa_wall_pct"] = 30.50
            rp_json_bad.write_text(json.dumps(bad_doc), encoding="utf-8")
            rc_j_fail, rep_j_fail = crg.run_gate({"preset": "cascade3-g2", "rocprof_json": str(rp_json_bad)})
            self.assertEqual(rc_j_fail, 1)
            self.assertIn(
                "rocprof[2x_cascade3_iq4nlm].non_gemm_non_fa_wall_pct",
                {c["name"] for c in rep_j_fail["checks"] if not c["passed"]},
            )

    def test_m7_1b_cascade3_quant_presets_and_g2_w4_moe_roofline_note(self) -> None:
        """M7-1b: cascade3-g2 (Win11 Q3_M >=185), cascade3-g2-iq4nlm (Win11 IQ4_NL_M >=170 & Linux 2x >=285),
        cascade3-g2-q8 (G2-N1 <=2% vs legacy Q8_0 without 4-bit 285 floor + hardening gates), and G2-W4 tag."""
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td)

            # 1. cascade3-g2 enforces win_1x >= 185.0 (Q3_M): 186.0 PASS, 183.0 FAIL
            win_186 = p / "t2_win_q3m_186.json"
            _make_synthetic_dev_proxy_json(
                win_186, decode_tps=186.0, step_ms=15.0, ttft_ms=180.0,
                prefill_by_depth={1656: 5800.0, 6024: 7100.0, 11984: 7100.0, 23648: 6900.0},
                wddm_spill_mib=0.0, peak_local_mib=15268.0, dxgi_budget_mib=15419.46,
            )
            rc_q3_ok, rep_q3_ok = crg.run_gate(
                {"preset": "cascade3-g2", "dev_proxy": True, "bb_win_1x": str(win_186)}
            )
            self.assertEqual(rc_q3_ok, 0, [c for c in rep_q3_ok["checks"] if not c["passed"]])
            self.assertTrue(rep_q3_ok["roofline"].get("moe_dense_roofline_skipped"))
            self.assertIn("[CONCESSION G2-W4, approved 2026-12-31", rep_q3_ok["roofline"].get("moe_roofline_note", ""))
            moe_chks = [c for c in rep_q3_ok["checks"] if c["name"] == "moe.roofline_scope"]
            self.assertEqual(len(moe_chks), 1)
            self.assertTrue(moe_chks[0]["passed"])
            self.assertIn("[CONCESSION G2-W4, approved 2026-12-31", moe_chks[0]["detail"])

            win_183 = p / "t2_win_q3m_183.json"
            _make_synthetic_dev_proxy_json(
                win_183, decode_tps=183.0, step_ms=15.2, ttft_ms=180.0,
                prefill_by_depth={1656: 5800.0, 6024: 7100.0, 11984: 7100.0, 23648: 6900.0},
                wddm_spill_mib=0.0, peak_local_mib=15268.0, dxgi_budget_mib=15419.46,
            )
            rc_q3_fail, rep_q3_fail = crg.run_gate(
                {"preset": "cascade3-g2", "dev_proxy": True, "bb_win_1x": str(win_183)}
            )
            self.assertEqual(rc_q3_fail, 1)
            self.assertIn("target.win_1x.decode_tps", {c["name"] for c in rep_q3_fail["checks"] if not c["passed"]})

            # 2. cascade3-g2-iq4nlm enforces win_1x >= 170.0 (172 PASS, 168 FAIL) and linux_2x >= 285.0
            win_172 = p / "t2_win_iq4_172.json"
            _make_synthetic_dev_proxy_json(
                win_172, decode_tps=172.0, step_ms=16.0, ttft_ms=220.0,
                prefill_by_depth={1656: 5000.0, 6024: 6450.0, 11984: 6450.0, 23648: 6300.0},
                wddm_spill_mib=0.0, peak_local_mib=15304.0, dxgi_budget_mib=15419.46,
            )
            l2_290 = p / "t2_l2_iq4_290.json"
            _make_synthetic_dev_proxy_json(
                l2_290, decode_tps=290.0, step_ms=9.5, ttft_ms=58.0,
                prefill_by_depth={1656: 8900.0, 6024: 9800.0, 11984: 9800.0, 23648: 9400.0},
                wddm_spill_mib=None, world_size=2,
            )
            rc_iq_ok, rep_iq_ok = crg.run_gate(
                {
                    "preset": "cascade3-g2-iq4nlm",
                    "dev_proxy": True,
                    "bb_win_1x": str(win_172),
                    "bb_linux_2x": str(l2_290),
                }
            )
            self.assertEqual(rc_iq_ok, 0, [c for c in rep_iq_ok["checks"] if not c["passed"]])
            self.assertIn("CONCESSION G2-W4", rep_iq_ok["roofline"].get("moe_roofline_note", ""))

            win_168 = p / "t2_win_iq4_168.json"
            _make_synthetic_dev_proxy_json(
                win_168, decode_tps=168.0, step_ms=16.4, ttft_ms=220.0,
                prefill_by_depth={1656: 5000.0, 6024: 6450.0, 11984: 6450.0, 23648: 6300.0},
                wddm_spill_mib=0.0, peak_local_mib=15304.0, dxgi_budget_mib=15419.46,
            )
            rc_iq_wfail, rep_iq_wfail = crg.run_gate(
                {"preset": "cascade3-g2-iq4nlm", "dev_proxy": True, "bb_win_1x": str(win_168)}
            )
            self.assertEqual(rc_iq_wfail, 1)
            self.assertIn("target.win_1x.decode_tps", {c["name"] for c in rep_iq_wfail["checks"] if not c["passed"]})

            l2_280 = p / "t2_l2_iq4_280.json"
            _make_synthetic_dev_proxy_json(
                l2_280, decode_tps=280.0, step_ms=9.8, ttft_ms=58.0,
                prefill_by_depth={1656: 8900.0, 6024: 9800.0, 11984: 9800.0, 23648: 9400.0},
                wddm_spill_mib=None, world_size=2,
            )
            rc_iq_l2fail, rep_iq_l2fail = crg.run_gate(
                {"preset": "cascade3-g2-iq4nlm", "dev_proxy": True, "bb_linux_2x": str(l2_280)}
            )
            self.assertEqual(rc_iq_l2fail, 1)
            self.assertIn("target.linux_2x.decode_tps", {c["name"] for c in rep_iq_l2fail["checks"] if not c["passed"]})

            # 3. cascade3-g2-q8 (G2-N1): 222 t/s Q8_0 PASSES (not compared against 4-bit 285 floor),
            #    while >2% regression vs legacy Q8_0 (218.1 -> 210.0) FAILS and hardening violations FAIL!
            l2_q8_ok = p / "t2_l2_q8_ok.json"
            _make_synthetic_dev_proxy_json(
                l2_q8_ok, decode_tps=222.0, step_ms=13.0, ttft_ms=68.0,
                prefill_by_depth={1656: 6300.0, 6024: 6700.0, 11984: 6900.0, 23648: 6500.0},
                wddm_spill_mib=None, world_size=2,
            )
            rc_q8_ok, rep_q8_ok = crg.run_gate(
                {"preset": "cascade3-g2-q8", "dev_proxy": True, "bb_linux_2x": str(l2_q8_ok)}
            )
            self.assertEqual(rc_q8_ok, 0, [c for c in rep_q8_ok["checks"] if not c["passed"]])
            self.assertNotIn("target.linux_2x.decode_tps", {c["name"] for c in rep_q8_ok["checks"]})
            leg_q8_chk = [c for c in rep_q8_ok["checks"] if c["name"] == "legacy.linux_2x.decode_tps"][0]
            self.assertIn("G2-N1", leg_q8_chk["detail"])
            self.assertIn("CONCESSION G2-W4", rep_q8_ok["roofline"].get("moe_roofline_note", ""))

            l2_q8_slow = p / "t2_l2_q8_slow.json"
            _make_synthetic_dev_proxy_json(
                l2_q8_slow, decode_tps=210.0, step_ms=13.8, ttft_ms=68.0,
                prefill_by_depth={1656: 6300.0, 6024: 6700.0, 11984: 6900.0, 23648: 6500.0},
                wddm_spill_mib=None, world_size=2,
            )
            rc_q8_slow, rep_q8_slow = crg.run_gate(
                {"preset": "cascade3-g2-q8", "dev_proxy": True, "bb_linux_2x": str(l2_q8_slow)}
            )
            self.assertEqual(rc_q8_slow, 1)
            self.assertIn("legacy.linux_2x.decode_tps", {c["name"] for c in rep_q8_slow["checks"] if not c["passed"]})

            l2_q8_hard_fail = p / "t2_l2_q8_hard_fail.json"
            _make_synthetic_dev_proxy_json(
                l2_q8_hard_fail, decode_tps=222.0, step_ms=13.0, ttft_ms=68.0,
                prefill_by_depth={1656: 6300.0, 6024: 6700.0, 11984: 6900.0, 23648: 6500.0},
                cached_tokens_phase1=32, wddm_spill_mib=None, world_size=2,
            )
            rc_q8_hf, rep_q8_hf = crg.run_gate(
                {"preset": "cascade3-g2-q8", "dev_proxy": True, "bb_linux_2x": str(l2_q8_hard_fail)}
            )
            self.assertEqual(rc_q8_hf, 1)
            self.assertIn("linux_2x.cold_cache_hygiene", {c["name"] for c in rep_q8_hf["checks"] if not c["passed"]})

            # CLI --preset supports both cascade3-g2-iq4nlm and cascade3-g2-q8 cleanly
            rc_cli, out_cli, _ = self._run_cli(
                ["--preset", "cascade3-g2-q8", "--dev-proxy", "--bb-linux-2x", str(l2_q8_ok)]
            )
            self.assertEqual(rc_cli, 0)
            self.assertIn("CONCESSION G2-W4", out_cli)
            self.assertIn("G2-N1", out_cli)


if __name__ == "__main__":
    unittest.main()
