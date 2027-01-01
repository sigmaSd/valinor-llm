#!/usr/bin/env python3
"""ADR-0011 Automated Roofline, rocprofv3 Overhead, Coverage & Zero-Regression Gate.

Stdlib-only Python 3 CLI enforcing Milestone Gate G1C -> G5 criteria:
  1. BetterBench v26.12.2.2 provenance, cold-cache hygiene (cache_hits == 0,
     unique_nonce == true), and independent recomputation of weighted decode
     tok/s, burst-collapsed update p50/p99 ms, TTFT p50, and 2k/8k/16k/32k
     prefill tok/s directly from raw per-prompt records (with consistency
     checks against any embedded or companion summary blocks).
  2. Zero-Regression-vs-Legacy (<= 2.0% tolerance, ADR-0011 §1) across every
     headline cell on 1x Linux, 2x TP Linux, and 1x Windows (zero waivers by
     default; explicit --waiver <cell>:<reason> required for any waiver).
  3. No-Regression-vs-Self Ratchet (User Standing Rule 2026-12-28) against
     ratcheted high-water marks (built-in Gate G1B 646fbfe9e baseline in
     --preset muse-g1c; overridable via --self-baseline for G2-G5).
  4. Calibrated Measured-Roofline Floors (ADR-0011 §2 & §6):
     - 1x Linux VRAM-bound decode: >= 75.0% calibrated sustained READ VRAM BW.
     - 1x Linux RDNA3 prefill: >= 65.0% calibrated FP16 WMMA.
     - 1x Windows RDNA4 prefill: >= 65.0% calibrated FP8/native WMMA (or
       >= 48.0% with --rdna4-fp16-unpack).
     - 1x Windows DENSE_HOST_STREAM:
       * wddm_shared_spill_mib <= 0.1 (0 MiB WDDM Shared spill)
       * peak_local_usage_mib < dxgi_local_budget_mib
       * offloaded_ffn_layers <= max_offloaded_layers (7 for Gate G1C)
       * Honest dual-ceiling accounting:
         T_pcie_dma_ms = total_h2d_bytes_incl_fc / calibrated_pcie_h2d_gbps
         T_vram_read_ms = vram_bytes / calibrated_vram_read_gbps (read-only 512 MiB, NEVER D2D copy BW)
         - When PCIe-bound (T_pcie_dma_ms >= T_vram_read_ms):
           T_pcie_dma_ms / step_p50_ms >= 0.80 (>= 80% PCIe H2D DMA floor).
         - When VRAM-bound / fully overlapped H2D (T_vram_read_ms > T_pcie_dma_ms,
           e.g. WP 1C.4 K=6): max(T_vram_read_ms, T_pcie_dma_ms) / step_p50_ms >= 0.75
           AND in_engine_h2d_transfer_gbps / calibrated_pcie_h2d_gbps >= 0.80 when
           distinct in-engine DMA transfer BW is reported.
  5. rocprofv3 Sorted Interval-Union Overhead Gate + M1B Audit R2 LOW-R2-3 Fix:
     - Parses raw rocprofv3 kernel trace CSV (exact sorted interval-union across
       overlapping intervals) OR pre-summarized rocprofv3 JSON.
     - Explicitly closes M1B Audit R2 LOW-R2-3: matches dflash/dfly/dspine/draft
       BEFORE flash so k_dflash2_* kernels are classified under Draft
       (sub-split into DraftCompute vs DraftNonCompute), NEVER misclassified
       under FlashAttention/FA2.
     - Enforces BOTH non_gemm_non_fa_pct <= 15.0% (active kernel union) AND
       non_gemm_non_fa_wall_pct <= 15.0% (wall time incl. GPU idle bubbles) AND
       max_scratch_size_bytes == 0.
  6. Zone 1 llvm-cov & Zero LCOV_EXCL Gate (ADR-0011 §2):
     - Parses llvm-cov export JSON OR llvm-cov report text table and enforces
       line_pct >= 95.0% AND branch_pct >= 90.0%.
     - Independently walks Zone 1 pure host sources/headers under --zone1-root
       and FAILS if any LCOV_EXCL annotation exists (count > 0).
"""

from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import json
import math
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# Authoritative Built-In Presets (Muse-Glimmer-1.5-30B Q4_K + DFlash2, G1C)
# ---------------------------------------------------------------------------

DEFAULT_BB_WEIGHTS: Dict[str, float] = {
    "code": 0.30,
    "reasoning": 0.20,
    "prose": 0.15,
    "json": 0.15,
    "file_edit": 0.10,
    "summarization": 0.10,
}

# ADR-0012 internal Tier 1 / Tier 2 authoritative weight profiles.
# Tier 3 official BetterBench JSONs ALWAYS retain DEFAULT_BB_WEIGHTS unchanged.
WEIGHT_PROFILE_AGENTIC = "agentic_v1"
WEIGHT_PROFILE_LEGACY = "legacy_bb6"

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

LEGACY_CATEGORY_WEIGHTS: Dict[str, float] = dict(DEFAULT_BB_WEIGHTS)

AUTHORITATIVE_WEIGHT_PROFILES: Dict[str, Dict[str, float]] = {
    WEIGHT_PROFILE_AGENTIC: AGENTIC_CATEGORY_WEIGHTS,
    WEIGHT_PROFILE_LEGACY: LEGACY_CATEGORY_WEIGHTS,
}

WEIGHTED_HEADLINE_METRICS: Set[str] = {
    "decode_tps",
    "p50_ms",
    "p99_ms",
    "ttft_ms",
    "cold_ttft_ms",
}


def resolve_weight_profile(
    doc: Dict[str, Any],
) -> Tuple[Optional[str], Optional[Dict[str, float]], Optional[str]]:
    """Resolve ADR-0012 weight_profile & verify declared weights against authoritative map.

    Returns (profile_name, authoritative_weights, error_message_or_None).
    """
    cfg = doc.get("config") if isinstance(doc.get("config"), dict) else {}
    p1 = doc.get("phase1_decode") if isinstance(doc.get("phase1_decode"), dict) else {}
    sblk = doc.get("summary") if isinstance(doc.get("summary"), dict) else {}

    declared: Optional[str] = None
    for cand in (
        doc.get("weight_profile"),
        cfg.get("weight_profile"),
        p1.get("weight_profile"),
        sblk.get("weight_profile"),
    ):
        if isinstance(cand, str) and cand.strip():
            declared = cand.strip()
            break

    reported_weights: Optional[Dict[str, float]] = None
    for w_cand in (doc.get("weights"), cfg.get("weights"), p1.get("weights")):
        if isinstance(w_cand, dict) and w_cand:
            reported_weights = {str(k): float(v) for k, v in w_cand.items()}
            break

    inferred: Optional[str] = None
    key_sources: List[Any] = [
        reported_weights,
        p1.get("categories"),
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
            inferred = WEIGHT_PROFILE_LEGACY
            break
        if kset & {"chat", "thinking", "math"}:
            inferred = WEIGHT_PROFILE_AGENTIC
            break

    profile = declared or inferred
    if profile is None:
        return None, None, None

    if profile not in AUTHORITATIVE_WEIGHT_PROFILES:
        return (
            profile,
            None,
            f"unrecognized weight_profile={profile!r} (expected one of {sorted(AUTHORITATIVE_WEIGHT_PROFILES)})",
        )

    auth_weights = dict(AUTHORITATIVE_WEIGHT_PROFILES[profile])
    if declared and inferred and declared != inferred:
        return (
            profile,
            auth_weights,
            f"declared weight_profile={declared!r} conflicts with category set implying {inferred!r}",
        )

    if reported_weights is not None:
        if set(reported_weights.keys()) != set(auth_weights.keys()):
            return (
                profile,
                auth_weights,
                f"reported weights keys {sorted(reported_weights.keys())} do not match "
                f"authoritative '{profile}' keys {sorted(auth_weights.keys())}",
            )
        bad_vals = [
            f"{k}: reported={reported_weights[k]:.4f} != auth={auth_weights[k]:.4f}"
            for k in sorted(auth_weights.keys())
            if abs(float(reported_weights[k]) - float(auth_weights[k])) > 1e-6
        ]
        if bad_vals:
            return (
                profile,
                auth_weights,
                f"reported weights mismatch authoritative '{profile}': {'; '.join(bad_vals)}",
            )

    return profile, auth_weights, None

LOWER_IS_BETTER_METRICS: Set[str] = {
    "p50_ms",
    "p99_ms",
    "ttft_ms",
    "ttft_cold_ms",
    "cold_ttft_ms",
    "warm_ttft_ms",
}

PRESETS: Dict[str, Dict[str, Any]] = {
    "muse-g1c": {
        "description": "Gate G1C — Muse-Glimmer-1.5-30B INT4 (Q4_K) + DFlash2 (ADR-0011)",
        "baseline_weight_profile": WEIGHT_PROFILE_LEGACY,
        "min_bb_version": "26.12.2.2",
        "max_offloaded_layers": 7,
        "max_non_compute_pct": 15.0,
        "min_line_cov_pct": 95.0,
        "min_branch_cov_pct": 90.0,
        "model": {
            "target_active_weight_bytes": 14_911_064_064,
            "draft_gguf_bytes": 1_883_980_192,
            "total_spec_weight_bytes": 16_795_044_256,
            "per_ffn_layer_bytes": 224_280_576,
            "prefill_linear_flops_per_tok": 47_492_104_192,
            "prefill_attn_flops_per_tok_at_2048": 872_415_232,
        },
        "hw_cal_defaults": {
            "linux_1x": {
                "sustained_read_gbps": 782.64,
                "wmma_tflops": 87.09,
                "arch": "gfx1100",
            },
            "win_1x": {
                "sustained_read_gbps": 615.86,
                "pcie_h2d_gbps": 52.57,
                "wmma_tflops": 195.0,
                "arch": "gfx1201",
            },
        },
        # Legacy Valinor v1.1.x authoritative baselines (G1B-evidence.md §2)
        "legacy_baseline": {
            "linux_1x": {
                "decode_tps": 157.0,
                "p50_ms": 37.4,
                "p99_ms": 41.3,
                "ttft_ms": 170.0,
                "prefill_2k": 1309.0,
                "prefill_8k": 1205.0,
                "prefill_16k": 1205.0,
                "prefill_32k": 1176.0,
            },
            "linux_2x": {
                "decode_tps": 216.3,
                "p50_ms": 26.8,
                "p99_ms": 31.1,
                "ttft_ms": 131.0,
                "prefill_2k": 1928.0,
                "prefill_8k": 1893.0,
                "prefill_16k": 1956.0,
                "prefill_32k": 1927.0,
                "np8_tps": 365.0,
            },
            "win_1x": {
                "decode_tps": 66.6,
                "p50_ms": 90.1,
                "ttft_ms": 317.0,
                "prefill_2k": 1789.0,
                "prefill_8k": 1699.0,
                "prefill_16k": 1744.0,
                "prefill_32k": 1730.0,
            },
        },
        # User Standing Self-Ratchet high-water marks locked at Gate G1B (646fbfe9e)
        "self_baseline": {
            "linux_1x": {
                "decode_tps": 203.16,
                "p50_ms": 29.73,
                "p99_ms": 31.49,
                "ttft_ms": 100.32,
                "prefill_2k": 1433.36,
                "prefill_8k": 1396.53,
                "prefill_16k": 1372.41,
                "prefill_32k": 1332.53,
            },
            "linux_2x": {
                "decode_tps": 284.17,
                "p50_ms": 20.62,
                "p99_ms": 22.42,
                "ttft_ms": 69.23,
                "prefill_2k": 1790.77,
                "prefill_8k": 1746.64,
                "prefill_16k": 1740.64,
                "prefill_32k": 1698.26,
                "np8_tps": 373.60,
            },
            "win_1x": {
                "decode_tps": 112.00,
                "p50_ms": 50.10,
                "p99_ms": 63.60,
                "ttft_ms": 158.80,
                "prefill_2k": 1857.11,
                "prefill_8k": 1857.10,
                "prefill_16k": 1830.47,
                "prefill_32k": 1772.25,
            },
        },
        # Hard Milestone Gate G1C targets (MASTER-IMPLEMENTATION-PLAN-V2.md §5)
        "hard_targets": {
            "linux_1x": {
                "decode_tps": 187.0,
                "p99_ms": 34.5,
                "ttft_ms": 143.0,
                "prefill_2k": 1410.0,
                "prefill_8k": 1336.0,
                "prefill_16k": 1318.0,
                "prefill_32k": 1274.0,
            },
            "linux_2x": {
                "decode_tps": 285.0,
                "p50_ms": 21.5,
                "prefill_2k": 1950.0,
                "prefill_8k": 1950.0,
                "prefill_16k": 1950.0,
                "prefill_32k": 1950.0,
                "np8_tps": 365.0,
            },
            "win_1x": {
                "decode_tps": 135.0,
                "prefill_2k": 2200.0,
                "prefill_8k": 2200.0,
                "prefill_16k": 2200.0,
                "prefill_32k": 1730.0,
            },
        },
    },
    "muse-g1d": {
        "description": "Gate G1D — Muse-Glimmer-1.5-30B INT4 (Q4_K) + DFlash2 (Ratcheted Gate G1C Self-Baselines + WP-H1..H6 Hardening)",
        "baseline_weight_profile": WEIGHT_PROFILE_LEGACY,
        "min_bb_version": "26.12.2.2",
        "max_offloaded_layers": 6,
        "max_non_compute_pct": 15.0,
        "min_line_cov_pct": 95.0,
        "min_branch_cov_pct": 90.0,
        "model": {
            "target_active_weight_bytes": 14_911_064_064,
            "draft_gguf_bytes": 1_883_980_192,
            "total_spec_weight_bytes": 16_795_044_256,
            "per_ffn_layer_bytes": 224_280_576,
            "prefill_linear_flops_per_tok": 47_492_104_192,
            "prefill_attn_flops_per_tok_at_2048": 872_415_232,
        },
        "hw_cal_defaults": {
            "linux_1x": {
                "sustained_read_gbps": 782.64,
                "wmma_tflops": 87.09,
                "arch": "gfx1100",
            },
            "win_1x": {
                "sustained_read_gbps": 615.86,
                "pcie_h2d_gbps": 52.57,
                "wmma_tflops": 195.0,
                "arch": "gfx1201",
            },
        },
        # Legacy Valinor v1.1.x authoritative baselines (G1B/G1C-evidence.md)
        # Note [CONCESSION G1D-W2, approved 2026-12-30, see CONCESSIONS-AND-WAIVERS.md]:
        # Split linux_1x TTFT into cold_ttft_ms (G1C true cold BetterBench 187.67 ms + 2% = 191.42 ms)
        # and warm_ttft_ms (Valinor v1.1.x prompt-cached 170.0 ms / Gate G1 143.0 ms per G1B-evidence.md:39).
        "legacy_baseline": {
            "linux_1x": {
                "decode_tps": 157.0,
                "p50_ms": 37.4,
                "p99_ms": 41.3,
                "cold_ttft_ms": 187.67,
                "warm_ttft_ms": 170.0,
                "prefill_2k": 1309.0,
                "prefill_8k": 1205.0,
                "prefill_16k": 1205.0,
                "prefill_32k": 1176.0,
            },
            "linux_2x": {
                "decode_tps": 216.3,
                "p50_ms": 26.8,
                "p99_ms": 31.1,
                "ttft_ms": 131.0,
                "prefill_2k": 1928.0,
                "prefill_8k": 1893.0,
                "prefill_16k": 1956.0,
                "prefill_32k": 1927.0,
                "np8_tps": 365.0,
            },
            "win_1x": {
                "decode_tps": 66.6,
                "p50_ms": 90.1,
                "ttft_ms": 317.0,
                "prefill_2k": 1789.0,
                "prefill_8k": 1699.0,
                "prefill_16k": 1744.0,
                "prefill_32k": 1730.0,
            },
        },
        # Ratcheted Self-Baseline high-water marks locked at Gate G1C (54bed5674)
        # Note [CONCESSION G1D-W2, approved 2026-12-30, see CONCESSIONS-AND-WAIVERS.md]:
        # linux_1x.cold_ttft_ms holds G1C BetterBench cold (~215-tok) TTFT (187.67 ms);
        # ttft_warm_probe_ms holds G1C warm-template (cached=144) Autopilot probe TTFT.
        "self_baseline": {
            "linux_1x": {
                "decode_tps": 203.16,
                "p50_ms": 29.73,
                "p99_ms": 31.49,
                "cold_ttft_ms": 187.67,
                "ttft_warm_probe_ms": 100.32,
                "prefill_2k": 1433.36,
                "prefill_8k": 1396.53,
                "prefill_16k": 1372.41,
                "prefill_32k": 1332.53,
            },
            "linux_2x": {
                "decode_tps": 300.21,
                "p50_ms": 19.97,
                "p99_ms": 21.28,
                "ttft_ms": 110.79,
                "ttft_warm_probe_ms": 65.13,
                "prefill_2k": 2446.80,
                "prefill_8k": 2401.20,
                "prefill_16k": 2350.20,
                "prefill_32k": 2269.40,
                "np8_tps": 368.97,
            },
            "win_1x": {
                "decode_tps": 154.94,
                "p50_ms": 35.70,
                "p99_ms": 40.28,
                "ttft_ms": 126.47,
                "prefill_2k": 2736.90,
                "prefill_8k": 2744.00,
                "prefill_16k": 2687.30,
                "prefill_32k": 2563.20,
            },
        },
        # Hard Milestone Gate G1C/G1D targets
        "hard_targets": {
            "linux_1x": {
                "decode_tps": 187.0,
                "p99_ms": 34.5,
                "warm_ttft_ms": 143.0,
                "prefill_2k": 1410.0,
                "prefill_8k": 1336.0,
                "prefill_16k": 1318.0,
                "prefill_32k": 1274.0,
            },
            "linux_2x": {
                "decode_tps": 285.0,
                "p50_ms": 21.5,
                "prefill_2k": 1950.0,
                "prefill_8k": 1950.0,
                "prefill_16k": 1950.0,
                "prefill_32k": 1950.0,
                "np8_tps": 365.0,
            },
            "win_1x": {
                "decode_tps": 135.0,
                "prefill_2k": 2200.0,
                "prefill_8k": 2200.0,
                "prefill_16k": 2200.0,
                "prefill_32k": 1730.0,
            },
        },
    },
    "cascade3-g2": {
        "description": "Gate G2 — Nemotron-Labs-Cascade-3-30B-A3B (Linux 1x/2x IQ4_NL_M; Win11 Q3_M >= 185 t/s) + DFlash2 (ADR-0011)",
        "arch": "nemotron_h_moe",
        "is_moe": True,
        "baseline_weight_profile": WEIGHT_PROFILE_LEGACY,
        "min_bb_version": "26.12.2.2",
        "max_non_compute_pct": 15.0,
        # [CONCESSION G2-W1, approved 2026-12-31, see CONCESSIONS-AND-WAIVERS.md]:
        # Keep honest per-agent active non-GEMM/non-FA/non-SSM strictly <= 15.0% and
        # keep 1x Cascade-3 under strict G1D-W1 wall-time limits (<= 18.5% unprofiled / <= 23.0% raw).
        # On 2x TP 52-layer hybrid MoE (nemotron_h_moe), permit <= 30.0% unprofiled / <= 36.0% raw profiled wall.
        "max_wall_unprofiled_pct": 18.5,
        "max_wall_profiled_pct": 23.0,
        "tp_max_wall_unprofiled_pct": 30.0,
        "tp_max_wall_profiled_pct": 36.0,
        "tp_wall_concession_tag": " [CONCESSION G2-W1, approved 2026-12-31, see CONCESSIONS-AND-WAIVERS.md]",
        "min_line_cov_pct": 95.0,
        "min_branch_cov_pct": 90.0,
        "model": {
            "target_active_weight_bytes": 2_843_589_632,
            "draft_gguf_bytes": 306_000_000,
            "total_spec_weight_bytes": 7_000_000_000,
            "prefill_linear_flops_per_tok": 5_750_000_000,
            "prefill_attn_flops_per_tok_at_2048": 200_000_000,
        },
        "hw_cal_defaults": {
            "linux_1x": {
                "sustained_read_gbps": 782.64,
                "wmma_tflops": 87.09,
                "arch": "gfx1100",
            },
            "win_1x": {
                "sustained_read_gbps": 615.86,
                "pcie_h2d_gbps": 52.57,
                "wmma_tflops": 195.0,
                "arch": "gfx1201",
            },
        },
        # Legacy Valinor v1.1.2 authoritative Cascade-3 BetterBench baselines (docs/DETAILED-BENCHMARKS.md)
        "legacy_baseline": {
            "linux_1x": {
                "decode_tps": 231.1,
                "p99_ms": 20.2,
                "ttft_ms": 77.0,
                "prefill_2k": 5214.0,
                "prefill_8k": 5334.0,
                "prefill_16k": 5447.0,
                "prefill_32k": 4995.0,
            },
            "linux_2x": {
                "decode_tps": 284.3,
                "p99_ms": 17.4,
                "ttft_ms": 67.0,
                "prefill_2k": 6247.0,
                "prefill_8k": 6529.0,
                "prefill_16k": 6839.0,
                "prefill_32k": 6377.0,
                "np8_tps": 682.9,
            },
            "win_1x": {
                "decode_tps": 184.6,
                "p99_ms": 23.4,
                "ttft_ms": 198.0,
                "prefill_2k": 3597.0,
                "prefill_8k": 6233.0,
                "prefill_16k": 6332.0,
                "prefill_32k": 6532.0,
            },
        },
        "self_baseline": {},
        # Hard Milestone Gate G2 targets (MASTER-IMPLEMENTATION-PLAN-V2.md §6)
        "hard_targets": {
            "linux_1x": {
                "decode_tps": 235.0,
                "prefill_2k": 5200.0,
                "prefill_8k": 5200.0,
                "prefill_16k": 5200.0,
                "prefill_32k": 5200.0,
            },
            "linux_2x": {
                "decode_tps": 285.0,
                "prefill_2k": 6500.0,
                "prefill_8k": 6500.0,
                "prefill_16k": 6500.0,
                "prefill_32k": 6500.0,
                "np8_tps": 685.0,
            },
            "win_1x": {
                "decode_tps": 185.0,
            },
        },
    },
}


def _register_derived_cascade3_presets() -> None:
    """Register quant-specific Cascade-3 Gate G2 presets derived from cascade3-g2.

    - cascade3-g2-iq4nlm: Win11 RX 9070 XT IQ4_NL_M >= 170.0 t/s (legacy v1.1.2 IQ4_NL_M 166.6 t/s)
      while keeping Linux 1x/2x IQ4_NL_M targets (>= 235 / >= 285 t/s) unchanged.
    - cascade3-g2-q8 (G2-N1): Q8_0 gated <= 2% vs legacy v1.1.2 Q8_0 (218.1 t/s on 2x TP, 107.2 t/s
      on 1x Linux) without imposing the 4-bit IQ4_NL_M 285.0 t/s floor, while enforcing all
      hardening, rocprofv3 (G2-W1), and MoE roofline (G2-W4) gates.
    """
    iq4nlm = copy.deepcopy(PRESETS["cascade3-g2"])
    iq4nlm["description"] = (
        "Gate G2 — Nemotron-Labs-Cascade-3-30B-A3B "
        "(IQ4_NL_M: Win11 >= 170 t/s, Linux 2x >= 285 t/s) + DFlash2 (ADR-0011)"
    )
    iq4nlm["quant_variant"] = "iq4_nl_m"
    # Authoritative Legacy Valinor v1.1.2 Win11 IQ4_NL_M + DFlash2 baseline (docs/DETAILED-BENCHMARKS.md)
    iq4nlm["legacy_baseline"]["win_1x"] = {
        "decode_tps": 166.6,
        "p99_ms": 26.3,
        "ttft_ms": 270.0,
        "prefill_2k": 2941.0,
        "prefill_8k": 5186.0,
        "prefill_16k": 5799.0,
        "prefill_32k": 6078.0,
    }
    iq4nlm["hard_targets"]["win_1x"] = {
        "decode_tps": 170.0,
    }
    PRESETS["cascade3-g2-iq4nlm"] = iq4nlm

    q8 = copy.deepcopy(PRESETS["cascade3-g2"])
    q8["description"] = (
        "Gate G2 — Nemotron-Labs-Cascade-3-30B-A3B "
        "(Q8_0: <=2% vs legacy Q8_0 without 4-bit 285 t/s floor; G2-N1) + DFlash2 (ADR-0011)"
    )
    q8["quant_variant"] = "q8_0"
    q8["legacy_decode_note"] = " [G2-N1: Q8_0 gated <=2% vs legacy Q8_0; 4-bit IQ4_NL_M 285.0 t/s floor N/A]"
    # Authoritative Legacy Valinor v1.1.2 Q8_0 + DFlash2 baselines (docs/DETAILED-BENCHMARKS.md)
    q8["legacy_baseline"] = {
        "linux_1x": {
            "decode_tps": 107.2,
            "p99_ms": 42.1,
            "ttft_ms": 792.0,
            "prefill_2k": 1364.0,
            "prefill_8k": 3139.0,
            "prefill_16k": 3292.0,
            "prefill_32k": 3597.0,
        },
        "linux_2x": {
            "decode_tps": 218.1,
            "p99_ms": 20.6,
            "ttft_ms": 75.0,
            "prefill_2k": 6086.0,
            "prefill_8k": 6506.0,
            "prefill_16k": 6777.0,
            "prefill_32k": 6273.0,
        },
    }
    # G2-N1: 8-bit Q8_0 is not gated against 4-bit IQ4_NL_M / Q3_M decode floors.
    q8["hard_targets"] = {}
    PRESETS["cascade3-g2-q8"] = q8


_register_derived_cascade3_presets()


# Exact Zone 1 pure host library scope (matching valinor/CMakeLists.txt & Gate G1/G1B llvm-cov)
ZONE1_SOURCE_EXTENSIONS: Set[str] = {".h", ".hpp", ".hh", ".hxx", ".c", ".cc", ".cpp", ".cxx"}
ZONE1_EXCLUDED_DIRS: Set[str] = {"third_party", "_deps", ".git", "__pycache__", "tests", "scripts"}
# Zone 2 GPU/driver/OS glue files under engine/ that are outside pure host Zone 1
ZONE2_ENGINE_SUBSTRINGS: Tuple[str, ...] = (
    "muse_glimmer.cpp",
    "muse_glimmer.hpp",
    "nemotron_h_moe.cpp",
    "nemotron_h_moe.hpp",
    "dflash2_drafter.cpp",
    "dflash2_drafter.hpp",
    "attention_block.cpp",
    "attention_block.hpp",
    "dense_ffn_block.cpp",
    "dense_ffn_block.hpp",
    "lm_head_block.cpp",
    "lm_head_block.hpp",
    "norm_block.cpp",
    "norm_block.hpp",
    "kv_pool_buffers.cpp",
    "kv_pool_buffers.hpp",
    "hip_raii.cpp",
    "hip_raii.hpp",
    "vram_allocator.cpp",
    "vram_allocator.hpp",
    "tp_world.cpp",
    "tp_world.hpp",
    "gemm_dispatch.cpp",
    "fused_ops_dispatch.cpp",
    "paged_attention_dispatch.cpp",
    "tp_sampler_dispatch.cpp",
    "bench_runner_gpu.cpp",
    "auto_tuner_gpu.cpp",
    "stb_image_impl.cpp",
    "/cli/main.cpp",
)

LCOV_EXCL_RE = re.compile(r"\bLCOV_EXCL(?:_BR)?(?:_LINE|_START|_STOP)?\b")


@dataclasses.dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    waived: bool = False
    waiver_reason: str = ""
    metrics: Dict[str, Any] = dataclasses.field(default_factory=dict)


# ---------------------------------------------------------------------------
# Numeric & Statistical Helpers
# ---------------------------------------------------------------------------

def parse_version_tuple(version_str: str) -> Tuple[int, ...]:
    nums = re.findall(r"\d+", str(version_str))
    if not nums:
        return (0,)
    return tuple(int(x) for x in nums)


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * max(0.0, min(100.0, pct)) / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def collapse_update_gaps(gaps_ms: Sequence[float], burst_thresh_ms: float = 1.0) -> List[float]:
    """Collapse sub-ms SSE speculative token burst gaps into true inter-update intervals."""
    out: List[float] = []
    acc = 0.0
    for g in gaps_ms:
        val = float(g)
        acc += val
        if val >= burst_thresh_ms:
            out.append(acc)
            acc = 0.0
    if not out and gaps_ms:
        return [float(g) for g in gaps_ms]
    return out


PROVENANCE_TIER_STANDARD = "tier3_official_betterbench"
PROVENANCE_TIER_DEV_PROXY = "tier2_dev_proxy"


def _depth_to_prefill_key(depth: int) -> Tuple[Optional[str], int]:
    """Map exact or realistic BetterBench/Tier-2 token depths to (prefill_<N>k, bucket_depth)."""
    if depth <= 0:
        return None, 0
    if depth <= 3000:
        return "prefill_2k", 2000
    if depth <= 9000:
        return "prefill_8k", 8000
    if depth <= 18000:
        return "prefill_16k", 16000
    if depth <= 36000:
        return "prefill_32k", 32000
    return None, depth


# ---------------------------------------------------------------------------
# 1. BetterBench v26.12.2.2 Parser, Provenance & Recomputation Auditor
# ---------------------------------------------------------------------------

def audit_betterbench_json(
    path: pathlib.Path,
    topology_label: str,
    min_version: str = "26.12.2.2",
    allow_warm_cache: bool = False,
) -> Tuple[Dict[str, Any], List[CheckResult]]:
    """Parse BetterBench JSON, verify provenance/cold-hygiene, recompute all metrics."""
    checks: List[CheckResult] = []
    data = json.loads(path.read_text(encoding="utf-8"))

    # 1a-0. Strict Tier 3 provenance firewall: reject Tier 2 dev-proxy JSONs in standard mode
    prov_tier = str(data.get("provenance_tier", ""))
    tool_name = str(data.get("tool", ""))
    if prov_tier == PROVENANCE_TIER_DEV_PROXY or tool_name == "valinor_dev_server_bench":
        checks.append(
            CheckResult(
                name=f"{topology_label}.tier3_provenance",
                passed=False,
                detail=(
                    f"Rejected Tier 2 dev-proxy JSON (provenance_tier='{prov_tier}', tool='{tool_name}') "
                    f"in standard Tier 3 mode; pass --dev-proxy for Tier 2 runs"
                ),
            )
        )

    # 1a. Version check
    bb_ver = str(data.get("betterbench_version", ""))
    ver_ok = bool(bb_ver) and parse_version_tuple(bb_ver) >= parse_version_tuple(min_version)
    checks.append(
        CheckResult(
            name=f"{topology_label}.bb_version",
            passed=ver_ok,
            detail=f"betterbench_version='{bb_ver}' (required >= {min_version})",
        )
    )

    # 1b. unique_nonce check (when present in config)
    cfg = data.get("config", {}) if isinstance(data.get("config"), dict) else {}
    if "unique_nonce" in cfg:
        nonce_ok = bool(cfg["unique_nonce"]) is True
        checks.append(
            CheckResult(
                name=f"{topology_label}.unique_nonce",
                passed=nonce_ok,
                detail=f"config.unique_nonce={cfg['unique_nonce']}",
            )
        )

    # 1c. Cold-run hygiene (cache_hits == 0 and cached_tokens == 0 across all records)
    nonzero_cache_records = 0
    total_checked_records = 0

    for top_key in ("cache_hits",):
        if top_key in data and int(data[top_key] or 0) > 0:
            nonzero_cache_records += int(data[top_key])
    if isinstance(data.get("report"), dict) and "cache_hits" in data["report"]:
        if int(data["report"]["cache_hits"] or 0) > 0:
            nonzero_cache_records += int(data["report"]["cache_hits"])

    # 1d. Recompute single_stream decode metrics from raw per-prompt records
    weights_raw = cfg.get("weights") if isinstance(cfg.get("weights"), dict) else DEFAULT_BB_WEIGHTS
    weights: Dict[str, float] = {str(k): float(v) for k, v in weights_raw.items() if float(v) > 0.0}
    ss = data.get("single_stream", {}) if isinstance(data.get("single_stream"), dict) else {}

    per_record_mismatches: List[str] = []
    cat_metrics: Dict[str, Dict[str, float]] = {}

    for cat, recs in ss.items():
        if not isinstance(recs, list):
            continue
        ok_recs = [r for r in recs if isinstance(r, dict) and r.get("ok", True)]
        if not ok_recs:
            continue

        dec_vals: List[float] = []
        ttft_vals: List[float] = []
        all_update_gaps: List[float] = []

        for r in ok_recs:
            total_checked_records += 1
            ct_cached = r.get("cached_tokens", 0)
            if isinstance(ct_cached, list):
                if any(int(x or 0) > 0 for x in ct_cached):
                    nonzero_cache_records += 1
            elif int(ct_cached or 0) > 0:
                nonzero_cache_records += 1

            rec_dec = float(r.get("decode_tps", 0.0))
            rec_ttft = float(r.get("ttft_ms", 0.0))
            rec_wall = float(r.get("wall_ms", 0.0))
            rec_ctok = int(r.get("completion_tokens", 0))
            rec_ptok = int(r.get("prompt_tokens", 0))
            gaps = [float(x) for x in r.get("update_gaps_ms", [])]

            # Independent per-record math verification
            if rec_ctok > 1 and gaps and sum(gaps) > 0.0 and rec_dec > 0.0:
                expected_dec = (rec_ctok - 1) / (sum(gaps) / 1000.0)
                # Also accept ctok / (wall - ttft) formula within 2%
                rel_err_gaps = abs(rec_dec - expected_dec) / max(expected_dec, 1e-9)
                alt_den = (rec_wall - rec_ttft) / 1000.0
                rel_err_wall = (
                    abs(rec_dec - ((rec_ctok - 1) / alt_den)) / max((rec_ctok - 1) / alt_den, 1e-9)
                    if alt_den > 0.0
                    else 1.0
                )
                if min(rel_err_gaps, rel_err_wall) > 0.025:
                    per_record_mismatches.append(
                        f"{cat}/{r.get('prompt_id','?')}: decode_tps={rec_dec:.2f} vs recomputed={expected_dec:.2f}"
                    )

            if rec_ptok > 0 and rec_ttft > 0.0 and "pp_tps" in r and float(r["pp_tps"]) > 0.0:
                expected_pp = rec_ptok / (rec_ttft / 1000.0)
                if abs(float(r["pp_tps"]) - expected_pp) / expected_pp > 0.02:
                    per_record_mismatches.append(
                        f"{cat}/{r.get('prompt_id','?')}: pp_tps={float(r['pp_tps']):.2f} vs recomputed={expected_pp:.2f}"
                    )

            dec_vals.append(rec_dec)
            ttft_vals.append(rec_ttft)
            all_update_gaps.extend(collapse_update_gaps(gaps, burst_thresh_ms=1.0))

        cat_metrics[cat] = {
            "decode_tps_median": statistics.median(dec_vals) if dec_vals else 0.0,
            "ttft_p50_ms": statistics.median(ttft_vals) if ttft_vals else 0.0,
            "update_p50_ms": percentile(all_update_gaps, 50.0) if all_update_gaps else 0.0,
            "update_p99_ms": percentile(all_update_gaps, 99.0) if all_update_gaps else 0.0,
        }

    # Weighted summary across configured weights (or unweighted mean if custom categories)
    w_sum = 0.0
    w_dec = 0.0
    w_ttft = 0.0
    w_p50 = 0.0
    w_p99 = 0.0
    for cat, w in weights.items():
        if cat in cat_metrics:
            w_dec += w * cat_metrics[cat]["decode_tps_median"]
            w_ttft += w * cat_metrics[cat]["ttft_p50_ms"]
            w_p50 += w * cat_metrics[cat]["update_p50_ms"]
            w_p99 += w * cat_metrics[cat]["update_p99_ms"]
            w_sum += w
    if w_sum == 0.0 and cat_metrics:
        for cm in cat_metrics.values():
            w_dec += cm["decode_tps_median"]
            w_ttft += cm["ttft_p50_ms"]
            w_p50 += cm["update_p50_ms"]
            w_p99 += cm["update_p99_ms"]
            w_sum += 1.0

    recomputed: Dict[str, Any] = {
        "betterbench_version": bb_ver,
        "decode_tps": round(w_dec / w_sum, 4) if w_sum > 0.0 else 0.0,
        "p50_ms": round(w_p50 / w_sum, 4) if w_sum > 0.0 else 0.0,
        "p99_ms": round(w_p99 / w_sum, 4) if w_sum > 0.0 else 0.0,
        "ttft_cold_ms": round(w_ttft / w_sum, 4) if w_sum > 0.0 else 0.0,
        "ttft_ms": round(w_ttft / w_sum, 4) if w_sum > 0.0 else 0.0,
        "categories": cat_metrics,
        "prefill": {},
    }

    # 1e. Recompute prefill 2k/8k/16k/32k from raw per-run lists
    depth_key_map = {
        2000: "prefill_2k",
        2048: "prefill_2k",
        8000: "prefill_8k",
        8192: "prefill_8k",
        16000: "prefill_16k",
        16384: "prefill_16k",
        32000: "prefill_32k",
        32768: "prefill_32k",
    }
    prefill_raw = data.get("prefill", [])
    if isinstance(prefill_raw, list):
        for entry in prefill_raw:
            if not isinstance(entry, dict) or entry.get("skipped"):
                continue
            depth = int(entry.get("target_depth", 0))
            ptoks = [int(x) for x in entry.get("prompt_tokens", [])]
            ttfts = [float(x) for x in entry.get("ttft_ms", [])]
            pptps = [float(x) for x in entry.get("pp_tps", [])]
            cached = entry.get("cached_tokens", [])

            for cval in cached:
                total_checked_records += 1
                if int(cval or 0) > 0:
                    nonzero_cache_records += 1

            for idx in range(min(len(ptoks), len(ttfts), len(pptps))):
                if ptoks[idx] > 0 and ttfts[idx] > 0.0:
                    exp_pp = ptoks[idx] / (ttfts[idx] / 1000.0)
                    if abs(pptps[idx] - exp_pp) / exp_pp > 0.02:
                        per_record_mismatches.append(
                            f"prefill_{depth}[{idx}]: pp_tps={pptps[idx]:.2f} vs recomputed={exp_pp:.2f}"
                        )

            if pptps:
                med_pp = round(statistics.median(pptps), 4)
                recomputed["prefill"][str(depth)] = med_pp
                if depth in depth_key_map:
                    recomputed[depth_key_map[depth]] = med_pp

    # Cold-cache check verdict
    if not allow_warm_cache:
        checks.append(
            CheckResult(
                name=f"{topology_label}.cold_cache_hygiene",
                passed=(nonzero_cache_records == 0),
                detail=(
                    f"nonzero_cached_records={nonzero_cache_records} across {total_checked_records} records "
                    f"(required 0)"
                ),
            )
        )

    # Embedded summary consistency check (if BetterBench JSON contains a summary/report block)
    summary_mismatches: List[str] = list(per_record_mismatches)
    for sum_key in ("summary", "report"):
        sblk = data.get(sum_key)
        if not isinstance(sblk, dict):
            continue
        _compare_summary_block(sblk, recomputed, summary_mismatches, f"{topology_label}.{sum_key}")

    checks.append(
        CheckResult(
            name=f"{topology_label}.metric_recomputation_consistency",
            passed=(len(summary_mismatches) == 0 and recomputed["decode_tps"] > 0.0),
            detail=(
                f"recomputed decode={recomputed['decode_tps']:.2f} t/s, "
                f"p50={recomputed['p50_ms']:.2f} ms, p99={recomputed['p99_ms']:.2f} ms, "
                f"cold_ttft={recomputed['ttft_cold_ms']:.2f} ms"
                + (f"; MISMATCHES: {summary_mismatches[:4]}" if summary_mismatches else " (consistent)")
            ),
            metrics=recomputed,
        )
    )

    return recomputed, checks


def _compare_summary_block(
    sblk: Dict[str, Any],
    recomputed: Dict[str, Any],
    mismatches: List[str],
    prefix: str,
) -> None:
    field_map = [
        (("weighted_decode_tps_median", "weighted_decode_tps", "decode_tps"), "decode_tps", 0.015, 0.2),
        (("weighted_update_p50_ms", "update_p50_ms", "p50_ms"), "p50_ms", 0.02, 0.5),
        (("weighted_update_p99_ms", "update_p99_ms", "p99_ms"), "p99_ms", 0.025, 0.6),
        (("weighted_ttft_p50_ms", "cold_ttft_p50_ms", "ttft_p50_ms"), "ttft_cold_ms", 0.02, 1.0),
    ]
    for cand_keys, rec_key, rel_tol, abs_tol in field_map:
        for k in cand_keys:
            if k in sblk and sblk[k] is not None:
                claimed = float(sblk[k])
                actual = float(recomputed.get(rec_key, 0.0))
                if actual > 0.0 and abs(claimed - actual) > max(abs_tol, actual * rel_tol):
                    mismatches.append(f"{prefix}.{k}={claimed:.2f} != recomputed {actual:.2f}")
                break

    # Flat prefill_<N>k_tps fields (dev_server_bench.py summary schema)
    for sum_k, rec_key in (
        ("prefill_2k_tps", "prefill_2k"),
        ("prefill_8k_tps", "prefill_8k"),
        ("prefill_16k_tps", "prefill_16k"),
        ("prefill_32k_tps", "prefill_32k"),
    ):
        if sum_k in sblk and sblk[sum_k] is not None:
            claimed = float(sblk[sum_k])
            actual = recomputed.get(rec_key)
            if actual is not None and float(actual) > 0.0:
                if abs(claimed - float(actual)) > max(1.0, float(actual) * 0.015):
                    mismatches.append(f"{prefix}.{sum_k}={claimed:.2f} != recomputed {float(actual):.2f}")

    # Prefill dict check inside summary block (e.g. win_perfmon.betterbench_metrics.prefill)
    pf = sblk.get("prefill")
    if isinstance(pf, dict):
        for depth_str, rec_key in (("2000", "prefill_2k"), ("8000", "prefill_8k"), ("16000", "prefill_16k"), ("32000", "prefill_32k")):
            if depth_str in pf and isinstance(pf[depth_str], dict) and not pf[depth_str].get("skipped"):
                claimed = pf[depth_str].get("pp_tps_median")
                actual = recomputed.get(rec_key)
                if claimed is not None and actual is not None and actual > 0.0:
                    if abs(float(claimed) - float(actual)) > max(1.0, float(actual) * 0.015):
                        mismatches.append(f"{prefix}.prefill.{depth_str}={float(claimed):.2f} != recomputed {float(actual):.2f}")


# ---------------------------------------------------------------------------
# 1b. Tier 2 Dev-Proxy (dev_server_bench.py) & Tier 1 (--bench-json) Parsers
# ---------------------------------------------------------------------------

def audit_dev_proxy_json(
    path: pathlib.Path,
    topology_label: str,
    allow_warm_cache: bool = False,
    waivers: Optional[Dict[str, str]] = None,
    enforce_hardening: bool = False,
    enforce_autopilot_drift: bool = False,
) -> Tuple[Dict[str, Any], List[CheckResult], Dict[str, Any]]:
    """Parse dev_server_bench.py Tier 2 JSON, verify schema/guards/hygiene, recompute metrics."""
    waivers = waivers or {}
    checks: List[CheckResult] = []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in Tier 2 dev-proxy file: {path}")

    # 1. Strict Tier 2 provenance & schema_version == 1 validation
    prov_tier = data.get("provenance_tier")
    schema_ver = data.get("schema_version")
    prov_ok = (prov_tier == PROVENANCE_TIER_DEV_PROXY) and (schema_ver == 1)
    checks.append(
        CheckResult(
            name=f"{topology_label}.dev_proxy_provenance",
            passed=prov_ok,
            detail=(
                f"provenance_tier={prov_tier!r}, schema_version={schema_ver!r} "
                f"(required provenance_tier='{PROVENANCE_TIER_DEV_PROXY}', schema_version=1)"
            ),
        )
    )

    cfg = data.get("config", {}) if isinstance(data.get("config"), dict) else {}
    if "unique_nonce" in cfg:
        nonce_ok = bool(cfg["unique_nonce"]) is True
        checks.append(
            CheckResult(
                name=f"{topology_label}.unique_nonce",
                passed=nonce_ok,
                detail=f"config.unique_nonce={cfg['unique_nonce']}",
            )
        )

    # 2. Phase 0 preflight health & Autopilot consistency guard
    p0 = data.get("phase0_preflight")
    if isinstance(p0, dict):
        health = p0.get("health", {}) if isinstance(p0.get("health"), dict) else {}
        h_status = str(health.get("status", ""))
        m_loaded = health.get("model_loaded", True)
        ac = p0.get("autopilot_consistency")
        ac_ok = True if not isinstance(ac, dict) else bool(ac.get("passed", True))
        p0_ok = (h_status == "ok") and bool(m_loaded) and ac_ok
        checks.append(
            CheckResult(
                name=f"{topology_label}.preflight_health",
                passed=p0_ok,
                detail=(
                    f"health.status={h_status!r}, model_loaded={m_loaded}, "
                    f"autopilot_consistency_passed={ac_ok}"
                ),
            )
        )

    # 3. Cold-cache hygiene, ADR-0012 weight_profile audit & independent Phase 1 recomputation
    burst_thresh = float(cfg.get("burst_threshold_ms", 2.0))
    resolved_wp, auth_weights, wp_err = resolve_weight_profile(data)
    if resolved_wp is not None or wp_err is not None:
        checks.append(
            CheckResult(
                name=f"{topology_label}.weight_profile_consistency",
                passed=(wp_err is None and auth_weights is not None),
                detail=(
                    f"weight_profile={resolved_wp!r} matches authoritative ADR-0012 weights "
                    f"({len(auth_weights or {})} categories, sum={sum((auth_weights or {}).values()):.2f})"
                    if (wp_err is None and auth_weights is not None)
                    else f"FAIL: {wp_err}"
                ),
            )
        )
    if auth_weights is not None:
        weights: Dict[str, float] = dict(auth_weights)
    else:
        weights_raw = cfg.get("weights") if isinstance(cfg.get("weights"), dict) else DEFAULT_BB_WEIGHTS
        weights = {str(k): float(v) for k, v in weights_raw.items() if float(v) > 0.0}
    ss = data.get("single_stream", {}) if isinstance(data.get("single_stream"), dict) else {}

    nonzero_cache_records = 0
    total_checked_records = 0
    failed_stream_requests = 0
    per_record_mismatches: List[str] = []
    cat_metrics: Dict[str, Dict[str, float]] = {}

    for cat, recs in ss.items():
        if not isinstance(recs, list):
            continue
        dec_vals: List[float] = []
        ttft_vals: List[float] = []
        all_update_gaps: List[float] = []
        all_fallback_gaps: List[float] = []

        for r in recs:
            if not isinstance(r, dict):
                continue
            if not r.get("ok", True):
                failed_stream_requests += 1
                per_record_mismatches.append(f"{cat}/{r.get('prompt_id','?')}: request failed ({r.get('error')})")
                continue

            total_checked_records += 1
            turns_raw = r.get("turns") if (r.get("multi_turn") and isinstance(r.get("turns"), list) and r.get("turns")) else None
            ct_cached = r.get("cached_tokens", 0)
            if isinstance(ct_cached, list):
                if any(int(x or 0) > 0 for x in ct_cached):
                    nonzero_cache_records += 1
            elif int(ct_cached or 0) > 0:
                nonzero_cache_records += 1
            elif turns_raw is not None and isinstance(turns_raw[0], dict) and int(turns_raw[0].get("cached_tokens") or 0) > 0:
                # Multi-turn chat: Turn 1 must start strictly cold; Turns 2..N reuse KV prefix cleanly.
                nonzero_cache_records += 1

            rec_dec = float(r.get("decode_tps", 0.0))
            rec_ttft = float(r.get("ttft_ms", 0.0))
            rec_wall = float(r.get("wall_ms", 0.0))
            rec_ctok = int(r.get("completion_tokens", 0))
            rec_ptok = int(r.get("prompt_tokens", 0))
            raw_gaps = [float(x) for x in r.get("update_gaps_ms", [])]

            if turns_raw is not None:
                ok_turns = [t for t in turns_raw if isinstance(t, dict) and t.get("ok", True)]
                t_dec_toks = 0
                t_gap_ms_sum = 0.0
                for t in ok_turns:
                    t_raw = [float(x) for x in t.get("update_gaps_ms", [])]
                    t_ct = int(t.get("completion_tokens", 0))
                    if t_ct > 1 and t_raw and sum(t_raw) > 0.0:
                        t_dec_toks += t_ct - 1
                        t_gap_ms_sum += sum(t_raw)
                    t_col = collapse_update_gaps(t_raw, burst_thresh_ms=burst_thresh)
                    if any(g >= burst_thresh for g in t_raw):
                        all_update_gaps.extend(t_col)
                    all_fallback_gaps.extend(t_raw)
                if t_dec_toks > 0 and t_gap_ms_sum > 0.0 and rec_dec > 0.0:
                    expected_dec = t_dec_toks / (t_gap_ms_sum / 1000.0)
                    if abs(rec_dec - expected_dec) / max(expected_dec, 1e-9) > 0.025:
                        per_record_mismatches.append(
                            f"{cat}/{r.get('prompt_id','?')}: multi-turn decode_tps={rec_dec:.2f} vs recomputed={expected_dec:.2f}"
                        )
            else:
                if rec_ctok > 1 and raw_gaps and sum(raw_gaps) > 0.0 and rec_dec > 0.0:
                    expected_dec = (rec_ctok - 1) / (sum(raw_gaps) / 1000.0)
                    rel_err_gaps = abs(rec_dec - expected_dec) / max(expected_dec, 1e-9)
                    alt_den = (rec_wall - rec_ttft) / 1000.0
                    rel_err_wall = (
                        abs(rec_dec - ((rec_ctok - 1) / alt_den)) / max((rec_ctok - 1) / alt_den, 1e-9)
                        if alt_den > 0.0
                        else 1.0
                    )
                    if min(rel_err_gaps, rel_err_wall) > 0.025:
                        per_record_mismatches.append(
                            f"{cat}/{r.get('prompt_id','?')}: decode_tps={rec_dec:.2f} vs recomputed={expected_dec:.2f}"
                        )
                # Recompute burst-collapsed gaps independently from raw gaps (matching dev_server_bench.py)
                collapsed = collapse_update_gaps(raw_gaps, burst_thresh_ms=burst_thresh)
                if any(g >= burst_thresh for g in raw_gaps):
                    all_update_gaps.extend(collapsed)
                all_fallback_gaps.extend(raw_gaps)

            if rec_ptok > 0 and rec_ttft > 0.0 and "client_pp_tps" in r and float(r["client_pp_tps"]) > 0.0:
                expected_pp = rec_ptok / (rec_ttft / 1000.0)
                if abs(float(r["client_pp_tps"]) - expected_pp) / expected_pp > 0.02:
                    per_record_mismatches.append(
                        f"{cat}/{r.get('prompt_id','?')}: client_pp_tps={float(r['client_pp_tps']):.2f} vs recomputed={expected_pp:.2f}"
                    )

            dec_vals.append(rec_dec)
            ttft_vals.append(rec_ttft)

        if dec_vals:
            gap_pool = all_update_gaps if all_update_gaps else all_fallback_gaps
            cat_metrics[cat] = {
                "decode_tps_median": statistics.median(dec_vals),
                "ttft_p50_ms": statistics.median(ttft_vals) if ttft_vals else 0.0,
                "update_p50_ms": percentile(gap_pool, 50.0) if gap_pool else 0.0,
                "update_p99_ms": percentile(gap_pool, 99.0) if gap_pool else 0.0,
            }

    w_sum = 0.0
    w_dec = 0.0
    w_ttft = 0.0
    w_p50 = 0.0
    w_p99 = 0.0
    for cat, w in weights.items():
        if cat in cat_metrics:
            w_dec += w * cat_metrics[cat]["decode_tps_median"]
            w_ttft += w * cat_metrics[cat]["ttft_p50_ms"]
            w_p50 += w * cat_metrics[cat]["update_p50_ms"]
            w_p99 += w * cat_metrics[cat]["update_p99_ms"]
            w_sum += w
    if w_sum == 0.0 and cat_metrics:
        for cm in cat_metrics.values():
            w_dec += cm["decode_tps_median"]
            w_ttft += cm["ttft_p50_ms"]
            w_p50 += cm["update_p50_ms"]
            w_p99 += cm["update_p99_ms"]
            w_sum += 1.0

    recomputed: Dict[str, Any] = {
        "provenance_tier": str(prov_tier or ""),
        "schema_version": schema_ver,
        "weight_profile": resolved_wp,
        "weights": dict(weights),
        "decode_tps": round(w_dec / w_sum, 4) if w_sum > 0.0 else 0.0,
        "p50_ms": round(w_p50 / w_sum, 4) if w_sum > 0.0 else 0.0,
        "p99_ms": round(w_p99 / w_sum, 4) if w_sum > 0.0 else 0.0,
        "ttft_cold_ms": round(w_ttft / w_sum, 4) if w_sum > 0.0 else 0.0,
        "ttft_ms": round(w_ttft / w_sum, 4) if w_sum > 0.0 else 0.0,
        "categories": cat_metrics,
        "prefill": {},
    }

    # 3b. ADR-0012 Rev 2 agentic_content_emission sanity guard (agentic_v1 with max_tokens >= 512)
    p1_blk = data.get("phase1_decode") if isinstance(data.get("phase1_decode"), dict) else {}
    ce_guard = p1_blk.get("content_emission_guard") if isinstance(p1_blk.get("content_emission_guard"), dict) else None
    cfg_max_tok = int(cfg.get("max_tokens") or p1_blk.get("max_tokens") or 0)
    any_content_chars_recorded = any(
        isinstance(r, dict) and ("content_chars" in r)
        for recs in ss.values()
        if isinstance(recs, list)
        for r in recs
    )
    enforce_ce = (
        resolved_wp == WEIGHT_PROFILE_AGENTIC
        and (
            (ce_guard is not None and bool(ce_guard.get("enforced")))
            or (cfg_max_tok >= 512 and any_content_chars_recorded)
        )
    )
    if enforce_ce:
        ce_violations: List[str] = []
        if ce_guard is not None and not bool(ce_guard.get("passed", True)):
            ce_violations.append(str(ce_guard.get("detail") or "content_emission_guard.passed=false"))
        for cat, recs in ss.items():
            if not isinstance(recs, list):
                continue
            for r in recs:
                if not isinstance(r, dict) or not r.get("ok", True):
                    continue
                if "content_chars" in r and int(r.get("content_chars") or 0) <= 0:
                    ce_violations.append(f"{cat}/{r.get('prompt_id','?')}: content_chars=0")
                if r.get("multi_turn") and isinstance(r.get("turns"), list):
                    for t in r["turns"]:
                        if isinstance(t, dict) and t.get("ok", True) and "content_chars" in t and int(t.get("content_chars") or 0) <= 0:
                            ce_violations.append(f"{cat}/{r.get('prompt_id','?')}[turn {t.get('turn','?')}]: content_chars=0")
        ce_ok = len(ce_violations) == 0
        checks.append(
            CheckResult(
                name=f"{topology_label}.agentic_content_emission",
                passed=ce_ok,
                detail=(
                    f"PASS (all agentic_v1 categories emitted content_chars > 0 at max_tokens={cfg_max_tok or 'default'})"
                    if ce_ok
                    else f"FAIL: {'; '.join(ce_violations[:4])}"
                ),
            )
        )

    # 4. Recompute Phase 2 prefill 2k/8k/16k/32k from raw per-run lists
    prefill_raw = data.get("prefill", [])
    if isinstance(prefill_raw, list):
        for entry in prefill_raw:
            if not isinstance(entry, dict) or entry.get("skipped"):
                continue
            target_depth = int(entry.get("target_depth", 0))
            bucket_depth = int(entry.get("bucket_depth", 0))
            rec_key, norm_bucket = _depth_to_prefill_key(bucket_depth if bucket_depth > 0 else target_depth)
            ptoks = [int(x) for x in entry.get("prompt_tokens", [])]
            ttfts = [float(x) for x in entry.get("ttft_ms", [])]
            pptps = [float(x) for x in entry.get("pp_tps", [])]
            srv_pps = entry.get("server_prompt_per_second", [])
            cli_pps = entry.get("client_pp_tps", [])
            cached = entry.get("cached_tokens", [])

            for cval in cached:
                total_checked_records += 1
                if int(cval or 0) > 0:
                    nonzero_cache_records += 1

            for idx in range(min(len(ptoks), len(ttfts), len(pptps))):
                if ptoks[idx] > 0 and ttfts[idx] > 0.0:
                    exp_cli = ptoks[idx] / (ttfts[idx] / 1000.0)
                    if isinstance(cli_pps, list) and idx < len(cli_pps) and float(cli_pps[idx]) > 0.0:
                        if abs(float(cli_pps[idx]) - exp_cli) / exp_cli > 0.02:
                            per_record_mismatches.append(
                                f"prefill_{target_depth}[{idx}]: client_pp_tps={float(cli_pps[idx]):.2f} vs recomputed={exp_cli:.2f}"
                            )
                    srv_v = (
                        float(srv_pps[idx])
                        if (isinstance(srv_pps, list) and idx < len(srv_pps) and srv_pps[idx] is not None and float(srv_pps[idx]) > 0.0)
                        else None
                    )
                    ref_pp = srv_v if srv_v is not None else exp_cli
                    if abs(pptps[idx] - ref_pp) / max(ref_pp, 1e-9) > 0.02:
                        per_record_mismatches.append(
                            f"prefill_{target_depth}[{idx}]: pp_tps={pptps[idx]:.2f} vs expected={ref_pp:.2f}"
                        )

            if pptps:
                med_pp = round(statistics.median(pptps), 4)
                recomputed["prefill"][str(norm_bucket)] = med_pp
                if rec_key:
                    recomputed[rec_key] = med_pp

    # Cold-cache check verdict (walked records + reported summary counter)
    sblk_top = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    reported_cold_viol = int(sblk_top.get("cold_cache_violations") or 0)
    if not allow_warm_cache:
        checks.append(
            CheckResult(
                name=f"{topology_label}.cold_cache_hygiene",
                passed=(nonzero_cache_records == 0 and reported_cold_viol == 0),
                detail=(
                    f"nonzero_cached_records={nonzero_cache_records}, "
                    f"summary.cold_cache_violations={reported_cold_viol} across {total_checked_records} records (required 0)"
                ),
            )
        )

    # Summary consistency check
    summary_mismatches: List[str] = list(per_record_mismatches)
    if sblk_top:
        _compare_summary_block(sblk_top, recomputed, summary_mismatches, f"{topology_label}.summary")
        if sblk_top.get("warm_ttft_p50_ms") is not None:
            recomputed["phase4_warm_ttft_ms"] = float(sblk_top["warm_ttft_p50_ms"])

    checks.append(
        CheckResult(
            name=f"{topology_label}.metric_recomputation_consistency",
            passed=(len(summary_mismatches) == 0 and recomputed["decode_tps"] > 0.0 and failed_stream_requests == 0),
            detail=(
                f"recomputed decode={recomputed['decode_tps']:.2f} t/s, "
                f"p50={recomputed['p50_ms']:.2f} ms, p99={recomputed['p99_ms']:.2f} ms, "
                f"cold_ttft={recomputed['ttft_cold_ms']:.2f} ms"
                + (f"; MISMATCHES: {summary_mismatches[:4]}" if summary_mismatches else " (consistent)")
            ),
            metrics=recomputed,
        )
    )

    # 5. Phase 3 concurrency extraction (when executed at N >= 8)
    p3 = data.get("phase3_concurrency")
    if isinstance(p3, dict) and not p3.get("skipped"):
        p3_failed = int(p3.get("failed_streams") or 0)
        p3_conc = int(p3.get("concurrency") or 0)
        p3_agg = p3.get("aggregate_decode_tps")
        checks.append(
            CheckResult(
                name=f"{topology_label}.phase3_concurrency_health",
                passed=(p3_failed == 0 and p3_agg is not None and float(p3_agg) > 0.0),
                detail=(
                    f"concurrency={p3_conc}, ok_streams={p3.get('ok_streams', 0)}, "
                    f"failed_streams={p3_failed}, aggregate_decode_tps={p3_agg}"
                ),
            )
        )
        if p3_conc >= 8 and p3_agg is not None and float(p3_agg) > 0.0:
            recomputed["np8_tps"] = float(p3_agg)

    # 6. Phase 4 SWA, Prefix Cache & Unlimited max_tokens Protocol Guard
    p4_cell = f"{topology_label}.phase4_swa_cache_protocol"
    p4 = data.get("phase4_guards")
    p4_waiver = waivers.get(p4_cell, "")
    if not isinstance(p4, dict) or p4.get("skipped"):
        p4_passed = False
        p4_detail = "phase4_guards missing or skipped in Tier 2 artifact (required for dev-proxy gate)"
    else:
        sub_checks = p4.get("checks", {}) if isinstance(p4.get("checks"), dict) else {}
        failed_subs = [
            f"{k}({v.get('detail', v.get('error', 'failed'))})"
            for k, v in sub_checks.items()
            if isinstance(v, dict) and not bool(v.get("passed", False))
        ]
        p4_passed = bool(p4.get("passed", False)) and (len(failed_subs) == 0) and (len(sub_checks) > 0)
        p4_detail = (
            f"all {len(sub_checks)} Phase 4 SWA/cache/protocol checks PASS"
            if p4_passed
            else f"Phase 4 guard FAIL: passed={p4.get('passed')}, failed_checks={failed_subs or ['none_recorded']}"
        )
    p4_waived = (not p4_passed) and bool(p4_waiver)
    checks.append(
        CheckResult(
            name=p4_cell,
            passed=(p4_passed or p4_waived),
            waived=p4_waived,
            waiver_reason=p4_waiver,
            detail=p4_detail + (f" [WAIVED: {p4_waiver}]" if p4_waived else ""),
        )
    )

    # 7. OS / VRAM telemetry observer guard
    vram_tel = data.get("os_vram_telemetry")
    if isinstance(vram_tel, dict):
        vram_ok = bool(vram_tel.get("passed", True))
        spill_raw = vram_tel.get("wddm_shared_spill_mib")
        if spill_raw is not None and float(spill_raw) > 0.1 + 1e-9:
            vram_ok = False
        checks.append(
            CheckResult(
                name=f"{topology_label}.os_vram_telemetry",
                passed=vram_ok,
                detail=str(vram_tel.get("detail") or f"passed={vram_ok}, wddm_shared_spill_mib={spill_raw}"),
            )
        )

    # 8. WP-H6 Hardening Sections (Phase 0 Autopilot VRAM Drift + Phase 4A/4B/4C)
    if enforce_hardening or enforce_autopilot_drift:
        checks.extend(
            audit_dev_proxy_hardening_sections(
                data=data,
                topology_label=topology_label,
                waivers=waivers,
                enforce_hardening=enforce_hardening,
                enforce_autopilot_drift=enforce_autopilot_drift,
            )
        )

    return recomputed, checks, data


def parse_tier1_bench_json(path: pathlib.Path, model_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Parse valinor-engine --bench-json (Tier 1) to supply unprofiled step_p50 & H2D BW."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object in Tier 1 bench JSON: {path}")

    summary = doc.get("summary", {}) if isinstance(doc.get("summary"), dict) else {}
    in_h2d = doc.get("in_engine_h2d", {}) if isinstance(doc.get("in_engine_h2d"), dict) else {}
    resolved_wp, auth_weights, wp_err = resolve_weight_profile(doc)

    recomputed_w_dec: Optional[float] = None
    weighted_decode_err: Optional[str] = None
    cats_raw = doc.get("categories")
    if isinstance(cats_raw, list) and cats_raw and auth_weights is not None:
        w_sum = 0.0
        w_acc = 0.0
        cat_weight_mismatches: List[str] = []
        for item in cats_raw:
            if not isinstance(item, dict):
                continue
            cname = str(item.get("category", ""))
            if cname not in auth_weights:
                cat_weight_mismatches.append(f"unexpected category {cname!r} for profile {resolved_wp!r}")
                continue
            aw = float(auth_weights[cname])
            if "weight" in item and abs(float(item["weight"]) - aw) > 1e-6:
                cat_weight_mismatches.append(f"{cname}: weight={float(item['weight']):.4f} != auth={aw:.4f}")
            w_acc += aw * float(item.get("decode_tok_s") or 0.0)
            w_sum += aw
        if cat_weight_mismatches and wp_err is None:
            wp_err = "; ".join(cat_weight_mismatches)
        if w_sum > 0.0:
            recomputed_w_dec = round(w_acc / w_sum, 4)
            rep_w_dec = float(summary.get("weighted_decode_tok_s") or 0.0)
            if rep_w_dec > 0.0 and abs(rep_w_dec - recomputed_w_dec) / max(recomputed_w_dec, 1e-9) > 0.015:
                weighted_decode_err = (
                    f"reported summary.weighted_decode_tok_s={rep_w_dec:.2f} != "
                    f"recomputed({resolved_wp})={recomputed_w_dec:.2f}"
                )

    out: Dict[str, Any] = {
        "source": str(path),
        "architecture": doc.get("architecture", ""),
        "quant_label": str(doc.get("quant_label") or ""),
        "model_name": str(doc.get("model_name") or ""),
        "active_weight_bytes": int(doc.get("active_weight_bytes") or 0),
        "world_size": int(doc.get("world_size") or 1),
        "weight_profile": resolved_wp,
        "weights": dict(auth_weights) if auth_weights is not None else {},
        "weight_profile_error": wp_err,
        "recomputed_weighted_decode_tok_s": recomputed_w_dec,
        "weighted_decode_mismatch_error": weighted_decode_err,
        "bench_wall_ms": float(doc.get("bench_wall_ms") or 0.0),
        "weighted_decode_tok_s": recomputed_w_dec if recomputed_w_dec is not None else float(summary.get("weighted_decode_tok_s") or 0.0),
        "engine_bench_unprofiled_step_p50_ms": float(summary.get("update_p50_ms") or 0.0),
        "update_p99_ms": float(summary.get("update_p99_ms") or 0.0),
        "mean_ttft_ms": float(summary.get("mean_ttft_ms") or 0.0),
        "total_updates": int(summary.get("total_updates") or 0),
        "has_roofline_profile": bool(doc.get("roofline_profile_phases") or doc.get("roofline")),
        "dma_timing_active": int(in_h2d.get("transfers") or 0) > 0,
        "prefill": {},
    }

    if doc.get("calibrated_read_gbps") is not None and float(doc["calibrated_read_gbps"]) > 0.0:
        out["calibrated_read_gbps"] = float(doc["calibrated_read_gbps"])
    if doc.get("calibrated_pcie_h2d_gbps") is not None and float(doc["calibrated_pcie_h2d_gbps"]) > 0.0:
        out["calibrated_pcie_h2d_gbps"] = float(doc["calibrated_pcie_h2d_gbps"])

    h2d_gbps = in_h2d.get("in_engine_h2d_transfer_gbps", doc.get("in_engine_h2d_transfer_gbps"))
    if h2d_gbps is not None and float(h2d_gbps) > 0.0:
        out["in_engine_h2d_transfer_gbps"] = float(h2d_gbps)

    ffn_transfers = int(in_h2d.get("ffn_transfers") or 0)
    fc_transfers = int(in_h2d.get("fc_transfers") or 0)
    ffn_bytes_total = int(in_h2d.get("ffn_bytes") or 0)
    fc_bytes_total = int(in_h2d.get("fc_bytes") or 0)
    steps = fc_transfers if fc_transfers > 0 else out["total_updates"]
    per_layer_bytes = int(model_cfg.get("per_ffn_layer_bytes", 224_280_576))

    if steps > 0 and ffn_transfers > 0:
        out["offloaded_ffn_layers"] = int(round(ffn_transfers / float(steps)))
        out["ffn_h2d_bytes"] = int(round(ffn_bytes_total / float(steps))) if ffn_bytes_total > 0 else (out["offloaded_ffn_layers"] * per_layer_bytes)
    elif steps > 0 and ffn_bytes_total > 0 and per_layer_bytes > 0:
        out["ffn_h2d_bytes"] = int(round(ffn_bytes_total / float(steps)))
        out["offloaded_ffn_layers"] = int(round(out["ffn_h2d_bytes"] / float(per_layer_bytes)))

    if fc_transfers > 0 and fc_bytes_total > 0:
        out["host_drafter_fc_bytes"] = int(round(fc_bytes_total / float(fc_transfers)))
    elif steps > 0 and fc_bytes_total > 0:
        out["host_drafter_fc_bytes"] = int(round(fc_bytes_total / float(steps)))

    if "ffn_h2d_bytes" in out or "host_drafter_fc_bytes" in out:
        out["total_h2d_bytes_incl_fc"] = int(out.get("ffn_h2d_bytes", 0)) + int(out.get("host_drafter_fc_bytes", 0))

    pf_list = doc.get("prefill", [])
    if isinstance(pf_list, list):
        for entry in pf_list:
            if not isinstance(entry, dict):
                continue
            ptok = int(entry.get("prompt_tokens") or 0)
            tps = float(entry.get("prefill_tok_s") or 0.0)
            rec_key, norm_bucket = _depth_to_prefill_key(ptok)
            if tps > 0.0 and rec_key:
                out["prefill"][str(norm_bucket)] = round(tps, 4)
                out[rec_key] = round(tps, 4)

    return out


# ---------------------------------------------------------------------------
# 2. Regression & Target Evaluators (Legacy <= 2%, Self Ratchet, Hard Targets)
# ---------------------------------------------------------------------------

def evaluate_metric_comparison(
    cell_id: str,
    metric_name: str,
    measured: float,
    baseline: float,
    tolerance_pct: float,
    mode_label: str,
    waivers: Dict[str, str],
) -> CheckResult:
    lower_better = metric_name in LOWER_IS_BETTER_METRICS
    if lower_better:
        limit = baseline * (1.0 + tolerance_pct / 100.0)
        passed = measured <= limit + 1e-9
        delta_pct = ((measured - baseline) / baseline) * 100.0 if baseline > 0 else 0.0
        cmp_str = f"{measured:.2f} <= {limit:.2f} (base {baseline:.2f}, {delta_pct:+.2f}%, tol +{tolerance_pct:.1f}%)"
    else:
        limit = baseline * (1.0 - tolerance_pct / 100.0)
        passed = measured >= limit - 1e-9
        delta_pct = ((measured - baseline) / baseline) * 100.0 if baseline > 0 else 0.0
        cmp_str = f"{measured:.2f} >= {limit:.2f} (base {baseline:.2f}, {delta_pct:+.2f}%, tol -{tolerance_pct:.1f}%)"

    waiver_reason = waivers.get(cell_id) or waivers.get(f"{mode_label}:{cell_id}", "")
    waived = (not passed) and bool(waiver_reason)
    return CheckResult(
        name=f"{mode_label}.{cell_id}",
        passed=(passed or waived),
        waived=waived,
        waiver_reason=waiver_reason,
        detail=cmp_str + (f" [WAIVED: {waiver_reason}]" if waived else ""),
        metrics={
            "measured": measured,
            "baseline": baseline,
            "limit": round(limit, 4),
            "delta_pct": round(delta_pct, 2),
        },
    )


# ---------------------------------------------------------------------------
# 3. rocprofv3 Sorted Interval-Union Analyzer + M1B LOW-R2-3 Classifier Fix
# ---------------------------------------------------------------------------

def merge_interval_union_ns(intervals: Sequence[Tuple[int, int]]) -> int:
    """Compute exact sorted interval-union length over possibly overlapping [start, end] spans."""
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return 0
    valid.sort(key=lambda pair: (pair[0], pair[1]))
    total = 0
    cur_s, cur_e = valid[0]
    for s, e in valid[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def classify_rocprof_kernel(kernel_name: str) -> Tuple[str, Optional[str]]:
    """Classify a HIP kernel name into (category, draft_sub_category).

    Explicitly closes M1B Audit R2 LOW-R2-3:
      Matches dflash / dflash2 / dfly / dspine / k_draft BEFORE checking 'flash'
      so speculative drafter kernels (k_dflash2_dyn_conv, k_dflash2_concat_taps,
      k_dflash2_selector_score_lds, k_dflash2_publish_ready,
      k_dflash2_assemble_block_tokens, etc.) are categorized under 'Draft'
      (sub-split into 'DraftCompute' vs 'DraftNonCompute'), NEVER misclassified
      under 'FA2' / 'FlashAttention'.
    """
    low = kernel_name.lower()

    # 1. Draft kernels FIRST (LOW-R2-3: prevent 'dflash2' matching 'flash'!)
    if any(tok in low for tok in ("dflash", "dfly", "dspine", "k_draft_", "draft_")):
        if any(tok in low for tok in ("gemm", "wmma", "swiglu", "qkvg", "fa2", "fattn", "attn", "matmul")):
            return "Draft", "DraftCompute"
        return "Draft", "DraftNonCompute"

    # 2. P2P / Tensor-Parallel AllReduce communication kernels
    if any(
        tok in low
        for tok in (
            "push_peer",
            "tp_add_peer",
            "allreduce",
            "all_reduce",
            "tp_reduce",
            "tp_exchange",
            "peer_signal",
            "bar1_p2p",
            "q8_allreduce",
            "p2p_",
        )
    ):
        return "P2P_AllReduce", None

    # 3. FlashAttention / MLA / QSA sequence-mixing kernels
    if any(tok in low for tok in ("fa2", "fattn", "paged_attention", "flash_attn", "flashattention", "mla_", "qsa_")):
        return "FA2", None

    # 3b. Mamba-2 SSM sequence-mixing compute kernels (M2 analog of FA2; excludes standalone RMSNorms)
    if any(
        tok in low
        for tok in (
            "ssm_scan",
            "mamba2_ssd",
            "ssd_chunk",
            "conv1d_tree",
            "conv1d_prefill",
            "conv1d_commit_tail",
        )
    ):
        return "SSM", None

    # 4. GEMM / WMMA / SwiGLU / QKVG / MoE-Router-GEMM / SplitK compute kernels
    if any(tok in low for tok in ("gemm", "swiglu", "qkvg", "wmma", "splitk", "matmul", "mmvq", "mmq", "moe_router_logits")):
        return "GEMM", None

    # 5. Fused boundary M-turn & QKV prep kernels
    if any(tok in low for tok in ("m_turn", "qkv_prep", "rmsnorm_qkv")):
        return "M_Turn", None

    # 6. Norms, elementwise, sampling, embedding, copies, misc
    return "Norm_Elementwise_Other", None


def analyze_rocprof_csv(
    csv_path: pathlib.Path,
    max_non_compute_pct: float = 15.0,
    waivers: Optional[Dict[str, str]] = None,
    bare_step_ms: Optional[float] = None,
    max_wall_profiled_pct: float = 23.0,
    max_wall_unprofiled_pct: float = 18.5,
    tp_max_wall_profiled_pct: Optional[float] = None,
    tp_max_wall_unprofiled_pct: Optional[float] = None,
    tp_wall_concession_tag: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[CheckResult]]:
    """Parse raw rocprofv3 kernel trace CSV using honest per-agent interval-union math.

    For multi-step GPU runs (>= 1000 dispatches/agent and >= 500 ms contiguous inference span),
    slices the steady-state decode window [10%..95%] to exclude cold prefill / HIP-graph capture
    init and final teardown while preserving every real per-GPU dispatch bubble (NEVER OR-unioning
    staggered GPUs across agents!).

    [CONCESSION G1D-W1, approved 2026-12-30, see CONCESSIONS-AND-WAIVERS.md]:
      - Honest per-agent active non-GEMM/non-FA kernel time: strictly <= 15.0% (`max_non_compute_pct`).
      - Honest per-agent steady-state wall-time (active non-compute + GPU idle bubbles):
        <= 23.0% raw profiled (`max_wall_profiled_pct`), or <= 18.5% unprofiled (`max_wall_unprofiled_pct`)
        when paired with `--rocprof-bare-step-ms` to de-embed hardware AQL timestamping tax.

    [CONCESSION G2-W1, approved 2026-12-31, see CONCESSIONS-AND-WAIVERS.md]:
      - For `--preset cascade3-g2` on multi-GPU 2x TP (`n_agents >= 2`), active non-compute remains
        strictly <= 15.0% while honest per-agent steady-state wall-time permits
        <= 30.0% unprofiled (`tp_max_wall_unprofiled_pct`) / <= 36.0% raw profiled (`tp_max_wall_profiled_pct`).
      - Single-GPU 1x (`n_agents == 1`) and `muse-g1c`/`muse-g1d` remain strictly under G1D-W1 (18.5% / 23.0%).
    """
    waivers = waivers or {}
    by_agent_all: Dict[str, List[Tuple[int, int]]] = {}
    by_agent_compute: Dict[str, List[Tuple[int, int]]] = {}
    by_agent_cats: Dict[str, Dict[str, List[Tuple[int, int]]]] = {}
    by_agent_draft_sub: Dict[str, Dict[str, List[Tuple[int, int]]]] = {}
    by_agent_dfs_starts: Dict[str, List[int]] = {}
    by_agent_embed_starts: Dict[str, List[int]] = {}
    by_agent_vtopk_starts: Dict[str, List[int]] = {}
    kernel_stats: Dict[str, Dict[str, Any]] = {}
    max_scratch_bytes = 0
    total_dispatches = 0

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty rocprofv3 CSV: {csv_path}")
        cols = {c.strip(): c for c in reader.fieldnames}

        def pick_col(candidates: Sequence[str]) -> Optional[str]:
            for cand in candidates:
                for norm, orig in cols.items():
                    if norm.lower() == cand.lower():
                        return orig
            return None

        col_name = pick_col(("Kernel_Name", "KernelName", "Name", "kernel"))
        col_start = pick_col(("Start_Timestamp", "BeginNs", "StartNs", "Start_Time", "start_ns"))
        col_end = pick_col(("End_Timestamp", "EndNs", "End_Time", "end_ns"))
        col_scratch = pick_col(("Scratch_Size", "Private_Segment_Size", "scratch_size", "private_segment_size"))
        col_agent = pick_col(("Agent_Id", "GPU_ID", "Agent", "agent_id"))

        if not col_name or not col_start or not col_end:
            raise ValueError(
                f"rocprofv3 CSV {csv_path} missing required columns (need Kernel_Name, Start_Timestamp, End_Timestamp; got {reader.fieldnames})"
            )

        for row in reader:
            kname = (row.get(col_name) or "").strip()
            if not kname:
                continue
            # Exclude 1-thread eager .hsaco preload stubs (k_*preload*) launched during model load() before benchmark timing begins.
            if "preload" in kname.lower():
                continue
            try:
                s_ns = int(float(row[col_start]))
                e_ns = int(float(row[col_end]))
            except (TypeError, ValueError):
                continue
            if e_ns <= s_ns:
                continue

            agent = (row.get(col_agent) or "Agent 0").strip() if col_agent else "Agent 0"
            if col_scratch and row.get(col_scratch):
                try:
                    scratch_val = int(float(row[col_scratch]))
                    if scratch_val > max_scratch_bytes:
                        max_scratch_bytes = scratch_val
                except ValueError:
                    pass

            cat, draft_sub = classify_rocprof_kernel(kname)
            total_dispatches += 1

            by_agent_all.setdefault(agent, []).append((s_ns, e_ns))
            by_agent_cats.setdefault(agent, {}).setdefault(cat, []).append((s_ns, e_ns))
            if draft_sub:
                by_agent_draft_sub.setdefault(agent, {}).setdefault(draft_sub, []).append((s_ns, e_ns))
            if cat in ("GEMM", "FA2", "SSM") or draft_sub == "DraftCompute":
                by_agent_compute.setdefault(agent, []).append((s_ns, e_ns))
            klow = kname.lower()
            if "dfs_reject_sample" in klow or "k_sample_" in klow:
                by_agent_dfs_starts.setdefault(agent, []).append(s_ns)
            elif "embed_lookup" in klow:
                by_agent_embed_starts.setdefault(agent, []).append(s_ns)
            elif "vtopk_block_pass<false, true>" in klow:
                by_agent_vtopk_starts.setdefault(agent, []).append(s_ns)

            ks = kernel_stats.setdefault(
                kname,
                {"kernel": kname, "category": cat, "draft_sub": draft_sub, "dispatches": 0, "raw_ns": 0},
            )
            ks["dispatches"] += 1
            ks["raw_ns"] += e_ns - s_ns

    # Aggregate strictly per-agent (NEVER cross-GPU OR-union! Staggered GPUs must NEVER cancel
    # each other's real CP fence / idle bubbles — reverted per CAT3-R4-HIGH-2 / CAT5-R4-H2 & G1D-W1).
    total_wall_ns = 0
    total_active_ns = 0
    total_compute_ns = 0
    per_agent_summary: Dict[str, Dict[str, Any]] = {}
    cat_union_ns: Dict[str, int] = {
        "GEMM": 0,
        "FA2": 0,
        "SSM": 0,
        "Draft": 0,
        "M_Turn": 0,
        "P2P_AllReduce": 0,
        "Norm_Elementwise_Other": 0,
    }
    draft_sub_ns: Dict[str, int] = {"DraftCompute": 0, "DraftNonCompute": 0}

    def _clip_intervals(ivs: List[Tuple[int, int]], lo: int, hi: int) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for s_ns, e_ns in ivs:
            cs = s_ns if s_ns > lo else lo
            ce = e_ns if e_ns < hi else hi
            if ce > cs:
                out.append((cs, ce))
        return out

    # Determine unified inference floor & optional steady-state window [10%..95%] across all agents
    # so every agent is sliced on the exact same steady-state wall clock boundaries.
    all_infer_starts: List[int] = []
    for agent in by_agent_all:
        for icat in ("GEMM", "FA2", "SSM"):
            c_ivs = by_agent_cats.get(agent, {}).get(icat, [])
            if c_ivs:
                all_infer_starts.append(min(s for s, _ in c_ivs))
    global_win_floor = (
        min(all_infer_starts)
        if all_infer_starts
        else min(s for ivs in by_agent_all.values() for s, _ in ivs)
    )
    all_post_floor = [
        (s, e)
        for ivs in by_agent_all.values()
        for s, e in ivs
        if e > global_win_floor
    ]
    all_sorted = sorted(all_post_floor, key=lambda x: (x[0], x[1]))
    global_windows: List[Tuple[int, int]] = []
    gw0, gw1 = all_sorted[0]
    for s_ns, e_ns in all_sorted[1:]:
        if s_ns - gw1 > 100_000_000:
            global_windows.append((gw0, gw1))
            gw0, gw1 = s_ns, e_ns
        elif e_ns > gw1:
            gw1 = e_ns
    global_windows.append((gw0, gw1))
    longest_gw0, longest_gw1 = max(global_windows, key=lambda w: w[1] - w[0])
    longest_gspan = longest_gw1 - longest_gw0
    steady_state_sliced = (len(all_post_floor) >= 1000 * max(1, len(by_agent_all)) and longest_gspan >= 500_000_000)
    if steady_state_sliced:
        global_steady_lo = longest_gw0 + int(longest_gspan * 0.10)
        global_steady_hi = longest_gw1 - int(longest_gspan * 0.05)
    else:
        global_steady_lo = global_win_floor
        global_steady_hi = max(e for _, e in all_sorted)

    steady_dispatches = 0
    agent_dfs_counts: List[int] = []
    agent_vtopk_counts: List[int] = []
    agent_embed_counts: List[int] = []

    for agent, intervals in sorted(by_agent_all.items()):
        if steady_state_sliced:
            steady_lo = global_steady_lo
            steady_hi = global_steady_hi
            agent_wall_ns = max(0, steady_hi - steady_lo)
            eff_ivs = _clip_intervals(intervals, steady_lo, steady_hi)
            eff_compute = _clip_intervals(by_agent_compute.get(agent, []), steady_lo, steady_hi)
            steady_dispatches += len(eff_ivs)
            agent_dfs_counts.append(sum(1 for s in by_agent_dfs_starts.get(agent, []) if steady_lo <= s < steady_hi))
            agent_vtopk_counts.append(sum(1 for s in by_agent_vtopk_starts.get(agent, []) if steady_lo <= s < steady_hi))
            agent_embed_counts.append(sum(1 for s in by_agent_embed_starts.get(agent, []) if steady_lo <= s < steady_hi))
        else:
            infer_starts = []
            for icat in ("GEMM", "FA2", "SSM"):
                c_ivs = by_agent_cats.get(agent, {}).get(icat, [])
                if c_ivs:
                    infer_starts.append(min(s for s, _ in c_ivs))
            win_floor = min(infer_starts) if infer_starts else min(s for s, _ in intervals)
            infer_ivs = [(s, e) for s, e in intervals if e > win_floor]
            sorted_iv = sorted(infer_ivs, key=lambda x: (x[0], x[1]))
            windows: List[Tuple[int, int]] = []
            win_start, win_end = sorted_iv[0]
            for s_ns, e_ns in sorted_iv[1:]:
                if s_ns - win_end > 100_000_000:
                    windows.append((win_start, win_end))
                    win_start, win_end = s_ns, e_ns
                elif e_ns > win_end:
                    win_end = e_ns
            windows.append((win_start, win_end))
            steady_lo = win_floor
            steady_hi = max(e for _, e in sorted_iv)
            agent_wall_ns = sum(max(0, w1 - w0) for w0, w1 in windows)
            eff_ivs = infer_ivs
            eff_compute = [(s, e) for s, e in by_agent_compute.get(agent, []) if e > win_floor]
            steady_dispatches += len(eff_ivs)
            agent_dfs_counts.append(sum(1 for s in by_agent_dfs_starts.get(agent, []) if s >= win_floor))
            agent_vtopk_counts.append(sum(1 for s in by_agent_vtopk_starts.get(agent, []) if s >= win_floor))
            agent_embed_counts.append(sum(1 for s in by_agent_embed_starts.get(agent, []) if s >= win_floor))

        agent_active_ns = merge_interval_union_ns(eff_ivs)
        agent_compute_ns = merge_interval_union_ns(eff_compute)
        agent_idle_ns = max(0, agent_wall_ns - agent_active_ns)
        agent_nc_active_ns = max(0, agent_active_ns - agent_compute_ns)
        per_agent_summary[agent] = {
            "wall_span_ms": round(agent_wall_ns / 1e6, 3),
            "active_union_ms": round(agent_active_ns / 1e6, 3),
            "compute_union_ms": round(agent_compute_ns / 1e6, 3),
            "idle_bubble_ms": round(agent_idle_ns / 1e6, 3),
            "non_gemm_non_fa_pct": round((agent_nc_active_ns / agent_active_ns * 100.0) if agent_active_ns > 0 else 0.0, 2),
            "idle_bubble_pct": round((agent_idle_ns / agent_wall_ns * 100.0) if agent_wall_ns > 0 else 0.0, 2),
            "raw_profiled_wall_pct": round(
                ((agent_nc_active_ns + agent_idle_ns) / agent_wall_ns * 100.0) if agent_wall_ns > 0 else 0.0, 2
            ),
        }

        total_wall_ns += agent_wall_ns
        total_active_ns += agent_active_ns
        total_compute_ns += agent_compute_ns
        for cat_name in cat_union_ns:
            c_raw = by_agent_cats.get(agent, {}).get(cat_name, [])
            c_eff = _clip_intervals(c_raw, steady_lo, steady_hi) if steady_state_sliced else [
                (s, e) for s, e in c_raw if e > steady_lo
            ]
            cat_union_ns[cat_name] += merge_interval_union_ns(c_eff)
        for dsub in draft_sub_ns:
            d_raw = by_agent_draft_sub.get(agent, {}).get(dsub, [])
            d_eff = _clip_intervals(d_raw, steady_lo, steady_hi) if steady_state_sliced else [
                (s, e) for s, e in d_raw if e > steady_lo
            ]
            draft_sub_ns[dsub] += merge_interval_union_ns(d_eff)

    # Honest per-agent mean/sum accounting across all participating GPUs (identical semantics for 1x & 2x!)
    n_agents = max(1, len(by_agent_all))
    idle_ns = max(0, total_wall_ns - total_active_ns)
    non_compute_active_ns = max(0, total_active_ns - total_compute_ns)
    non_compute_active_pct = (non_compute_active_ns / total_active_ns * 100.0) if total_active_ns > 0 else 0.0
    raw_profiled_wall_pct = (
        ((non_compute_active_ns + idle_ns) / total_wall_ns * 100.0) if total_wall_ns > 0 else 0.0
    )
    idle_pct = (idle_ns / total_wall_ns * 100.0) if total_wall_ns > 0 else 0.0

    # Prefer exact 1/step markers (k_gpu_dfs_reject_sample on Rank 0 or k_vtopk_block_pass<false, true>
    # on every rank) over k_embed_lookup (which fires twice per speculative step: target + drafter!).
    max_dfs = max(agent_dfs_counts) if agent_dfs_counts else 0
    valid_vtopk = [c for c in agent_vtopk_counts if c >= 4]
    valid_embed = [c for c in agent_embed_counts if c >= 4]
    if max_dfs >= 4:
        steps_per_agent = max_dfs
    elif len(valid_vtopk) == n_agents:
        steps_per_agent = int(round(sum(valid_vtopk) / len(valid_vtopk)))
    elif len(valid_embed) == n_agents:
        steps_per_agent = int(round(sum(valid_embed) / len(valid_embed)))
    else:
        steps_per_agent = 0
    profiled_step_ms = (total_wall_ns / n_agents / 1e6) / steps_per_agent if steps_per_agent >= 4 else None
    active_step_ms = (total_active_ns / n_agents / 1e6) / steps_per_agent if steps_per_agent >= 4 else None
    non_compute_active_step_ms = (
        (non_compute_active_ns / n_agents / 1e6) / steps_per_agent if steps_per_agent >= 4 else None
    )
    dispatches_per_step = (steady_dispatches / (n_agents * steps_per_agent)) if steps_per_agent >= 4 else None

    unprofiled_wall_pct: Optional[float] = None
    profiler_tax_ms: Optional[float] = None
    profiler_tax_us_per_dispatch: Optional[float] = None
    true_unprofiled_idle_ms: Optional[float] = None
    true_unprofiled_idle_pct: Optional[float] = None
    bare_step_rejected_reason: Optional[str] = None

    if bare_step_ms is not None and bare_step_ms > 0.0:
        if steps_per_agent < 4 or active_step_ms is None or profiled_step_ms is None or non_compute_active_step_ms is None:
            bare_step_rejected_reason = f"insufficient steady steps detected ({steps_per_agent} < 4)"
        elif bare_step_ms < active_step_ms * 0.90:
            bare_step_rejected_reason = (
                f"bare_step_ms={bare_step_ms:.3f} < 0.90 * active_step_ms={active_step_ms:.3f} (unphysical)"
            )
        else:
            eff_bare_ms = max(float(bare_step_ms), active_step_ms)
            profiler_tax_ms = max(0.0, profiled_step_ms - eff_bare_ms)
            if dispatches_per_step and dispatches_per_step > 0.0:
                profiler_tax_us_per_dispatch = (profiler_tax_ms * 1000.0) / dispatches_per_step
            true_unprofiled_idle_ms = max(0.0, eff_bare_ms - active_step_ms)
            true_unprofiled_idle_pct = (true_unprofiled_idle_ms / eff_bare_ms) * 100.0
            unprofiled_wall_pct = ((non_compute_active_step_ms + true_unprofiled_idle_ms) / eff_bare_ms) * 100.0

    use_tp_wall_limits = (
        n_agents >= 2
        and (tp_max_wall_unprofiled_pct is not None or tp_max_wall_profiled_pct is not None)
    )
    eff_max_wall_unprofiled = (
        float(tp_max_wall_unprofiled_pct)
        if (use_tp_wall_limits and tp_max_wall_unprofiled_pct is not None)
        else float(max_wall_unprofiled_pct)
    )
    eff_max_wall_profiled = (
        float(tp_max_wall_profiled_pct)
        if (use_tp_wall_limits and tp_max_wall_profiled_pct is not None)
        else float(max_wall_profiled_pct)
    )
    non_compute_wall_pct = unprofiled_wall_pct if unprofiled_wall_pct is not None else raw_profiled_wall_pct
    wall_limit_pct = eff_max_wall_unprofiled if unprofiled_wall_pct is not None else eff_max_wall_profiled

    summary: Dict[str, Any] = {
        "source": str(csv_path),
        "agents": sorted(by_agent_all.keys()),
        "aggregation_mode": "honest_per_agent",
        "per_agent": per_agent_summary,
        "dispatches": total_dispatches,
        "steady_state_sliced": steady_state_sliced,
        "steady_dispatches": steady_dispatches,
        "steady_steps_per_agent": steps_per_agent,
        "max_scratch_size_bytes": max_scratch_bytes,
        "wall_span_ms": round(total_wall_ns / 1e6, 3),
        "active_union_ms": round(total_active_ns / 1e6, 3),
        "compute_union_ms": round(total_compute_ns / 1e6, 3),
        "non_gemm_non_fa_active_ms": round(non_compute_active_ns / 1e6, 3),
        "non_gemm_non_fa_pct": round(non_compute_active_pct, 2),
        "non_gemm_non_fa_wall_pct": round(non_compute_wall_pct, 2),
        "raw_profiled_wall_pct": round(raw_profiled_wall_pct, 2),
        "unprofiled_wall_pct": round(unprofiled_wall_pct, 2) if unprofiled_wall_pct is not None else None,
        "wall_limit_pct": round(wall_limit_pct, 2),
        "wall_limit_scope": "tp_multi_gpu" if use_tp_wall_limits else "default_1x_or_dense",
        "profiled_step_ms": round(profiled_step_ms, 3) if profiled_step_ms is not None else None,
        "active_step_ms": round(active_step_ms, 3) if active_step_ms is not None else None,
        "bare_step_ms": round(float(bare_step_ms), 3) if bare_step_ms is not None else None,
        "profiler_tax_ms_per_step": round(profiler_tax_ms, 3) if profiler_tax_ms is not None else None,
        "profiler_tax_us_per_dispatch": (
            round(profiler_tax_us_per_dispatch, 3) if profiler_tax_us_per_dispatch is not None else None
        ),
        "true_unprofiled_idle_ms_per_step": (
            round(true_unprofiled_idle_ms, 3) if true_unprofiled_idle_ms is not None else None
        ),
        "true_unprofiled_idle_pct": (
            round(true_unprofiled_idle_pct, 2) if true_unprofiled_idle_pct is not None else None
        ),
        "bare_step_rejected_reason": bare_step_rejected_reason,
        "idle_bubble_ms": round(idle_ns / 1e6, 3),
        "idle_bubble_pct": round(idle_pct, 2),
        "categories_ms": {
            **{k: round(v / 1e6, 3) for k, v in cat_union_ns.items()},
            "DraftCompute": round(draft_sub_ns["DraftCompute"] / 1e6, 3),
            "DraftNonCompute": round(draft_sub_ns["DraftNonCompute"] / 1e6, 3),
            "IdleBubble": round(idle_ns / 1e6, 3),
        },
        "top_kernels": sorted(kernel_stats.values(), key=lambda x: x["raw_ns"], reverse=True)[:15],
    }

    label = f"rocprof_csv[{csv_path.name}]"
    act_cell = f"{label}.non_gemm_non_fa_pct"
    act_passed = total_dispatches > 0 and non_compute_active_pct <= max_non_compute_pct + 1e-9
    act_waiver = waivers.get(act_cell, "")
    act_waived = (not act_passed) and bool(act_waiver)

    wall_cell = f"{label}.non_gemm_non_fa_wall_pct"
    wall_passed = (
        total_dispatches > 0
        and bare_step_rejected_reason is None
        and non_compute_wall_pct <= wall_limit_pct + 1e-9
    )
    wall_waiver = waivers.get(wall_cell, "")
    wall_waived = (not wall_passed) and bool(wall_waiver)
    if use_tp_wall_limits and tp_wall_concession_tag:
        concession_tag = tp_wall_concession_tag
    else:
        concession_tag = " [CONCESSION G1D-W1, approved 2026-12-30, see CONCESSIONS-AND-WAIVERS.md]"

    if unprofiled_wall_pct is not None:
        wall_detail = (
            f"non_gemm_non_fa_wall={unprofiled_wall_pct:.2f}% unprofiled per-agent "
            f"(active={non_compute_active_pct:.2f}%, true_idle={true_unprofiled_idle_ms:.3f} ms / "
            f"{max(float(bare_step_ms), active_step_ms):.3f} ms [{true_unprofiled_idle_pct:.2f}%], "
            f"raw_profiled={raw_profiled_wall_pct:.2f}% with rocprofv3_tax={profiler_tax_ms:.3f} ms/step "
            f"[{profiler_tax_us_per_dispatch or 0.0:.2f} us/dispatch], limit <= {wall_limit_pct:.1f}%)"
            + concession_tag
            + (f" [WAIVED: {wall_waiver}]" if wall_waived else "")
        )
    else:
        wall_detail = (
            f"non_gemm_non_fa_wall={non_compute_wall_pct:.2f}% raw profiled per-agent "
            f"(active={non_compute_active_pct:.2f}%, idle_bubble={summary['idle_bubble_ms']:.3f} ms / "
            f"{summary['wall_span_ms']:.3f} ms [{idle_pct:.2f}%]"
            + (f", bare_step_rejected={bare_step_rejected_reason}" if bare_step_rejected_reason else "")
            + f", limit <= {wall_limit_pct:.1f}%)"
            + concession_tag
            + (f" [WAIVED: {wall_waiver}]" if wall_waived else "")
        )

    checks = [
        CheckResult(
            name=act_cell,
            passed=(act_passed or act_waived),
            waived=act_waived,
            waiver_reason=act_waiver,
            detail=(
                f"non_gemm_non_fa={non_compute_active_pct:.2f}% active "
                f"(wall_incl_idle={non_compute_wall_pct:.2f}%, Draft={summary['categories_ms']['Draft']:.3f} ms "
                f"[compute={summary['categories_ms']['DraftCompute']:.3f}, non_compute={summary['categories_ms']['DraftNonCompute']:.3f}], "
                f"limit <= {max_non_compute_pct:.1f}%)"
                + (f" [WAIVED: {act_waiver}]" if act_waived else "")
            ),
            metrics=summary,
        ),
        CheckResult(
            name=wall_cell,
            passed=(wall_passed or wall_waived),
            waived=wall_waived,
            waiver_reason=wall_waiver,
            detail=wall_detail,
            metrics=summary,
        ),
        CheckResult(
            name=f"{label}.max_scratch_size_bytes",
            passed=(max_scratch_bytes == 0),
            detail=f"max_scratch_size_bytes={max_scratch_bytes} (required 0)",
        ),
    ]
    return summary, checks


def _reclassify_legacy_dflash_in_phase(phase_blk: Dict[str, Any]) -> Dict[str, Any]:
    """Audit pre-summarized rocprofv3 JSON phase and fix any LOW-R2-3 dflash2->FA misclassification."""
    active_ms = float(phase_blk.get("active_union_ms", 0.0))
    wall_ms = float(phase_blk.get("wall_span_ms", 0.0))
    idle_ms = float(phase_blk.get("gpu_idle_bubble_ms", max(0.0, wall_ms - active_ms)))
    non_compute_ms = float(phase_blk.get("non_gemm_non_fa_active_ms", 0.0))
    non_compute_pct = float(phase_blk.get("non_gemm_non_fa_pct", 0.0))

    reclassified_draft_non_compute_ms = 0.0
    reclassified_draft_compute_ms = 0.0
    reclassified_kernels: List[str] = []

    for tk in phase_blk.get("top_kernels", []):
        if not isinstance(tk, dict):
            continue
        kname = str(tk.get("kernel", ""))
        orig_cat = str(tk.get("category", ""))
        true_cat, draft_sub = classify_rocprof_kernel(kname)
        if true_cat == "Draft" and orig_cat.lower() in ("flashattention", "fa2", "gemm"):
            ms = float(tk.get("union_ms", 0.0))
            if draft_sub == "DraftCompute":
                reclassified_draft_compute_ms += ms
            else:
                reclassified_draft_non_compute_ms += ms
            reclassified_kernels.append(f"{kname.split('::')[-1]}({ms:.3f}ms)")

    adjusted_non_compute_ms = non_compute_ms + reclassified_draft_non_compute_ms
    adjusted_non_compute_pct = (
        (adjusted_non_compute_ms / active_ms * 100.0) if active_ms > 0.0 else non_compute_pct
    )
    if phase_blk.get("unprofiled_wall_pct") is not None and reclassified_draft_non_compute_ms == 0.0:
        adjusted_wall_pct = float(phase_blk["unprofiled_wall_pct"])
    elif wall_ms > 0.0:
        adjusted_wall_pct = (adjusted_non_compute_ms + idle_ms) / wall_ms * 100.0
    else:
        adjusted_wall_pct = float(phase_blk.get("non_gemm_non_fa_wall_pct", 0.0))

    return {
        "active_union_ms": active_ms,
        "wall_span_ms": wall_ms,
        "idle_bubble_ms": idle_ms,
        "has_wall_timing": (
            wall_ms > 0.0
            or "non_gemm_non_fa_wall_pct" in phase_blk
            or phase_blk.get("unprofiled_wall_pct") is not None
            or phase_blk.get("raw_profiled_wall_pct") is not None
        ),
        "is_unprofiled_wall": phase_blk.get("unprofiled_wall_pct") is not None,
        "is_raw_profiled_wall": (
            phase_blk.get("raw_profiled_wall_pct") is not None and phase_blk.get("unprofiled_wall_pct") is None
        ),
        "orig_non_gemm_non_fa_pct": non_compute_pct,
        "adjusted_non_gemm_non_fa_ms": round(adjusted_non_compute_ms, 3),
        "adjusted_non_gemm_non_fa_pct": round(adjusted_non_compute_pct, 2),
        "adjusted_non_gemm_non_fa_wall_pct": round(adjusted_wall_pct, 2),
        "low_r2_3_reclassified_draft_non_compute_ms": round(reclassified_draft_non_compute_ms, 3),
        "low_r2_3_reclassified_draft_compute_ms": round(reclassified_draft_compute_ms, 3),
        "low_r2_3_reclassified_kernels": reclassified_kernels,
    }


def _is_multi_gpu_rocprof_topology(topo_key: str, tdata: Dict[str, Any], phase_blk: Dict[str, Any]) -> bool:
    for blk in (phase_blk, tdata):
        if not isinstance(blk, dict):
            continue
        agents = blk.get("agents")
        if isinstance(agents, list) and len(agents) >= 2:
            return True
        per_agent = blk.get("per_agent")
        if isinstance(per_agent, dict) and len(per_agent) >= 2:
            return True
    tk = topo_key.lower()
    return bool(re.search(r"(?:^|[_-])([2-9]x|tp[2-9]|tp_[2-9]|multi_gpu)(?:$|[_-])", tk))


def audit_rocprof_json(
    json_path: pathlib.Path,
    max_non_compute_pct: float = 15.0,
    topology_filter: Optional[str] = None,
    waivers: Optional[Dict[str, str]] = None,
    max_wall_profiled_pct: Optional[float] = None,
    max_wall_unprofiled_pct: Optional[float] = None,
    tp_max_wall_profiled_pct: Optional[float] = None,
    tp_max_wall_unprofiled_pct: Optional[float] = None,
    tp_wall_concession_tag: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[CheckResult]]:
    """Audit pre-summarized rocprofv3 JSON (matching m1b_rocprofv3_summary.json schema)."""
    waivers = waivers or {}
    data = json.loads(json_path.read_text(encoding="utf-8"))
    checks: List[CheckResult] = []
    out: Dict[str, Any] = {"source": str(json_path), "topologies": {}}

    breakdowns = data.get("rocprofv3_breakdowns")
    if not isinstance(breakdowns, dict):
        # Support flat single-topology rocprofv3 summary JSON too
        breakdowns = {"default": data}

    for topo_key, tdata in breakdowns.items():
        if not isinstance(tdata, dict):
            continue
        if topology_filter and topology_filter != "all" and topo_key != topology_filter:
            continue

        max_scratch = int(tdata.get("max_scratch_size_bytes", 0))
        checks.append(
            CheckResult(
                name=f"rocprof[{topo_key}].max_scratch_size_bytes",
                passed=(max_scratch == 0),
                detail=f"max_scratch_size_bytes={max_scratch} (required 0)",
            )
        )

        # Find combined_bench (or aggregated.combined_bench for 2x TP)
        phase_blk: Optional[Dict[str, Any]] = None
        if isinstance(tdata.get("combined_bench"), dict):
            phase_blk = tdata["combined_bench"]
        elif isinstance(tdata.get("aggregated"), dict) and isinstance(tdata["aggregated"].get("combined_bench"), dict):
            phase_blk = tdata["aggregated"]["combined_bench"]
        elif "non_gemm_non_fa_pct" in tdata:
            phase_blk = tdata

        if phase_blk is not None:
            adj = _reclassify_legacy_dflash_in_phase(phase_blk)
            out["topologies"][topo_key] = {
                "max_scratch_size_bytes": max_scratch,
                **adj,
            }
            pct = adj["adjusted_non_gemm_non_fa_pct"]
            cell_name = f"rocprof[{topo_key}].non_gemm_non_fa_pct"
            passed = pct <= max_non_compute_pct + 1e-9
            w_reason = waivers.get(cell_name, "")
            waived = (not passed) and bool(w_reason)
            note = ""
            if adj["low_r2_3_reclassified_kernels"]:
                note = (
                    f"; LOW-R2-3 reclassified {len(adj['low_r2_3_reclassified_kernels'])} Draft kernels "
                    f"(+{adj['low_r2_3_reclassified_draft_non_compute_ms']:.3f} ms -> {pct:.2f}% vs raw {adj['orig_non_gemm_non_fa_pct']:.2f}%)"
                )
            checks.append(
                CheckResult(
                    name=cell_name,
                    passed=(passed or waived),
                    waived=waived,
                    waiver_reason=w_reason,
                    detail=(
                        f"non_gemm_non_fa={pct:.2f}% active (wall={adj['adjusted_non_gemm_non_fa_wall_pct']:.2f}%, "
                        f"limit <= {max_non_compute_pct:.1f}%){note}"
                        + (f" [WAIVED: {w_reason}]" if waived else "")
                    ),
                    metrics=adj,
                )
            )
            if adj.get("has_wall_timing", False):
                wall_pct = adj["adjusted_non_gemm_non_fa_wall_pct"]
                wall_cell = f"rocprof[{topo_key}].non_gemm_non_fa_wall_pct"
                wall_limit = max_non_compute_pct
                wall_concession = ""
                is_tp_topo = _is_multi_gpu_rocprof_topology(topo_key, tdata, phase_blk)
                if is_tp_topo and (tp_max_wall_unprofiled_pct is not None or tp_max_wall_profiled_pct is not None):
                    if adj.get("is_raw_profiled_wall") and tp_max_wall_profiled_pct is not None:
                        wall_limit = float(tp_max_wall_profiled_pct)
                    elif tp_max_wall_unprofiled_pct is not None:
                        wall_limit = float(tp_max_wall_unprofiled_pct)
                    else:
                        wall_limit = float(tp_max_wall_profiled_pct)
                    wall_concession = tp_wall_concession_tag or ""
                elif (not is_tp_topo) and (tp_max_wall_unprofiled_pct is not None or tp_max_wall_profiled_pct is not None):
                    if adj.get("is_unprofiled_wall") and max_wall_unprofiled_pct is not None:
                        wall_limit = float(max_wall_unprofiled_pct)
                        wall_concession = " [CONCESSION G1D-W1, approved 2026-12-30, see CONCESSIONS-AND-WAIVERS.md]"
                    elif adj.get("is_raw_profiled_wall") and max_wall_profiled_pct is not None:
                        wall_limit = float(max_wall_profiled_pct)
                        wall_concession = " [CONCESSION G1D-W1, approved 2026-12-30, see CONCESSIONS-AND-WAIVERS.md]"
                wall_passed = wall_pct <= wall_limit + 1e-9
                wall_waiver = waivers.get(wall_cell, "")
                wall_waived = (not wall_passed) and bool(wall_waiver)
                idle_pct = (adj["idle_bubble_ms"] / adj["wall_span_ms"] * 100.0) if adj["wall_span_ms"] > 0.0 else 0.0
                checks.append(
                    CheckResult(
                        name=wall_cell,
                        passed=(wall_passed or wall_waived),
                        waived=wall_waived,
                        waiver_reason=wall_waiver,
                        detail=(
                            f"non_gemm_non_fa_wall={wall_pct:.2f}% "
                            f"(active={pct:.2f}%, idle_bubble={adj['idle_bubble_ms']:.3f} ms / "
                            f"{adj['wall_span_ms']:.3f} ms [{idle_pct:.2f}%], "
                            f"limit <= {wall_limit:.1f}%){note}"
                            + wall_concession
                            + (f" [WAIVED: {wall_waiver}]" if wall_waived else "")
                        ),
                        metrics={**adj, "wall_limit_pct": round(wall_limit, 2)},
                    )
                )

    return out, checks


# ---------------------------------------------------------------------------
# 4. Windows 16 GiB DENSE_HOST_STREAM PerfMon & Honest Dual-Ceiling Roofline
# ---------------------------------------------------------------------------

def audit_win_perfmon_and_roofline(
    perfmon_path: pathlib.Path,
    win_bb_metrics: Optional[Dict[str, Any]],
    model_cfg: Dict[str, Any],
    hw_win_cfg: Dict[str, Any],
    max_offloaded_layers: int = 7,
    waivers: Optional[Dict[str, str]] = None,
    hw_win_explicit_keys: Optional[Set[str]] = None,
    tier1_win: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[CheckResult]]:
    """Verify WDDM 0 MiB spill, DXGI LocalBudget, offloaded layer cap & dual-ceiling roofline."""
    waivers = waivers or {}
    explicit_keys = hw_win_explicit_keys or set()
    data = json.loads(perfmon_path.read_text(encoding="utf-8"))
    checks: List[CheckResult] = []

    # Consistency check if both win_bb_metrics and perfmon.betterbench_metrics exist
    if win_bb_metrics and isinstance(data.get("betterbench_metrics"), dict):
        mismatches: List[str] = []
        _compare_summary_block(data["betterbench_metrics"], win_bb_metrics, mismatches, "win_perfmon.betterbench_metrics")
        checks.append(
            CheckResult(
                name="win_1x.perfmon_bb_consistency",
                passed=(len(mismatches) == 0),
                detail="PerfMon summary matches recomputed BetterBench JSON" if not mismatches else f"MISMATCHES: {mismatches}",
            )
        )

    # 4a. WDDM Shared Spill & DXGI LocalBudget
    spill_blk = data.get("perfmon_vram_audit", {}).get("wddm_shared_spill_proof", {})
    if not spill_blk and "wddm_shared_spill_mib" in data:
        spill_blk = data

    spill_mib = float(
        spill_blk.get(
            "wddm_vram_to_shared_spill_mib",
            spill_blk.get("wddm_shared_spill_mib", -1.0),
        )
    )
    peak_local_mib = float(
        spill_blk.get(
            "valinor_proc_peak_local_mib",
            spill_blk.get("peak_local_usage_mib", spill_blk.get("valinor_proc_peak_dedicated_mib", 0.0)),
        )
    )
    dxgi_budget_mib = float(
        spill_blk.get(
            "dxgi_local_budget_mib",
            data.get("hardware", {}).get("dxgi_local_budget_mib", 0.0),
        )
    )

    checks.append(
        CheckResult(
            name="win_1x.wddm_shared_spill",
            passed=(0.0 <= spill_mib <= 0.1),
            detail=f"wddm_shared_spill_mib={spill_mib:.3f} MiB (required <= 0.1 MiB)",
        )
    )
    checks.append(
        CheckResult(
            name="win_1x.dxgi_local_budget",
            passed=(peak_local_mib > 0.0 and dxgi_budget_mib > 0.0 and peak_local_mib < dxgi_budget_mib),
            detail=(
                f"peak_local_usage={peak_local_mib:.2f} MiB < dxgi_local_budget={dxgi_budget_mib:.2f} MiB "
                f"(headroom={dxgi_budget_mib - peak_local_mib:.2f} MiB)"
            ),
        )
    )

    # 4b. Offloaded FFN layer count
    auto_blk = data.get("autopilot_config", {})
    dma_blk = data.get("pcie_gen5_dma_floor_analysis", {})
    offloaded_layers = int(
        auto_blk.get(
            "overflow_ffn_layers",
            dma_blk.get("overflow_ffn_layers", data.get("offloaded_ffn_layers", 999)),
        )
    )
    layer_cell = "win_1x.offloaded_ffn_layers"
    layers_ok = offloaded_layers <= max_offloaded_layers
    w_reason = waivers.get(layer_cell, "")
    layers_waived = (not layers_ok) and bool(w_reason)
    checks.append(
        CheckResult(
            name=layer_cell,
            passed=(layers_ok or layers_waived),
            waived=layers_waived,
            waiver_reason=w_reason,
            detail=(
                f"offloaded_ffn_layers={offloaded_layers} <= {max_offloaded_layers}"
                + (f" [WAIVED: {w_reason}]" if layers_waived else "")
            ),
        )
    )

    # 4c. Honest Dual-Ceiling Physical Roofline Accounting (PCIe H2D vs VRAM READ)
    hw_blk = data.get("hardware", {}) if isinstance(data.get("hardware"), dict) else {}
    hw_cal_blk = data.get("hw_cal", {}) if isinstance(data.get("hw_cal"), dict) else {}
    raw_meas = (
        hw_cal_blk.get("raw_live_measurements", {})
        if isinstance(hw_cal_blk.get("raw_live_measurements"), dict)
        else {}
    )

    # Separate read-only 512 MiB benchmark vs D2D copy benchmark (NEVER substitute copy BW for read BW!)
    raw_read_blk = (
        raw_meas.get("read_only_512_mib", {})
        if isinstance(raw_meas.get("read_only_512_mib"), dict)
        else {}
    )
    read_only_512_mib_raw = (
        hw_blk.get("read_only_512_mib_gbps")
        if hw_blk.get("read_only_512_mib_gbps") is not None
        else (
            hw_cal_blk.get("read_only_512_mib_gbps")
            if hw_cal_blk.get("read_only_512_mib_gbps") is not None
            else raw_read_blk.get(
                "read_only_512_mib_gbps",
                raw_read_blk.get("median_read_gbps", raw_read_blk.get("median_gbps")),
            )
        )
    )
    read_only_512_mib = float(read_only_512_mib_raw) if read_only_512_mib_raw is not None else None

    raw_copy_blk = (
        raw_meas.get("d2d_copy_512_mib", {})
        if isinstance(raw_meas.get("d2d_copy_512_mib"), dict)
        else {}
    )
    d2d_copy_512_mib_raw = (
        hw_blk.get("d2d_copy_512_mib_gbps")
        if hw_blk.get("d2d_copy_512_mib_gbps") is not None
        else (
            hw_cal_blk.get("d2d_copy_512_mib_gbps")
            if hw_cal_blk.get("d2d_copy_512_mib_gbps") is not None
            else (
                hw_cal_blk.get("calibrated_sustained_copy_gbps_512m")
                if hw_cal_blk.get("calibrated_sustained_copy_gbps_512m") is not None
                else (
                    raw_copy_blk.get("median_effective_copy_gbps")
                    if raw_copy_blk.get("median_effective_copy_gbps") is not None
                    else dma_blk.get("measured_vram_sustained_copy_gb_s")
                )
            )
        )
    )
    d2d_copy_512_mib = float(d2d_copy_512_mib_raw) if d2d_copy_512_mib_raw is not None else None

    claimed_read_raw = (
        hw_blk.get("calibrated_sustained_read_gbps")
        if hw_blk.get("calibrated_sustained_read_gbps") is not None
        else hw_cal_blk.get("calibrated_sustained_read_gbps")
    )
    claimed_read_gbps = float(claimed_read_raw) if claimed_read_raw is not None else None

    cal_integrity_ok = True
    cal_integrity_detail = ""
    if read_only_512_mib is not None and read_only_512_mib <= 0.0:
        cal_integrity_ok = False
        cal_integrity_detail = f"invalid non-positive read_only_512_mib_gbps={read_only_512_mib}"
    elif d2d_copy_512_mib is not None and read_only_512_mib is None:
        if claimed_read_gbps is None:
            cal_integrity_ok = False
            cal_integrity_detail = (
                f"d2d_copy_512_mib_gbps={d2d_copy_512_mib:.2f} reported without separate "
                f"read_only_512_mib_gbps or calibrated_sustained_read_gbps (copy-BW fallback prohibited)"
            )
        elif abs(claimed_read_gbps - d2d_copy_512_mib) / max(abs(d2d_copy_512_mib), 1e-9) <= 0.001:
            cal_integrity_ok = False
            cal_integrity_detail = (
                f"D2D-copy denominator substitution detected: calibrated_sustained_read_gbps="
                f"{claimed_read_gbps:.2f} matches d2d_copy_512_mib_gbps={d2d_copy_512_mib:.2f} "
                f"within 0.1% without separate read_only_512_mib_gbps benchmark"
            )
    elif (
        read_only_512_mib is not None
        and claimed_read_gbps is not None
        and abs(claimed_read_gbps - read_only_512_mib) / max(abs(read_only_512_mib), 1e-9) > 0.01
    ):
        cal_integrity_ok = False
        cal_integrity_detail = (
            f"calibrated_sustained_read_gbps={claimed_read_gbps:.2f} contradicts "
            f"read_only_512_mib_gbps={read_only_512_mib:.2f}"
        )

    if not cal_integrity_ok:
        checks.append(
            CheckResult(
                name="win_1x.vram_read_calibration_integrity",
                passed=False,
                detail=cal_integrity_detail,
            )
        )
    elif read_only_512_mib is not None:
        checks.append(
            CheckResult(
                name="win_1x.vram_read_calibration_integrity",
                passed=True,
                detail=(
                    f"separate read_only_512_mib_gbps={read_only_512_mib:.2f} GB/s verified"
                    + (f" (d2d_copy_512_mib={d2d_copy_512_mib:.2f} GB/s)" if d2d_copy_512_mib is not None else "")
                ),
            )
        )

    # CLI --hw-cal-win ALWAYS takes precedence over values embedded in perfmon JSON
    hw_pcie_dict = hw_blk.get("pcie_gen5_h2d_dma_measured_gb_s", {})
    if "pcie_h2d_gbps" in explicit_keys:
        cal_pcie_gbps = float(hw_win_cfg["pcie_h2d_gbps"])
        pcie_cal_source = "cli(--hw-cal-win)"
    else:
        cal_pcie_gbps = float(
            dma_blk.get(
                "measured_pcie_h2d_gb_s",
                hw_pcie_dict.get("224_3_mib_layer_sized", hw_win_cfg.get("pcie_h2d_gbps", 52.57))
                if isinstance(hw_pcie_dict, dict)
                else hw_win_cfg.get("pcie_h2d_gbps", 52.57),
            )
        )
        pcie_cal_source = "artifact"

    if "sustained_read_gbps" in explicit_keys:
        cal_vram_gbps = float(hw_win_cfg["sustained_read_gbps"])
        vram_cal_source = "cli(--hw-cal-win)"
    elif read_only_512_mib is not None and cal_integrity_ok:
        cal_vram_gbps = read_only_512_mib
        vram_cal_source = "artifact(read_only_512_mib_gbps)"
    elif claimed_read_gbps is not None and cal_integrity_ok:
        cal_vram_gbps = claimed_read_gbps
        vram_cal_source = "artifact(calibrated_sustained_read_gbps)"
    else:
        cal_vram_gbps = float(hw_win_cfg.get("sustained_read_gbps", 615.86))
        vram_cal_source = "preset_default"

    # Honest Total H2D byte accounting: include host_drafter_fc_bytes whenever host_drafter_fc is active!
    per_layer_bytes = int(model_cfg.get("per_ffn_layer_bytes", 224_280_576))
    ffn_h2d_bytes = int(dma_blk.get("overflow_ffn_bytes", offloaded_layers * per_layer_bytes))
    fc_h2d_bytes = int(dma_blk.get("host_drafter_fc_bytes", 0))
    host_drafter_fc_active = bool(
        auto_blk.get("host_drafter_fc", False)
        or fc_h2d_bytes > 0
        or ("total_h2d_bytes_per_step_incl_fc" in dma_blk)
    )
    if fc_h2d_bytes == 0 and host_drafter_fc_active:
        if "total_h2d_bytes_per_step_incl_fc" in dma_blk:
            fc_h2d_bytes = max(0, int(dma_blk["total_h2d_bytes_per_step_incl_fc"]) - ffn_h2d_bytes)
        else:
            vzones = auto_blk.get("vram_zones_mib", {}) if isinstance(auto_blk.get("vram_zones_mib"), dict) else {}
            fc_mib = float(vzones.get("dflash_host_fc_pinned", 0.0))
            if fc_mib > 0.0:
                fc_h2d_bytes = int(round(fc_mib * 1024.0 * 1024.0))
    if "total_h2d_bytes_per_step_incl_fc" in dma_blk:
        total_h2d_bytes = max(int(dma_blk["total_h2d_bytes_per_step_incl_fc"]), ffn_h2d_bytes + fc_h2d_bytes)
    elif host_drafter_fc_active:
        total_h2d_bytes = ffn_h2d_bytes + fc_h2d_bytes
    else:
        total_h2d_bytes = ffn_h2d_bytes

    total_spec_bytes = int(model_cfg.get("total_spec_weight_bytes", 16_795_044_256))
    # Resident weights read from VRAM per speculative step (plus staged overflow reads from VRAM)
    vram_bytes = int(dma_blk.get("vram_read_bytes_per_step", total_spec_bytes))

    # Prefer unprofiled GPU engine step_p50_ms (apples-to-apples with linux_1x.roofline_decode_vram_read,
    # excluding HTTP/SSE framing), while transparently reporting end-to-end BetterBench HTTP step_p50_ms too!
    engine_step_p50_raw = dma_blk.get("engine_bench_unprofiled_step_p50_ms")
    if (engine_step_p50_raw is None or float(engine_step_p50_raw) <= 0.0) and isinstance(tier1_win, dict):
        if float(tier1_win.get("engine_bench_unprofiled_step_p50_ms") or 0.0) > 0.0:
            engine_step_p50_raw = tier1_win["engine_bench_unprofiled_step_p50_ms"]
    bb_step_p50_ms = float(
        dma_blk.get(
            "measured_step_p50_ms",
            (win_bb_metrics or {}).get("p50_ms", data.get("betterbench_metrics", {}).get("weighted_update_p50_ms", 0.0)),
        )
    )
    if engine_step_p50_raw is not None and float(engine_step_p50_raw) > 0.0:
        step_p50_ms = float(engine_step_p50_raw)
        step_p50_src = "engine_unprofiled"
    else:
        step_p50_ms = bb_step_p50_ms
        step_p50_src = "betterbench_http"

    t_pcie_ffn_only_ms = (ffn_h2d_bytes / (cal_pcie_gbps * 1e9)) * 1000.0 if cal_pcie_gbps > 0 else 0.0
    t_pcie_dma_ms = (total_h2d_bytes / (cal_pcie_gbps * 1e9)) * 1000.0 if cal_pcie_gbps > 0 else 0.0
    t_vram_read_ms = (vram_bytes / (cal_vram_gbps * 1e9)) * 1000.0 if cal_vram_gbps > 0 else 0.0

    pcie_ffn_only_eff_pct = (t_pcie_ffn_only_ms / step_p50_ms * 100.0) if step_p50_ms > 0 else 0.0
    pcie_eff_pct = (t_pcie_dma_ms / step_p50_ms * 100.0) if step_p50_ms > 0 else 0.0
    vram_eff_pct = (t_vram_read_ms / step_p50_ms * 100.0) if step_p50_ms > 0 else 0.0
    dominant_ms = max(t_pcie_dma_ms, t_vram_read_ms)
    dominant_eff_pct = (dominant_ms / step_p50_ms * 100.0) if step_p50_ms > 0 else 0.0

    fc_note = (
        f" [FFN-only={ffn_h2d_bytes/1e9:.3f} GB/{t_pcie_ffn_only_ms:.2f} ms ({pcie_ffn_only_eff_pct:.2f}%), "
        f"Total-incl-FC={total_h2d_bytes/1e9:.3f} GB/{t_pcie_dma_ms:.2f} ms ({pcie_eff_pct:.2f}%)]"
        if fc_h2d_bytes > 0
        else ""
    )

    bb_note = ""
    if step_p50_src == "engine_unprofiled" and bb_step_p50_ms > 0.0:
        bb_pcie_pct = (t_pcie_dma_ms / bb_step_p50_ms * 100.0)
        bb_vram_pct = (t_vram_read_ms / bb_step_p50_ms * 100.0)
        bb_note = f"; bb_http_p50={bb_step_p50_ms:.2f} ms (PCIe={bb_pcie_pct:.2f}%, VRAM={bb_vram_pct:.2f}%)"

    if t_pcie_dma_ms >= t_vram_read_ms:
        regime = "PCIe_H2D_BOUND"
        floor_pct = 80.0
        roof_ok = step_p50_ms > 0.0 and pcie_eff_pct >= floor_pct - 1e-9
        roof_detail = (
            f"[{regime}] T_pcie={t_pcie_dma_ms:.2f} ms ({total_h2d_bytes/1e9:.3f} GB @ {cal_pcie_gbps:.2f} GB/s [{pcie_cal_source}]) "
            f">= T_vram={t_vram_read_ms:.2f} ms ({vram_bytes/1e9:.3f} GB @ {cal_vram_gbps:.2f} GB/s [{vram_cal_source}]); "
            f"step_p50={step_p50_ms:.2f} ms [{step_p50_src}] -> PCIe_eff={pcie_eff_pct:.2f}% (floor >= 80.0%), "
            f"VRAM_eff={vram_eff_pct:.2f}%{bb_note}{fc_note}"
        )
    else:
        regime = "VRAM_READ_BOUND_OVERLAPPED_H2D"
        floor_pct = 75.0
        roof_ok = step_p50_ms > 0.0 and dominant_eff_pct >= floor_pct - 1e-9
        roof_detail = (
            f"[{regime}] T_vram={t_vram_read_ms:.2f} ms ({vram_bytes/1e9:.3f} GB @ {cal_vram_gbps:.2f} GB/s [{vram_cal_source}]) "
            f"> T_pcie={t_pcie_dma_ms:.2f} ms ({total_h2d_bytes/1e9:.3f} GB @ {cal_pcie_gbps:.2f} GB/s [{pcie_cal_source}]); "
            f"step_p50={step_p50_ms:.2f} ms [{step_p50_src}] -> dominant_eff={dominant_eff_pct:.2f}% (floor >= 75.0%), "
            f"PCIe_overlap_ratio={pcie_eff_pct:.2f}%{bb_note}{fc_note}"
        )

    roof_cell = "win_1x.dense_host_stream_roofline"
    roof_waiver = waivers.get(roof_cell, "")
    roof_waived = (not roof_ok) and bool(roof_waiver)
    checks.append(
        CheckResult(
            name=roof_cell,
            passed=(roof_ok or roof_waived),
            waived=roof_waived,
            waiver_reason=roof_waiver,
            detail=roof_detail + (f" [WAIVED: {roof_waiver}]" if roof_waived else ""),
            metrics={
                "regime": regime,
                "vram_cal_gbps": round(cal_vram_gbps, 2),
                "vram_cal_source": vram_cal_source,
                "pcie_cal_gbps": round(cal_pcie_gbps, 2),
                "pcie_cal_source": pcie_cal_source,
                "ffn_h2d_bytes": ffn_h2d_bytes,
                "host_drafter_fc_bytes": fc_h2d_bytes,
                "total_h2d_bytes_incl_fc": total_h2d_bytes,
                "T_pcie_ffn_only_ms": round(t_pcie_ffn_only_ms, 3),
                "T_pcie_dma_ms": round(t_pcie_dma_ms, 3),
                "T_vram_read_ms": round(t_vram_read_ms, 3),
                "step_p50_ms": round(step_p50_ms, 3),
                "pcie_ffn_only_eff_pct": round(pcie_ffn_only_eff_pct, 2),
                "pcie_eff_pct": round(pcie_eff_pct, 2),
                "vram_eff_pct": round(vram_eff_pct, 2),
                "dominant_eff_pct": round(dominant_eff_pct, 2),
            },
        )
    )

    # Distinct in-engine H2D transfer BW verification (reject tautological standalone self-division!)
    in_engine_h2d_gbps = dma_blk.get("in_engine_h2d_transfer_gbps")
    if in_engine_h2d_gbps is None and isinstance(tier1_win, dict):
        in_engine_h2d_gbps = tier1_win.get("in_engine_h2d_transfer_gbps")
    legacy_h2d_gbps = dma_blk.get("measured_h2d_transfer_gbps")
    standalone_pcie_gbps = dma_blk.get("measured_pcie_h2d_gb_s")

    if in_engine_h2d_gbps is not None:
        in_eng_val = float(in_engine_h2d_gbps)
        xfer_eff = (in_eng_val / cal_pcie_gbps * 100.0) if cal_pcie_gbps > 0 else 0.0
        checks.append(
            CheckResult(
                name="win_1x.h2d_transfer_bw_floor",
                passed=(in_eng_val > 0.0 and xfer_eff >= 80.0 - 1e-9),
                detail=(
                    f"in_engine_h2d_transfer={in_eng_val:.2f} / "
                    f"standalone_pcie_cal={cal_pcie_gbps:.2f} GB/s = {xfer_eff:.2f}% (floor >= 80.0%)"
                ),
            )
        )
    elif legacy_h2d_gbps is not None:
        leg_val = float(legacy_h2d_gbps)
        ref_standalone = float(standalone_pcie_gbps) if standalone_pcie_gbps is not None else cal_pcie_gbps
        is_tautological = (
            ref_standalone > 0.0 and abs(leg_val - ref_standalone) / ref_standalone <= 0.001
        )
        checks.append(
            CheckResult(
                name="win_1x.h2d_transfer_bw_floor",
                passed=False,
                detail=(
                    f"tautological H2D self-division rejected: measured_h2d_transfer_gbps={leg_val:.2f} "
                    f"duplicates standalone measured_pcie_h2d_gb_s={ref_standalone:.2f} without distinct "
                    f"in_engine_h2d_transfer_gbps measured inside valinor-engine DMA stream events"
                    if is_tautological
                    else (
                        f"unverified measured_h2d_transfer_gbps={leg_val:.2f} without distinct "
                        f"in_engine_h2d_transfer_gbps measured inside valinor-engine DMA stream events"
                    )
                ),
            )
        )

    summary = {
        "wddm_shared_spill_mib": spill_mib,
        "peak_local_usage_mib": peak_local_mib,
        "dxgi_local_budget_mib": dxgi_budget_mib,
        "offloaded_ffn_layers": offloaded_layers,
        "regime": regime,
        "vram_cal_gbps": round(cal_vram_gbps, 2),
        "vram_cal_source": vram_cal_source,
        "pcie_cal_gbps": round(cal_pcie_gbps, 2),
        "pcie_cal_source": pcie_cal_source,
        "ffn_h2d_bytes": ffn_h2d_bytes,
        "host_drafter_fc_bytes": fc_h2d_bytes,
        "total_h2d_bytes_incl_fc": total_h2d_bytes,
        "T_pcie_ffn_only_ms": round(t_pcie_ffn_only_ms, 3),
        "T_pcie_dma_ms": round(t_pcie_dma_ms, 3),
        "T_vram_read_ms": round(t_vram_read_ms, 3),
        "pcie_ffn_only_eff_pct": round(pcie_ffn_only_eff_pct, 2),
        "pcie_eff_pct": round(pcie_eff_pct, 2),
        "vram_eff_pct": round(vram_eff_pct, 2),
        "dominant_eff_pct": round(dominant_eff_pct, 2),
    }
    return summary, checks


def audit_win_dev_proxy_roofline(
    win_dev_raw: Optional[Dict[str, Any]],
    win_bb_metrics: Optional[Dict[str, Any]],
    model_cfg: Dict[str, Any],
    hw_win_cfg: Dict[str, Any],
    max_offloaded_layers: int = 7,
    waivers: Optional[Dict[str, str]] = None,
    hw_win_explicit_keys: Optional[Set[str]] = None,
    tier1_win: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[CheckResult]]:
    """Evaluate Windows WDDM 0 MiB spill, DXGI LocalBudget & dual-ceiling roofline directly from Tier 2 + optional Tier 1."""
    waivers = waivers or {}
    explicit_keys = hw_win_explicit_keys or set()
    checks: List[CheckResult] = []

    raw = win_dev_raw if isinstance(win_dev_raw, dict) else {}
    vram_tel = raw.get("os_vram_telemetry", {}) if isinstance(raw.get("os_vram_telemetry"), dict) else {}
    p0 = raw.get("phase0_preflight", {}) if isinstance(raw.get("phase0_preflight"), dict) else {}
    dry_run = p0.get("autopilot_dry_run", {}) if isinstance(p0.get("autopilot_dry_run"), dict) else {}

    # 1. WDDM Shared spill & DXGI LocalBudget directly from Tier 2 os_vram_telemetry
    spill_raw = vram_tel.get("wddm_shared_spill_mib")
    spill_mib = float(spill_raw) if spill_raw is not None else -1.0
    peak_local_mib = float(vram_tel.get("peak_local_mib") or vram_tel.get("peak_dedicated_mib") or 0.0)
    dxgi_budget_mib = float(vram_tel.get("dxgi_local_budget_mib") or 0.0)

    if win_dev_raw is not None:
        checks.append(
            CheckResult(
                name="win_1x.wddm_shared_spill",
                passed=(0.0 <= spill_mib <= 0.1),
                detail=(
                    f"wddm_shared_spill_mib={spill_mib:.3f} MiB (required <= 0.1 MiB; from Tier 2 os_vram_telemetry)"
                    if spill_raw is not None
                    else "os_vram_telemetry.wddm_shared_spill_mib missing in Tier 2 win_1x artifact"
                ),
            )
        )
        checks.append(
            CheckResult(
                name="win_1x.dxgi_local_budget",
                passed=(peak_local_mib > 0.0 and dxgi_budget_mib > 0.0 and peak_local_mib < dxgi_budget_mib),
                detail=(
                    f"peak_local_usage={peak_local_mib:.2f} MiB < dxgi_local_budget={dxgi_budget_mib:.2f} MiB "
                    f"(headroom={dxgi_budget_mib - peak_local_mib:.2f} MiB; from Tier 2 os_vram_telemetry)"
                ),
            )
        )

    # 2. Calibrated ceilings (CLI --hw-cal-win > Tier 1 calibrated > preset default; NEVER copy BW!)
    if "pcie_h2d_gbps" in explicit_keys:
        cal_pcie_gbps = float(hw_win_cfg["pcie_h2d_gbps"])
        pcie_cal_source = "cli(--hw-cal-win)"
    elif isinstance(tier1_win, dict) and float(tier1_win.get("calibrated_pcie_h2d_gbps") or 0.0) > 0.0:
        cal_pcie_gbps = float(tier1_win["calibrated_pcie_h2d_gbps"])
        pcie_cal_source = "tier1(--tier1-win)"
    else:
        cal_pcie_gbps = float(hw_win_cfg.get("pcie_h2d_gbps", 52.57))
        pcie_cal_source = "preset_default"

    if "sustained_read_gbps" in explicit_keys:
        cal_vram_gbps = float(hw_win_cfg["sustained_read_gbps"])
        vram_cal_source = "cli(--hw-cal-win)"
    elif isinstance(tier1_win, dict) and float(tier1_win.get("calibrated_read_gbps") or 0.0) > 0.0:
        cal_vram_gbps = float(tier1_win["calibrated_read_gbps"])
        vram_cal_source = "tier1(--tier1-win)"
    else:
        cal_vram_gbps = float(hw_win_cfg.get("sustained_read_gbps", 615.86))
        vram_cal_source = "preset_default"

    # 3. Offloaded FFN layers & honest total H2D bytes (incl. host_drafter_fc)
    per_layer_bytes = int(model_cfg.get("per_ffn_layer_bytes", 224_280_576))
    offloaded_layers: Optional[int] = None
    ffn_h2d_bytes = 0
    fc_h2d_bytes = 0

    if isinstance(tier1_win, dict) and "offloaded_ffn_layers" in tier1_win:
        offloaded_layers = int(tier1_win["offloaded_ffn_layers"])
        ffn_h2d_bytes = int(tier1_win.get("ffn_h2d_bytes", offloaded_layers * per_layer_bytes))
        fc_h2d_bytes = int(tier1_win.get("host_drafter_fc_bytes", 0))
    elif dry_run.get("active") and "host_stream_ffn_layers" in dry_run:
        offloaded_layers = int(dry_run["host_stream_ffn_layers"])
        ffn_h2d_bytes = offloaded_layers * per_layer_bytes

    if offloaded_layers is not None:
        layer_cell = "win_1x.offloaded_ffn_layers"
        layers_ok = offloaded_layers <= max_offloaded_layers
        w_reason = waivers.get(layer_cell, "")
        layers_waived = (not layers_ok) and bool(w_reason)
        checks.append(
            CheckResult(
                name=layer_cell,
                passed=(layers_ok or layers_waived),
                waived=layers_waived,
                waiver_reason=w_reason,
                detail=(
                    f"offloaded_ffn_layers={offloaded_layers} <= {max_offloaded_layers}"
                    + (f" [WAIVED: {w_reason}]" if layers_waived else "")
                ),
            )
        )

    total_h2d_bytes = ffn_h2d_bytes + fc_h2d_bytes
    total_spec_bytes = int(model_cfg.get("total_spec_weight_bytes", 16_795_044_256))
    vram_bytes = total_spec_bytes

    # Choose genuinely unprofiled step_p50_ms:
    # - Tier 2 live server runs with ZERO DMA HIP event timing overhead.
    # - Tier 1 valinor-engine --bench-quick enables dma_timing_enabled(true) on DENSE_HOST_STREAM
    #   to capture in_engine_h2d_transfer_gbps, adding ~0.5 ms WDDM event overhead.
    tier2_p50_ms = float((win_bb_metrics or {}).get("p50_ms", 0.0))
    tier1_p50_ms = float((tier1_win or {}).get("engine_bench_unprofiled_step_p50_ms", 0.0))
    tier1_unprofiled = (
        isinstance(tier1_win, dict)
        and tier1_p50_ms > 0.0
        and not bool(tier1_win.get("dma_timing_active", False))
        and not bool(tier1_win.get("has_roofline_profile", False))
    )
    if tier1_unprofiled:
        step_p50_ms = tier1_p50_ms
        step_p50_src = "tier1_engine_unprofiled"
    elif tier2_p50_ms > 0.0:
        step_p50_ms = tier2_p50_ms
        step_p50_src = "tier2_dev_proxy_http"
    else:
        step_p50_ms = tier1_p50_ms
        step_p50_src = "tier1_engine_dma_timed"

    t_pcie_ffn_only_ms = (ffn_h2d_bytes / (cal_pcie_gbps * 1e9)) * 1000.0 if (cal_pcie_gbps > 0 and ffn_h2d_bytes > 0) else 0.0
    t_pcie_dma_ms = (total_h2d_bytes / (cal_pcie_gbps * 1e9)) * 1000.0 if (cal_pcie_gbps > 0 and total_h2d_bytes > 0) else 0.0
    t_vram_read_ms = (vram_bytes / (cal_vram_gbps * 1e9)) * 1000.0 if cal_vram_gbps > 0 else 0.0

    pcie_ffn_only_eff_pct = (t_pcie_ffn_only_ms / step_p50_ms * 100.0) if step_p50_ms > 0 else 0.0
    pcie_eff_pct = (t_pcie_dma_ms / step_p50_ms * 100.0) if step_p50_ms > 0 else 0.0
    vram_eff_pct = (t_vram_read_ms / step_p50_ms * 100.0) if step_p50_ms > 0 else 0.0
    dominant_ms = max(t_pcie_dma_ms, t_vram_read_ms)
    dominant_eff_pct = (dominant_ms / step_p50_ms * 100.0) if step_p50_ms > 0 else 0.0

    fc_note = (
        f" [FFN-only={ffn_h2d_bytes/1e9:.3f} GB/{t_pcie_ffn_only_ms:.2f} ms ({pcie_ffn_only_eff_pct:.2f}%), "
        f"Total-incl-FC={total_h2d_bytes/1e9:.3f} GB/{t_pcie_dma_ms:.2f} ms ({pcie_eff_pct:.2f}%)]"
        if fc_h2d_bytes > 0
        else ""
    )
    t1_note = (
        f"; tier1_dma_timed_p50={tier1_p50_ms:.2f} ms"
        if (step_p50_src == "tier2_dev_proxy_http" and tier1_p50_ms > 0.0)
        else ""
    )

    if total_h2d_bytes > 0 and t_pcie_dma_ms >= t_vram_read_ms:
        regime = "PCIe_H2D_BOUND"
        floor_pct = 80.0
        roof_ok = step_p50_ms > 0.0 and pcie_eff_pct >= floor_pct - 1e-9
        roof_detail = (
            f"[{regime}] T_pcie={t_pcie_dma_ms:.2f} ms ({total_h2d_bytes/1e9:.3f} GB @ {cal_pcie_gbps:.2f} GB/s [{pcie_cal_source}]) "
            f">= T_vram={t_vram_read_ms:.2f} ms ({vram_bytes/1e9:.3f} GB @ {cal_vram_gbps:.2f} GB/s [{vram_cal_source}]); "
            f"step_p50={step_p50_ms:.2f} ms [{step_p50_src}] -> PCIe_eff={pcie_eff_pct:.2f}% (floor >= 80.0%), "
            f"VRAM_eff={vram_eff_pct:.2f}%{t1_note}{fc_note}"
        )
    else:
        regime = "VRAM_READ_BOUND_OVERLAPPED_H2D" if total_h2d_bytes > 0 else "VRAM_READ_BOUND"
        floor_pct = 75.0
        roof_ok = step_p50_ms > 0.0 and dominant_eff_pct >= floor_pct - 1e-9
        roof_detail = (
            f"[{regime}] T_vram={t_vram_read_ms:.2f} ms ({vram_bytes/1e9:.3f} GB @ {cal_vram_gbps:.2f} GB/s [{vram_cal_source}])"
            + (
                f" > T_pcie={t_pcie_dma_ms:.2f} ms ({total_h2d_bytes/1e9:.3f} GB @ {cal_pcie_gbps:.2f} GB/s [{pcie_cal_source}])"
                if total_h2d_bytes > 0
                else ""
            )
            + f"; step_p50={step_p50_ms:.2f} ms [{step_p50_src}] -> dominant_eff={dominant_eff_pct:.2f}% (floor >= 75.0%){t1_note}{fc_note}"
        )

    roof_cell = "win_1x.dense_host_stream_roofline"
    roof_waiver = waivers.get(roof_cell, "")
    roof_waived = (not roof_ok) and bool(roof_waiver)
    checks.append(
        CheckResult(
            name=roof_cell,
            passed=(roof_ok or roof_waived),
            waived=roof_waived,
            waiver_reason=roof_waiver,
            detail=roof_detail + (f" [WAIVED: {roof_waiver}]" if roof_waived else ""),
            metrics={
                "regime": regime,
                "vram_cal_gbps": round(cal_vram_gbps, 2),
                "vram_cal_source": vram_cal_source,
                "pcie_cal_gbps": round(cal_pcie_gbps, 2),
                "pcie_cal_source": pcie_cal_source,
                "ffn_h2d_bytes": ffn_h2d_bytes,
                "host_drafter_fc_bytes": fc_h2d_bytes,
                "total_h2d_bytes_incl_fc": total_h2d_bytes,
                "T_pcie_ffn_only_ms": round(t_pcie_ffn_only_ms, 3),
                "T_pcie_dma_ms": round(t_pcie_dma_ms, 3),
                "T_vram_read_ms": round(t_vram_read_ms, 3),
                "step_p50_ms": round(step_p50_ms, 3),
                "step_p50_source": step_p50_src,
                "pcie_ffn_only_eff_pct": round(pcie_ffn_only_eff_pct, 2),
                "pcie_eff_pct": round(pcie_eff_pct, 2),
                "vram_eff_pct": round(vram_eff_pct, 2),
                "dominant_eff_pct": round(dominant_eff_pct, 2),
            },
        )
    )

    # 4. Distinct in-engine H2D transfer BW floor from --tier1-win (>= 80% of calibrated PCIe H2D)
    if isinstance(tier1_win, dict) and tier1_win.get("in_engine_h2d_transfer_gbps") is not None:
        in_eng_val = float(tier1_win["in_engine_h2d_transfer_gbps"])
        xfer_eff = (in_eng_val / cal_pcie_gbps * 100.0) if cal_pcie_gbps > 0 else 0.0
        checks.append(
            CheckResult(
                name="win_1x.h2d_transfer_bw_floor",
                passed=(in_eng_val > 0.0 and xfer_eff >= 80.0 - 1e-9),
                detail=(
                    f"in_engine_h2d_transfer={in_eng_val:.2f} / "
                    f"standalone_pcie_cal={cal_pcie_gbps:.2f} GB/s = {xfer_eff:.2f}% "
                    f"(floor >= 80.0%; from --tier1-win)"
                ),
            )
        )

    summary = {
        "source": "tier2_os_vram_telemetry" + (" + tier1_win" if tier1_win else ""),
        "wddm_shared_spill_mib": spill_mib,
        "peak_local_usage_mib": peak_local_mib,
        "dxgi_local_budget_mib": dxgi_budget_mib,
        "offloaded_ffn_layers": offloaded_layers,
        "regime": regime,
        "vram_cal_gbps": round(cal_vram_gbps, 2),
        "vram_cal_source": vram_cal_source,
        "pcie_cal_gbps": round(cal_pcie_gbps, 2),
        "pcie_cal_source": pcie_cal_source,
        "ffn_h2d_bytes": ffn_h2d_bytes,
        "host_drafter_fc_bytes": fc_h2d_bytes,
        "total_h2d_bytes_incl_fc": total_h2d_bytes,
        "T_pcie_ffn_only_ms": round(t_pcie_ffn_only_ms, 3),
        "T_pcie_dma_ms": round(t_pcie_dma_ms, 3),
        "T_vram_read_ms": round(t_vram_read_ms, 3),
        "step_p50_ms": round(step_p50_ms, 3),
        "step_p50_source": step_p50_src,
        "pcie_ffn_only_eff_pct": round(pcie_ffn_only_eff_pct, 2),
        "pcie_eff_pct": round(pcie_eff_pct, 2),
        "vram_eff_pct": round(vram_eff_pct, 2),
        "dominant_eff_pct": round(dominant_eff_pct, 2),
    }
    return summary, checks


# ---------------------------------------------------------------------------
# 5. Zone 1 llvm-cov & Zero LCOV_EXCL Auditor (ADR-0011 §2)
# ---------------------------------------------------------------------------

def _read_text_auto_encoding(path: pathlib.Path) -> str:
    """Read UTF-8, UTF-8-BOM, or Windows PowerShell UTF-16LE/BE redirected text."""
    raw_bytes = path.read_bytes()
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw_bytes.decode("utf-16", errors="replace")
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return raw_bytes.decode("utf-8-sig", errors="replace")
    return raw_bytes.decode("utf-8", errors="replace")


def parse_llvm_cov_report(report_path: pathlib.Path) -> Tuple[float, float, str]:
    """Parse either llvm-cov export JSON OR llvm-cov report text table -> (line_pct, branch_pct, fmt)."""
    raw = _read_text_auto_encoding(report_path).strip()
    if raw.startswith("{"):
        doc = json.loads(raw)
        data_list = doc.get("data", [])
        if data_list and isinstance(data_list, list):
            totals = data_list[0].get("totals", {})
            line_pct = float(totals.get("lines", {}).get("percent", 0.0))
            branch_pct = float(totals.get("branches", {}).get("percent", 0.0))
            return line_pct, branch_pct, "llvm-cov-export-json"
        if "lines" in doc and "branches" in doc:
            return float(doc["lines"]["percent"]), float(doc["branches"]["percent"]), "json"
        raise ValueError(f"Unrecognized llvm-cov JSON schema in {report_path}")

    # Parse llvm-cov report text table TOTAL line:
    # TOTAL  Regions  Missed  Cover%  Functions  Missed  Exec%  Lines  Missed  Cover%  Branches  Missed  Cover%
    for line in reversed(raw.splitlines()):
        s = line.strip()
        if s.startswith("TOTAL"):
            pcts = re.findall(r"(\d+(?:\.\d+)?)%", s)
            if len(pcts) >= 4:
                return float(pcts[2]), float(pcts[3]), "llvm-cov-report-text"
            if len(pcts) == 3:
                return float(pcts[2]), 0.0, "llvm-cov-report-text-no-branches"
    raise ValueError(f"Could not find TOTAL coverage row in {report_path}")


def iter_zone1_files(zone1_root: pathlib.Path) -> Iterable[pathlib.Path]:
    """Yield every Zone 1 pure host library source/header file under valinor/."""
    for path in sorted(zone1_root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix not in ZONE1_SOURCE_EXTENSIONS:
            continue
        rel = path.relative_to(zone1_root)
        parts = rel.parts
        if any(p in ZONE1_EXCLUDED_DIRS or p.startswith("build") for p in parts[:-1]):
            continue
        rel_posix = rel.as_posix()
        # Only core/, monitor/, server/, and Zone-1 pure host files in engine/
        if parts[0] in ("core", "monitor", "server"):
            if rel_posix == "server/src/main.cpp":
                continue
            yield path
        elif parts[0] == "engine":
            if any(sub in rel_posix for sub in ZONE2_ENGINE_SUBSTRINGS):
                continue
            yield path
        elif len(parts) == 1:
            # Support flat temp directories in --selftest or targeted subdir invocation
            yield path


def audit_zone1_lcov_excl(zone1_root: pathlib.Path) -> Tuple[int, List[str]]:
    """Walk all Zone 1 pure host files and return (files_checked, list_of_LCOV_EXCL_hits)."""
    checked = 0
    hits: List[str] = []
    for path in iter_zone1_files(zone1_root):
        checked += 1
        rel = path.relative_to(zone1_root).as_posix()
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lno, line in enumerate(text.splitlines(), start=1):
            m = LCOV_EXCL_RE.search(line)
            if m:
                hits.append(f"{rel}:{lno}: {m.group(0)} ({line.strip()})")
    return checked, hits


# ---------------------------------------------------------------------------
# Hardware Calibration Loader
# ---------------------------------------------------------------------------

def load_hw_cal_overrides(path: pathlib.Path) -> Dict[str, Any]:
    """Load calibrated GPU ceilings from valinor hw-cal JSON or rocprofv3 summary JSON.

    Never falls back to D2D copy bandwidth for sustained_read_gbps.
    """
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        return {}
    hw = doc.get("hw_cal", doc) if isinstance(doc.get("hw_cal"), dict) else doc
    hw_alt = doc.get("hardware", {}) if isinstance(doc.get("hardware"), dict) else {}
    out: Dict[str, Any] = {}
    gpus = hw.get("gpus", [])
    if isinstance(gpus, list) and gpus:
        g0 = gpus[0]
        if "read_only_512_mib_gbps" in g0:
            out["sustained_read_gbps"] = float(g0["read_only_512_mib_gbps"])
        elif "calibrated_sustained_read_gbps_512m" in g0:
            out["sustained_read_gbps"] = float(g0["calibrated_sustained_read_gbps_512m"])
        elif "gddr_bandwidth_gbps" in g0 and float(g0["gddr_bandwidth_gbps"]) > 0:
            out["sustained_read_gbps"] = float(g0["gddr_bandwidth_gbps"])
        if "peak_fp16_wmma_tflops_at_dpm_sclk" in g0:
            out["wmma_tflops"] = float(g0["peak_fp16_wmma_tflops_at_dpm_sclk"])
        elif "calibrated_wmma_tflops" in g0:
            out["wmma_tflops"] = float(g0["calibrated_wmma_tflops"])
        if "pcie_h2d_gbps" in g0:
            out["pcie_h2d_gbps"] = float(g0["pcie_h2d_gbps"])
        elif "pcie_h2d_224_mib_gbps" in g0:
            out["pcie_h2d_gbps"] = float(g0["pcie_h2d_224_mib_gbps"])

    for src in (hw_alt, hw, doc):
        if not isinstance(src, dict):
            continue
        if "read_only_512_mib_gbps" in src:
            out["sustained_read_gbps"] = float(src["read_only_512_mib_gbps"])
        elif "calibrated_sustained_read_gbps" in src:
            out["sustained_read_gbps"] = float(src["calibrated_sustained_read_gbps"])
        elif "calibrated_read_gbps" in src and float(src["calibrated_read_gbps"]) > 0.0:
            out["sustained_read_gbps"] = float(src["calibrated_read_gbps"])
        elif "sustained_read_gbps" in src:
            out["sustained_read_gbps"] = float(src["sustained_read_gbps"])
        if "calibrated_wmma_tflops" in src:
            out["wmma_tflops"] = float(src["calibrated_wmma_tflops"])
        elif "calibrated_fp8_wmma_tflops_preset" in src:
            out["wmma_tflops"] = float(src["calibrated_fp8_wmma_tflops_preset"])
        elif "wmma_tflops" in src:
            out["wmma_tflops"] = float(src["wmma_tflops"])
        if "calibrated_pcie_h2d_gbps" in src and float(src["calibrated_pcie_h2d_gbps"]) > 0.0:
            out["pcie_h2d_gbps"] = float(src["calibrated_pcie_h2d_gbps"])
        elif "calibrated_pcie_h2d_gbps_224m" in src and float(src["calibrated_pcie_h2d_gbps_224m"]) > 0.0:
            out["pcie_h2d_gbps"] = float(src["calibrated_pcie_h2d_gbps_224m"])
        elif "pcie_h2d_224_mib_gbps" in src and float(src["pcie_h2d_224_mib_gbps"]) > 0.0:
            out["pcie_h2d_gbps"] = float(src["pcie_h2d_224_mib_gbps"])
        elif "pcie_h2d_gbps" in src and float(src["pcie_h2d_gbps"]) > 0.0:
            out["pcie_h2d_gbps"] = float(src["pcie_h2d_gbps"])
    return out


# ---------------------------------------------------------------------------
# 6. WP-H6 Hardening Gates (Phase 0/4A/4B/4C, --bench-quants, --bench-long-ctx,
#    36-Slice Quant Verification, Mixed-GGUF vs Q4_K, Static Subprocess Audits)
# ---------------------------------------------------------------------------

def _finite_float_or_none(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _as_path_list(raw: Any) -> List[pathlib.Path]:
    if raw is None:
        return []
    if isinstance(raw, (str, pathlib.Path)):
        return [pathlib.Path(raw)]
    if isinstance(raw, (list, tuple)):
        return [pathlib.Path(x) for x in raw if x is not None and str(x).strip()]
    return []


def _make_waivable_check(
    name: str,
    passed: bool,
    detail: str,
    waivers: Dict[str, str],
    metrics: Optional[Dict[str, Any]] = None,
) -> CheckResult:
    w_reason = waivers.get(name, "")
    waived = (not passed) and bool(w_reason)
    return CheckResult(
        name=name,
        passed=(passed or waived),
        waived=waived,
        waiver_reason=w_reason,
        detail=detail + (f" [WAIVED: {w_reason}]" if waived else ""),
        metrics=metrics or {},
    )


def audit_dev_proxy_hardening_sections(
    data: Dict[str, Any],
    topology_label: str,
    waivers: Optional[Dict[str, str]] = None,
    enforce_hardening: bool = False,
    enforce_autopilot_drift: bool = False,
) -> List[CheckResult]:
    """Audit WP-H1/WP-H4 hardening sections inside a dev_server_bench.py Tier-2 JSON."""
    waivers = waivers or {}
    checks: List[CheckResult] = []

    # 8a. Phase 0 Autopilot-vs-Actual VRAM drift (enforced whenever present with skipped == False)
    p0_blk = data.get("phase0_preflight") if isinstance(data.get("phase0_preflight"), dict) else {}
    p0_drift = data.get("phase0_autopilot_drift")
    if not isinstance(p0_drift, dict) and isinstance(p0_blk.get("autopilot_drift"), dict):
        p0_drift = p0_blk["autopilot_drift"]

    if (enforce_autopilot_drift or enforce_hardening) and isinstance(p0_drift, dict):
        if not bool(p0_drift.get("skipped", False)):
            drift_reasons: List[str] = []
            passed_flag = bool(p0_drift.get("passed", p0_drift.get("pass", False)))
            if not passed_flag:
                drift_reasons.append(str(p0_drift.get("detail") or "phase0_autopilot_drift.passed is False"))
            if bool(p0_drift.get("under_estimate_fail", False)):
                drift_reasons.append("under_estimate_fail=True")
            if bool(p0_drift.get("over_estimate_fail", False)):
                drift_reasons.append("over_estimate_fail=True")

            planned = _finite_float_or_none(p0_drift.get("planned_total_vram_mib"))
            actual = _finite_float_or_none(p0_drift.get("actual_vram_mib"))
            if planned is not None and actual is not None and planned > 0.0 and actual > 0.0:
                if (actual > planned * 1.05) and ((actual - planned) > 256.0):
                    drift_reasons.append(
                        f"recomputed under-estimate: actual {actual:.1f} MiB > planned {planned:.1f} MiB "
                        f"(+{actual - planned:.1f} MiB / +{(actual - planned) / planned * 100.0:.2f}%)"
                    )
                if (planned > actual * 1.15) and ((planned - actual) > 512.0):
                    drift_reasons.append(
                        f"recomputed over-estimate: planned {planned:.1f} MiB > actual {actual:.1f} MiB "
                        f"(-{planned - actual:.1f} MiB / -{(planned - actual) / planned * 100.0:.2f}%)"
                    )

            drift_ok = len(drift_reasons) == 0
            detail = (
                str(p0_drift.get("detail") or f"PASS (actual={actual} MiB vs planned={planned} MiB)")
                if drift_ok
                else f"Phase 0 Autopilot VRAM drift FAIL: {'; '.join(dict.fromkeys(drift_reasons))}"
            )
            checks.append(
                _make_waivable_check(
                    f"{topology_label}.phase0_autopilot_drift",
                    drift_ok,
                    detail,
                    waivers,
                    metrics={
                        "planned_total_vram_mib": planned,
                        "actual_vram_mib": actual,
                        "drift_mib": p0_drift.get("drift_mib"),
                        "drift_pct": p0_drift.get("drift_pct"),
                    },
                )
            )

    if not enforce_hardening:
        return checks

    # 8b. Phase 4A Hermes Multi-Turn Cache Hygiene & Real temp=0.7 Sampling
    p4a = data.get("phase4a_hermes_cache")
    p4a_cell = f"{topology_label}.phase4a_hermes_cache"
    if not isinstance(p4a, dict) or bool(p4a.get("skipped", False)):
        checks.append(
            _make_waivable_check(
                p4a_cell,
                False,
                "phase4a_hermes_cache missing or skipped in Tier 2 artifact (required under --hardening)",
                waivers,
            )
        )
    else:
        p4a_fails: List[str] = []
        if not bool(p4a.get("passed", p4a.get("pass", False))):
            p4a_fails.append(str(p4a.get("detail") or "phase4a_hermes_cache.passed is False"))
        invs = p4a.get("invariants") if isinstance(p4a.get("invariants"), dict) else {}
        for inv_name, inv_blk in invs.items():
            if not isinstance(inv_blk, dict):
                continue
            if not bool(inv_blk.get("passed", inv_blk.get("pass", False))):
                p4a_fails.append(f"{inv_name}({inv_blk.get('detail', 'failed')})")
        # Independent anti-tamper invariants
        ssd_inv = invs.get("zero_ssd_write_storm") if isinstance(invs.get("zero_ssd_write_storm"), dict) else {}
        if ssd_inv:
            allowed_pin = int(_finite_float_or_none(ssd_inv.get("allowed_pinned_writes")) or 0)
            new_cnt = int(_finite_float_or_none(ssd_inv.get("new_or_modified_valkv_count")) or 0)
            srv_dw = int(_finite_float_or_none(ssd_inv.get("server_disk_writes_bytes_delta")) or 0)
            if new_cnt > allowed_pin:
                p4a_fails.append(
                    f"zero_ssd_write_storm: new_or_modified_valkv_count={new_cnt} > allowed_pinned_writes={allowed_pin}"
                )
            if allowed_pin == 0 and srv_dw > 0:
                p4a_fails.append(
                    f"zero_ssd_write_storm: server_disk_writes_bytes_delta={srv_dw} B > 0 with allowed_pinned=0"
                )
        ram_inv = invs.get("zero_redundant_ram_reupload") if isinstance(invs.get("zero_redundant_ram_reupload"), dict) else {}
        if ram_inv:
            ram_hits = int(_finite_float_or_none(ram_inv.get("cache_ram_hits_delta")) or 0)
            if ram_hits > 0:
                p4a_fails.append(f"zero_redundant_ram_reupload: cache_ram_hits_delta={ram_hits} > 0")
        swa_inv = (
            invs.get("unlimited_max_tokens_and_swa_resilience")
            if isinstance(invs.get("unlimited_max_tokens_and_swa_resilience"), dict)
            else {}
        )
        if swa_inv:
            swa_errs = int(_finite_float_or_none(swa_inv.get("swa_pool_error_count")) or 0)
            if swa_errs > 0:
                p4a_fails.append(f"unlimited_max_tokens_and_swa_resilience: swa_pool_error_count={swa_errs} > 0")

        p4a_ok = len(p4a_fails) == 0
        checks.append(
            _make_waivable_check(
                p4a_cell,
                p4a_ok,
                (
                    str(p4a.get("detail") or f"PASS ({len(invs)} Phase 4A Hermes cache invariants verified)")
                    if p4a_ok
                    else f"Phase 4A FAIL: {'; '.join(dict.fromkeys(p4a_fails[:5]))}"
                ),
                waivers,
                metrics={"invariants_checked": len(invs)},
            )
        )

    # 8c. Phase 4B Long-Context Decode Scaling (512 -> 32K)
    p4b = data.get("phase4b_long_ctx_decode")
    p4b_cell = f"{topology_label}.phase4b_long_ctx_decode"
    if not isinstance(p4b, dict) or bool(p4b.get("skipped", False)):
        checks.append(
            _make_waivable_check(
                p4b_cell,
                False,
                "phase4b_long_ctx_decode missing or skipped in Tier 2 artifact (required under --hardening)",
                waivers,
            )
        )
    else:
        p4b_fails: List[str] = []
        if not bool(p4b.get("passed", p4b.get("pass", False))):
            p4b_fails.append(str(p4b.get("detail") or "phase4b_long_ctx_decode.passed is False"))
        delta_ms = _finite_float_or_none(p4b.get("delta_ms"))
        limit_ms = _finite_float_or_none(p4b.get("limit_ms"))
        if limit_ms is None:
            limit_ms = _finite_float_or_none(p4b.get("gate_limit_ms"))
        phys_ms = _finite_float_or_none(p4b.get("physical_kv_read_ms"))
        if delta_ms is not None and limit_ms is not None and delta_ms > limit_ms + 1e-9:
            p4b_fails.append(f"delta_ms={delta_ms:.3f} ms > limit_ms={limit_ms:.3f} ms")
        if delta_ms is not None and phys_ms is not None and phys_ms >= 0.0:
            phys_lim = max(1.5, 2.5 * phys_ms)
            if delta_ms > phys_lim + 1e-6:
                p4b_fails.append(f"delta_ms={delta_ms:.3f} ms > max(1.5, 2.5*phys={phys_lim:.3f}) ms")
        thrash = _finite_float_or_none(p4b.get("graph_thrash_captures"))
        if thrash is not None and int(thrash) > 0:
            p4b_fails.append(f"graph_thrash_captures={int(thrash)} (required 0)")
        curve = p4b.get("curve") if isinstance(p4b.get("curve"), list) else []
        for entry in curve:
            if isinstance(entry, dict) and not entry.get("skipped") and entry.get("ok") is False:
                p4b_fails.append(f"depth {entry.get('target_kv_tokens')} failed: {entry.get('error')}")

        p4b_ok = len(p4b_fails) == 0
        checks.append(
            _make_waivable_check(
                p4b_cell,
                p4b_ok,
                (
                    str(p4b.get("detail") or f"PASS (delta_ms={delta_ms}, limit_ms={limit_ms})")
                    if p4b_ok
                    else f"Phase 4B FAIL: {'; '.join(dict.fromkeys(p4b_fails[:5]))}"
                ),
                waivers,
                metrics={
                    "delta_ms": delta_ms,
                    "limit_ms": limit_ms,
                    "physical_kv_read_ms": phys_ms,
                },
            )
        )

    # 8d. Phase 4C Live Semantic Telemetry Invariants
    p4c = data.get("phase4c_telemetry")
    p4c_cell = f"{topology_label}.phase4c_telemetry"
    if not isinstance(p4c, dict) or bool(p4c.get("skipped", False)):
        checks.append(
            _make_waivable_check(
                p4c_cell,
                False,
                "phase4c_telemetry missing or skipped in Tier 2 artifact (required under --hardening)",
                waivers,
            )
        )
    else:
        p4c_fails: List[str] = []
        if not bool(p4c.get("passed", p4c.get("pass", False))):
            p4c_fails.append(str(p4c.get("detail") or "phase4c_telemetry.passed is False"))
        invs_c = p4c.get("invariants") if isinstance(p4c.get("invariants"), dict) else {}
        for inv_name, inv_blk in invs_c.items():
            if not isinstance(inv_blk, dict):
                continue
            inv_ok = bool(inv_blk.get("passed", inv_blk.get("pass", False)))
            inv_viols = inv_blk.get("violations") if isinstance(inv_blk.get("violations"), list) else []
            if (not inv_ok) or len(inv_viols) > 0:
                p4c_fails.append(f"{inv_name}({inv_blk.get('detail') or '; '.join(str(v) for v in inv_viols[:3])})")

        # Anti-tamper direct draft_acceptance check if a snapshot/row value is embedded
        for acc_key in ("draft_acceptance", "max_draft_acceptance"):
            acc_v = _finite_float_or_none(p4c.get(acc_key))
            if acc_v is not None and (acc_v < 0.0 or acc_v > 1.0):
                p4c_fails.append(f"{acc_key}={acc_v} outside [0.0, 1.0]")

        p4c_ok = len(p4c_fails) == 0
        checks.append(
            _make_waivable_check(
                p4c_cell,
                p4c_ok,
                (
                    str(p4c.get("detail") or f"PASS ({len(invs_c)} Phase 4C telemetry invariants verified)")
                    if p4c_ok
                    else f"Phase 4C FAIL: {'; '.join(dict.fromkeys(p4c_fails[:5]))}"
                ),
                waivers,
                metrics={"invariants_checked": len(invs_c)},
            )
        )

    # 8e. Hardening summary cross-check (catches any unexpected failed gate in hardening_summary)
    hsum = data.get("hardening_summary")
    if isinstance(hsum, dict) and hsum.get("all_hardening_passed") is False:
        already_failed = any(not c.passed for c in checks)
        if not already_failed:
            fg = hsum.get("failed_gates") or ["unknown"]
            checks.append(
                _make_waivable_check(
                    f"{topology_label}.hardening_summary",
                    False,
                    f"hardening_summary.all_hardening_passed=False (failed_gates={fg})",
                    waivers,
                )
            )

    return checks


def audit_bench_quants_json(
    path: pathlib.Path,
    label: str = "bench_quants",
    allow_gate_a_jitter_us: float = 0.0,
    waivers: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], List[CheckResult]]:
    """Ingest valinor-engine --bench-quants JSON and enforce WP-H3 Gates A/B/C."""
    waivers = waivers or {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object in --bench-quants JSON: {path}")

    jitter_us = max(0.0, float(allow_gate_a_jitter_us))
    jitter_ms = jitter_us / 1000.0
    quants = doc.get("quants") if isinstance(doc.get("quants"), list) else []
    mixed_pairs = doc.get("mixed_pairs") if isinstance(doc.get("mixed_pairs"), list) else []
    gates_blk = doc.get("gates") if isinstance(doc.get("gates"), dict) else {}

    compiled_quants = [q for q in quants if isinstance(q, dict) and bool(q.get("compiled", True))]
    q4k_row = next((q for q in compiled_quants if str(q.get("quant_name", "")).upper() == "Q4_K"), None)

    q4k_bpw = 4.5
    q4k_sw_t16 = 0.0
    q4k_sq_t16 = 0.0
    q4k_sw_tflops = 0.0
    if q4k_row is not None:
        q4k_bpw = float(_finite_float_or_none(q4k_row.get("bpw")) or 4.5)
        sw = q4k_row.get("swiglu") if isinstance(q4k_row.get("swiglu"), dict) else {}
        sq = q4k_row.get("square") if isinstance(q4k_row.get("square"), dict) else {}
        q4k_sw_t16 = float(_finite_float_or_none(sw.get("t16_ms")) or 0.0)
        q4k_sq_t16 = float(_finite_float_or_none(sq.get("t16_ms")) or 0.0)
        q4k_sw_tflops = float(_finite_float_or_none(sw.get("t512_eff_tflops")) or 0.0)

    # Gate A: Lower-BPW Monotonicity <= 1.10x Q4_K at T=16 (+ optional jitter_ms)
    gate_a_fails: List[str] = []
    gate_a_jitter_notes: List[str] = []
    for row in compiled_quants:
        if bool(row.get("is_native_float", False)):
            continue
        qname = str(row.get("quant_name", "?"))
        bpw = float(_finite_float_or_none(row.get("bpw")) or 0.0)
        if not (0.0 < bpw < q4k_bpw):
            continue
        sw = row.get("swiglu") if isinstance(row.get("swiglu"), dict) else {}
        sq = row.get("square") if isinstance(row.get("square"), dict) else {}
        sw_t16 = _finite_float_or_none(sw.get("t16_ms"))
        sq_t16 = _finite_float_or_none(sq.get("t16_ms"))

        if q4k_sw_t16 > 0.0 and sw_t16 is not None:
            strict_lim = q4k_sw_t16 * 1.10
            eff_lim = strict_lim + jitter_ms
            if sw_t16 > eff_lim + 1e-9:
                gate_a_fails.append(
                    f"{qname} ({bpw:.2f} bpw) SwiGLU T=16 {sw_t16:.4f} ms > {eff_lim:.4f} ms"
                )
            elif jitter_us > 0.0 and sw_t16 > strict_lim + 1e-9:
                over_us = (sw_t16 - strict_lim) * 1000.0
                gate_a_jitter_notes.append(f"{qname} SwiGLU +{over_us:.1f} us")

        if q4k_sq_t16 > 0.0 and sq_t16 is not None:
            strict_lim = q4k_sq_t16 * 1.10
            eff_lim = strict_lim + jitter_ms
            if sq_t16 > eff_lim + 1e-9:
                gate_a_fails.append(
                    f"{qname} ({bpw:.2f} bpw) Square T=16 {sq_t16:.4f} ms > {eff_lim:.4f} ms"
                )
            elif jitter_us > 0.0 and sq_t16 > strict_lim + 1e-9:
                over_us = (sq_t16 - strict_lim) * 1000.0
                gate_a_jitter_notes.append(f"{qname} Square +{over_us:.1f} us")

    if not compiled_quants:
        if gates_blk.get("gate_a_passed") is False:
            gate_a_fails.extend(str(x) for x in (gates_blk.get("gate_a_failures") or ["gates.gate_a_passed=False"]))
        elif "gate_a_passed" not in gates_blk:
            gate_a_fails.append("no compiled quants or gates.gate_a_passed present")
    elif jitter_us == 0.0 and gates_blk.get("gate_a_passed") is False and not gate_a_fails:
        gate_a_fails.extend(str(x) for x in (gates_blk.get("gate_a_failures") or ["gates.gate_a_passed=False"]))

    gate_a_ok = len(gate_a_fails) == 0
    jitter_suffix = (
        f" (within --allow-gate-a-jitter-us={jitter_us:.1f}: {', '.join(gate_a_jitter_notes)}) "
        f"[CONCESSION G2-W3, approved 2026-12-31, see CONCESSIONS-AND-WAIVERS.md]"
        if (gate_a_ok and gate_a_jitter_notes)
        else ""
    )

    # Gate B: Mixed-Quant Overhead <= +12.0% vs constituent average
    gate_b_fails: List[str] = []
    for mp in mixed_pairs:
        if not isinstance(mp, dict):
            continue
        mname = str(mp.get("name", "?"))
        for lbl, act_k, ref_k, ovh_k in (
            ("SwiGLU T=16", "swiglu_t16_ms", "swiglu_ref_t16_ms", "swiglu_t16_overhead_pct"),
            ("SwiGLU T=512", "swiglu_t512_ms", "swiglu_ref_t512_ms", "swiglu_t512_overhead_pct"),
            ("QKVG T=16", "qkvg_t16_ms", "qkvg_ref_t16_ms", "qkvg_t16_overhead_pct"),
            ("QKVG T=512", "qkvg_t512_ms", "qkvg_ref_t512_ms", "qkvg_t512_overhead_pct"),
        ):
            act = _finite_float_or_none(mp.get(act_k))
            ref = _finite_float_or_none(mp.get(ref_k))
            if act is not None and ref is not None and act > 0.0 and ref > 0.0:
                ovh = ((act - ref) / ref) * 100.0
            else:
                ovh = _finite_float_or_none(mp.get(ovh_k))
            if ovh is not None and ovh > 12.0 + 1e-9:
                gate_b_fails.append(f"{mname} {lbl}: {ovh:+.1f}% > +12.0%")

    if gates_blk.get("gate_b_passed") is False and not gate_b_fails:
        gate_b_fails.extend(str(x) for x in (gates_blk.get("gate_b_failures") or ["gates.gate_b_passed=False"]))
    if not mixed_pairs and "gate_b_passed" not in gates_blk:
        gate_b_fails.append("no mixed_pairs or gates.gate_b_passed present")
    gate_b_ok = len(gate_b_fails) == 0

    # Gate C: Prefill Parity >= 75.0% of Q4_K SwiGLU T=512 TFLOPS
    gate_c_fails: List[str] = []
    for row in compiled_quants:
        if bool(row.get("is_native_float", False)):
            continue
        qname = str(row.get("quant_name", "?"))
        sw = row.get("swiglu") if isinstance(row.get("swiglu"), dict) else {}
        tflops = _finite_float_or_none(sw.get("t512_eff_tflops"))
        if q4k_sw_tflops > 0.0 and tflops is not None:
            pct = (tflops / q4k_sw_tflops) * 100.0
        else:
            pct = _finite_float_or_none(sw.get("t512_pct_of_q4k"))
        if pct is not None and pct < 75.0 - 1e-9:
            gate_c_fails.append(f"{qname} SwiGLU T=512 {pct:.1f}% of Q4_K < 75.0%")

    if gates_blk.get("gate_c_passed") is False and not gate_c_fails:
        gate_c_fails.extend(str(x) for x in (gates_blk.get("gate_c_failures") or ["gates.gate_c_passed=False"]))
    if not compiled_quants and "gate_c_passed" not in gates_blk:
        gate_c_fails.append("no compiled quants or gates.gate_c_passed present")
    gate_c_ok = len(gate_c_fails) == 0

    checks = [
        _make_waivable_check(
            f"{label}.gate_a_monotonicity",
            gate_a_ok,
            (
                f"PASS ({len(compiled_quants)} quants, lower-BPW T=16 <= 1.10x Q4_K"
                + (f" + {jitter_us:.1f} us" if jitter_us > 0.0 else "")
                + f"){jitter_suffix}"
                if gate_a_ok
                else f"FAIL: {'; '.join(gate_a_fails[:5])}"
            ),
            waivers,
        ),
        _make_waivable_check(
            f"{label}.gate_b_mixed_overhead",
            gate_b_ok,
            (
                f"PASS ({len(mixed_pairs)} mixed pairs within <= +12.0% of constituent average)"
                if gate_b_ok
                else f"FAIL: {'; '.join(gate_b_fails[:5])}"
            ),
            waivers,
        ),
        _make_waivable_check(
            f"{label}.gate_c_prefill_parity",
            gate_c_ok,
            (
                f"PASS ({len(compiled_quants)} quants >= 75.0% of Q4_K SwiGLU T=512 TFLOPS)"
                if gate_c_ok
                else f"FAIL: {'; '.join(gate_c_fails[:5])}"
            ),
            waivers,
        ),
    ]
    summary = {
        "source": str(path),
        "gpu_name": doc.get("gpu_name", ""),
        "gcn_arch_name": doc.get("gcn_arch_name", ""),
        "quants_checked": len(compiled_quants),
        "mixed_pairs_checked": len(mixed_pairs),
        "allow_gate_a_jitter_us": jitter_us,
        "gate_a_passed": gate_a_ok,
        "gate_b_passed": gate_b_ok,
        "gate_c_passed": gate_c_ok,
        "gate_a_jitter_notes": gate_a_jitter_notes,
    }
    return summary, checks


def audit_bench_long_ctx_json(
    path: pathlib.Path,
    label: str = "bench_long_ctx",
    waivers: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], List[CheckResult]]:
    """Ingest valinor-engine --bench-long-ctx JSON and enforce delta_ms <= gate_limit_ms & 0 graph thrash."""
    waivers = waivers or {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object in --bench-long-ctx JSON: {path}")

    points = doc.get("points") if isinstance(doc.get("points"), list) else []
    delta_ms = _finite_float_or_none(doc.get("delta_ms"))
    gate_limit_ms = _finite_float_or_none(doc.get("gate_limit_ms"))
    if gate_limit_ms is None:
        gate_limit_ms = _finite_float_or_none(doc.get("limit_ms"))
    phys_ms = _finite_float_or_none(doc.get("physical_kv_read_ms"))
    phys_comp_ms = _finite_float_or_none(doc.get("physical_attn_compute_ms"))
    if phys_comp_ms is None:
        delta_flops = _finite_float_or_none(doc.get("delta_attn_flops"))
        peak_tflops = _finite_float_or_none(doc.get("peak_fp16_wmma_tflops") or doc.get("peak_wmma_tflops"))
        if peak_tflops is None:
            gcn = str(doc.get("gcn_arch_name") or doc.get("gpu_arch") or "").lower()
            ws = max(1, int(_finite_float_or_none(doc.get("world_size")) or 1))
            if "gfx12" in gcn or "rdna4" in gcn:
                peak_tflops = 195.0 * ws
            elif "gfx11" in gcn or "rdna3" in gcn:
                peak_tflops = 87.09 * ws
        if delta_flops is not None and peak_tflops is not None and peak_tflops > 0.0:
            phys_comp_ms = (delta_flops / (peak_tflops * 1e12)) * 1000.0
    if phys_comp_ms is None:
        phys_comp_ms = 0.0

    scale_fails: List[str] = []
    if len(points) >= 2:
        p_first = _finite_float_or_none(points[0].get("update_p50_ms"))
        p_last = _finite_float_or_none(points[-1].get("update_p50_ms"))
        if p_first is not None and p_last is not None:
            recomp_delta = p_last - p_first
            if delta_ms is None:
                delta_ms = recomp_delta
            elif abs(recomp_delta - delta_ms) > 0.05:
                scale_fails.append(f"delta_ms={delta_ms:.3f} contradicts points diff={recomp_delta:.3f} ms")

    eff_limit_ms = gate_limit_ms
    phys_total_json = _finite_float_or_none(doc.get("physical_total_ms"))
    phys_floor_ms = (
        phys_total_json
        if (phys_total_json is not None and phys_total_json >= 0.0)
        else ((phys_ms + phys_comp_ms) if (phys_ms is not None and phys_ms >= 0.0) else None)
    )
    if phys_ms is not None and phys_ms >= 0.0:
        phys_lim = max(1.5, 2.5 * phys_ms, (1.75 * (phys_ms + phys_comp_ms)) if phys_comp_ms > 0.0 else 0.0)
        if eff_limit_ms is None:
            eff_limit_ms = phys_lim
        else:
            if abs(eff_limit_ms - phys_lim) > 0.05:
                scale_fails.append(f"gate_limit_ms={eff_limit_ms:.3f} ms disagrees with unified BW+WMMA floor={phys_lim:.3f} ms")
            eff_limit_ms = min(eff_limit_ms, phys_lim)

    if delta_ms is None or eff_limit_ms is None:
        scale_fails.append(f"missing delta_ms ({delta_ms}) or gate_limit_ms ({gate_limit_ms})")
    elif delta_ms > eff_limit_ms + 1e-9:
        scale_fails.append(f"delta_ms={delta_ms:.3f} ms > gate_limit_ms={eff_limit_ms:.3f} ms")

    # CAT3-R2-HIGH-2: C++ and Python share the exact unified BW+WMMA formula; never suppress doc["passed"] == False!
    if doc.get("passed") is False:
        scale_fails.append("reported passed=False")

    thrash_reported = int(_finite_float_or_none(doc.get("graph_thrash_captures")) or 0)
    thrash_points = sum(
        int(_finite_float_or_none(pt.get("graph_captures_delta")) or 0)
        for pt in points
        if isinstance(pt, dict)
    )
    thrash_total = max(thrash_reported, thrash_points)
    thrash_ok = thrash_total == 0

    scale_ok = len(scale_fails) == 0
    checks = [
        _make_waivable_check(
            f"{label}.scaling_delta_ms",
            scale_ok,
            (
                f"PASS (kv {doc.get('baseline_kv_tokens')}->{doc.get('max_kv_tokens')}: "
                f"delta_ms={delta_ms:.3f} <= gate_limit_ms={eff_limit_ms:.3f} ms, "
                f"phys_kv={phys_ms}, phys_comp={phys_comp_ms:.3f} ms)"
                if (scale_ok and delta_ms is not None and eff_limit_ms is not None)
                else f"FAIL: {'; '.join(scale_fails)}"
            ),
            waivers,
            metrics={
                "delta_ms": delta_ms,
                "gate_limit_ms": eff_limit_ms,
                "physical_kv_read_ms": phys_ms,
                "physical_attn_compute_ms": round(phys_comp_ms, 4),
                "physical_floor_ms": round(phys_floor_ms, 4) if phys_floor_ms is not None else None,
            },
        ),
        _make_waivable_check(
            f"{label}.zero_graph_thrash",
            thrash_ok,
            f"graph_thrash_captures={thrash_total} (reported={thrash_reported}, points_sum={thrash_points}; required 0)",
            waivers,
            metrics={"graph_thrash_captures": thrash_total},
        ),
    ]
    summary = {
        "source": str(path),
        "model_name": doc.get("model_name", ""),
        "baseline_kv_tokens": doc.get("baseline_kv_tokens"),
        "max_kv_tokens": doc.get("max_kv_tokens"),
        "delta_ms": delta_ms,
        "gate_limit_ms": eff_limit_ms,
        "graph_thrash_captures": thrash_total,
        "passed": scale_ok and thrash_ok,
    }
    return summary, checks


def audit_quant_slices_json(
    path: pathlib.Path,
    label: str = "quant_slices",
    min_slices: int = 36,
    waivers: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], List[CheckResult]]:
    """Ingest test_quant_slices.py JSON and verify overall_passed == True (36/36, 0.000 MiB spill)."""
    waivers = waivers or {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Expected JSON object in --quant-slices-json: {path}")

    overall_fails: List[str] = []
    has_overall = ("overall_passed" in doc) or ("all_passed" in doc)
    if not has_overall:
        overall_fails.append("missing overall_passed / all_passed verdict field")
    else:
        if "overall_passed" in doc and not bool(doc["overall_passed"]):
            overall_fails.append("overall_passed=False")
        if "all_passed" in doc and not bool(doc["all_passed"]):
            overall_fails.append("all_passed=False")

    pass4_skipped = bool(doc.get("pass4_skipped", False))
    for pkey in ("pass1_passed", "pass2_passed", "monotonicity_passed", "pass3_passed", "pass4_passed", "pass5_passed"):
        if pkey == "pass4_passed" and pass4_skipped:
            continue
        if pkey in doc and not bool(doc[pkey]):
            overall_fails.append(f"{pkey}=False")

    slices = doc.get("slices") if isinstance(doc.get("slices"), list) else []
    total_slices = len(slices) if slices else int(_finite_float_or_none(doc.get("slices_tested")) or 0)
    passed_slices = (
        sum(1 for s in slices if isinstance(s, dict) and bool(s.get("overall_pass", False)))
        if slices
        else (total_slices if (has_overall and not overall_fails) else 0)
    )
    failed_slice_names = [
        str(s.get("quant_name", "?"))
        for s in slices
        if isinstance(s, dict) and not bool(s.get("overall_pass", False))
    ]
    if total_slices < int(min_slices):
        overall_fails.append(f"slices_tested={total_slices} < required {min_slices}")
    if failed_slice_names:
        overall_fails.append(f"failed slices ({len(failed_slice_names)}): {', '.join(failed_slice_names[:6])}")

    doc_failures = doc.get("failures") if isinstance(doc.get("failures"), list) else []
    if doc_failures:
        overall_fails.append(f"{len(doc_failures)} failure(s): {doc_failures[0]}")

    # WDDM shared spill check across all slices (<= 0.1 MiB, target 0.000 MiB)
    spill_vals: List[float] = []
    spilling_slices: List[str] = []
    for s in slices:
        if not isinstance(s, dict):
            continue
        sp = _finite_float_or_none(s.get("peak_spill_mib"))
        if sp is not None:
            spill_vals.append(sp)
            if sp > 0.1 + 1e-9:
                spilling_slices.append(f"{s.get('quant_name', '?')}={sp:.3f} MiB")
    for top_sp_k in ("max_peak_spill_mib", "wddm_shared_spill_mib"):
        tsp = _finite_float_or_none(doc.get(top_sp_k))
        if tsp is not None:
            spill_vals.append(tsp)
            if tsp > 0.1 + 1e-9:
                spilling_slices.append(f"{top_sp_k}={tsp:.3f} MiB")

    max_spill_mib = max(spill_vals) if spill_vals else 0.0
    spill_ok = (len(spilling_slices) == 0) and (max_spill_mib <= 0.1 + 1e-9)
    overall_ok = len(overall_fails) == 0

    checks = [
        _make_waivable_check(
            f"{label}.overall_passed",
            overall_ok,
            (
                f"PASS ({passed_slices}/{total_slices} slices passed, arch={doc.get('gpu_arch', 'unknown')})"
                if overall_ok
                else f"FAIL ({passed_slices}/{total_slices}): {'; '.join(overall_fails[:5])}"
            ),
            waivers,
            metrics={"passed_slices": passed_slices, "total_slices": total_slices},
        ),
        _make_waivable_check(
            f"{label}.wddm_shared_spill",
            spill_ok,
            (
                f"max_peak_spill_mib={max_spill_mib:.3f} MiB across {len(spill_vals)} slice(s) (required <= 0.1 MiB)"
                if spill_ok
                else f"WDDM shared spill detected: {', '.join(spilling_slices[:5])}"
            ),
            waivers,
            metrics={"max_peak_spill_mib": round(max_spill_mib, 4)},
        ),
    ]
    summary = {
        "source": str(path),
        "gpu_arch": doc.get("gpu_arch", ""),
        "passed_slices": passed_slices,
        "total_slices": total_slices,
        "max_peak_spill_mib": round(max_spill_mib, 4),
        "overall_passed": overall_ok and spill_ok,
    }
    return summary, checks


def audit_bench_shapes_json(
    path: pathlib.Path,
    baseline_path: Optional[pathlib.Path] = None,
    label: str = "bench_shapes",
    waivers: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], List[CheckResult]]:
    """CAT3-HIGH-5: Ingest valinor-engine --bench-shapes JSON and enforce M1D aliasing & peak checks."""
    waivers = waivers or {}
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("cells"), list):
        raise ValueError(f"Expected JSON object with 'cells' array in --bench-shapes JSON: {path}")

    target_quants = ("FP8", "BF16", "F16", "Q8_0", "Q4_K")
    cells_by_qk: Dict[Tuple[str, int], float] = {}
    for c in doc["cells"]:
        if not isinstance(c, dict):
            continue
        if str(c.get("op", "")).lower() != "gemm":
            continue
        q = str(c.get("quant", "")).upper()
        k = int(_finite_float_or_none(c.get("k")) or 0)
        tf = _finite_float_or_none(c.get("tflops"))
        if q and k > 0 and tf is not None and tf > 0.0:
            cells_by_qk[(q, k)] = max(cells_by_qk.get((q, k), 0.0), tf)

    # 1. Pow2 (k=16384) vs non-pow2 (k=14336) cache-set aliasing dip <= 5%
    dip_fails: List[str] = []
    dip_metrics: Dict[str, float] = {}
    for q in target_quants:
        tf16 = cells_by_qk.get((q, 16384))
        tf14 = cells_by_qk.get((q, 14336))
        if tf16 is not None and tf14 is not None and tf14 > 0.0:
            dip_pct = (tf14 - tf16) / tf14 * 100.0
            dip_metrics[q] = round(dip_pct, 2)
            if dip_pct > 5.0:
                dip_fails.append(f"{q}: k16384={tf16:.1f} vs k14336={tf14:.1f} TFLOPS (dip={dip_pct:+.2f}% > 5.0%)")

    dip_ok = (len(dip_metrics) > 0) and (len(dip_fails) == 0)
    checks: List[CheckResult] = [
        _make_waivable_check(
            f"{label}.k16384_aliasing_dip",
            dip_ok,
            (
                f"PASS (k16384 vs k14336 aliasing dip <= 5.0%: {dip_metrics})"
                if dip_ok
                else f"FAIL: {'; '.join(dip_fails) if dip_fails else 'no k16384/k14336 target cells found'}"
            ),
            waivers,
            metrics={"dip_pct_by_quant": dip_metrics},
        )
    ]

    # 2. Optional baseline comparison: >= +15% improvement on k16384 across FP8/BF16/F16/Q8_0/Q4_K
    gain_metrics: Dict[str, float] = {}
    gain_ok = True
    if baseline_path is not None:
        bdoc = json.loads(baseline_path.read_text(encoding="utf-8"))
        base_by_qk: Dict[Tuple[str, int], float] = {}
        for c in (bdoc.get("cells") or []):
            if isinstance(c, dict) and str(c.get("op", "")).lower() == "gemm":
                q = str(c.get("quant", "")).upper()
                k = int(_finite_float_or_none(c.get("k")) or 0)
                tf = _finite_float_or_none(c.get("tflops"))
                if q and k > 0 and tf is not None and tf > 0.0:
                    base_by_qk[(q, k)] = max(base_by_qk.get((q, k), 0.0), tf)
        gain_fails: List[str] = []
        for q in target_quants:
            cur_tf = cells_by_qk.get((q, 16384))
            base_tf = base_by_qk.get((q, 16384))
            if cur_tf is not None and base_tf is not None and base_tf > 0.0:
                gain_pct = (cur_tf - base_tf) / base_tf * 100.0
                gain_metrics[q] = round(gain_pct, 2)
                if gain_pct < 15.0:
                    gain_fails.append(f"{q}: k16384 {base_tf:.1f}->{cur_tf:.1f} TFLOPS ({gain_pct:+.2f}% < +15.0%)")
        gain_ok = (len(gain_metrics) > 0) and (len(gain_fails) == 0)
        checks.append(
            _make_waivable_check(
                f"{label}.k16384_improvement_vs_baseline",
                gain_ok,
                (
                    f"PASS (k16384 >= +15.0% vs baseline: {gain_metrics})"
                    if gain_ok
                    else f"FAIL: {'; '.join(gain_fails) if gain_fails else 'no overlapping k16384 baseline cells'}"
                ),
                waivers,
                metrics={"gain_pct_by_quant": gain_metrics},
            )
        )

    # 3. Operating-clock FP16 WMMA peak efficiency on k16384 (195.0 TFLOPS gfx12 / 87.09 TFLOPS gfx11)
    gcn = str(doc.get("gcn_arch_name") or "").lower()
    fp16_peak = 195.0 if "gfx12" in gcn else (87.09 if "gfx11" in gcn else 0.0)
    eff_ok = True
    eff_metrics: Dict[str, float] = {}
    if fp16_peak > 0.0:
        eff_fails: List[str] = []
        for q in target_quants:
            tf16 = cells_by_qk.get((q, 16384))
            if tf16 is not None:
                pct = tf16 / fp16_peak * 100.0
                eff_metrics[q] = round(pct, 2)
                if pct < 80.0:
                    eff_fails.append(f"{q}: k16384={tf16:.1f} TFLOPS ({pct:.1f}% < 80.0% of {fp16_peak:.1f} TFLOPS)")
        eff_ok = (len(eff_metrics) > 0) and (len(eff_fails) == 0)
        checks.append(
            _make_waivable_check(
                f"{label}.k16384_fp16_peak_pct",
                eff_ok,
                (
                    f"PASS (k16384 >= 80.0% of {fp16_peak:.1f} TFLOPS operating FP16 peak: {eff_metrics})"
                    if eff_ok
                    else f"FAIL: {'; '.join(eff_fails) if eff_fails else 'no k16384 cells found'}"
                ),
                waivers,
                metrics={"fp16_peak_tflops": fp16_peak, "pct_by_quant": eff_metrics},
            )
        )

    summary = {
        "source": str(path),
        "gcn_arch_name": doc.get("gcn_arch_name"),
        "k16384_tflops": {q: round(cells_by_qk[(q, 16384)], 2) for q in target_quants if (q, 16384) in cells_by_qk},
        "aliasing_dip_pct": dip_metrics,
        "baseline_gain_pct": gain_metrics,
        "fp16_peak_pct": eff_metrics,
        "passed": dip_ok and gain_ok and eff_ok,
    }
    return summary, checks


def audit_mixed_gguf_vs_q4k(
    mixed_path: pathlib.Path,
    q4k_path: pathlib.Path,
    model_cfg: Dict[str, Any],
    waivers: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], List[CheckResult]]:
    """Mandate #4 / CAT3-HIGH-6 real mixed-quant GGUF sanity check: all-VRAM lower-BPW mixed beats host-streamed Q4_K."""
    waivers = waivers or {}
    mixed_t1 = parse_tier1_bench_json(mixed_path, model_cfg)
    q4k_t1 = parse_tier1_bench_json(q4k_path, model_cfg)

    m_wp = mixed_t1.get("weight_profile")
    q_wp = q4k_t1.get("weight_profile")
    wp_mismatch = bool(m_wp and q_wp and m_wp != q_wp)
    wp_err_detail = (
        f"weight_profile mismatch: mixed uses '{m_wp}' vs Q4_K uses '{q_wp}' — "
        "both Tier-1 reports must use the same ADR-0012 weight_profile"
        if wp_mismatch
        else (
            mixed_t1.get("weight_profile_error")
            or q4k_t1.get("weight_profile_error")
            or mixed_t1.get("weighted_decode_mismatch_error")
            or q4k_t1.get("weighted_decode_mismatch_error")
        )
    )
    wp_ok = (not wp_mismatch) and (wp_err_detail is None)

    m_p50 = float(mixed_t1.get("engine_bench_unprofiled_step_p50_ms") or 0.0)
    q_p50 = float(q4k_t1.get("engine_bench_unprofiled_step_p50_ms") or 0.0)
    m_dec = float(mixed_t1.get("weighted_decode_tok_s") or 0.0)
    q_dec = float(q4k_t1.get("weighted_decode_tok_s") or 0.0)

    p50_ok = (m_p50 > 0.0) and (q_p50 > 0.0) and (m_p50 < q_p50)
    dec_ok = wp_ok and (m_dec > 0.0) and (q_dec > 0.0) and (m_dec > q_dec)
    p50_delta_pct = ((m_p50 - q_p50) / q_p50 * 100.0) if q_p50 > 0.0 else 0.0
    dec_delta_pct = ((m_dec - q_dec) / q_dec * 100.0) if q_dec > 0.0 else 0.0

    checks: List[CheckResult] = []
    if m_wp or q_wp or not wp_ok:
        checks.append(
            CheckResult(
                name="mixed_gguf_vs_q4k.weight_profile_match",
                passed=wp_ok,
                detail=(
                    f"both Tier-1 reports use weight_profile={m_wp or q_wp!r}"
                    if wp_ok
                    else f"FAIL: {wp_err_detail}"
                ),
            )
        )
    checks.extend([
        _make_waivable_check(
            "mixed_gguf_vs_q4k.update_p50_ms",
            p50_ok,
            f"mixed update_p50_ms={m_p50:.2f} ms < Q4_K={q_p50:.2f} ms ({p50_delta_pct:+.2f}%)",
            waivers,
            metrics={"mixed_update_p50_ms": m_p50, "q4k_update_p50_ms": q_p50},
        ),
        _make_waivable_check(
            "mixed_gguf_vs_q4k.weighted_decode_tok_s",
            dec_ok,
            f"mixed weighted_decode_tok_s={m_dec:.2f} t/s > Q4_K={q_dec:.2f} t/s ({dec_delta_pct:+.2f}%)",
            waivers,
            metrics={"mixed_weighted_decode_tok_s": m_dec, "q4k_weighted_decode_tok_s": q_dec},
        ),
    ])

    # CAT3-HIGH-6: Validate prefill_tps when both Tier-1 JSONs include prefill sweep points!
    m_pf_map = mixed_t1.get("prefill") if isinstance(mixed_t1.get("prefill"), dict) else {}
    q_pf_map = q4k_t1.get("prefill") if isinstance(q4k_t1.get("prefill"), dict) else {}
    common_depths = sorted(set(m_pf_map.keys()) & set(q_pf_map.keys()), key=lambda s: int(s))
    pf_ok = True
    pf_ratios: Dict[str, float] = {}
    if common_depths:
        # [CONCESSION G1D-W3, approved 2026-12-30, see CONCESSIONS-AND-WAIVERS.md]:
        # On gfx1201, mixed sub-4-bit codebook GGUFs (e.g. Ora-2.5bpw using IQ2_*/IQ3_*/IQ1_*/Q6_K)
        # execute ~2x more VALU/LUT instructions per weight byte (154-167 TFLOPS harmonic ceiling =
        # 91.1% of Q4_K's 181.1 TFLOPS). Enforce >= 0.90 (90% of Q4_K) for mixed sub-4-bit codebook
        # GGUFs while strictly preserving >= 0.98 (98% of Q4_K) for >= 4-bit quants!
        m_qlabel = str(mixed_t1.get("quant_label") or "").upper()
        m_hint = f"{m_qlabel} {mixed_t1.get('model_name', '')} {mixed_path.name}".lower()
        m_bytes = int(mixed_t1.get("active_weight_bytes") or 0)
        q_bytes = int(q4k_t1.get("active_weight_bytes") or 0)
        is_sub4_codebook = (
            m_qlabel.startswith(("IQ1", "IQ2", "IQ3", "Q2", "Q3"))
            or any(tok in m_hint for tok in ("ora", "2.5bpw", "3bpw", "iq1_", "iq2_", "iq3_", "q2_", "q3_"))
            or (m_bytes > 0 and q_bytes > 0 and m_bytes < int(q_bytes * 0.80))
        )
        k_mixed_prefill_min_ratio = 0.90 if is_sub4_codebook else 0.98
        w3_tag = (
            " [CONCESSION G1D-W3, approved 2026-12-30, see CONCESSIONS-AND-WAIVERS.md]"
            if is_sub4_codebook
            else ""
        )
        pf_fails: List[str] = []
        for dk in common_depths:
            mv = float(m_pf_map[dk])
            qv = float(q_pf_map[dk])
            if qv > 0.0:
                delta_pct = (mv - qv) / qv * 100.0
                pf_ratios[dk] = round(delta_pct, 2)
                if mv < qv * k_mixed_prefill_min_ratio:
                    pf_fails.append(
                        f"depth={dk}: mixed {mv:.1f} < {k_mixed_prefill_min_ratio * 100.0:.0f}% Q4_K "
                        f"({qv * k_mixed_prefill_min_ratio:.1f} t/s; Q4_K={qv:.1f}, {delta_pct:+.2f}%)"
                    )
        pf_ok = len(pf_fails) == 0
        checks.append(
            _make_waivable_check(
                "mixed_gguf_vs_q4k.prefill_tps",
                pf_ok,
                (
                    f"PASS (all-VRAM {'sub-4-bit codebook' if is_sub4_codebook else '>=4-bit'} prefill clears "
                    f"{k_mixed_prefill_min_ratio * 100.0:.0f}% Q4_K floor across {common_depths}: {pf_ratios})"
                    + w3_tag
                    if pf_ok
                    else f"FAIL: {'; '.join(pf_fails)}{w3_tag}"
                ),
                waivers,
                metrics={
                    "mixed_prefill": m_pf_map,
                    "q4k_prefill": q_pf_map,
                    "delta_pct": pf_ratios,
                    "min_ratio": k_mixed_prefill_min_ratio,
                    "is_sub4_codebook": is_sub4_codebook,
                },
            )
        )

    summary = {
        "mixed_source": str(mixed_path),
        "q4k_source": str(q4k_path),
        "mixed_weight_profile": m_wp,
        "q4k_weight_profile": q_wp,
        "mixed_update_p50_ms": m_p50,
        "q4k_update_p50_ms": q_p50,
        "mixed_weighted_decode_tok_s": m_dec,
        "q4k_weighted_decode_tok_s": q_dec,
        "prefill_delta_pct": pf_ratios,
        "passed": wp_ok and p50_ok and dec_ok and pf_ok,
    }
    return summary, checks


def run_hardening_subprocess_audit(
    check_name: str,
    script_filename: str,
    script_args: Sequence[str],
    waivers: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], CheckResult]:
    """Run one of the WP-H1..H5 stdlib static audit scripts as a subprocess gate."""
    waivers = waivers or {}
    script_path = pathlib.Path(__file__).resolve().parent / script_filename
    if not script_path.is_file():
        chk = _make_waivable_check(
            check_name,
            False,
            f"hardening audit script not found: {script_path}",
            waivers,
        )
        return {"script": str(script_path), "returncode": 2, "passed": False}, chk

    cmd = [sys.executable, str(script_path), *script_args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60.0, check=False)
    passed = proc.returncode == 0
    out_lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    err_lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
    if passed:
        headline = out_lines[-1] if out_lines else f"{script_filename} exited 0"
    else:
        headline = (
            "; ".join(err_lines[:3])
            if err_lines
            else (out_lines[-1] if out_lines else f"{script_filename} exited {proc.returncode}")
        )
    chk = _make_waivable_check(
        check_name,
        passed,
        f"rc={proc.returncode}: {headline}",
        waivers,
        metrics={"returncode": proc.returncode, "script": script_filename},
    )
    summary = {
        "script": str(script_path),
        "args": list(script_args),
        "returncode": proc.returncode,
        "passed": passed,
        "summary": headline,
    }
    return summary, chk


# ---------------------------------------------------------------------------
# Gate Orchestrator
# ---------------------------------------------------------------------------

def parse_waivers(raw_waivers: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in raw_waivers:
        if ":" not in item:
            raise ValueError(f"Invalid --waiver '{item}': expected '<cell>:<reason>'")
        cell, reason = item.split(":", 1)
        out[cell.strip()] = reason.strip()
    return out


def run_gate(cfg: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    checks: List[CheckResult] = []
    dev_proxy = bool(cfg.get("dev_proxy", False))
    enforce_hardening = bool(cfg.get("hardening", False))
    enforce_autopilot_drift = bool(cfg.get("autopilot_drift", False))
    report: Dict[str, Any] = {
        "provenance_tier": PROVENANCE_TIER_DEV_PROXY if dev_proxy else PROVENANCE_TIER_STANDARD,
        "preset": cfg.get("preset"),
        "waivers": cfg.get("waivers", {}),
        "metrics": {},
        "roofline": {},
        "rocprofv3": {},
        "coverage": {},
        "hardening": {},
    }

    preset_name = cfg.get("preset")
    preset = PRESETS.get(preset_name, {}) if preset_name else {}

    min_bb_version = str(cfg.get("min_bb_version") or preset.get("min_bb_version") or "26.12.2.2")
    allow_warm_cache = bool(cfg.get("allow_warm_cache", False))
    legacy_tol = float(cfg.get("legacy_tolerance_pct", 2.0))
    self_tol = 0.0 if cfg.get("strict_self") else float(cfg.get("self_tolerance_pct", 2.0))
    max_offloaded = int(
        cfg["max_offloaded_layers"]
        if cfg.get("max_offloaded_layers") is not None
        else preset.get("max_offloaded_layers", 7)
    )
    max_non_compute = float(
        cfg["max_non_compute_pct"]
        if cfg.get("max_non_compute_pct") is not None
        else preset.get("max_non_compute_pct", 15.0)
    )
    max_wall_profiled = float(preset.get("max_wall_profiled_pct", 23.0))
    max_wall_unprofiled = float(preset.get("max_wall_unprofiled_pct", 18.5))
    tp_max_wall_profiled = (
        float(preset["tp_max_wall_profiled_pct"])
        if preset.get("tp_max_wall_profiled_pct") is not None
        else None
    )
    tp_max_wall_unprofiled = (
        float(preset["tp_max_wall_unprofiled_pct"])
        if preset.get("tp_max_wall_unprofiled_pct") is not None
        else None
    )
    tp_wall_concession_tag = preset.get("tp_wall_concession_tag")
    min_line_cov = float(cfg.get("min_line_cov", preset.get("min_line_cov_pct", 95.0)))
    min_branch_cov = float(cfg.get("min_branch_cov", preset.get("min_branch_cov_pct", 90.0)))
    rdna4_fp16_unpack = bool(cfg.get("rdna4_fp16_unpack", False))
    waivers: Dict[str, str] = dict(cfg.get("waivers", {}))

    model_cfg = dict(preset.get("model", {}))
    model_cfg.update(cfg.get("model", {}))

    hw_linux = dict(preset.get("hw_cal_defaults", {}).get("linux_1x", {}))
    hw_win = dict(preset.get("hw_cal_defaults", {}).get("win_1x", {}))
    hw_linux_explicit_keys: Set[str] = set()
    hw_win_explicit_keys: Set[str] = set()

    if cfg.get("hw_cal_linux"):
        ov_l = load_hw_cal_overrides(pathlib.Path(cfg["hw_cal_linux"]))
        hw_linux.update(ov_l)
        hw_linux_explicit_keys = set(ov_l.keys())
    if cfg.get("hw_cal_win"):
        ov_w = load_hw_cal_overrides(pathlib.Path(cfg["hw_cal_win"]))
        hw_win.update(ov_w)
        hw_win_explicit_keys = set(ov_w.keys())

    # Load baselines (preset defaults overridden by explicit files/config dicts)
    preset_wp: Optional[str] = cfg.get("baseline_weight_profile") or preset.get("baseline_weight_profile")
    legacy_wp: Optional[str] = preset_wp
    self_wp: Optional[str] = preset_wp
    target_wp: Optional[str] = preset_wp

    legacy_base: Dict[str, Dict[str, float]] = json.loads(json.dumps(preset.get("legacy_baseline", {})))
    if cfg.get("legacy_baseline_path"):
        lb_raw = json.loads(pathlib.Path(cfg["legacy_baseline_path"]).read_text(encoding="utf-8"))
        if isinstance(lb_raw, dict):
            if isinstance(lb_raw.get("weight_profile"), str) and lb_raw["weight_profile"].strip():
                legacy_wp = lb_raw["weight_profile"].strip()
            for k, v in lb_raw.items():
                if isinstance(v, dict):
                    legacy_base[k] = v
    if isinstance(cfg.get("legacy_baseline"), dict):
        if isinstance(cfg["legacy_baseline"].get("weight_profile"), str) and cfg["legacy_baseline"]["weight_profile"].strip():
            legacy_wp = cfg["legacy_baseline"]["weight_profile"].strip()
        for k, v in cfg["legacy_baseline"].items():
            if isinstance(v, dict):
                legacy_base.setdefault(k, {}).update(v)

    self_base: Dict[str, Dict[str, float]] = json.loads(json.dumps(preset.get("self_baseline", {})))
    if cfg.get("self_baseline_path"):
        sb_raw = json.loads(pathlib.Path(cfg["self_baseline_path"]).read_text(encoding="utf-8"))
        if isinstance(sb_raw, dict):
            if isinstance(sb_raw.get("weight_profile"), str) and sb_raw["weight_profile"].strip():
                self_wp = sb_raw["weight_profile"].strip()
            for k, v in sb_raw.items():
                if isinstance(v, dict):
                    self_base[k] = v
    if isinstance(cfg.get("self_baseline"), dict):
        if isinstance(cfg["self_baseline"].get("weight_profile"), str) and cfg["self_baseline"]["weight_profile"].strip():
            self_wp = cfg["self_baseline"]["weight_profile"].strip()
        for k, v in cfg["self_baseline"].items():
            if isinstance(v, dict):
                self_base.setdefault(k, {}).update(v)

    hard_targets: Dict[str, Dict[str, float]] = json.loads(json.dumps(preset.get("hard_targets", {})))
    if isinstance(cfg.get("hard_targets"), dict):
        if isinstance(cfg["hard_targets"].get("weight_profile"), str) and cfg["hard_targets"]["weight_profile"].strip():
            target_wp = cfg["hard_targets"]["weight_profile"].strip()
        for k, v in cfg["hard_targets"].items():
            if isinstance(v, dict):
                hard_targets.setdefault(k, {}).update(v)

    # Optional rocprofv3 JSON (also carries hw_cal, engine roofline, and default-Autopilot TTFT probes)
    rocprof_json_doc: Optional[Dict[str, Any]] = None
    if cfg.get("rocprof_json"):
        rp_path = pathlib.Path(cfg["rocprof_json"])
        rocprof_json_doc = json.loads(rp_path.read_text(encoding="utf-8"))
        if isinstance(rocprof_json_doc.get("hw_cal"), dict):
            for k, v in load_hw_cal_overrides(rp_path).items():
                if k not in hw_linux_explicit_keys:
                    hw_linux[k] = v
        rp_summary, rp_checks = audit_rocprof_json(
            rp_path,
            max_non_compute_pct=max_non_compute,
            topology_filter=cfg.get("rocprof_topology"),
            waivers=waivers,
            max_wall_profiled_pct=max_wall_profiled,
            max_wall_unprofiled_pct=max_wall_unprofiled,
            tp_max_wall_profiled_pct=tp_max_wall_profiled,
            tp_max_wall_unprofiled_pct=tp_max_wall_unprofiled,
            tp_wall_concession_tag=tp_wall_concession_tag,
        )
        report["rocprofv3"]["json"] = rp_summary
        checks.extend(rp_checks)

    # Raw rocprofv3 kernel trace CSV(s)
    bare_step_ms_cfg = cfg.get("rocprof_bare_step_ms")
    bare_step_ms_val = float(bare_step_ms_cfg) if bare_step_ms_cfg is not None else None
    for csv_item in cfg.get("rocprof_csv", []):
        csv_summary, csv_checks = analyze_rocprof_csv(
            pathlib.Path(csv_item),
            max_non_compute_pct=max_non_compute,
            waivers=waivers,
            bare_step_ms=bare_step_ms_val,
            max_wall_profiled_pct=max_wall_profiled,
            max_wall_unprofiled_pct=max_wall_unprofiled,
            tp_max_wall_profiled_pct=tp_max_wall_profiled,
            tp_max_wall_unprofiled_pct=tp_max_wall_unprofiled,
            tp_wall_concession_tag=tp_wall_concession_tag,
        )
        report["rocprofv3"].setdefault("csv", []).append(csv_summary)
        checks.extend(csv_checks)

    # Optional warm TTFT probe overrides (apples-to-apples default Autopilot --cache-prompt ON)
    ttft_probes: Dict[str, float] = {}
    probe_src = None
    if cfg.get("ttft_probe_json"):
        raw_probe = json.loads(pathlib.Path(cfg["ttft_probe_json"]).read_text(encoding="utf-8"))
        probe_src = (
            raw_probe["default_autopilot_short_ttft_probe"]
            if isinstance(raw_probe, dict) and isinstance(raw_probe.get("default_autopilot_short_ttft_probe"), dict)
            else raw_probe
        )
    elif rocprof_json_doc and isinstance(rocprof_json_doc.get("default_autopilot_short_ttft_probe"), dict):
        probe_src = rocprof_json_doc["default_autopilot_short_ttft_probe"]
    if isinstance(probe_src, dict):
        for src_k, topo_k in (("1x_rx7900xt", "linux_1x"), ("linux_1x", "linux_1x"), ("2x_rx7900xt_tp2", "linux_2x"), ("linux_2x", "linux_2x")):
            if isinstance(probe_src.get(src_k), dict) and "ttft_p50_ms" in probe_src[src_k]:
                ttft_probes[topo_k] = float(probe_src[src_k]["ttft_p50_ms"])
    ttft_warm_explicit: Dict[str, float] = {}
    if cfg.get("ttft_linux_1x") is not None:
        ttft_warm_explicit["linux_1x"] = float(cfg["ttft_linux_1x"])

    # Optional Tier 1 (valinor-engine --bench-json) inputs
    tier1_map_cfg = {
        "linux_1x": cfg.get("tier1_linux_1x"),
        "linux_2x": cfg.get("tier1_linux_2x"),
        "win_1x": cfg.get("tier1_win"),
    }
    tier1_metrics: Dict[str, Dict[str, Any]] = {}
    for t_key, t_path in tier1_map_cfg.items():
        if not t_path:
            continue
        parsed_t1 = parse_tier1_bench_json(pathlib.Path(t_path), model_cfg)
        tier1_metrics[t_key] = parsed_t1
        report.setdefault("tier1", {})[t_key] = parsed_t1
        t1_wp = parsed_t1.get("weight_profile")
        t1_err = parsed_t1.get("weight_profile_error") or parsed_t1.get("weighted_decode_mismatch_error")
        if t1_wp is not None or t1_err is not None:
            checks.append(
                CheckResult(
                    name=f"{t_key}.tier1_weight_profile_consistency",
                    passed=(t1_err is None),
                    detail=(
                        f"Tier-1 weight_profile={t1_wp!r} verified consistent"
                        if t1_err is None
                        else f"FAIL: {t1_err}"
                    ),
                )
            )

    # Fallback hardware calibration from Tier 1 when explicit --hw-cal-* wasn't provided
    if "linux_1x" in tier1_metrics and "sustained_read_gbps" not in hw_linux_explicit_keys:
        if "calibrated_read_gbps" in tier1_metrics["linux_1x"] and not (
            isinstance(rocprof_json_doc, dict) and isinstance(rocprof_json_doc.get("hw_cal"), dict)
        ):
            hw_linux["sustained_read_gbps"] = float(tier1_metrics["linux_1x"]["calibrated_read_gbps"])
    if "win_1x" in tier1_metrics:
        if "sustained_read_gbps" not in hw_win_explicit_keys and "calibrated_read_gbps" in tier1_metrics["win_1x"]:
            hw_win["sustained_read_gbps"] = float(tier1_metrics["win_1x"]["calibrated_read_gbps"])
        if "pcie_h2d_gbps" not in hw_win_explicit_keys and "calibrated_pcie_h2d_gbps" in tier1_metrics["win_1x"]:
            hw_win["pcie_h2d_gbps"] = float(tier1_metrics["win_1x"]["calibrated_pcie_h2d_gbps"])

    # Parse BetterBench (standard Tier 3) or dev_server_bench.py (--dev-proxy Tier 2) JSONs
    bb_map = {
        "linux_1x": cfg.get("bb_linux_1x"),
        "linux_2x": cfg.get("bb_linux_2x"),
        "win_1x": cfg.get("bb_win_1x"),
    }
    topo_metrics: Dict[str, Dict[str, Any]] = {}
    dev_proxy_raw: Dict[str, Dict[str, Any]] = {}
    for topo_key, bb_path in bb_map.items():
        if not bb_path:
            continue
        if dev_proxy:
            rec, bb_checks, raw_doc = audit_dev_proxy_json(
                pathlib.Path(bb_path),
                topology_label=topo_key,
                allow_warm_cache=allow_warm_cache,
                waivers=waivers,
                enforce_hardening=enforce_hardening,
                enforce_autopilot_drift=enforce_autopilot_drift,
            )
            dev_proxy_raw[topo_key] = raw_doc
        else:
            rec, bb_checks = audit_betterbench_json(
                pathlib.Path(bb_path),
                topology_label=topo_key,
                min_version=min_bb_version,
                allow_warm_cache=allow_warm_cache,
            )
            rec["weight_profile"] = WEIGHT_PROFILE_LEGACY
        if rec.get("ttft_cold_ms") is not None:
            rec["cold_ttft_ms"] = float(rec["ttft_cold_ms"])
        if topo_key in ttft_probes:
            rec["ttft_autopilot_ms"] = ttft_probes[topo_key]
            rec["ttft_ms"] = ttft_probes[topo_key]
            rec["warm_ttft_ms"] = ttft_probes[topo_key]
        if topo_key in ttft_warm_explicit:
            rec["warm_ttft_ms"] = ttft_warm_explicit[topo_key]
        elif "warm_ttft_ms" not in rec and rec.get("phase4_warm_ttft_ms") is not None:
            rec["warm_ttft_ms"] = float(rec["phase4_warm_ttft_ms"])
        topo_metrics[topo_key] = rec
        report["metrics"][topo_key] = rec
        checks.extend(bb_checks)

    # Optional -np 8 multi-stream concurrency JSON
    if cfg.get("np8_json"):
        np8_doc = json.loads(pathlib.Path(cfg["np8_json"]).read_text(encoding="utf-8"))
        cblk = np8_doc.get("concurrent_s8_np8", np8_doc)
        np8_tps = float(cblk.get("best_chat_aggregate_decode_tok_per_s", cblk.get("np8_tps", 0.0)))
        topo_metrics.setdefault("linux_2x", {})["np8_tps"] = np8_tps
        report["metrics"].setdefault("linux_2x", {})["np8_tps"] = np8_tps

    # Compare every measured topology cell against Legacy (<= 2%), Self-Ratchet, and Hard Targets
    headline_keys = (
        "decode_tps",
        "p50_ms",
        "p99_ms",
        "ttft_ms",
        "cold_ttft_ms",
        "warm_ttft_ms",
        "prefill_2k",
        "prefill_8k",
        "prefill_16k",
        "prefill_32k",
        "np8_tps",
    )
    for topo_key, metrics in topo_metrics.items():
        measured_wp = metrics.get("weight_profile")
        has_weighted_measured = any(
            (m in metrics and metrics[m] is not None) for m in WEIGHTED_HEADLINE_METRICS
        )
        mismatched_sources: List[str] = []
        blocked_modes: Set[str] = set()
        if measured_wp and has_weighted_measured:
            for mode_lbl, expected_wp, base_map in (
                ("legacy", legacy_wp, legacy_base),
                ("self", self_wp, self_base),
                ("target", target_wp, hard_targets),
            ):
                base_topo = base_map.get(topo_key, {})
                has_weighted_base = any(m in base_topo for m in WEIGHTED_HEADLINE_METRICS)
                if has_weighted_base and expected_wp and measured_wp != expected_wp:
                    blocked_modes.add(mode_lbl)
                    mismatched_sources.append(f"{mode_lbl}={expected_wp}")
        if mismatched_sources:
            checks.append(
                CheckResult(
                    name=f"{topo_key}.weight_profile_mismatch",
                    passed=False,
                    detail=(
                        f"weight_profile mismatch on {topo_key}: measured '{measured_wp}' vs baseline(s) "
                        f"[{', '.join(mismatched_sources)}]. Cannot compare weighted decode metrics across "
                        f"ADR-0012 profiles — re-run dev_server_bench.py with --legacy for legacy_bb6 "
                        f"Gate G1C/G1D baselines, or supply matching '{measured_wp}' baselines."
                    ),
                )
            )
        for mkey in headline_keys:
            if mkey not in metrics or metrics[mkey] is None:
                continue
            val = float(metrics[mkey])
            cell_id = f"{topo_key}.{mkey}"
            is_weighted = mkey in WEIGHTED_HEADLINE_METRICS
            if (not (is_weighted and "legacy" in blocked_modes)) and (mkey in legacy_base.get(topo_key, {})):
                cr = evaluate_metric_comparison(
                    cell_id, mkey, val, float(legacy_base[topo_key][mkey]), legacy_tol, "legacy", waivers
                )
                if preset_name == "muse-g1d" and topo_key == "linux_1x" and mkey in ("cold_ttft_ms", "warm_ttft_ms"):
                    cr.detail += " [CONCESSION G1D-W2, approved 2026-12-30, see CONCESSIONS-AND-WAIVERS.md]"
                if mkey == "decode_tps" and preset.get("legacy_decode_note"):
                    cr.detail += str(preset["legacy_decode_note"])
                checks.append(cr)
            if (not (is_weighted and "self" in blocked_modes)) and (mkey in self_base.get(topo_key, {})):
                self_ref = float(self_base[topo_key][mkey])
                if mkey == "ttft_ms" and topo_key in ttft_probes and "ttft_warm_probe_ms" in self_base.get(topo_key, {}):
                    self_ref = float(self_base[topo_key]["ttft_warm_probe_ms"])
                cr = evaluate_metric_comparison(
                    cell_id, mkey, val, self_ref, self_tol, "self", waivers
                )
                if preset_name == "muse-g1d" and topo_key == "linux_1x" and mkey == "cold_ttft_ms":
                    cr.detail += " [CONCESSION G1D-W2, approved 2026-12-30, see CONCESSIONS-AND-WAIVERS.md]"
                checks.append(cr)
                if (
                    mkey == "ttft_ms"
                    and topo_key in ttft_probes
                    and "ttft_warm_probe_ms" in self_base.get(topo_key, {})
                    and metrics.get("ttft_cold_ms") is not None
                ):
                    checks.append(
                        evaluate_metric_comparison(
                            f"{topo_key}.ttft_cold_ms",
                            "ttft_ms",
                            float(metrics["ttft_cold_ms"]),
                            float(self_base[topo_key]["ttft_ms"]),
                            self_tol,
                            "self",
                            waivers,
                        )
                    )
            if (not (is_weighted and "target" in blocked_modes)) and (mkey in hard_targets.get(topo_key, {})):
                cr = evaluate_metric_comparison(
                    cell_id, mkey, val, float(hard_targets[topo_key][mkey]), 0.0, "target", waivers
                )
                if preset_name == "muse-g1d" and topo_key == "linux_1x" and mkey == "warm_ttft_ms":
                    cr.detail += " [CONCESSION G1D-W2, approved 2026-12-30, see CONCESSIONS-AND-WAIVERS.md]"
                checks.append(cr)
        # Preserve short-probe self-ratchet when --ttft-probe-json is supplied on split cold/warm topologies
        if (
            topo_key in ttft_probes
            and "ttft_ms" not in self_base.get(topo_key, {})
            and "ttft_warm_probe_ms" in self_base.get(topo_key, {})
        ):
            checks.append(
                evaluate_metric_comparison(
                    f"{topo_key}.ttft_warm_probe_ms",
                    "warm_ttft_ms",
                    float(ttft_probes[topo_key]),
                    float(self_base[topo_key]["ttft_warm_probe_ms"]),
                    self_tol,
                    "self",
                    waivers,
                )
            )

    # Calibrated Roofline: dense fixed-weight/fixed-FLOP checks (M1 Muse) vs MoE telemetry + WDDM spill (M2+)
    is_moe_preset = bool(preset.get("is_moe", False))
    cal_roof_blk = (
        rocprof_json_doc.get("calibrated_roofline_efficiency", {}).get("1x_rx7900xt_engine", {})
        if isinstance(rocprof_json_doc, dict)
        else {}
    )
    t1_l1 = tier1_metrics.get("linux_1x")
    if is_moe_preset and (topo_metrics or tier1_metrics or cal_roof_blk):
        # [CONCESSION G2-W4, approved 2026-12-31, see CONCESSIONS-AND-WAIVERS.md]:
        # Sparse MoE routed active-expert weight/FLOP footprints vary per token, so dense
        # fixed-weight/fixed-FLOP roofline floors are skipped and replaced by rocprofv3 overhead
        # (<=15% active), WDDM 0 MiB spill / DXGI LocalBudget, and <=2% legacy / hard-target gates.
        moe_roofline_note = (
            f"Dense fixed-weight/fixed-FLOP roofline floors skipped for sparse MoE preset "
            f"'{preset_name}' (routed active-expert footprint varies per token; "
            f"enforced via rocprofv3 overhead, WDDM 0 MiB spill, and <=2% legacy / hard-target gates) "
            f"[CONCESSION G2-W4, approved 2026-12-31, see CONCESSIONS-AND-WAIVERS.md]"
        )
        report["roofline"]["moe_dense_roofline_skipped"] = True
        report["roofline"]["moe_roofline_note"] = moe_roofline_note
        checks.append(
            CheckResult(
                name="moe.roofline_scope",
                passed=True,
                detail=moe_roofline_note,
            )
        )
    if (not is_moe_preset) and ("linux_1x" in topo_metrics or t1_l1 or (cal_roof_blk and not dev_proxy)):
        sustained_read = float(hw_linux.get("sustained_read_gbps", 782.64))
        total_bytes = float(model_cfg.get("total_spec_weight_bytes", 16_795_044_256))
        if t1_l1 and float(t1_l1.get("engine_bench_unprofiled_step_p50_ms") or 0.0) > 0.0:
            p50_ms = float(t1_l1["engine_bench_unprofiled_step_p50_ms"])
            eff_gbps = total_bytes / (p50_ms * 1e6)
            l1_dec_src = "tier1_engine"
        elif (not dev_proxy) and "decode_target_plus_dflash2_gbps" in cal_roof_blk:
            eff_gbps = float(cal_roof_blk["decode_target_plus_dflash2_gbps"])
            l1_dec_src = "rocprof_json"
        elif (not dev_proxy) and "decode_update_p50_ms" in cal_roof_blk:
            p50_ms = float(cal_roof_blk["decode_update_p50_ms"])
            eff_gbps = (total_bytes / (p50_ms * 1e6)) if p50_ms > 0 else 0.0
            l1_dec_src = "rocprof_json"
        else:
            p50_ms = float(topo_metrics.get("linux_1x", {}).get("p50_ms", 0.0))
            eff_gbps = (total_bytes / (p50_ms * 1e6)) if p50_ms > 0 else 0.0
            l1_dec_src = "tier2_http" if dev_proxy else "betterbench_http"

        read_ratio_pct = (eff_gbps / sustained_read * 100.0) if sustained_read > 0 else 0.0
        report["roofline"]["linux_1x_decode_read_pct"] = round(read_ratio_pct, 2)
        src_suffix = f" [{l1_dec_src}]" if (dev_proxy or t1_l1) else ""
        checks.append(
            CheckResult(
                name="linux_1x.roofline_decode_vram_read",
                passed=(read_ratio_pct >= 75.0 - 1e-9),
                detail=f"{eff_gbps:.2f} / {sustained_read:.2f} GB/s = {read_ratio_pct:.2f}% (floor >= 75.0%){src_suffix}",
            )
        )

        # 1x Linux RDNA3 prefill FP16 WMMA (>= 65%)
        wmma_ceil = float(hw_linux.get("wmma_tflops", 87.09))
        flops_per_tok = float(model_cfg.get("prefill_linear_flops_per_tok", 47_492_104_192)) + float(
            model_cfg.get("prefill_attn_flops_per_tok_at_2048", 872_415_232)
        )
        if dev_proxy and "prefill_2k" in topo_metrics.get("linux_1x", {}):
            pp2k = float(topo_metrics["linux_1x"]["prefill_2k"])
            ach_tflops = pp2k * flops_per_tok / 1e12
        elif (not dev_proxy) and "prefill_2048_achieved_tflops" in cal_roof_blk:
            ach_tflops = float(cal_roof_blk["prefill_2048_achieved_tflops"])
        elif t1_l1 and "prefill_2k" in t1_l1:
            pp2k = float(t1_l1["prefill_2k"])
            ach_tflops = pp2k * flops_per_tok / 1e12
        else:
            pp2k = float(cal_roof_blk.get("prefill_2048_tok_s", topo_metrics.get("linux_1x", {}).get("prefill_2k", 0.0)))
            ach_tflops = pp2k * flops_per_tok / 1e12
        wmma_pct = (ach_tflops / wmma_ceil * 100.0) if wmma_ceil > 0 else 0.0
        report["roofline"]["linux_1x_prefill_wmma_pct"] = round(wmma_pct, 2)
        checks.append(
            CheckResult(
                name="linux_1x.roofline_prefill_rdna3_wmma",
                passed=(wmma_pct >= 65.0 - 1e-9),
                detail=f"{ach_tflops:.2f} / {wmma_ceil:.2f} TFLOPS = {wmma_pct:.2f}% (floor >= 65.0%)",
            )
        )

    # Calibrated Roofline: 1x Windows RDNA4 prefill WMMA (>= 65% native / >= 48% if --rdna4-fp16-unpack)
    if (not is_moe_preset) and "win_1x" in topo_metrics and "prefill_2k" in topo_metrics["win_1x"]:
        win_wmma_ceil = float(hw_win.get("wmma_tflops", 195.0))
        flops_per_tok = float(model_cfg.get("prefill_linear_flops_per_tok", 47_492_104_192)) + float(
            model_cfg.get("prefill_attn_flops_per_tok_at_2048", 872_415_232)
        )
        win_pp2k = float(topo_metrics["win_1x"]["prefill_2k"])
        win_tflops = win_pp2k * flops_per_tok / 1e12
        win_wmma_pct = (win_tflops / win_wmma_ceil * 100.0) if win_wmma_ceil > 0 else 0.0
        rdna4_floor = 48.0 if rdna4_fp16_unpack else 65.0
        cell_name = "win_1x.roofline_prefill_rdna4_wmma"
        passed = win_wmma_pct >= rdna4_floor - 1e-9
        w_reason = waivers.get(cell_name, "")
        waived = (not passed) and bool(w_reason)
        report["roofline"]["win_1x_prefill_wmma_pct"] = round(win_wmma_pct, 2)
        checks.append(
            CheckResult(
                name=cell_name,
                passed=(passed or waived),
                waived=waived,
                waiver_reason=w_reason,
                detail=(
                    f"{win_tflops:.2f} / {win_wmma_ceil:.2f} TFLOPS = {win_wmma_pct:.2f}% "
                    f"(floor >= {rdna4_floor:.1f}%{' [fp16-unpack]' if rdna4_fp16_unpack else ' [native WMMA]'})"
                    + (f" [WAIVED: {w_reason}]" if waived else "")
                ),
            )
        )

    # Windows PerfMon + DENSE_HOST_STREAM dual-ceiling roofline (or MoE WDDM 0 MiB spill + DXGI LocalBudget)
    if is_moe_preset:
        win_raw_doc = dev_proxy_raw.get("win_1x")
        if isinstance(win_raw_doc, dict):
            vtel = win_raw_doc.get("os_vram_telemetry", {}) if isinstance(win_raw_doc.get("os_vram_telemetry"), dict) else {}
            spill_raw = vtel.get("wddm_shared_spill_mib")
            spill_mib = float(spill_raw) if spill_raw is not None else -1.0
            peak_loc = float(vtel.get("peak_local_mib") or vtel.get("peak_dedicated_mib") or 0.0)
            dxgi_bud = float(vtel.get("dxgi_local_budget_mib") or 0.0)
            checks.append(
                CheckResult(
                    name="win_1x.wddm_shared_spill",
                    passed=(0.0 <= spill_mib <= 0.1),
                    detail=(
                        f"wddm_shared_spill_mib={spill_mib:.3f} MiB (required <= 0.1 MiB; MoE Tier 2 os_vram_telemetry)"
                        if spill_raw is not None
                        else "os_vram_telemetry.wddm_shared_spill_mib missing in Tier 2 win_1x artifact"
                    ),
                )
            )
            if dxgi_bud > 0.0:
                checks.append(
                    CheckResult(
                        name="win_1x.dxgi_local_budget",
                        passed=(peak_loc > 0.0 and peak_loc < dxgi_bud),
                        detail=(
                            f"peak_local_usage={peak_loc:.2f} MiB < dxgi_local_budget={dxgi_bud:.2f} MiB "
                            f"(headroom={dxgi_bud - peak_loc:.2f} MiB; MoE Tier 2 os_vram_telemetry)"
                        ),
                    )
                )
    elif cfg.get("win_perfmon"):
        win_pf_summary, win_pf_checks = audit_win_perfmon_and_roofline(
            pathlib.Path(cfg["win_perfmon"]),
            topo_metrics.get("win_1x"),
            model_cfg,
            hw_win,
            max_offloaded_layers=max_offloaded,
            waivers=waivers,
            hw_win_explicit_keys=hw_win_explicit_keys,
            tier1_win=tier1_metrics.get("win_1x"),
        )
        report["roofline"]["win_1x_dense_host_stream"] = win_pf_summary
        checks.extend(win_pf_checks)
    elif dev_proxy and ("win_1x" in dev_proxy_raw or "win_1x" in tier1_metrics):
        win_dp_summary, win_dp_checks = audit_win_dev_proxy_roofline(
            dev_proxy_raw.get("win_1x"),
            topo_metrics.get("win_1x"),
            model_cfg,
            hw_win,
            max_offloaded_layers=max_offloaded,
            waivers=waivers,
            hw_win_explicit_keys=hw_win_explicit_keys,
            tier1_win=tier1_metrics.get("win_1x"),
        )
        report["roofline"]["win_1x_dense_host_stream"] = win_dp_summary
        checks.extend(win_dp_checks)

    # Zone 1 llvm-cov report check
    if cfg.get("llvm_cov_report"):
        cov_path = pathlib.Path(cfg["llvm_cov_report"])
        line_pct, branch_pct, cov_fmt = parse_llvm_cov_report(cov_path)
        report["coverage"]["line_pct"] = line_pct
        report["coverage"]["branch_pct"] = branch_pct
        report["coverage"]["format"] = cov_fmt
        checks.append(
            CheckResult(
                name="zone1.llvm_cov_line",
                passed=(line_pct >= min_line_cov - 1e-9),
                detail=f"line_cov={line_pct:.2f}% >= {min_line_cov:.1f}% ({cov_fmt})",
            )
        )
        checks.append(
            CheckResult(
                name="zone1.llvm_cov_branch",
                passed=(branch_pct >= min_branch_cov - 1e-9),
                detail=f"branch_cov={branch_pct:.2f}% >= {min_branch_cov:.1f}% ({cov_fmt})",
            )
        )

    # Zone 1 Zero LCOV_EXCL source audit
    if cfg.get("zone1_root"):
        zroot = pathlib.Path(cfg["zone1_root"]).resolve()
        z_files, z_hits = audit_zone1_lcov_excl(zroot)
        report["coverage"]["zone1_files_audited"] = z_files
        report["coverage"]["zone1_lcov_excl_count"] = len(z_hits)
        report["coverage"]["zone1_lcov_excl_hits"] = z_hits
        checks.append(
            CheckResult(
                name="zone1.zero_lcov_excl",
                passed=(len(z_hits) == 0 and z_files > 0),
                detail=(
                    f"LCOV_EXCL count={len(z_hits)} across {z_files} Zone 1 files (required 0)"
                    + (f"; hits: {z_hits[:5]}" if z_hits else "")
                ),
            )
        )

    # WP-H6 Hardening Gates: --bench-quants-json / --bench-quants-win / --bench-quants-linux
    allow_gate_a_jitter_us = float(cfg.get("allow_gate_a_jitter_us") or 0.0)
    bq_inputs: List[Tuple[str, pathlib.Path]] = []
    raw_bq_list = _as_path_list(cfg.get("bench_quants_json"))
    for idx, bq_path in enumerate(raw_bq_list):
        lbl = "bench_quants" if len(raw_bq_list) == 1 else f"bench_quants[{bq_path.stem or idx}]"
        bq_inputs.append((lbl, bq_path))
    if cfg.get("bench_quants_win"):
        bq_inputs.append(("bench_quants_win", pathlib.Path(cfg["bench_quants_win"])))
    if cfg.get("bench_quants_linux"):
        bq_inputs.append(("bench_quants_linux", pathlib.Path(cfg["bench_quants_linux"])))
    for bq_label, bq_path in bq_inputs:
        bq_sum, bq_checks = audit_bench_quants_json(
            bq_path,
            label=bq_label,
            allow_gate_a_jitter_us=allow_gate_a_jitter_us,
            waivers=waivers,
        )
        report["hardening"].setdefault("bench_quants", {})[bq_label] = bq_sum
        checks.extend(bq_checks)

    # WP-H6 Hardening Gate: --bench-long-ctx-json
    lc_paths = _as_path_list(cfg.get("bench_long_ctx_json"))
    for idx, lc_path in enumerate(lc_paths):
        lbl = "bench_long_ctx" if len(lc_paths) == 1 else f"bench_long_ctx[{lc_path.stem or idx}]"
        lc_sum, lc_checks = audit_bench_long_ctx_json(lc_path, label=lbl, waivers=waivers)
        report["hardening"].setdefault("bench_long_ctx", {})[lbl] = lc_sum
        checks.extend(lc_checks)

    # M1D Gate #2 (CAT3-HIGH-5): --bench-shapes-json
    sh_paths = _as_path_list(cfg.get("bench_shapes_json"))
    sh_base_raw = cfg.get("bench_shapes_baseline_json")
    sh_base_path = pathlib.Path(sh_base_raw) if sh_base_raw else None
    for idx, sh_path in enumerate(sh_paths):
        lbl = "bench_shapes" if len(sh_paths) == 1 else f"bench_shapes[{sh_path.stem or idx}]"
        sh_sum, sh_checks = audit_bench_shapes_json(
            sh_path, baseline_path=sh_base_path, label=lbl, waivers=waivers
        )
        report["hardening"].setdefault("bench_shapes", {})[lbl] = sh_sum
        checks.extend(sh_checks)

    # Calibrated Tier-1 prefill floor audit (CAT3-HIGH-6)
    tier1_prefill_floors = (
        ("tier1_win", "win_1x", 2200.0),
        ("tier1_linux_1x", "linux_1x", 1200.0),
        ("tier1_linux_2x", "linux_2x", 2200.0),
    )
    for t1_key, rig_lbl, floor_tps in tier1_prefill_floors:
        if cfg.get(t1_key):
            t1_doc = parse_tier1_bench_json(pathlib.Path(cfg[t1_key]), model_cfg)
            pf_map = t1_doc.get("prefill") if isinstance(t1_doc.get("prefill"), dict) else {}
            if pf_map:
                pf_vals = [float(v) for v in pf_map.values() if float(v) > 0.0]
                if pf_vals:
                    min_pf = min(pf_vals)
                    pf_floor_ok = min_pf >= floor_tps
                    checks.append(
                        _make_waivable_check(
                            f"tier1.{rig_lbl}.prefill_tps_floor",
                            pf_floor_ok,
                            f"{rig_lbl} Tier-1 min prefill_tps={min_pf:.1f} t/s >= floor {floor_tps:.1f} t/s (depths={pf_map})",
                            waivers,
                            metrics={"min_prefill_tps": min_pf, "floor_tps": floor_tps, "prefill": pf_map},
                        )
                    )

    # WP-H6 Hardening Gate: --quant-slices-json
    min_quant_slices = int(cfg.get("min_quant_slices") if cfg.get("min_quant_slices") is not None else 36)
    qs_paths = _as_path_list(cfg.get("quant_slices_json"))
    for idx, qs_path in enumerate(qs_paths):
        lbl = "quant_slices" if len(qs_paths) == 1 else f"quant_slices[{qs_path.stem or idx}]"
        qs_sum, qs_checks = audit_quant_slices_json(
            qs_path,
            label=lbl,
            min_slices=min_quant_slices,
            waivers=waivers,
        )
        report["hardening"].setdefault("quant_slices", {})[lbl] = qs_sum
        checks.extend(qs_checks)

    # WP-H6 Mandate #4 Real Mixed-Quant GGUF vs Host-Streamed Q4_K Tier-1 Sanity Check
    mixed_t1_path = cfg.get("mixed_gguf_tier1_json")
    q4k_t1_path = cfg.get("q4k_tier1_json")
    if mixed_t1_path or q4k_t1_path:
        eff_q4k_path = q4k_t1_path or cfg.get("tier1_win")
        if not mixed_t1_path or not eff_q4k_path:
            raise ValueError(
                "--mixed-gguf-tier1-json requires --q4k-tier1-json (or --tier1-win) for Q4_K comparison"
            )
        mg_sum, mg_checks = audit_mixed_gguf_vs_q4k(
            pathlib.Path(mixed_t1_path),
            pathlib.Path(eff_q4k_path),
            model_cfg=model_cfg,
            waivers=waivers,
        )
        report["hardening"]["mixed_gguf_vs_q4k"] = mg_sum
        checks.extend(mg_checks)

    # WP-H6 Static Hardening Subprocess Audits
    static_audit_specs = (
        ("quant_parity_root", "hardening.quant_parity", "check_quant_parity.py", "--root"),
        ("ecosystem_sync_root", "hardening.ecosystem_sync", "check_ecosystem_sync.py", "--repo-root"),
        ("error_logging_root", "hardening.error_logging", "check_error_logging.py", "--root"),
        ("cpu_portability_root", "hardening.cpu_portability", "check_cpu_portability.py", "--root"),
    )
    for cfg_key, chk_name, script_name, flag_name in static_audit_specs:
        if cfg.get(cfg_key):
            sa_sum, sa_chk = run_hardening_subprocess_audit(
                chk_name,
                script_name,
                [flag_name, str(pathlib.Path(cfg[cfg_key]).resolve())],
                waivers=waivers,
            )
            report["hardening"].setdefault("static_audits", {})[chk_name] = sa_sum
            checks.append(sa_chk)

    if not checks:
        raise ValueError(
            "No gate checks were requested (provide BetterBench/PerfMon/rocprofv3/coverage/hardening inputs or --selftest)"
        )

    failed_checks = [c for c in checks if not c.passed]
    waived_checks = [c for c in checks if c.waived]
    overall_pass = len(failed_checks) == 0

    report["verdict"] = "PASS" if overall_pass else "FAIL"
    report["total_checks"] = len(checks)
    report["passed_checks"] = sum(1 for c in checks if c.passed)
    report["failed_checks"] = len(failed_checks)
    report["waived_checks"] = len(waived_checks)
    report["checks"] = [dataclasses.asdict(c) for c in checks]

    return (0 if overall_pass else 1), report


# ---------------------------------------------------------------------------
# Built-In Comprehensive Self-Test (--selftest)
# ---------------------------------------------------------------------------

def _make_synthetic_bb_json(
    path: pathlib.Path,
    decode_tps: float,
    step_ms: float,
    ttft_ms: float,
    prefill_by_depth: Dict[int, float],
    cached_tokens: int = 0,
    unique_nonce: bool = True,
    version: str = "26.12.2.2",
    tamper_summary_decode: Optional[float] = None,
) -> None:
    ctok = 120
    # 20 speculative bursts of 6 tokens each -> exact decode_tps
    total_decode_ms = (ctok - 1) * 1000.0 / decode_tps
    n_bursts = max(5, int(round(total_decode_ms / step_ms)))
    burst_gap = total_decode_ms / n_bursts
    gaps: List[float] = []
    for _ in range(n_bursts):
        gaps.append(burst_gap - 0.04)
        gaps.extend([0.01, 0.01, 0.01, 0.01])

    ss: Dict[str, List[Dict[str, Any]]] = {}
    for cat in DEFAULT_BB_WEIGHTS:
        ptok = 240
        rec = {
            "ok": True,
            "category": cat,
            "prompt_id": f"{cat}-0",
            "ttft_ms": ttft_ms,
            "update_gaps_ms": gaps,
            "decode_tps": decode_tps,
            "total_tps": ctok / ((ttft_ms + total_decode_ms) / 1000.0),
            "pp_tps": ptok / (ttft_ms / 1000.0),
            "prompt_tokens": ptok,
            "completion_tokens": ctok,
            "cached_tokens": cached_tokens,
            "wall_ms": ttft_ms + total_decode_ms,
        }
        ss[cat] = [rec]

    prefill_list = []
    for depth, pp_tps in prefill_by_depth.items():
        pt = int(depth * 0.8)
        t_ms = pt * 1000.0 / pp_tps
        prefill_list.append(
            {
                "target_depth": depth,
                "prompt_tokens": [pt, pt],
                "ttft_ms": [t_ms, t_ms],
                "pp_tps": [pp_tps, pp_tps],
                "cached_tokens": [cached_tokens, cached_tokens],
            }
        )

    doc: Dict[str, Any] = {
        "schema": 2,
        "betterbench_version": version,
        "config": {
            "unique_nonce": unique_nonce,
            "weights": DEFAULT_BB_WEIGHTS,
        },
        "single_stream": ss,
        "prefill": prefill_list,
    }
    if tamper_summary_decode is not None:
        doc["summary"] = {"weighted_decode_tps": tamper_summary_decode}

    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _make_synthetic_win_perfmon(
    path: pathlib.Path,
    offloaded_layers: int,
    step_p50_ms: float,
    spill_mib: float = 0.0,
    peak_local_mib: float = 15290.0,
    dxgi_budget_mib: float = 15419.46,
    pcie_gbps: float = 52.57,
    read_only_512_mib_gbps: Optional[float] = 615.86,
    calibrated_sustained_read_gbps: Optional[float] = 615.86,
    d2d_copy_512_mib_gbps: Optional[float] = 563.82,
    host_drafter_fc_bytes: int = 0,
    in_engine_h2d_transfer_gbps: Optional[float] = 48.0,
    measured_h2d_transfer_gbps: Optional[float] = None,
) -> None:
    per_layer_bytes = 224_280_576
    ffn_bytes = offloaded_layers * per_layer_bytes
    hw_sec: Dict[str, Any] = {
        "dxgi_local_budget_mib": dxgi_budget_mib,
        "pcie_gen5_h2d_dma_measured_gb_s": {"224_3_mib_layer_sized": pcie_gbps},
    }
    if calibrated_sustained_read_gbps is not None:
        hw_sec["calibrated_sustained_read_gbps"] = calibrated_sustained_read_gbps
    if read_only_512_mib_gbps is not None:
        hw_sec["read_only_512_mib_gbps"] = read_only_512_mib_gbps
    if d2d_copy_512_mib_gbps is not None:
        hw_sec["d2d_copy_512_mib_gbps"] = d2d_copy_512_mib_gbps

    dma_sec: Dict[str, Any] = {
        "overflow_ffn_layers": offloaded_layers,
        "overflow_ffn_bytes": ffn_bytes,
        "measured_pcie_h2d_gb_s": pcie_gbps,
        "measured_step_p50_ms": step_p50_ms,
    }
    if host_drafter_fc_bytes > 0:
        dma_sec["host_drafter_fc_bytes"] = host_drafter_fc_bytes
        dma_sec["total_h2d_bytes_per_step_incl_fc"] = ffn_bytes + host_drafter_fc_bytes
    if in_engine_h2d_transfer_gbps is not None:
        dma_sec["in_engine_h2d_transfer_gbps"] = in_engine_h2d_transfer_gbps
    if measured_h2d_transfer_gbps is not None:
        dma_sec["measured_h2d_transfer_gbps"] = measured_h2d_transfer_gbps

    doc: Dict[str, Any] = {
        "hardware": hw_sec,
        "autopilot_config": {
            "overflow_ffn_layers": offloaded_layers,
            "host_drafter_fc": host_drafter_fc_bytes > 0,
        },
        "perfmon_vram_audit": {
            "wddm_shared_spill_proof": {
                "valinor_proc_peak_local_mib": peak_local_mib,
                "dxgi_local_budget_mib": dxgi_budget_mib,
                "wddm_vram_to_shared_spill_mib": spill_mib,
            }
        },
        "pcie_gen5_dma_floor_analysis": dma_sec,
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def run_selftest() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        td = pathlib.Path(tmp)

        # Create valid Gate G1C synthetic artifacts
        bb_l1 = td / "bb_l1.json"
        bb_l2 = td / "bb_l2.json"
        bb_win = td / "bb_win.json"
        win_pf = td / "win_pf.json"
        ttft_probe = td / "ttft_probe.json"
        roc_csv = td / "rocprof.csv"
        cov_json = td / "cov.json"
        cov_txt = td / "cov.txt"
        z1_dir = td / "valinor_z1"
        (z1_dir / "core" / "src").mkdir(parents=True)
        (z1_dir / "core" / "src" / "clean.cpp").write_text("int f(int x) { return x > 0 ? x : -x; }\n", encoding="utf-8")

        _make_synthetic_bb_json(bb_l1, 210.0, 28.3, 185.0, {2000: 1475.0, 8000: 1410.0, 16000: 1385.0, 32000: 1345.0})
        _make_synthetic_bb_json(bb_l2, 304.0, 18.5, 132.0, {2000: 2700.0, 8000: 2660.0, 16000: 2610.0, 32000: 2490.0})
        _make_synthetic_bb_json(bb_win, 158.0, 35.5, 145.0, {2000: 2740.0, 8000: 2620.0, 16000: 2520.0, 32000: 2350.0})
        _make_synthetic_win_perfmon(win_pf, offloaded_layers=6, step_p50_ms=35.5, spill_mib=0.0, in_engine_h2d_transfer_gbps=48.0)
        ttft_probe.write_text(
            json.dumps({"linux_1x": {"ttft_p50_ms": 99.5}, "linux_2x": {"ttft_p50_ms": 68.0}}),
            encoding="utf-8",
        )

        # Overlapping rocprofv3 CSV with k_dflash2_* kernels (tests interval-union + LOW-R2-3!)
        # Intervals on Agent 1 (ns):
        #   GEMM: [0, 800_000] and overlapping [400_000, 900_000] -> union = 900_000 ns (NOT 1_300_000!)
        #   FA2:  [900_000, 950_000] -> 50_000 ns
        #   Draft (k_dflash2_dyn_conv): [950_000, 970_000] -> 20_000 ns (DraftNonCompute, NOT FA2!)
        #   M_Turn (k_m_turn_reg8k): [970_000, 1_000_000] -> 30_000 ns
        # Total active union = 1_000_000 ns; compute (GEMM+FA2) = 950_000 ns -> non_compute = 5.00% <= 15%!
        roc_csv.write_text(
            "Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Scratch_Size\n"
            "Agent 1,k_swiglu_decode_wmma,0,800000,0\n"
            "Agent 1,k_gemm_decode_wmma,400000,900000,0\n"
            "Agent 1,k_paged_fa2_decode_wmma_dsplit,900000,950000,0\n"
            "Agent 1,k_dflash2_dyn_conv,950000,970000,0\n"
            "Agent 1,k_m_turn_reg8k,970000,1000000,0\n",
            encoding="utf-8",
        )
        cov_json.write_text(
            json.dumps({"data": [{"totals": {"lines": {"percent": 97.8}, "branches": {"percent": 90.9}}}]}),
            encoding="utf-8",
        )
        cov_txt.write_text(
            "Filename  Regions  Missed  Cover  Functions  Missed  Executed  Lines  Missed  Cover  Branches  Missed  Cover\n"
            "TOTAL       1000      20   98.00%       100       0   100.00%   2000      40  98.00%      800      72  91.00%\n",
            encoding="utf-8",
        )

        # Case 1: Full valid Gate G1C payload -> PASS
        base_cfg: Dict[str, Any] = {
            "preset": "muse-g1c",
            "bb_linux_1x": str(bb_l1),
            "bb_linux_2x": str(bb_l2),
            "bb_win_1x": str(bb_win),
            "ttft_probe_json": str(ttft_probe),
            "win_perfmon": str(win_pf),
            "rocprof_csv": [str(roc_csv)],
            "llvm_cov_report": str(cov_json),
            "zone1_root": str(z1_dir),
        }
        rc, rep = run_gate(base_cfg)
        assert rc == 0, f"Expected valid Gate G1C payload to PASS, got failures: {[c for c in rep['checks'] if not c['passed']]}"
        csv_rep = rep["rocprofv3"]["csv"][0]
        assert abs(csv_rep["active_union_ms"] - 1.0) < 1e-6, f"Expected exact 1.0 ms union, got {csv_rep}"
        assert abs(csv_rep["non_gemm_non_fa_pct"] - 5.0) < 1e-6, f"Expected exact 5.0% non-compute, got {csv_rep}"
        assert abs(csv_rep["categories_ms"]["Draft"] - 0.02) < 1e-6, f"LOW-R2-3 failed: Draft != 0.02 ms: {csv_rep}"
        assert abs(csv_rep["categories_ms"]["FA2"] - 0.05) < 1e-6, f"LOW-R2-3 failed: FA2 polluted by dflash2: {csv_rep}"

        # Also verify llvm-cov text parser works identically (UTF-8 and Windows PowerShell UTF-16LE BOM)
        rc_txt, _ = run_gate({**base_cfg, "llvm_cov_report": str(cov_txt)})
        assert rc_txt == 0, "Expected llvm-cov UTF-8 text report to PASS"
        cov_utf16 = td / "cov_utf16.txt"
        cov_utf16.write_bytes(cov_txt.read_text(encoding="utf-8").encode("utf-16"))
        rc_u16, _ = run_gate({**base_cfg, "llvm_cov_report": str(cov_utf16)})
        assert rc_u16 == 0, "Expected llvm-cov UTF-16LE BOM text report to PASS"

        # Case 2: Legacy regression > 2.0% -> FAIL, and PASS only with explicit --waiver
        bb_l2_reg = td / "bb_l2_reg.json"
        _make_synthetic_bb_json(bb_l2_reg, 304.0, 18.5, 132.0, {2000: 1800.0, 8000: 2660.0, 16000: 2610.0, 32000: 2490.0})
        rc_reg, rep_reg = run_gate({**base_cfg, "bb_linux_2x": str(bb_l2_reg)})
        assert rc_reg == 1, "Expected legacy regression > 2% to FAIL"
        failed_names = {c["name"] for c in rep_reg["checks"] if not c["passed"]}
        assert "legacy.linux_2x.prefill_2k" in failed_names and "target.linux_2x.prefill_2k" in failed_names

        # Waiving linux_2x.prefill_2k turns it green
        rc_waiv, rep_waiv = run_gate(
            {**base_cfg, "bb_linux_2x": str(bb_l2_reg), "waivers": {"linux_2x.prefill_2k": "test-waiver"}}
        )
        assert rc_waiv == 0 and rep_waiv["waived_checks"] >= 2, f"Expected explicit waiver to PASS: {rep_waiv}"

        # Case 3: Self-ratchet regression (beats legacy 157, beats G1C hard target 187, but trails G1B self 203.16 by >2%) -> FAIL
        bb_l1_self_reg = td / "bb_l1_self_reg.json"
        _make_synthetic_bb_json(bb_l1_self_reg, 192.0, 28.4, 185.0, {2000: 1475.0, 8000: 1410.0, 16000: 1385.0, 32000: 1345.0})
        rc_sr, rep_sr = run_gate({**base_cfg, "bb_linux_1x": str(bb_l1_self_reg)})
        assert rc_sr == 1
        assert any(c["name"] == "self.linux_1x.decode_tps" and not c["passed"] for c in rep_sr["checks"])

        # Case 4: BetterBench cache_hits > 0 -> FAIL; tampered summary -> FAIL
        bb_warm = td / "bb_warm.json"
        _make_synthetic_bb_json(bb_warm, 206.0, 28.4, 185.0, {2000: 1475.0}, cached_tokens=144)
        rc_warm, rep_warm = run_gate({"bb_linux_1x": str(bb_warm)})
        assert rc_warm == 1 and any(c["name"] == "linux_1x.cold_cache_hygiene" and not c["passed"] for c in rep_warm["checks"])

        bb_tamp = td / "bb_tamp.json"
        _make_synthetic_bb_json(bb_tamp, 206.0, 28.4, 185.0, {2000: 1475.0}, tamper_summary_decode=260.0)
        rc_tamp, rep_tamp = run_gate({"bb_linux_1x": str(bb_tamp)})
        assert rc_tamp == 1 and any(c["name"] == "linux_1x.metric_recomputation_consistency" and not c["passed"] for c in rep_tamp["checks"])

        # Case 5: rocprofv3 overhead > 15% -> FAIL; scratch_size > 0 -> FAIL
        roc_hi = td / "roc_hi.csv"
        roc_hi.write_text(
            "Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Scratch_Size\n"
            "Agent 1,k_swiglu_decode_wmma,0,800000,0\n"
            "Agent 1,k_push_peer_f32_vec4,800000,1000000,0\n",
            encoding="utf-8",
        )
        rc_rhi, rep_rhi = run_gate({"rocprof_csv": [str(roc_hi)]})
        assert rc_rhi == 1 and any("non_gemm_non_fa_pct" in c["name"] and not c["passed"] for c in rep_rhi["checks"])

        roc_spill = td / "roc_spill.csv"
        roc_spill.write_text(
            "Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Scratch_Size\n"
            "Agent 1,k_swiglu_decode_wmma,0,1000000,32\n",
            encoding="utf-8",
        )
        rc_rsp, rep_rsp = run_gate({"rocprof_csv": [str(roc_spill)]})
        assert rc_rsp == 1 and any("max_scratch_size_bytes" in c["name"] and not c["passed"] for c in rep_rsp["checks"])

        # Case 6: Windows WDDM spill > 0 MiB OR offloaded_ffn_layers > 7 -> FAIL
        win_pf_spill = td / "win_pf_spill.json"
        _make_synthetic_win_perfmon(win_pf_spill, offloaded_layers=6, step_p50_ms=37.5, spill_mib=12.5)
        rc_wsp, rep_wsp = run_gate({"preset": "muse-g1c", "win_perfmon": str(win_pf_spill)})
        assert rc_wsp == 1 and any(c["name"] == "win_1x.wddm_shared_spill" and not c["passed"] for c in rep_wsp["checks"])

        win_pf_k9 = td / "win_pf_k9.json"
        _make_synthetic_win_perfmon(win_pf_k9, offloaded_layers=9, step_p50_ms=45.0, spill_mib=0.0)
        rc_wk9, rep_wk9 = run_gate({"preset": "muse-g1c", "win_perfmon": str(win_pf_k9)})
        assert rc_wk9 == 1 and any(c["name"] == "win_1x.offloaded_ffn_layers" and not c["passed"] for c in rep_wk9["checks"])

        # Case 6b: Dual-ceiling roofline checks (PCIe-bound K=7 >=80% PASS / <80% FAIL; VRAM-bound K=6 low H2D xfer FAIL)
        win_pf_k7_ok = td / "win_pf_k7_ok.json"
        _make_synthetic_win_perfmon(win_pf_k7_ok, offloaded_layers=7, step_p50_ms=36.0, spill_mib=0.0, in_engine_h2d_transfer_gbps=None)
        rc_k7_ok, rep_k7_ok = run_gate({"preset": "muse-g1c", "win_perfmon": str(win_pf_k7_ok)})
        assert rc_k7_ok == 0 and rep_k7_ok["roofline"]["win_1x_dense_host_stream"]["regime"] == "PCIe_H2D_BOUND"

        win_pf_k7_slow = td / "win_pf_k7_slow.json"
        _make_synthetic_win_perfmon(win_pf_k7_slow, offloaded_layers=7, step_p50_ms=42.0, spill_mib=0.0, in_engine_h2d_transfer_gbps=None)
        rc_k7_slow, rep_k7_slow = run_gate({"preset": "muse-g1c", "win_perfmon": str(win_pf_k7_slow)})
        assert rc_k7_slow == 1 and any(c["name"] == "win_1x.dense_host_stream_roofline" and not c["passed"] for c in rep_k7_slow["checks"])

        win_pf_k6_low_xfer = td / "win_pf_k6_low_xfer.json"
        _make_synthetic_win_perfmon(win_pf_k6_low_xfer, offloaded_layers=6, step_p50_ms=35.5, spill_mib=0.0, in_engine_h2d_transfer_gbps=35.0)
        rc_k6_lx, rep_k6_lx = run_gate({"preset": "muse-g1c", "win_perfmon": str(win_pf_k6_low_xfer)})
        assert rc_k6_lx == 1 and any(c["name"] == "win_1x.h2d_transfer_bw_floor" and not c["passed"] for c in rep_k6_lx["checks"])

        # Case 6d (HIGH-1): --hw-cal-win CLI override MUST take precedence over values embedded in perfmon JSON
        win_pf_lowcal = td / "win_pf_lowcal.json"
        _make_synthetic_win_perfmon(
            win_pf_lowcal,
            offloaded_layers=6,
            step_p50_ms=37.53,
            spill_mib=0.0,
            read_only_512_mib_gbps=580.0,
            calibrated_sustained_read_gbps=580.0,
            d2d_copy_512_mib_gbps=549.57,
            in_engine_h2d_transfer_gbps=48.0,
        )
        rc_lowcal, _ = run_gate({"preset": "muse-g1c", "win_perfmon": str(win_pf_lowcal)})
        assert rc_lowcal == 0, "Expected 580 GB/s artifact to pass before --hw-cal-win override"
        hw_cal_win_ov = td / "hw_cal_win_ov.json"
        hw_cal_win_ov.write_text(json.dumps({"read_only_512_mib_gbps": 615.86}), encoding="utf-8")
        rc_ov, rep_ov = run_gate({"preset": "muse-g1c", "win_perfmon": str(win_pf_lowcal), "hw_cal_win": str(hw_cal_win_ov)})
        assert rc_ov == 1, "Expected --hw-cal-win=615.86 override to flip 37.53 ms K=6 from PASS to FAIL"
        assert rep_ov["roofline"]["win_1x_dense_host_stream"]["vram_cal_gbps"] == 615.86
        assert rep_ov["roofline"]["win_1x_dense_host_stream"]["vram_cal_source"] == "cli(--hw-cal-win)"

        # Case 6e (HIGH-1): Copy-BW denominator substitution (missing read_only_512_mib_gbps and equal to d2d_copy) MUST FAIL
        win_pf_copysub = td / "win_pf_copysub.json"
        _make_synthetic_win_perfmon(
            win_pf_copysub,
            offloaded_layers=6,
            step_p50_ms=35.0,
            spill_mib=0.0,
            read_only_512_mib_gbps=None,
            calibrated_sustained_read_gbps=549.57,
            d2d_copy_512_mib_gbps=549.57,
            in_engine_h2d_transfer_gbps=48.0,
        )
        rc_csub, rep_csub = run_gate({"preset": "muse-g1c", "win_perfmon": str(win_pf_copysub)})
        assert rc_csub == 1 and any(
            c["name"] == "win_1x.vram_read_calibration_integrity" and not c["passed"] for c in rep_csub["checks"]
        ), f"Copy-BW substitution must fail vram_read_calibration_integrity: {rep_csub}"

        # Case 6f (HIGH-1): total_h2d_bytes_per_step_incl_fc flips borderline K=6 to PCIe_H2D_BOUND & enforces >= 80%
        win_pf_fc_fail = td / "win_pf_fc_fail.json"
        _make_synthetic_win_perfmon(
            win_pf_fc_fail,
            offloaded_layers=6,
            step_p50_ms=36.0,
            spill_mib=0.0,
            pcie_gbps=51.42,
            read_only_512_mib_gbps=615.86,
            calibrated_sustained_read_gbps=615.86,
            host_drafter_fc_bytes=124_600_320,
            in_engine_h2d_transfer_gbps=48.0,
        )
        # Note: FFN-only 26.17ms < VRAM 27.27ms (75.75% >= 75% would pass!),
        # but Total incl. FC = 28.59ms >= 27.27ms -> flips to PCIe_H2D_BOUND -> 28.59/36.0 = 79.43% < 80% -> FAIL!
        rc_fc_f, rep_fc_f = run_gate({"preset": "muse-g1c", "win_perfmon": str(win_pf_fc_fail)})
        assert rc_fc_f == 1
        assert rep_fc_f["roofline"]["win_1x_dense_host_stream"]["regime"] == "PCIe_H2D_BOUND"
        assert any(c["name"] == "win_1x.dense_host_stream_roofline" and not c["passed"] for c in rep_fc_f["checks"])

        win_pf_fc_pass = td / "win_pf_fc_pass.json"
        _make_synthetic_win_perfmon(
            win_pf_fc_pass,
            offloaded_layers=6,
            step_p50_ms=35.5,
            spill_mib=0.0,
            pcie_gbps=51.42,
            read_only_512_mib_gbps=615.86,
            calibrated_sustained_read_gbps=615.86,
            host_drafter_fc_bytes=124_600_320,
            in_engine_h2d_transfer_gbps=48.0,
        )
        rc_fc_p, rep_fc_p = run_gate({"preset": "muse-g1c", "win_perfmon": str(win_pf_fc_pass)})
        assert rc_fc_p == 0 and rep_fc_p["roofline"]["win_1x_dense_host_stream"]["regime"] == "PCIe_H2D_BOUND"

        # Case 6g (HIGH-1): Tautological measured_h2d_transfer_gbps without in_engine_h2d_transfer_gbps MUST FAIL
        win_pf_taut = td / "win_pf_taut.json"
        _make_synthetic_win_perfmon(
            win_pf_taut,
            offloaded_layers=6,
            step_p50_ms=35.5,
            spill_mib=0.0,
            pcie_gbps=51.42,
            in_engine_h2d_transfer_gbps=None,
            measured_h2d_transfer_gbps=51.42,
        )
        rc_taut, rep_taut = run_gate({"preset": "muse-g1c", "win_perfmon": str(win_pf_taut)})
        assert rc_taut == 1 and any(
            c["name"] == "win_1x.h2d_transfer_bw_floor" and not c["passed"] for c in rep_taut["checks"]
        ), f"Tautological measured_h2d_transfer_gbps must fail: {rep_taut}"

        # Case 6h (MED-2): rocprofv3 non_gemm_non_fa_wall_pct > 15% FAILS unless explicitly waived
        roc_wall_json = td / "roc_wall.json"
        roc_wall_json.write_text(
            json.dumps(
                {
                    "rocprofv3_breakdowns": {
                        "2x_rx7900xt_tp2": {
                            "max_scratch_size_bytes": 0,
                            "combined_bench": {
                                "wall_span_ms": 1000.0,
                                "active_union_ms": 888.7,
                                "gpu_idle_bubble_ms": 111.3,
                                "non_gemm_non_fa_active_ms": 73.9,
                                "non_gemm_non_fa_pct": 8.32,
                                "non_gemm_non_fa_wall_pct": 18.52,
                            },
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        rc_rw_fail, rep_rw_fail = run_gate({"rocprof_json": str(roc_wall_json)})
        assert rc_rw_fail == 1 and any(
            c["name"] == "rocprof[2x_rx7900xt_tp2].non_gemm_non_fa_wall_pct" and not c["passed"]
            for c in rep_rw_fail["checks"]
        ), f"rocprof wall > 15% must FAIL without waiver: {rep_rw_fail}"
        rc_rw_waiv, rep_rw_waiv = run_gate(
            {
                "rocprof_json": str(roc_wall_json),
                "waivers": {"rocprof[2x_rx7900xt_tp2].non_gemm_non_fa_wall_pct": "ADR-0011 test waiver"},
            }
        )
        assert rc_rw_waiv == 0 and rep_rw_waiv["waived_checks"] == 1

        roc_wall_csv = td / "roc_wall.csv"
        roc_wall_csv.write_text(
            "Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Scratch_Size\n"
            "Agent 1,k_swiglu_decode_wmma,0,750000,0\n"
            "Agent 1,k_m_turn_reg8k,950000,1000000,0\n",
            encoding="utf-8",
        )
        # Active union = 800us (non-compute 50/800 = 6.25% <= 15%), Wall = 1000us (idle 200 + 50 = 25.0% > 23.0% G1D-W1) -> FAIL!
        rc_rc_fail, rep_rc_fail = run_gate({"rocprof_csv": [str(roc_wall_csv)]})
        assert rc_rc_fail == 1 and any(
            "non_gemm_non_fa_wall_pct" in c["name"] and not c["passed"] for c in rep_rc_fail["checks"]
        )

        # Case 6i (CAT3-R4-HIGH-2 / G1D-W1): Staggered 2-GPU traces MUST NEVER cancel each other's idle gaps!
        # Agent 1 active [0..350us, 650..1000us] (30% idle); Agent 2 staggered [250..600us, 900..1250us] (30% idle).
        # An unsound Agent1 U Agent2 union would erase the 300us idle gap; honest per-agent MUST report 30% idle and FAIL!
        roc_stagger_csv = td / "roc_stagger_2gpu.csv"
        roc_stagger_csv.write_text(
            "Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp,Scratch_Size\n"
            "Agent 1,k_swiglu_decode_wmma,0,350000,0\n"
            "Agent 1,k_swiglu_decode_wmma,650000,1000000,0\n"
            "Agent 2,k_swiglu_decode_wmma,250000,600000,0\n"
            "Agent 2,k_swiglu_decode_wmma,900000,1250000,0\n",
            encoding="utf-8",
        )
        rc_stag, rep_stag = run_gate({"rocprof_csv": [str(roc_stagger_csv)]})
        assert rc_stag == 1, f"Staggered 2-GPU 30% idle MUST FAIL per-agent accounting: {rep_stag}"
        s_stag = rep_stag["rocprofv3"]["csv"][0]
        assert s_stag["aggregation_mode"] == "honest_per_agent"
        assert s_stag["idle_bubble_pct"] >= 29.5 and s_stag["non_gemm_non_fa_wall_pct"] >= 29.5, s_stag

        # Case 6c: 1x Linux VRAM-bound decode roofline < 75% -> FAIL
        bb_l1_slow = td / "bb_l1_slow.json"
        _make_synthetic_bb_json(bb_l1_slow, 204.0, 31.0, 185.0, {2000: 1475.0, 8000: 1410.0, 16000: 1385.0, 32000: 1345.0})
        rc_l1_slow, rep_l1_slow = run_gate({"preset": "muse-g1c", "bb_linux_1x": str(bb_l1_slow), "ttft_probe_json": str(ttft_probe)})
        assert rc_l1_slow == 1 and any(c["name"] == "linux_1x.roofline_decode_vram_read" and not c["passed"] for c in rep_l1_slow["checks"])

        # Case 7: Zone 1 llvm-cov < 95% line OR < 90% branch OR LCOV_EXCL > 0 -> FAIL
        cov_bad_line = td / "cov_bad_line.json"
        cov_bad_line.write_text(
            json.dumps({"data": [{"totals": {"lines": {"percent": 94.2}, "branches": {"percent": 91.5}}}]}),
            encoding="utf-8",
        )
        rc_cl, rep_cl = run_gate({"llvm_cov_report": str(cov_bad_line)})
        assert rc_cl == 1 and any(c["name"] == "zone1.llvm_cov_line" and not c["passed"] for c in rep_cl["checks"])

        cov_bad_br = td / "cov_bad_br.json"
        cov_bad_br.write_text(
            json.dumps({"data": [{"totals": {"lines": {"percent": 97.5}, "branches": {"percent": 89.4}}}]}),
            encoding="utf-8",
        )
        rc_cb, rep_cb = run_gate({"llvm_cov_report": str(cov_bad_br)})
        assert rc_cb == 1 and any(c["name"] == "zone1.llvm_cov_branch" and not c["passed"] for c in rep_cb["checks"])

        (z1_dir / "core" / "src" / "cheater.cpp").write_text(
            "int dead() { return 0; } // " + "LCOV_" + "EXCL_LINE\n",
            encoding="utf-8",
        )
        rc_ex, rep_ex = run_gate({"zone1_root": str(z1_dir)})
        assert rc_ex == 1 and any(c["name"] == "zone1.zero_lcov_excl" and not c["passed"] for c in rep_ex["checks"])

        # Case 8a: muse-g1d preset (ratcheted Gate G1C self-baselines, K <= 6, & G1D-W2 split cold/warm TTFT)
        bb_win_g1d = td / "bb_win_g1d.json"
        _make_synthetic_bb_json(bb_win_g1d, 156.0, 35.4, 125.0, {2000: 2800.0, 8000: 2810.0, 16000: 2760.0, 32000: 2630.0})
        win_pf_g1d = td / "win_pf_g1d.json"
        _make_synthetic_win_perfmon(win_pf_g1d, offloaded_layers=6, step_p50_ms=35.4, spill_mib=0.0, in_engine_h2d_transfer_gbps=48.0)
        rc_g1d_ok, rep_g1d_ok = run_gate({"preset": "muse-g1d", "bb_win_1x": str(bb_win_g1d), "win_perfmon": str(win_pf_g1d)})
        assert rc_g1d_ok == 0, f"Expected muse-g1d PASS: {[c for c in rep_g1d_ok['checks'] if not c['passed']]}"

        # G1D-W2: linux_1x cold 185.5 <= 191.42 ms (187.67 + 2%) AND warm 108.0 <= 143.0 ms target -> PASS;
        # cold 195.0 > 191.42 -> FAIL; warm 150.0 > 143.0 target -> FAIL!
        rc_w2_ok, rep_w2_ok = run_gate({"preset": "muse-g1d", "bb_linux_1x": str(bb_l1), "ttft_linux_1x": 108.0})
        assert rc_w2_ok == 0, f"Expected G1D-W2 PASS: {[c for c in rep_w2_ok['checks'] if not c['passed']]}"
        assert any(c["name"] == "legacy.linux_1x.cold_ttft_ms" and "G1D-W2" in c["detail"] for c in rep_w2_ok["checks"])
        assert any(c["name"] == "target.linux_1x.warm_ttft_ms" and c["passed"] for c in rep_w2_ok["checks"])
        rc_w2_warm_bad, rep_w2_warm_bad = run_gate({"preset": "muse-g1d", "bb_linux_1x": str(bb_l1), "ttft_linux_1x": 150.0})
        assert rc_w2_warm_bad == 1 and any(
            c["name"] == "target.linux_1x.warm_ttft_ms" and not c["passed"] for c in rep_w2_warm_bad["checks"]
        )
        bb_l1_cold_bad = td / "bb_l1_cold_bad.json"
        _make_synthetic_bb_json(bb_l1_cold_bad, 210.0, 28.3, 195.0, {2000: 1475.0, 8000: 1410.0, 16000: 1385.0, 32000: 1345.0})
        rc_w2_cold_bad, rep_w2_cold_bad = run_gate({"preset": "muse-g1d", "bb_linux_1x": str(bb_l1_cold_bad), "ttft_linux_1x": 108.0})
        assert rc_w2_cold_bad == 1 and any(
            c["name"] == "legacy.linux_1x.cold_ttft_ms" and not c["passed"] for c in rep_w2_cold_bad["checks"]
        )

        bb_win_g1d_reg = td / "bb_win_g1d_reg.json"
        _make_synthetic_bb_json(bb_win_g1d_reg, 156.0, 35.4, 125.0, {2000: 2650.0, 8000: 2810.0, 16000: 2760.0, 32000: 2630.0})
        rc_g1d_reg, rep_g1d_reg = run_gate({"preset": "muse-g1d", "bb_win_1x": str(bb_win_g1d_reg)})
        assert rc_g1d_reg == 1 and any(c["name"] == "self.win_1x.prefill_2k" and not c["passed"] for c in rep_g1d_reg["checks"])

        win_pf_k7_g1d = td / "win_pf_k7_g1d.json"
        _make_synthetic_win_perfmon(win_pf_k7_g1d, offloaded_layers=7, step_p50_ms=35.5, spill_mib=0.0, in_engine_h2d_transfer_gbps=48.0)
        rc_g1d_k7, rep_g1d_k7 = run_gate({"preset": "muse-g1d", "win_perfmon": str(win_pf_k7_g1d)})
        assert rc_g1d_k7 == 1 and any(c["name"] == "win_1x.offloaded_ffn_layers" and not c["passed"] for c in rep_g1d_k7["checks"])

        # Case 8b: WP-H6 --dev-proxy --hardening & --autopilot-drift (Phase 0 + 4A/4B/4C PASS & FAIL)
        def _write_hardening_t2(
            out_p: pathlib.Path,
            *,
            p0_pass: bool = True,
            p0_actual: float = 15250.0,
            p4a_ssd_writes: int = 0,
            p4b_delta: float = 0.65,
            p4c_acc_ok: bool = True,
        ) -> None:
            gaps = [35.0, 0.01, 0.01, 0.01, 0.01] * 8
            ss = {
                cat: [{
                    "ok": True, "prompt_id": f"{cat}-0", "ttft_ms": 125.0, "wall_ms": 125.0 + sum(gaps),
                    "prompt_tokens": 200, "completion_tokens": 41, "cached_tokens": 0,
                    "update_gaps_ms": gaps, "decode_tps": 40.0 / (sum(gaps) / 1000.0),
                    "client_pp_tps": 200.0 / 0.125, "pp_tps": 200.0 / 0.125,
                }]
                for cat in DEFAULT_BB_WEIGHTS
            }
            doc = {
                "schema_version": 1,
                "provenance_tier": PROVENANCE_TIER_DEV_PROXY,
                "tool": "valinor_dev_server_bench",
                "config": {"unique_nonce": True, "burst_threshold_ms": 2.0, "weights": DEFAULT_BB_WEIGHTS},
                "phase0_preflight": {"health": {"status": "ok", "model_loaded": True}},
                "phase0_autopilot_drift": {
                    "skipped": False,
                    "pass": p0_pass,
                    "passed": p0_pass,
                    "planned_total_vram_mib": 15200.0,
                    "actual_vram_mib": p0_actual,
                    "drift_mib": round(p0_actual - 15200.0, 2),
                    "drift_pct": round((p0_actual - 15200.0) / 15200.0 * 100.0, 2),
                    "under_estimate_fail": not p0_pass,
                    "over_estimate_fail": False,
                },
                "single_stream": ss,
                "prefill": [
                    {
                        "target_depth": 1656, "bucket_depth": 2000, "skipped": False,
                        "prompt_tokens": [1656], "ttft_ms": [600.0], "pp_tps": [2760.0],
                        "server_prompt_per_second": [2760.0], "client_pp_tps": [2760.0], "cached_tokens": [0],
                    }
                ],
                "phase4_guards": {"skipped": False, "passed": True, "checks": {"turn1_cold_prefix": {"passed": True}}},
                "phase4a_hermes_cache": {
                    "skipped": False,
                    "pass": p4a_ssd_writes == 0,
                    "passed": p4a_ssd_writes == 0,
                    "invariants": {
                        "zero_ssd_write_storm": {
                            "pass": p4a_ssd_writes == 0,
                            "passed": p4a_ssd_writes == 0,
                            "new_or_modified_valkv_count": p4a_ssd_writes,
                            "server_disk_writes_bytes_delta": p4a_ssd_writes * 65536,
                            "allowed_pinned_writes": 0,
                        },
                        "zero_redundant_ram_reupload": {"pass": True, "passed": True, "cache_ram_hits_delta": 0},
                    },
                },
                "phase4b_long_ctx_decode": {
                    "skipped": False,
                    "pass": p4b_delta <= 1.5,
                    "passed": p4b_delta <= 1.5,
                    "delta_ms": p4b_delta,
                    "limit_ms": 1.5,
                    "physical_kv_read_ms": 0.45,
                    "graph_thrash_captures": 0,
                },
                "phase4c_telemetry": {
                    "skipped": False,
                    "pass": p4c_acc_ok,
                    "passed": p4c_acc_ok,
                    "invariants": {
                        "draft_acceptance_bounds": {
                            "pass": p4c_acc_ok,
                            "passed": p4c_acc_ok,
                            "violations": [] if p4c_acc_ok else ["metrics.spec.acceptance=7.15 (required 0.0 <= v <= 1.0)"],
                        },
                    },
                },
                "os_vram_telemetry": {"wddm_shared_spill_mib": 0.0, "peak_local_mib": 15250.0, "dxgi_local_budget_mib": 15419.46, "passed": True},
            }
            out_p.write_text(json.dumps(doc), encoding="utf-8")

        t2_ok = td / "t2_hardening_ok.json"
        _write_hardening_t2(t2_ok)
        rc_h_ok, rep_h_ok = run_gate({"dev_proxy": True, "hardening": True, "autopilot_drift": True, "bb_win_1x": str(t2_ok)})
        assert rc_h_ok == 0, f"Expected --dev-proxy --hardening PASS: {[c for c in rep_h_ok['checks'] if not c['passed']]}"

        t2_p0 = td / "t2_p0_fail.json"
        _write_hardening_t2(t2_p0, p0_pass=False, p0_actual=16200.0)
        rc_p0, rep_p0 = run_gate({"dev_proxy": True, "autopilot_drift": True, "bb_win_1x": str(t2_p0)})
        assert rc_p0 == 1 and any(c["name"] == "win_1x.phase0_autopilot_drift" and not c["passed"] for c in rep_p0["checks"])

        t2_4a = td / "t2_4a_fail.json"
        _write_hardening_t2(t2_4a, p4a_ssd_writes=3)
        rc_4a, rep_4a = run_gate({"dev_proxy": True, "hardening": True, "bb_win_1x": str(t2_4a)})
        assert rc_4a == 1 and any(c["name"] == "win_1x.phase4a_hermes_cache" and not c["passed"] for c in rep_4a["checks"])

        t2_4b = td / "t2_4b_fail.json"
        _write_hardening_t2(t2_4b, p4b_delta=4.8)
        rc_4b, rep_4b = run_gate({"dev_proxy": True, "hardening": True, "bb_win_1x": str(t2_4b)})
        assert rc_4b == 1 and any(c["name"] == "win_1x.phase4b_long_ctx_decode" and not c["passed"] for c in rep_4b["checks"])

        t2_4c = td / "t2_4c_fail.json"
        _write_hardening_t2(t2_4c, p4c_acc_ok=False)
        rc_4c, rep_4c = run_gate({"dev_proxy": True, "hardening": True, "bb_win_1x": str(t2_4c)})
        assert rc_4c == 1 and any(c["name"] == "win_1x.phase4c_telemetry" and not c["passed"] for c in rep_4c["checks"])

        # Case 8c: --bench-quants-json (Gates A/B/C + --allow-gate-a-jitter-us)
        def _write_bq(out_p: pathlib.Path, iq_t16: float = 0.28, mix_t16: float = 0.31, iq_t512: float = 170.0) -> None:
            doc = {
                "tool": "valinor_bench_quants",
                "schema_version": 1,
                "gpu_name": "RX 9070 XT",
                "gcn_arch_name": "gfx1201",
                "quants": [
                    {"quant_name": "Q4_K", "bpw": 4.5, "is_native_float": False, "compiled": True,
                     "square": {"t16_ms": 0.10, "t512_eff_tflops": 200.0},
                     "swiglu": {"t16_ms": 0.30, "t512_eff_tflops": 200.0, "t512_pct_of_q4k": 100.0}},
                    {"quant_name": "IQ3_S", "bpw": 3.44, "is_native_float": False, "compiled": True,
                     "square": {"t16_ms": 0.09, "t512_eff_tflops": 180.0},
                     "swiglu": {"t16_ms": iq_t16, "t512_eff_tflops": iq_t512, "t512_pct_of_q4k": iq_t512 / 2.0}},
                ],
                "mixed_pairs": [
                    {"name": "IQ2_XXS+IQ3_S",
                     "swiglu_t16_ms": mix_t16, "swiglu_ref_t16_ms": 0.30, "swiglu_t16_overhead_pct": (mix_t16 - 0.30) / 0.30 * 100.0,
                     "swiglu_t512_ms": 2.05, "swiglu_ref_t512_ms": 2.00, "swiglu_t512_overhead_pct": 2.5,
                     "qkvg_t16_ms": 0.15, "qkvg_ref_t16_ms": 0.15, "qkvg_t16_overhead_pct": 0.0,
                     "qkvg_t512_ms": 1.02, "qkvg_ref_t512_ms": 1.00, "qkvg_t512_overhead_pct": 2.0},
                ],
                "gates": {
                    "gate_a_passed": iq_t16 <= 0.33,
                    "gate_b_passed": ((mix_t16 - 0.30) / 0.30 * 100.0) <= 12.0,
                    "gate_c_passed": (iq_t512 / 2.0) >= 75.0,
                },
            }
            out_p.write_text(json.dumps(doc), encoding="utf-8")

        bq_ok = td / "bq_ok.json"
        _write_bq(bq_ok)
        rc_bq_ok, _ = run_gate({"bench_quants_json": [str(bq_ok)]})
        assert rc_bq_ok == 0

        bq_jit = td / "bq_jit.json"
        _write_bq(bq_jit, iq_t16=0.338)  # +8 us over 1.10 * 0.30 = 0.330 ms
        rc_bq_strict, rep_bq_strict = run_gate({"bench_quants_json": [str(bq_jit)]})
        assert rc_bq_strict == 1 and any(c["name"] == "bench_quants.gate_a_monotonicity" and not c["passed"] for c in rep_bq_strict["checks"])
        rc_bq_waiv_jit, _ = run_gate({"bench_quants_json": [str(bq_jit)], "allow_gate_a_jitter_us": 15.0})
        assert rc_bq_waiv_jit == 0

        bq_bc_fail = td / "bq_bc_fail.json"
        _write_bq(bq_bc_fail, mix_t16=0.38, iq_t512=120.0)
        rc_bq_bc, rep_bq_bc = run_gate({"bench_quants_json": [str(bq_bc_fail)]})
        assert rc_bq_bc == 1
        failed_bc = {c["name"] for c in rep_bq_bc["checks"] if not c["passed"]}
        assert "bench_quants.gate_b_mixed_overhead" in failed_bc and "bench_quants.gate_c_prefill_parity" in failed_bc

        # Case 8d: --bench-long-ctx-json PASS & FAIL (delta > limit, graph thrash > 0)
        lc_ok = td / "lc_ok.json"
        lc_ok.write_text(
            json.dumps({
                "tool": "valinor_bench_long_ctx", "baseline_kv_tokens": 512, "max_kv_tokens": 32768,
                "delta_ms": 0.42, "physical_kv_read_ms": 0.31, "gate_limit_ms": 1.5,
                "graph_thrash_captures": 0, "passed": True,
                "points": [{"kv_tokens": 512, "update_p50_ms": 20.0, "graph_captures_delta": 0},
                           {"kv_tokens": 32768, "update_p50_ms": 20.42, "graph_captures_delta": 0}],
            }),
            encoding="utf-8",
        )
        assert run_gate({"bench_long_ctx_json": [str(lc_ok)]})[0] == 0

        lc_bad = td / "lc_bad.json"
        lc_bad.write_text(
            json.dumps({
                "tool": "valinor_bench_long_ctx", "baseline_kv_tokens": 512, "max_kv_tokens": 32768,
                "delta_ms": 5.2, "physical_kv_read_ms": 0.31, "gate_limit_ms": 1.5,
                "graph_thrash_captures": 4, "passed": False,
                "points": [{"kv_tokens": 512, "update_p50_ms": 20.0, "graph_captures_delta": 0},
                           {"kv_tokens": 32768, "update_p50_ms": 25.2, "graph_captures_delta": 4}],
            }),
            encoding="utf-8",
        )
        rc_lcb, rep_lcb = run_gate({"bench_long_ctx_json": [str(lc_bad)]})
        assert rc_lcb == 1
        failed_lc = {c["name"] for c in rep_lcb["checks"] if not c["passed"]}
        assert "bench_long_ctx.scaling_delta_ms" in failed_lc and "bench_long_ctx.zero_graph_thrash" in failed_lc

        # Case 8e: --quant-slices-json PASS (36/36, 0.000 MiB) & FAIL
        qs_ok = td / "qs_ok.json"
        qs_ok.write_text(
            json.dumps({
                "tool": "valinor_test_quant_slices", "gpu_arch": "gfx12", "slices_tested": 36,
                "pass1_passed": True, "pass2_passed": True, "monotonicity_passed": True,
                "pass3_passed": True, "pass4_passed": True, "pass5_passed": True,
                "all_passed": True, "overall_passed": True, "failures": [],
                "slices": [{"quant_name": f"Q{i}", "overall_pass": True, "peak_spill_mib": 0.0} for i in range(36)],
            }),
            encoding="utf-8",
        )
        assert run_gate({"quant_slices_json": [str(qs_ok)]})[0] == 0

        qs_bad = td / "qs_bad.json"
        qs_bad.write_text(
            json.dumps({
                "tool": "valinor_test_quant_slices", "gpu_arch": "gfx12", "slices_tested": 36,
                "all_passed": False, "overall_passed": False, "failures": ["IQ1_M failed Pass 2"],
                "slices": ([{"quant_name": f"Q{i}", "overall_pass": True, "peak_spill_mib": 0.0} for i in range(35)]
                           + [{"quant_name": "IQ1_M", "overall_pass": False, "peak_spill_mib": 12.5}]),
            }),
            encoding="utf-8",
        )
        rc_qsb, rep_qsb = run_gate({"quant_slices_json": [str(qs_bad)]})
        assert rc_qsb == 1
        failed_qs = {c["name"] for c in rep_qsb["checks"] if not c["passed"]}
        assert "quant_slices.overall_passed" in failed_qs and "quant_slices.wddm_shared_spill" in failed_qs

        # Case 8f: --mixed-gguf-tier1-json vs --q4k-tier1-json PASS & FAIL (incl. CAT3-HIGH-6 prefill_tps!)
        t1_q4k = td / "t1_q4k.json"
        t1_q4k.write_text(
            json.dumps({
                "summary": {"update_p50_ms": 36.2, "weighted_decode_tok_s": 250.0},
                "prefill": [{"prompt_tokens": 1656, "prefill_tok_s": 2700.0}, {"prompt_tokens": 6024, "prefill_tok_s": 2800.0}],
            }),
            encoding="utf-8",
        )
        t1_mix_fast = td / "t1_mix_fast.json"
        t1_mix_fast.write_text(
            json.dumps({
                "summary": {"update_p50_ms": 27.9, "weighted_decode_tok_s": 302.5},
                "prefill": [{"prompt_tokens": 1656, "prefill_tok_s": 2720.0}, {"prompt_tokens": 6024, "prefill_tok_s": 2810.0}],
            }),
            encoding="utf-8",
        )
        t1_mix_slow = td / "t1_mix_slow.json"
        t1_mix_slow.write_text(
            json.dumps({
                "summary": {"update_p50_ms": 42.1, "weighted_decode_tok_s": 210.0},
                "prefill": [{"prompt_tokens": 1656, "prefill_tok_s": 2300.0}, {"prompt_tokens": 6024, "prefill_tok_s": 2350.0}],
            }),
            encoding="utf-8",
        )
        assert run_gate({"mixed_gguf_tier1_json": str(t1_mix_fast), "q4k_tier1_json": str(t1_q4k)})[0] == 0
        rc_ms, rep_ms = run_gate({"mixed_gguf_tier1_json": str(t1_mix_slow), "q4k_tier1_json": str(t1_q4k)})
        assert rc_ms == 1
        failed_ms = {c["name"] for c in rep_ms["checks"] if not c["passed"]}
        assert (
            "mixed_gguf_vs_q4k.update_p50_ms" in failed_ms
            and "mixed_gguf_vs_q4k.weighted_decode_tok_s" in failed_ms
            and "mixed_gguf_vs_q4k.prefill_tps" in failed_ms
        )

        # Case 8h (CAT3-HIGH-5): --bench-shapes-json M1D aliasing dip, FP16 peak, and +15% baseline gain
        sh_base = td / "shapes_base.json"
        sh_base.write_text(
            json.dumps({
                "tool": "valinor_bench_shapes", "gcn_arch_name": "gfx1201",
                "cells": [
                    {"op": "gemm", "quant": q, "k": 16384, "tflops": 120.0}
                    for q in ("FP8", "BF16", "F16", "Q8_0", "Q4_K")
                ],
            }),
            encoding="utf-8",
        )
        sh_ok = td / "shapes_ok.json"
        sh_ok.write_text(
            json.dumps({
                "tool": "valinor_bench_shapes", "gcn_arch_name": "gfx1201",
                "cells": [
                    {"op": "gemm", "quant": q, "k": 14336, "tflops": 175.0}
                    for q in ("FP8", "BF16", "F16", "Q8_0", "Q4_K")
                ] + [
                    {"op": "gemm", "quant": q, "k": 16384, "tflops": 172.0}
                    for q in ("FP8", "BF16", "F16", "Q8_0", "Q4_K")
                ],
            }),
            encoding="utf-8",
        )
        assert run_gate({"bench_shapes_json": [str(sh_ok)], "bench_shapes_baseline_json": str(sh_base)})[0] == 0

        sh_bad = td / "shapes_bad.json"
        sh_bad.write_text(
            json.dumps({
                "tool": "valinor_bench_shapes", "gcn_arch_name": "gfx1201",
                "cells": [
                    {"op": "gemm", "quant": "FP8", "k": 14336, "tflops": 180.0},
                    {"op": "gemm", "quant": "FP8", "k": 16384, "tflops": 125.0},
                ],
            }),
            encoding="utf-8",
        )
        rc_shb, rep_shb = run_gate({"bench_shapes_json": [str(sh_bad)], "bench_shapes_baseline_json": str(sh_base)})
        assert rc_shb == 1
        failed_sh = {c["name"] for c in rep_shb["checks"] if not c["passed"]}
        assert "bench_shapes.k16384_aliasing_dip" in failed_sh
        assert "bench_shapes.k16384_improvement_vs_baseline" in failed_sh

        # Case 8i (CAT3-R2-HIGH-2): bench_long_ctx unified dynamic BW + WMMA compute floor & zero split-brain
        lc_comp_ok = td / "lc_comp_ok.json"
        lc_comp_ok.write_text(
            json.dumps({
                "gcn_arch_name": "gfx1100", "world_size": 2,
                "baseline_kv_tokens": 512, "max_kv_tokens": 48000,
                "delta_ms": 1.588, "physical_kv_read_ms": 0.455,
                "delta_attn_flops": 177536499712, "peak_fp16_wmma_tflops": 174.18,
                "physical_attn_compute_ms": 1.0193, "physical_total_ms": 1.4743,
                "gate_limit_ms": 2.580, "limit_ms": 2.580,
                "graph_thrash_captures": 0, "passed": True,
                "points": [{"kv_tokens": 512, "update_p50_ms": 20.0, "graph_captures_delta": 0},
                           {"kv_tokens": 48000, "update_p50_ms": 21.588, "graph_captures_delta": 0}],
            }),
            encoding="utf-8",
        )
        assert run_gate({"bench_long_ctx_json": [str(lc_comp_ok)]})[0] == 0
        lc_comp_bad = td / "lc_comp_bad.json"
        lc_comp_bad.write_text(
            json.dumps({
                "gcn_arch_name": "gfx1100", "world_size": 2,
                "baseline_kv_tokens": 512, "max_kv_tokens": 48000,
                "delta_ms": 3.91, "physical_kv_read_ms": 0.455,
                "physical_attn_compute_ms": 1.0193, "physical_total_ms": 1.4743,
                "gate_limit_ms": 2.580, "limit_ms": 2.580,
                "graph_thrash_captures": 0, "passed": False,
                "points": [{"kv_tokens": 512, "update_p50_ms": 20.48, "graph_captures_delta": 0},
                           {"kv_tokens": 48000, "update_p50_ms": 24.39, "graph_captures_delta": 0}],
            }),
            encoding="utf-8",
        )
        assert run_gate({"bench_long_ctx_json": [str(lc_comp_bad)]})[0] == 1
        # Split-brain check: Python MUST NOT suppress doc["passed"] == False!
        lc_split_brain = td / "lc_split_brain.json"
        lc_split_brain.write_text(
            json.dumps({
                "gcn_arch_name": "gfx1100", "world_size": 2,
                "baseline_kv_tokens": 512, "max_kv_tokens": 48000,
                "delta_ms": 1.588, "physical_kv_read_ms": 0.455,
                "physical_attn_compute_ms": 1.0193, "physical_total_ms": 1.4743,
                "gate_limit_ms": 2.580, "limit_ms": 2.580,
                "graph_thrash_captures": 0, "passed": False,
                "points": [{"kv_tokens": 512, "update_p50_ms": 20.0, "graph_captures_delta": 0},
                           {"kv_tokens": 48000, "update_p50_ms": 21.588, "graph_captures_delta": 0}],
            }),
            encoding="utf-8",
        )
        assert run_gate({"bench_long_ctx_json": [str(lc_split_brain)]})[0] == 1

        # Case 8g: Subprocess static hardening audit (--error-logging-root & --cpu-portability-root)
        clean_sub = td / "clean_valinor_sub"
        (clean_sub / "server" / "src").mkdir(parents=True)
        (clean_sub / "server" / "src" / "ok.cpp").write_text("int ok_fn() { return 0; }\n", encoding="utf-8")
        rc_sub_ok, _ = run_gate({"error_logging_root": str(clean_sub), "cpu_portability_root": str(clean_sub)})
        assert rc_sub_ok == 0
        (clean_sub / "server" / "src" / "bad.cpp").write_text(
            "void bad() { try { throw 1; } catch (...) {} }\n", encoding="utf-8"
        )
        rc_sub_bad, rep_sub_bad = run_gate({"error_logging_root": str(clean_sub)})
        assert rc_sub_bad == 1 and any(c["name"] == "hardening.error_logging" and not c["passed"] for c in rep_sub_bad["checks"])

        # Case 8h: ADR-0012 Rev 2 agentic_v1 (max_tokens=2048, multi-turn chat, content_chars > 0) vs legacy_bb6
        t2_agentic = td / "t2_agentic_v1.json"
        ag_gaps = [30.0, 0.01, 0.01, 0.01, 0.01] * 8
        ag_ss = {}
        for idx_c, cat in enumerate(AGENTIC_CATEGORY_WEIGHTS):
            dec = 160.0 + idx_c * 10.0
            if cat == "chat":
                t_gaps = [30.0, 0.01, 0.01, 0.01, 0.01] * 2  # 10 gaps = 60.08 ms -> 10 tok / 0.06008 s
                turn_ctok = 11
                t_dec = (turn_ctok - 1) / (sum(t_gaps) / 1000.0)
                turns = [
                    {
                        "turn": ti + 1, "ok": True, "prompt_tokens": 60 + ti * 40,
                        "cached_tokens": 0 if ti == 0 else (48 + ti * 32),
                        "completion_tokens": turn_ctok, "ttft_ms": 110.0 if ti == 0 else 42.0,
                        "wall_ms": (110.0 if ti == 0 else 42.0) + sum(t_gaps),
                        "update_gaps_ms": list(t_gaps), "decode_tps": round(t_dec, 4),
                        "content_chars": 120, "reasoning_chars": 60, "finish_reason": "stop",
                    }
                    for ti in range(4)
                ]
                ag_ss[cat] = [{
                    "ok": True, "prompt_id": "chat-0", "multi_turn": True, "turn_count": 4, "completed_turns": 4,
                    "ttft_ms": 110.0, "warm_ttft_p50_ms": 42.0, "wall_ms": sum(t["wall_ms"] for t in turns),
                    "prompt_tokens": 60, "completion_tokens": turn_ctok * 4, "cached_tokens": 0,
                    "update_gaps_ms": [g for t in turns for g in t["update_gaps_ms"]],
                    "decode_tps": round(t_dec, 4), "client_pp_tps": 60.0 / 0.11, "pp_tps": 60.0 / 0.11,
                    "content_chars": 480, "reasoning_chars": 240, "finish_reason": "stop", "turns": turns,
                }]
            else:
                c_dur_ms = 40.0 * 1000.0 / dec
                ag_ss[cat] = [{
                    "ok": True, "prompt_id": f"{cat}-0", "ttft_ms": 110.0, "wall_ms": 110.0 + c_dur_ms,
                    "prompt_tokens": 200, "completion_tokens": 41, "cached_tokens": 0,
                    "update_gaps_ms": ag_gaps, "decode_tps": dec,
                    "client_pp_tps": 200.0 / 0.11, "pp_tps": 200.0 / 0.11,
                    "content_chars": 180, "reasoning_chars": 90, "finish_reason": "stop",
                }]
        exp_ag_dec = sum(AGENTIC_CATEGORY_WEIGHTS[c] * ag_ss[c][0]["decode_tps"] for c in AGENTIC_CATEGORY_WEIGHTS)
        t2_ag_obj = {
            "schema_version": 1,
            "provenance_tier": PROVENANCE_TIER_DEV_PROXY,
            "tool": "valinor_dev_server_bench",
            "weight_profile": WEIGHT_PROFILE_AGENTIC,
            "weights": AGENTIC_CATEGORY_WEIGHTS,
            "config": {
                "unique_nonce": True, "burst_threshold_ms": 2.0, "max_tokens": 2048,
                "weight_profile": WEIGHT_PROFILE_AGENTIC, "weights": AGENTIC_CATEGORY_WEIGHTS,
            },
            "phase0_preflight": {"health": {"status": "ok", "model_loaded": True}},
            "phase1_decode": {
                "weight_profile": WEIGHT_PROFILE_AGENTIC, "max_tokens": 2048,
                "content_emission_guard": {"name": "agentic_content_emission", "enforced": True, "passed": True, "detail": "PASS"},
            },
            "summary": {"weighted_decode_tps": round(exp_ag_dec, 4), "cold_cache_violations": 0},
            "single_stream": ag_ss,
            "prefill": [],
            "phase4_guards": {"skipped": False, "passed": True, "checks": {"turn1_cold_prefix": {"passed": True}}},
            "os_vram_telemetry": {"wddm_shared_spill_mib": 0.0, "passed": True},
        }
        t2_agentic.write_text(json.dumps(t2_ag_obj), encoding="utf-8")
        ag_rec, ag_chks, _ = audit_dev_proxy_json(t2_agentic, "win_1x")
        assert ag_rec["weight_profile"] == WEIGHT_PROFILE_AGENTIC
        assert abs(ag_rec["decode_tps"] - exp_ag_dec) < 1e-2
        assert all(c.passed for c in ag_chks)
        assert any(c.name == "win_1x.agentic_content_emission" and c.passed for c in ag_chks)
        # Zero-content agentic_v1 output at max_tokens=2048 MUST FAIL agentic_content_emission!
        t2_ag_zero = td / "t2_agentic_zero_content.json"
        zero_obj = json.loads(json.dumps(t2_ag_obj))
        zero_obj["single_stream"]["json"][0]["content_chars"] = 0
        t2_ag_zero.write_text(json.dumps(zero_obj), encoding="utf-8")
        _, z_chks, _ = audit_dev_proxy_json(t2_ag_zero, "win_1x")
        assert any(c.name == "win_1x.agentic_content_emission" and not c.passed for c in z_chks)
        # Comparing agentic_v1 report against legacy_bb6 preset muse-g1d MUST FAIL loudly
        rc_ag_mis, rep_ag_mis = run_gate({"preset": "muse-g1d", "dev_proxy": True, "bb_win_1x": str(t2_agentic)})
        assert rc_ag_mis == 1 and any(c["name"] == "win_1x.weight_profile_mismatch" and not c["passed"] for c in rep_ag_mis["checks"])

        # Case 9: M2 Cascade-3 (cascade3-g2) classifier & preset verification
        assert classify_rocprof_kernel("k_mamba2_ssm_scan_tree") == ("SSM", None)
        assert classify_rocprof_kernel("k_mamba2_conv1d_tree") == ("SSM", None)
        assert classify_rocprof_kernel("k_moe_router_logits_vec4_t8_4w") == ("GEMM", None)
        # Norms MUST remain honest non-compute even in M2
        assert classify_rocprof_kernel("k_mamba2_gated_group_rmsnorm") == ("Norm_Elementwise_Other", None)
        assert "cascade3-g2" in PRESETS and PRESETS["cascade3-g2"]["is_moe"] is True
        bb_c3_l2 = td / "bb_c3_l2.json"
        _make_synthetic_bb_json(
            bb_c3_l2,
            decode_tps=340.0,
            step_ms=9.0,
            ttft_ms=55.0,
            prefill_by_depth={2048: 9200.0, 8192: 9500.0, 16384: 9300.0, 32768: 8900.0},
        )
        rc_c3_ok, rep_c3_ok = run_gate({"preset": "cascade3-g2", "bb_linux_2x": str(bb_c3_l2)})
        assert rc_c3_ok == 0, f"Expected cascade3-g2 PASS: {[c for c in rep_c3_ok['checks'] if not c['passed']]}"
        bb_c3_l2_slow = td / "bb_c3_l2_slow.json"
        _make_synthetic_bb_json(
            bb_c3_l2_slow,
            decode_tps=270.0,
            step_ms=11.0,
            ttft_ms=60.0,
            prefill_by_depth={2048: 9200.0, 8192: 9500.0, 16384: 9300.0, 32768: 8900.0},
        )
        rc_c3_fail, rep_c3_fail = run_gate({"preset": "cascade3-g2", "bb_linux_2x": str(bb_c3_l2_slow)})
        assert rc_c3_fail == 1 and any(
            "linux_2x.decode_tps" in c["name"] and not c["passed"] for c in rep_c3_fail["checks"]
        )

        # Case 9b (G2-W1): cascade3-g2 2x TP rocprofv3 limits (<=15.0% active, <=30.0% unprofiled, <=36.0% raw),
        # while keeping 1x Cascade-3 and muse-g1c/muse-g1d strictly at G1D-W1 (<=18.5% unprofiled / <=23.0% raw)!
        def _write_cascade3_rocprof_csv(
            path: pathlib.Path,
            agents: Sequence[str],
            active_nc_ns: int,
            compute_ns: int,
            idle_ns: int,
            steps: int = 200,
        ) -> None:
            # 25 dispatches/step/agent -> >=5000 dispatches/agent, >1.5s span (exact steady-state slice)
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

        # 2x TP Cascade-3: 14.25% active (1.02785 ms / 7.213 ms), bare_step_ms=8.662 -> 28.60% unprofiled, 34.14% raw -> PASS
        c3_tp2_ok = td / "c3_tp2_g2w1_ok.csv"
        _write_cascade3_rocprof_csv(c3_tp2_ok, ("Agent 1", "Agent 2"), 1_027_852, 6_185_148, 2_179_000)
        rc_g2w1_ok, rep_g2w1_ok = run_gate(
            {"preset": "cascade3-g2", "rocprof_csv": [str(c3_tp2_ok)], "rocprof_bare_step_ms": 8.662}
        )
        assert rc_g2w1_ok == 0, f"Expected G2-W1 2x TP PASS at 14.25%/28.60%: {rep_g2w1_ok['checks']}"
        s_g2w1 = rep_g2w1_ok["rocprofv3"]["csv"][0]
        assert abs(s_g2w1["non_gemm_non_fa_pct"] - 14.25) <= 0.15, s_g2w1
        assert abs(s_g2w1["unprofiled_wall_pct"] - 28.60) <= 0.15, s_g2w1
        assert s_g2w1["wall_limit_pct"] == 30.0, s_g2w1
        assert any("G2-W1" in c["detail"] for c in rep_g2w1_ok["checks"] if "non_gemm_non_fa_wall_pct" in c["name"])

        # Same 2x TP trace at bare_step_ms=8.900 -> 30.50% unprofiled (> 30.0% G2-W1) -> FAIL!
        rc_g2w1_wfail, rep_g2w1_wfail = run_gate(
            {"preset": "cascade3-g2", "rocprof_csv": [str(c3_tp2_ok)], "rocprof_bare_step_ms": 8.900}
        )
        assert rc_g2w1_wfail == 1 and any(
            "non_gemm_non_fa_wall_pct" in c["name"] and not c["passed"] for c in rep_g2w1_wfail["checks"]
        ), f"Expected G2-W1 FAIL at 30.5% unprofiled: {rep_g2w1_wfail['checks']}"

        # 2x TP trace at 15.50% active (> 15.0% strict active) even with <=30% unprofiled wall -> FAIL!
        c3_tp2_afail = td / "c3_tp2_g2w1_afail.csv"
        _write_cascade3_rocprof_csv(c3_tp2_afail, ("Agent 1", "Agent 2"), 1_118_015, 6_094_985, 2_000_000)
        rc_g2w1_afail, rep_g2w1_afail = run_gate(
            {"preset": "cascade3-g2", "rocprof_csv": [str(c3_tp2_afail)], "rocprof_bare_step_ms": 8.530}
        )
        assert rc_g2w1_afail == 1 and any(
            c["name"].endswith(".non_gemm_non_fa_pct") and not c["passed"] for c in rep_g2w1_afail["checks"]
        ), f"Expected G2-W1 FAIL at 15.5% active: {rep_g2w1_afail['checks']}"

        # Same 28.60% 2x TP trace under muse-g1d MUST STILL FAIL (G1D-W1 18.5% untouched)!
        rc_muse_strict, rep_muse_strict = run_gate(
            {"preset": "muse-g1d", "rocprof_csv": [str(c3_tp2_ok)], "rocprof_bare_step_ms": 8.662}
        )
        assert rc_muse_strict == 1 and any(
            "non_gemm_non_fa_wall_pct" in c["name"] and not c["passed"] for c in rep_muse_strict["checks"]
        ), f"muse-g1d must stay strictly <= 18.5% unprofiled: {rep_muse_strict['checks']}"

        # 1x Cascade-3 (single Agent 1) MUST STAY STRICT <= 18.5% unprofiled (NO G2-W1 relaxation on 1x)!
        c3_1x_trace = td / "c3_1x_strict.csv"
        _write_cascade3_rocprof_csv(c3_1x_trace, ("Agent 1",), 735_000, 10_535_000, 2_058_000)
        rc_1x_ok, rep_1x_ok = run_gate(
            {"preset": "cascade3-g2", "rocprof_csv": [str(c3_1x_trace)], "rocprof_bare_step_ms": 12.605}
        )
        assert rc_1x_ok == 0 and rep_1x_ok["rocprofv3"]["csv"][0]["wall_limit_pct"] == 18.5, rep_1x_ok["checks"]
        rc_1x_fail, rep_1x_fail = run_gate(
            {"preset": "cascade3-g2", "rocprof_csv": [str(c3_1x_trace)], "rocprof_bare_step_ms": 13.350}
        )
        assert rc_1x_fail == 1 and any(
            "non_gemm_non_fa_wall_pct" in c["name"] and not c["passed"] for c in rep_1x_fail["checks"]
        ), f"1x Cascade-3 must stay strictly <= 18.5% unprofiled: {rep_1x_fail['checks']}"

        # Case 9c (M7-1b): cascade3-g2 (Win11 Q3_M >= 185), cascade3-g2-iq4nlm (Win11 IQ4_NL_M >= 170,
        # Linux 2x >= 285), cascade3-g2-q8 (G2-N1 <=2% vs legacy Q8_0 without 4-bit 285 floor), & G2-W4 tag
        assert "cascade3-g2-iq4nlm" in PRESETS and PRESETS["cascade3-g2-iq4nlm"]["is_moe"] is True
        assert "cascade3-g2-q8" in PRESETS and PRESETS["cascade3-g2-q8"]["is_moe"] is True
        assert "G2-W4" in rep_c3_ok["roofline"].get("moe_roofline_note", "")
        assert any(
            c["name"] == "moe.roofline_scope" and c["passed"] and "CONCESSION G2-W4" in c["detail"]
            for c in rep_c3_ok["checks"]
        ), f"Expected G2-W4 MoE roofline note on cascade3-g2: {rep_c3_ok['checks']}"

        # cascade3-g2 enforces win_1x >= 185.0 (Q3_M): 186.0 PASS, 183.0 FAIL
        bb_c3_win_186 = td / "bb_c3_win_186.json"
        _make_synthetic_bb_json(
            bb_c3_win_186, decode_tps=186.0, step_ms=14.0, ttft_ms=180.0,
            prefill_by_depth={2048: 5800.0, 8192: 7100.0, 16384: 7100.0, 32768: 6900.0},
        )
        rc_w186, rep_w186 = run_gate({"preset": "cascade3-g2", "bb_win_1x": str(bb_c3_win_186)})
        assert rc_w186 == 0, f"Expected cascade3-g2 win_1x 186 PASS: {[c for c in rep_w186['checks'] if not c['passed']]}"
        bb_c3_win_183 = td / "bb_c3_win_183.json"
        _make_synthetic_bb_json(
            bb_c3_win_183, decode_tps=183.0, step_ms=14.2, ttft_ms=180.0,
            prefill_by_depth={2048: 5800.0, 8192: 7100.0, 16384: 7100.0, 32768: 6900.0},
        )
        rc_w183, rep_w183 = run_gate({"preset": "cascade3-g2", "bb_win_1x": str(bb_c3_win_183)})
        assert rc_w183 == 1 and any(
            c["name"] == "target.win_1x.decode_tps" and not c["passed"] for c in rep_w183["checks"]
        ), f"Expected cascade3-g2 win_1x 183 FAIL (<185): {rep_w183['checks']}"

        # cascade3-g2-iq4nlm enforces win_1x >= 170.0 (172 PASS, 168 FAIL) and linux_2x >= 285.0
        bb_c3_win_172 = td / "bb_c3_win_172.json"
        _make_synthetic_bb_json(
            bb_c3_win_172, decode_tps=172.0, step_ms=16.0, ttft_ms=220.0,
            prefill_by_depth={2048: 5000.0, 8192: 6450.0, 16384: 6450.0, 32768: 6300.0},
        )
        rc_iq_ok, rep_iq_ok = run_gate(
            {"preset": "cascade3-g2-iq4nlm", "bb_win_1x": str(bb_c3_win_172), "bb_linux_2x": str(bb_c3_l2)}
        )
        assert rc_iq_ok == 0, f"Expected cascade3-g2-iq4nlm PASS at 172/340: {[c for c in rep_iq_ok['checks'] if not c['passed']]}"
        assert "CONCESSION G2-W4" in rep_iq_ok["roofline"].get("moe_roofline_note", "")

        bb_c3_win_168 = td / "bb_c3_win_168.json"
        _make_synthetic_bb_json(
            bb_c3_win_168, decode_tps=168.0, step_ms=16.4, ttft_ms=220.0,
            prefill_by_depth={2048: 5000.0, 8192: 6450.0, 16384: 6450.0, 32768: 6300.0},
        )
        rc_iq_fail, rep_iq_fail = run_gate({"preset": "cascade3-g2-iq4nlm", "bb_win_1x": str(bb_c3_win_168)})
        assert rc_iq_fail == 1 and any(
            c["name"] == "target.win_1x.decode_tps" and not c["passed"] for c in rep_iq_fail["checks"]
        ), f"Expected cascade3-g2-iq4nlm win_1x 168 FAIL (<170): {rep_iq_fail['checks']}"

        rc_iq_l2_fail, rep_iq_l2_fail = run_gate({"preset": "cascade3-g2-iq4nlm", "bb_linux_2x": str(bb_c3_l2_slow)})
        assert rc_iq_l2_fail == 1 and any(
            c["name"] == "target.linux_2x.decode_tps" and not c["passed"] for c in rep_iq_l2_fail["checks"]
        ), f"Expected cascade3-g2-iq4nlm linux_2x 270 FAIL (<285): {rep_iq_l2_fail['checks']}"

        # cascade3-g2-q8 (G2-N1): 220 t/s Q8_0 on linux_2x PASSES (no 4-bit 285 floor),
        # while 210 t/s (>2% below 218.1 legacy Q8_0) FAILS legacy.linux_2x.decode_tps!
        bb_c3_q8_ok = td / "bb_c3_q8_ok.json"
        _make_synthetic_bb_json(
            bb_c3_q8_ok, decode_tps=220.0, step_ms=13.0, ttft_ms=68.0,
            prefill_by_depth={2048: 6300.0, 8192: 6700.0, 16384: 6900.0, 32768: 6500.0},
        )
        rc_q8_ok, rep_q8_ok = run_gate({"preset": "cascade3-g2-q8", "bb_linux_2x": str(bb_c3_q8_ok)})
        assert rc_q8_ok == 0, f"Expected cascade3-g2-q8 220 t/s PASS: {[c for c in rep_q8_ok['checks'] if not c['passed']]}"
        assert "CONCESSION G2-W4" in rep_q8_ok["roofline"].get("moe_roofline_note", "")
        assert any(
            c["name"] == "legacy.linux_2x.decode_tps" and "G2-N1" in c["detail"] for c in rep_q8_ok["checks"]
        )

        bb_c3_q8_slow = td / "bb_c3_q8_slow.json"
        _make_synthetic_bb_json(
            bb_c3_q8_slow, decode_tps=210.0, step_ms=13.8, ttft_ms=68.0,
            prefill_by_depth={2048: 6300.0, 8192: 6700.0, 16384: 6900.0, 32768: 6500.0},
        )
        rc_q8_fail, rep_q8_fail = run_gate({"preset": "cascade3-g2-q8", "bb_linux_2x": str(bb_c3_q8_slow)})
        assert rc_q8_fail == 1 and any(
            c["name"] == "legacy.linux_2x.decode_tps" and not c["passed"] for c in rep_q8_fail["checks"]
        ), f"Expected cascade3-g2-q8 210 t/s FAIL vs 218.1 legacy Q8_0: {rep_q8_fail['checks']}"

    print(
        "[check_roofline_gate] self-test PASS "
        "(valid G1C & G1D, legacy <=2% + waiver, self-ratchet, BB hygiene/consistency, "
        "rocprofv3 interval-union + wall-time gate + LOW-R2-3 Draft, Win spill/layers/dual-roofline/"
        "hw-cal-win precedence/copy-BW ban/incl-FC/non-tautological H2D, llvm-cov + zero LCOV_EXCL, "
        "WP-H6 hardening: Phase 0/4A/4B/4C, bench-quants A/B/C, bench-long-ctx, quant-slices 36/36, mixed-GGUF, static audits, ADR-0012 profiles)"
    )
    return 0


def print_human_summary(report: Dict[str, Any]) -> None:
    verdict = report["verdict"]
    print(
        f"[check_roofline_gate] {verdict} "
        f"({report['passed_checks']}/{report['total_checks']} passed, "
        f"{report['failed_checks']} failed, {report['waived_checks']} waived)"
    )
    for chk in report["checks"]:
        tag = "WAIV" if chk["waived"] else ("PASS" if chk["passed"] else "FAIL")
        stream = sys.stdout if chk["passed"] else sys.stderr
        print(f"  [{tag}] {chk['name']}: {chk['detail']}", file=stream)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Valinor ADR-0011 Automated Roofline, rocprofv3 Overhead, Coverage & Zero-Regression Gate"
    )
    p.add_argument("--config", type=pathlib.Path, default=None, help="JSON gate configuration file")
    p.add_argument("--preset", choices=sorted(PRESETS.keys()), default=None, help="Built-in milestone gate preset")
    p.add_argument(
        "--dev-proxy",
        action="store_true",
        help="Tier 2 dev-proxy mode: accept dev_server_bench.py JSONs (provenance_tier='tier2_dev_proxy', schema_version=1)",
    )
    p.add_argument(
        "--hardening",
        action="store_true",
        help="Enforce WP-H1..H6 hardening sections (Phase 4A/4B/4C + Phase 0 drift if present) in --dev-proxy JSONs",
    )
    p.add_argument(
        "--autopilot-drift",
        action="store_true",
        help="Explicitly enforce phase0_autopilot_drift.passed == True when present (skipped == False) in --dev-proxy JSONs",
    )
    p.add_argument(
        "--bb-linux-1x",
        "--tier2-linux-1x",
        dest="bb_linux_1x",
        type=pathlib.Path,
        default=None,
        help="1x Linux BetterBench (or Tier 2 dev-proxy) JSON",
    )
    p.add_argument(
        "--bb-linux-2x",
        "--bb-linux-2x-tp",
        "--tier2-linux-2x",
        "--tier2-linux-2x-tp",
        dest="bb_linux_2x",
        type=pathlib.Path,
        default=None,
        help="2x TP Linux BetterBench (or Tier 2 dev-proxy) JSON",
    )
    p.add_argument(
        "--bb-win-1x",
        "--tier2-win",
        "--tier2-win-1x",
        dest="bb_win_1x",
        type=pathlib.Path,
        default=None,
        help="1x Windows BetterBench (or Tier 2 dev-proxy) JSON",
    )
    p.add_argument("--tier1-win", "--tier1-win-1x", dest="tier1_win", type=pathlib.Path, default=None, help="Optional 1x Windows Tier 1 valinor-engine --bench-json")
    p.add_argument("--tier1-linux-1x", type=pathlib.Path, default=None, help="Optional 1x Linux Tier 1 valinor-engine --bench-json")
    p.add_argument(
        "--tier1-linux-2x-tp",
        "--tier1-linux-2x",
        dest="tier1_linux_2x",
        type=pathlib.Path,
        default=None,
        help="Optional 2x TP Linux Tier 1 valinor-engine --bench-json",
    )
    p.add_argument("--ttft-probe-json", type=pathlib.Path, default=None, help="Default-Autopilot warm TTFT probe JSON")
    p.add_argument("--ttft-linux-1x", type=float, default=None, help="Optional 1x Linux warm TTFT (ms) for G1D-W2 split warm_ttft_ms gating")
    p.add_argument("--np8-json", type=pathlib.Path, default=None, help="Multi-stream -np 8 concurrency JSON")
    p.add_argument("--legacy-baseline", type=pathlib.Path, default=None, help="Legacy baseline JSON override")
    p.add_argument("--self-baseline", type=pathlib.Path, default=None, help="Self-ratchet baseline JSON override")
    p.add_argument("--legacy-tolerance-pct", type=float, default=None, help="Max allowed legacy regression %% (default 2.0)")
    p.add_argument("--self-tolerance-pct", type=float, default=None, help="Max allowed self-ratchet jitter %% (default 2.0)")
    p.add_argument("--strict-self", action="store_true", help="Enforce 0.0%% tolerance against self-ratchet baseline")
    p.add_argument("--waiver", action="append", default=[], help="Explicit cell waiver '<cell>:<reason>' (default: none)")
    p.add_argument("--min-bb-version", type=str, default=None, help="Minimum BetterBench version (default 26.12.2.2)")
    p.add_argument("--allow-warm-cache", action="store_true", help="Permit non-zero cache_hits on warm-cache suites")
    p.add_argument("--hw-cal-linux", type=pathlib.Path, default=None, help="Linux hw-cal calibration JSON")
    p.add_argument("--hw-cal-win", type=pathlib.Path, default=None, help="Windows hw-cal calibration JSON")
    p.add_argument("--rdna4-fp16-unpack", action="store_true", help="Use 48%% RDNA4 WMMA floor for legacy FP16-unpack quants")
    p.add_argument("--win-perfmon", type=pathlib.Path, default=None, help="Windows PerfMon + DXGI + PCIe DMA audit JSON")
    p.add_argument("--max-offloaded-layers", type=int, default=None, help="Max host-offloaded FFN layers (default 7 for G1C)")
    p.add_argument("--rocprof-csv", type=pathlib.Path, action="append", default=[], help="Raw rocprofv3 kernel trace CSV")
    p.add_argument("--rocprof-bare-step-ms", type=float, default=None, help="Optional unprofiled bare decode step p50 (ms) paired with --rocprof-csv to de-embed AQL dispatch-timestamping tax")
    p.add_argument("--rocprof-json", type=pathlib.Path, default=None, help="Pre-summarized rocprofv3 JSON")
    p.add_argument("--rocprof-topology", type=str, default=None, help="Filter rocprofv3 JSON topology (default: all)")
    p.add_argument("--max-non-compute-pct", type=float, default=None, help="Max rocprofv3 non-GEMM/non-FA %% (default 15.0)")
    p.add_argument("--llvm-cov-report", type=pathlib.Path, default=None, help="Zone 1 llvm-cov export JSON or report text")
    p.add_argument("--min-line-cov", type=float, default=None, help="Minimum Zone 1 line coverage %% (default 95.0)")
    p.add_argument("--min-branch-cov", type=float, default=None, help="Minimum Zone 1 branch coverage %% (default 90.0)")
    p.add_argument("--zone1-root", type=pathlib.Path, default=None, help="valinor/ root directory for Zone 1 zero LCOV_EXCL check")
    p.add_argument("--bench-quants-json", type=pathlib.Path, action="append", default=[], help="WP-H3 valinor-engine --bench-quants JSON (enforces Gates A/B/C)")
    p.add_argument("--bench-quants-win", type=pathlib.Path, default=None, help="Windows valinor-engine --bench-quants JSON")
    p.add_argument("--bench-quants-linux", type=pathlib.Path, default=None, help="Linux valinor-engine --bench-quants JSON")
    p.add_argument("--allow-gate-a-jitter-us", type=float, default=0.0, help="Optional microsecond jitter tolerance for --bench-quants Gate A (default 0.0 strict)")
    p.add_argument("--bench-long-ctx-json", type=pathlib.Path, action="append", default=[], help="WP-H4 valinor-engine --bench-long-ctx JSON (delta_ms <= gate_limit_ms & 0 graph thrash)")
    p.add_argument("--bench-shapes-json", type=pathlib.Path, action="append", default=[], help="M1D valinor-engine --bench-shapes JSON (validates k16384 aliasing & operating peak)")
    p.add_argument("--bench-shapes-baseline-json", type=pathlib.Path, default=None, help="Optional pre-M1D --bench-shapes baseline JSON (enforces >= +15%% gain on k16384)")
    p.add_argument("--quant-slices-json", type=pathlib.Path, action="append", default=[], help="test_quant_slices.py JSON report (verifies overall_passed == True, 36/36, 0.000 MiB spill)")
    p.add_argument("--min-quant-slices", type=int, default=36, help="Minimum required slice count for --quant-slices-json (default 36)")
    p.add_argument("--mixed-gguf-tier1-json", type=pathlib.Path, default=None, help="Mandate #4 real mixed-quant GGUF Tier-1 JSON (must beat --q4k-tier1-json)")
    p.add_argument("--q4k-tier1-json", type=pathlib.Path, default=None, help="Mandate #4 host-streamed Q4_K Tier-1 JSON baseline for --mixed-gguf-tier1-json")
    p.add_argument("--quant-parity-root", type=pathlib.Path, default=None, help="valinor/ root directory to run check_quant_parity.py subprocess check")
    p.add_argument("--ecosystem-sync-root", type=pathlib.Path, default=None, help="Repository root directory to run check_ecosystem_sync.py subprocess check")
    p.add_argument("--error-logging-root", type=pathlib.Path, default=None, help="valinor/ root directory to run check_error_logging.py subprocess check")
    p.add_argument("--cpu-portability-root", type=pathlib.Path, default=None, help="valinor/ root directory to run check_cpu_portability.py subprocess check")
    p.add_argument("--json-out", type=pathlib.Path, default=None, help="Optional path to write full JSON verdict report")
    p.add_argument("--selftest", "--self-test", dest="selftest", action="store_true", help="Run built-in unit self-test")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest()

    cfg: Dict[str, Any] = {}
    if args.config:
        if not args.config.is_file():
            print(f"[check_roofline_gate] ERROR: config not found: {args.config}", file=sys.stderr)
            return 2
        cfg.update(json.loads(args.config.read_text(encoding="utf-8")))

    # CLI flags override config file values
    cli_overrides = {
        "preset": args.preset,
        "bb_linux_1x": str(args.bb_linux_1x) if args.bb_linux_1x else None,
        "bb_linux_2x": str(args.bb_linux_2x) if args.bb_linux_2x else None,
        "bb_win_1x": str(args.bb_win_1x) if args.bb_win_1x else None,
        "tier1_win": str(args.tier1_win) if args.tier1_win else None,
        "tier1_linux_1x": str(args.tier1_linux_1x) if args.tier1_linux_1x else None,
        "tier1_linux_2x": str(args.tier1_linux_2x) if args.tier1_linux_2x else None,
        "ttft_probe_json": str(args.ttft_probe_json) if args.ttft_probe_json else None,
        "ttft_linux_1x": args.ttft_linux_1x,
        "np8_json": str(args.np8_json) if args.np8_json else None,
        "legacy_baseline_path": str(args.legacy_baseline) if args.legacy_baseline else None,
        "self_baseline_path": str(args.self_baseline) if args.self_baseline else None,
        "legacy_tolerance_pct": args.legacy_tolerance_pct,
        "self_tolerance_pct": args.self_tolerance_pct,
        "min_bb_version": args.min_bb_version,
        "hw_cal_linux": str(args.hw_cal_linux) if args.hw_cal_linux else None,
        "hw_cal_win": str(args.hw_cal_win) if args.hw_cal_win else None,
        "win_perfmon": str(args.win_perfmon) if args.win_perfmon else None,
        "max_offloaded_layers": args.max_offloaded_layers,
        "rocprof_json": str(args.rocprof_json) if args.rocprof_json else None,
        "rocprof_bare_step_ms": args.rocprof_bare_step_ms,
        "rocprof_topology": args.rocprof_topology,
        "max_non_compute_pct": args.max_non_compute_pct,
        "llvm_cov_report": str(args.llvm_cov_report) if args.llvm_cov_report else None,
        "min_line_cov": args.min_line_cov,
        "min_branch_cov": args.min_branch_cov,
        "zone1_root": str(args.zone1_root) if args.zone1_root else None,
        "bench_quants_win": str(args.bench_quants_win) if args.bench_quants_win else None,
        "bench_quants_linux": str(args.bench_quants_linux) if args.bench_quants_linux else None,
        "allow_gate_a_jitter_us": args.allow_gate_a_jitter_us if args.allow_gate_a_jitter_us else None,
        "min_quant_slices": args.min_quant_slices if args.min_quant_slices != 36 else None,
        "mixed_gguf_tier1_json": str(args.mixed_gguf_tier1_json) if args.mixed_gguf_tier1_json else None,
        "q4k_tier1_json": str(args.q4k_tier1_json) if args.q4k_tier1_json else None,
        "quant_parity_root": str(args.quant_parity_root) if args.quant_parity_root else None,
        "ecosystem_sync_root": str(args.ecosystem_sync_root) if args.ecosystem_sync_root else None,
        "error_logging_root": str(args.error_logging_root) if args.error_logging_root else None,
        "cpu_portability_root": str(args.cpu_portability_root) if args.cpu_portability_root else None,
    }
    for k, v in cli_overrides.items():
        if v is not None:
            cfg[k] = v

    if args.dev_proxy:
        cfg["dev_proxy"] = True
    if args.hardening:
        cfg["hardening"] = True
    if args.autopilot_drift:
        cfg["autopilot_drift"] = True
    if args.strict_self:
        cfg["strict_self"] = True
    if args.allow_warm_cache:
        cfg["allow_warm_cache"] = True
    if args.rdna4_fp16_unpack:
        cfg["rdna4_fp16_unpack"] = True
    if args.rocprof_csv:
        cfg.setdefault("rocprof_csv", [])
        cfg["rocprof_csv"].extend(str(p) for p in args.rocprof_csv)
    if args.bench_quants_json:
        cfg.setdefault("bench_quants_json", [])
        cfg["bench_quants_json"].extend(str(p) for p in args.bench_quants_json)
    if args.bench_long_ctx_json:
        cfg.setdefault("bench_long_ctx_json", [])
        cfg["bench_long_ctx_json"].extend(str(p) for p in args.bench_long_ctx_json)
    if args.bench_shapes_json:
        cfg.setdefault("bench_shapes_json", [])
        cfg["bench_shapes_json"].extend(str(p) for p in args.bench_shapes_json)
    if args.bench_shapes_baseline_json:
        cfg["bench_shapes_baseline_json"] = str(args.bench_shapes_baseline_json)
    if args.quant_slices_json:
        cfg.setdefault("quant_slices_json", [])
        cfg["quant_slices_json"].extend(str(p) for p in args.quant_slices_json)

    waivers = dict(cfg.get("waivers", {}))
    if args.waiver:
        waivers.update(parse_waivers(args.waiver))
    cfg["waivers"] = waivers

    try:
        rc, report = run_gate(cfg)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[check_roofline_gate] ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print_human_summary(report)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
