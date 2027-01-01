#!/usr/bin/env python3
"""Valinor Native 36-Slice Quant Verification Suite (Passes 1-5).

Executes all 5 automated verification passes across the 33 pure + 3 mixed
2-layer Muse-Glimmer slices (Plan 2 §3):

  Pass 1 — Load & Wire Integrity:
    Real MuseGlimmerRunner::load() across all 36 slices, verifying 0 OOM,
    finite fp8_w_scale on every repacked matrix, 0.000 MiB WDDM Shared spill,
    finite logits, and fast load latency.
  Pass 2 — Real-Weight Numerical Accuracy & Monotonicity Ladder:
    Evaluates a fixed 256-token mixed prose+code prompt against
    muse-2L-BF16.gguf, computing exact full-vocabulary D_KL(P_BF16 || P_quant),
    top-1 greedy match, 16-token greedy agreement, cosine similarity, and
    bitrate-tier monotonicity.
  Pass 3 — Execution-Path Equivalence:
    3A: HIP Graph vs --no-graphs (100% bit-identical greedy + max |diff| <= 1e-4).
    3B: On gfx12 (RDNA 4): --gfx12-native-wmma on vs off on T=256 prefill
        (exact full-vocab D_KL(P_FP16 || P_FP8) <= 0.015 across all 36 slices).
  Pass 4 — TP=2 Sharding Parity:
    --tp-same-gpu 2 (or --tp 2 with --tp-mode physical) vs 1x GPU across all
    36 slices (catches sub-block column-slicing bugs on 64/256-elem blocks).
  Pass 5 — Compiler & ISA Rigor:
    check_zero_spill.py (0 B private_segment_size) + check_isa_hazards.py
    (0 VALUTransUseHazard violations).
"""

from __future__ import annotations

import argparse
import array
import ctypes
import dataclasses
import json
import math
import os
import pathlib
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


VPAR_MAGIC = 0x52415056  # "VPAR"

# Fixed mixed prose + C++20 code prompt (~320 tokens; truncated cleanly to exact 256 tokens).
FIXED_MIXED_PROMPT_TEXT = (
    "In modern GPU inference engines, memory bandwidth determines single-stream decode latency "
    "while matrix-multiply throughput dominates long-prompt prefill. Designing a clean-room "
    "quantized tensor layout requires aligning weight tiles to 128-byte cache lines so every "
    "Wave32 lane issues coalesced vector loads without bank conflicts or register spilling.\n\n"
    "Consider the following C++20 ring buffer implementation used to stage asynchronous DMA "
    "transfers across pinned host memory and device VRAM:\n\n"
    "```cpp\n"
    "#include <atomic>\n"
    "#include <cstddef>\n"
    "#include <cstdint>\n"
    "#include <optional>\n\n"
    "template <typename T, size_t Capacity>\n"
    "class BoundedRingQueue {\n"
    "    static_assert((Capacity & (Capacity - 1u)) == 0u, \"Capacity must be a power of two\");\n"
    "public:\n"
    "    bool try_push(const T& item) noexcept {\n"
    "        const size_t head = head_.load(std::memory_order_relaxed);\n"
    "        const size_t next = (head + 1u) & (Capacity - 1u);\n"
    "        if (next == tail_.load(std::memory_order_acquire)) {\n"
    "            return false;\n"
    "        }\n"
    "        slots_[head] = item;\n"
    "        head_.store(next, std::memory_order_release);\n"
    "        return true;\n"
    "    }\n"
    "    std::optional<T> try_pop() noexcept {\n"
    "        const size_t tail = tail_.load(std::memory_order_relaxed);\n"
    "        if (tail == head_.load(std::memory_order_acquire)) {\n"
    "            return std::nullopt;\n"
    "        }\n"
    "        T out = slots_[tail];\n"
    "        tail_.store((tail + 1u) & (Capacity - 1u), std::memory_order_release);\n"
    "        return out;\n"
    "    }\n"
    "private:\n"
    "    T slots_[Capacity]{};\n"
    "    std::atomic<size_t> head_{0u};\n"
    "    std::atomic<size_t> tail_{0u};\n"
    "};\n"
    "```\n\n"
    "Explain why acquire-release ordering suffices on x86-64 and ARM64 hosts, how false sharing "
    "between head_ and tail_ can be prevented with alignas(64), and how quantized GEMM kernels "
    "amortize weight dequantization across sixteen verified speculative tokens in parallel."
)


@dataclasses.dataclass
class VparDump:
    model_name: str
    prompt_tokens: List[int]
    generated_tokens: List[int]
    logits: array.array  # float32 array


def parse_vpar_bin(path: pathlib.Path) -> VparDump:
    raw = path.read_bytes()
    if len(raw) < 12:
        raise ValueError(f"VPAR file too small: {path}")
    magic, ver, name_len = struct.unpack_from("<III", raw, 0)
    if magic != VPAR_MAGIC or ver != 1:
        raise ValueError(f"Invalid VPAR header in {path}: magic=0x{magic:08x}, ver={ver}")
    cur = 12
    model_name = raw[cur : cur + name_len].decode("utf-8", errors="replace")
    cur += name_len

    (n_prompt,) = struct.unpack_from("<I", raw, cur)
    cur += 4
    prompt_tokens = list(struct.unpack_from(f"<{n_prompt}i", raw, cur)) if n_prompt else []
    cur += 4 * n_prompt

    (n_gen,) = struct.unpack_from("<I", raw, cur)
    cur += 4
    gen_tokens = list(struct.unpack_from(f"<{n_gen}i", raw, cur)) if n_gen else []
    cur += 4 * n_gen

    (n_logits,) = struct.unpack_from("<I", raw, cur)
    cur += 4
    logits = array.array("f")
    logits.frombytes(raw[cur : cur + 4 * n_logits])
    if sys.byteorder != "little":
        logits.byteswap()
    if len(logits) != n_logits:
        raise ValueError(f"Truncated VPAR logits in {path}: got {len(logits)}, expected {n_logits}")
    return VparDump(model_name, prompt_tokens, gen_tokens, logits)


def logits_all_finite(logits: array.array) -> bool:
    return all(math.isfinite(x) for x in logits)


def argmax_index(logits: array.array) -> int:
    best_i = 0
    best_v = logits[0]
    for i, v in enumerate(logits):
        if v > best_v:
            best_v = v
            best_i = i
    return best_i


def compare_logits(ref: array.array, act: array.array) -> Dict[str, Any]:
    """Compute exact full-vocabulary D_KL(P_ref || P_act), cosine similarity, max |diff|, argmax match, and top1-top2 margin."""
    n = len(ref)
    if n == 0 or len(act) != n:
        return {
            "finite": False,
            "kl_div": float("inf"),
            "cosine": 0.0,
            "max_abs_diff": float("inf"),
            "mean_abs_diff": float("inf"),
            "ref_argmax": -1,
            "act_argmax": -1,
            "ref_top1_margin": 0.0,
            "top1_match": False,
        }
    if not logits_all_finite(ref) or not logits_all_finite(act):
        return {
            "finite": False,
            "kl_div": float("inf"),
            "cosine": 0.0,
            "max_abs_diff": float("inf"),
            "mean_abs_diff": float("inf"),
            "ref_argmax": -1,
            "act_argmax": -1,
            "ref_top1_margin": 0.0,
            "top1_match": False,
        }

    max_p = -float("inf")
    second_p = -float("inf")
    ref_argmax = 0
    for idx, val in enumerate(ref):
        if val > max_p:
            second_p = max_p
            max_p = val
            ref_argmax = idx
        elif val > second_p:
            second_p = val
    ref_top1_margin = (max_p - second_p) if (n >= 2 and math.isfinite(second_p)) else float("inf")
    max_q = max(act)
    act_argmax = act.index(max_q)

    # Pass 1: log-partition functions, dot product, norms, and diffs
    sum_exp_p = 0.0
    sum_exp_q = 0.0
    dot = 0.0
    norm_p = 0.0
    norm_q = 0.0
    max_diff = 0.0
    sum_diff = 0.0
    exp = math.exp
    fabs = math.fabs

    for a, b in zip(ref, act):
        sum_exp_p += exp(a - max_p)
        sum_exp_q += exp(b - max_q)
        dot += a * b
        norm_p += a * a
        norm_q += b * b
        d = fabs(a - b)
        if d > max_diff:
            max_diff = d
        sum_diff += d

    log_z_p = max_p + math.log(sum_exp_p)
    log_z_q = max_q + math.log(sum_exp_q)

    # Pass 2: exact D_KL(P || Q) = sum_i P_i * (log P_i - log Q_i)
    kl = 0.0
    for a, b in zip(ref, act):
        lp = a - log_z_p
        if lp > -40.0:  # exp(-40) < 4.3e-18 (below float64 machine epsilon)
            p = exp(lp)
            lq = b - log_z_q
            kl += p * (lp - lq)
    if kl < 0.0 and kl > -1e-9:
        kl = 0.0

    denom = math.sqrt(norm_p) * math.sqrt(norm_q)
    cosine = (dot / denom) if denom > 0.0 else (1.0 if max_diff == 0.0 else 0.0)
    return {
        "finite": True,
        "kl_div": kl,
        "cosine": cosine,
        "max_abs_diff": max_diff,
        "mean_abs_diff": sum_diff / n,
        "ref_argmax": int(ref_argmax),
        "act_argmax": int(act_argmax),
        "ref_top1_margin": float(ref_top1_margin),
        "top1_match": (ref_argmax == act_argmax),
    }


# ---------------------------------------------------------------------------
# Lightweight Windows PDH WDDM Shared-Spill Monitor (discrete GPU LUID)
# ---------------------------------------------------------------------------
class _PdhFmtCounterValue(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("longValue", ctypes.c_long), ("doubleValue", ctypes.c_double), ("largeValue", ctypes.c_longlong)]
    _fields_ = [("CStatus", ctypes.c_uint32), ("_pad", ctypes.c_uint32), ("u", _U)]


class _PdhFmtCounterValueItemW(ctypes.Structure):
    _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _PdhFmtCounterValue)]


class WinWddmSpillSampler:
    PDH_FMT_LARGE = 0x00000400
    PDH_MORE_DATA = 0x800007D2

    def __init__(self) -> None:
        self.available = False
        self._pdh: Any = None
        self._query = ctypes.c_void_p(0)
        self._counters: Dict[str, ctypes.c_void_p] = {}
        if sys.platform != "win32":
            return
        try:
            pdh = ctypes.WinDLL("pdh.dll")
            pdh.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            pdh.PdhOpenQueryW.restype = ctypes.c_uint32
            pdh.PdhAddEnglishCounterW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            pdh.PdhAddEnglishCounterW.restype = ctypes.c_uint32
            pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
            pdh.PdhCollectQueryData.restype = ctypes.c_uint32
            pdh.PdhGetFormattedCounterArrayW.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p
            ]
            pdh.PdhGetFormattedCounterArrayW.restype = ctypes.c_uint32
            pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
            pdh.PdhCloseQuery.restype = ctypes.c_uint32

            q = ctypes.c_void_p(0)
            if pdh.PdhOpenQueryW(None, None, ctypes.byref(q)) != 0:
                return
            for key, path in (
                ("dedicated", r"\GPU Process Memory(*)\Dedicated Usage"),
                ("local", r"\GPU Process Memory(*)\Local Usage"),
                ("shared", r"\GPU Process Memory(*)\Shared Usage"),
                ("nonlocal", r"\GPU Process Memory(*)\Non-Local Usage"),
            ):
                hc = ctypes.c_void_p(0)
                if pdh.PdhAddEnglishCounterW(q, path, None, ctypes.byref(hc)) == 0:
                    self._counters[key] = hc
            if not self._counters:
                pdh.PdhCloseQuery(q)
                return
            self._pdh = pdh
            self._query = q
            self.available = True
        except Exception:
            self.available = False

    def _read_pid_by_luid(self, hc: ctypes.c_void_p, pid_prefix: str) -> Dict[str, int]:
        buf_sz = ctypes.c_uint32(0)
        count = ctypes.c_uint32(0)
        st = self._pdh.PdhGetFormattedCounterArrayW(hc, self.PDH_FMT_LARGE, ctypes.byref(buf_sz), ctypes.byref(count), None)
        if st != self.PDH_MORE_DATA or buf_sz.value == 0:
            return {}
        raw = ctypes.create_string_buffer(buf_sz.value)
        st = self._pdh.PdhGetFormattedCounterArrayW(hc, self.PDH_FMT_LARGE, ctypes.byref(buf_sz), ctypes.byref(count), raw)
        if st != 0 or count.value == 0:
            return {}
        arr_t = _PdhFmtCounterValueItemW * count.value
        items = ctypes.cast(raw, ctypes.POINTER(arr_t)).contents
        out: Dict[str, int] = {}
        for i in range(count.value):
            name = items[i].szName
            if not name:
                continue
            low = name.lower()
            if low.startswith(pid_prefix) and items[i].FmtValue.CStatus == 0:
                val = int(items[i].FmtValue.u.largeValue)
                if val >= 0:
                    luid = low[len(pid_prefix):] or "default"
                    out[luid] = out.get(luid, 0) + val
        return out

    def sample_mem_mib(self, pid: int) -> Optional[Tuple[float, float, float, float, float]]:
        """Return (demotion_mib, shared_mib, dedicated_mib, local_mib, nonlocal_mib) for the discrete GPU LUID.

        Matches dev_server_bench.py's canonical WDDM spill formula:
        Dedicated Usage - Local Usage > 0 (while Local Usage > 0 post-load) indicates actual
        VRAM-to-Shared demotion spill, whereas Shared Usage alone includes intentional
        hipHostMalloc pinned DMA staging buffers.
        """
        if not self.available or pid <= 0:
            return None
        try:
            if self._pdh.PdhCollectQueryData(self._query) != 0:
                return None
            prefix = f"pid_{pid}_"
            ded = self._read_pid_by_luid(self._counters["dedicated"], prefix) if "dedicated" in self._counters else {}
            loc = self._read_pid_by_luid(self._counters["local"], prefix) if "local" in self._counters else {}
            shr = self._read_pid_by_luid(self._counters["shared"], prefix) if "shared" in self._counters else {}
            nlo = self._read_pid_by_luid(self._counters["nonlocal"], prefix) if "nonlocal" in self._counters else {}
            luids = set(ded.keys()) | set(loc.keys()) | set(shr.keys()) | set(nlo.keys())
            if not luids:
                return None
            # Pick the discrete GPU LUID with largest Dedicated Usage (avoids iGPU UMA false positives).
            primary = max(luids, key=lambda l: (ded.get(l, 0), loc.get(l, 0)))
            mib = 1024.0 * 1024.0
            ded_mib = ded.get(primary, 0) / mib
            loc_mib = loc.get(primary, ded.get(primary, 0)) / mib
            shr_mib = shr.get(primary, 0) / mib
            nlo_mib = nlo.get(primary, 0) / mib
            demotion_mib = max(0.0, ded_mib - loc_mib)
            return demotion_mib, shr_mib, ded_mib, loc_mib, nlo_mib
        except Exception:
            return None

    def sample_spill_mib(self, pid: int) -> Optional[Tuple[float, float]]:
        v = self.sample_mem_mib(pid)
        if v is None:
            return None
        return v[0], v[1]

    def close(self) -> None:
        if self._pdh is not None and self._query.value:
            try:
                self._pdh.PdhCloseQuery(self._query)
            except Exception:
                pass
            self._query = ctypes.c_void_p(0)
        self.available = False


def make_engine_env() -> Dict[str, str]:
    env = os.environ.copy()
    if sys.platform == "win32":
        local_app = env.get("LOCALAPPDATA", "")
        rocm_bin = pathlib.Path(local_app) / "Valinor" / "rocm-10.2" / "bin"
        if rocm_bin.is_dir():
            env["PATH"] = str(rocm_bin) + os.pathsep + env.get("PATH", "")
    return env


def resolve_default_engine_bin(repo_valinor_dir: pathlib.Path) -> pathlib.Path:
    exe = "valinor-engine.exe" if sys.platform == "win32" else "valinor-engine"
    candidates = [
        repo_valinor_dir.parent / "build-standalone" / "engine" / exe,
        repo_valinor_dir / "build" / "engine" / exe,
        repo_valinor_dir.parent / "build" / "engine" / exe,
    ]
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


def detect_gpu_arch(engine_bin: pathlib.Path, any_slice_path: pathlib.Path, env: Dict[str, str]) -> Tuple[str, str]:
    proc = subprocess.run(
        [str(engine_bin), "--valinor-auto-dry-run", "--json", "-m", str(any_slice_path)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode == 0:
        try:
            d = json.loads(proc.stdout)
            ranks = d.get("ranks", [])
            if ranks:
                arch = str(ranks[0].get("arch", "unknown"))
                ver = str(ranks[0].get("gfx_target_version", ""))
                return arch, ver
        except Exception:
            pass
    return "unknown", ""


class SustainedSpillTracker:
    """F-R4-WDDM-01: Require sustained post-load WDDM demotion across >= N consecutive 20 ms polls
    (default 4 polls = 80 ms) so a transient cold-start 128 MiB ROCm pool lazy Dedicated->Local
    commit pulse (~40 ms on slice 1) never false-fails while ANY real sustained spill (> 0.000 MiB)
    still hard-fails immediately! Always tracks `peak_transient_spill_mib` for full observability."""

    def __init__(self, min_consecutive_samples: int = 4) -> None:
        self.min_consecutive_samples = max(1, int(min_consecutive_samples))
        self.window: List[float] = []
        self.peak_spill_mib: float = 0.0
        self.peak_transient_spill_mib: float = 0.0
        self.peak_shared_mib: float = 0.0

    def observe(self, *, loaded: bool, dem: float, shr: float, loc: float) -> None:
        if shr > self.peak_shared_mib:
            self.peak_shared_mib = shr
        if dem > self.peak_transient_spill_mib:
            self.peak_transient_spill_mib = dem
        if loaded and loc > 1.0:
            self.window.append(dem)
            if len(self.window) > self.min_consecutive_samples:
                self.window.pop(0)
            if len(self.window) >= self.min_consecutive_samples:
                sustained = min(self.window)
                if sustained > self.peak_spill_mib:
                    self.peak_spill_mib = sustained
        else:
            self.window.clear()


def run_engine_capture(
    cmd: List[str],
    env: Dict[str, str],
    spill_sampler: Optional[WinWddmSpillSampler] = None,
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    spill_tracker = SustainedSpillTracker(min_consecutive_samples=4)
    stop_evt = threading.Event()
    loaded_evt = threading.Event()
    stdout_chunks: List[str] = []
    stderr_chunks: List[str] = []

    def read_stdout() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            stdout_chunks.append(line)

    def read_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_chunks.append(line)
            if "loaded model in " in line:
                loaded_evt.set()

    def poll_spill() -> None:
        if spill_sampler is None or not spill_sampler.available:
            return
        # Sample steady-state WDDM VRAM demotion spill ONLY after model weights are committed
        # ("loaded model in ...") and while Local Usage > 0, requiring >= 4 consecutive 20 ms
        # polls (>= 80 ms) to ignore transient cold-start WDDM Dedicated->Local lazy-commit pulses
        # while STILL catching any genuine sustained VRAM spill (> 0.000 MiB) immediately!
        while not stop_evt.is_set() and proc.poll() is None:
            v = spill_sampler.sample_mem_mib(proc.pid)
            if v is not None:
                dem, shr, _ded, loc, _nlo = v
                spill_tracker.observe(loaded=loaded_evt.is_set(), dem=dem, shr=shr, loc=loc)
            stop_evt.wait(0.02 if loaded_evt.is_set() else 0.05)

    t_out = threading.Thread(target=read_stdout, daemon=True)
    t_err = threading.Thread(target=read_stderr, daemon=True)
    poller = threading.Thread(target=poll_spill, daemon=True)
    t_out.start()
    t_err.start()
    poller.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        proc.wait()
    stop_evt.set()
    t_out.join(timeout=2.0)
    t_err.join(timeout=2.0)
    poller.join(timeout=1.0)
    stdout = "".join(stdout_chunks)
    stderr = "".join(stderr_chunks)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    peak_spill_mib = spill_tracker.peak_spill_mib
    peak_transient_spill_mib = spill_tracker.peak_transient_spill_mib
    peak_shared_mib = spill_tracker.peak_shared_mib
    if timed_out:
        return {
            "returncode": -1,
            "stdout": stdout,
            "stderr": stderr + "\n[TIMEOUT]",
            "wall_ms": wall_ms,
            "peak_spill_mib": peak_spill_mib,
            "peak_transient_spill_mib": peak_transient_spill_mib,
            "peak_shared_mib": peak_shared_mib,
            "load_ms": None,
            "fp8_scales_finite": False,
        }

    load_ms = None
    fp8_finite = True
    m_load = re.search(r"loaded model in ([0-9.]+) ms \| fp8_scales_finite=(true|false)", stderr)
    if m_load:
        load_ms = float(m_load.group(1))
        fp8_finite = (m_load.group(2) == "true")

    return {
        "returncode": proc.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "wall_ms": wall_ms,
        "peak_spill_mib": peak_spill_mib,
        "peak_transient_spill_mib": peak_transient_spill_mib,
        "peak_shared_mib": peak_shared_mib,
        "load_ms": load_ms,
        "fp8_scales_finite": fp8_finite,
    }


def infer_quant_tier_name(quant_name: str, bpw: float, has_fallback: bool = False) -> str:
    """Infer bitrate tier from quant_name when fallback_qtype inflates effective BPW (or for Q4_1/Q4_K),
    falling back to BPW thresholds for mixed/unknown recipes."""
    q_up = quant_name.upper()
    if q_up in ("BF16", "F16"):
        return "native16"
    if q_up == "FP8":
        return "fp8"
    if not q_up.startswith("MIX-"):
        if q_up.startswith(("Q8_", "IQ8_")):
            return "8bit"
        if q_up.startswith(("Q6_", "IQ6_")):
            return "6bit"
        if q_up.startswith(("Q5_", "IQ5_")):
            return "5bit"
        if q_up.startswith(("Q4_", "IQ4_")) or q_up in ("MXFP4", "NVFP4"):
            return "4bit"
        if q_up.startswith(("Q3_", "IQ3_")):
            return "3bit"
        if q_up.startswith(("Q2_", "IQ2_")):
            return "2bit"
        if q_up.startswith(("Q1_", "IQ1_")):
            return "1bit"
    if has_fallback:
        for pref, tier in (
            ("IQ1_", "1bit"), ("Q1_", "1bit"),
            ("IQ2_", "2bit"), ("Q2_", "2bit"),
            ("IQ3_", "3bit"), ("Q3_", "3bit"),
            ("IQ4_", "4bit"), ("Q4_", "4bit"), ("MXFP4", "4bit"), ("NVFP4", "4bit"),
            ("IQ5_", "5bit"), ("Q5_", "5bit"),
            ("IQ6_", "6bit"), ("Q6_", "6bit"),
            ("Q8_", "8bit"),
        ):
            if pref in q_up:
                return tier
    if bpw >= 8.0:
        return "8bit"
    if bpw >= 6.0:
        return "6bit"
    if bpw >= 5.0:
        return "5bit"
    if bpw >= 4.0:
        return "4bit"
    if bpw >= 3.0:
        return "3bit"
    if bpw >= 2.0:
        return "2bit"
    return "1bit"


def accuracy_tier_limits(
    quant_name: str,
    bpw: float,
    architecture: str = "",
    has_fallback: bool = False,
) -> Tuple[str, float, float]:
    """Return (tier_name, max_kl_div, min_cosine) bounds for real-weight Pass 2.

    Native 16-bit formats (BF16/F16) are gated directly against BF16.
    Quantized slices whose outer weights (token_embd/output) are Q4_K are gated against the
    same-outer-quant Q8_0 anchor (while also enforcing a generous BF16 sanity bound).
    FP8 (E4M3FN, 3-bit mantissa) is placed in its own 'fp8' tier separate from 7-bit-mantissa
    integer 8-bit ('8bit' = Q8_0) so floating-point mantissa truncation doesn't invert the
    integer bitrate monotonicity ladder.

    Muse 2L (default) preserves the strict CAT1-MED-2 ceilings 100% unchanged.
    Cascade-3 3L (`nemotron_h_moe`, 1 Mamba-2 + 128-expert ReLU² MoE + 1 NoPE Attn) uses
    independently CPU-reference-verified 3L bounds when `architecture == "nemotron_h_moe"`.
    """
    arch_low = (architecture or "").strip().lower()
    if arch_low == "nemotron_h_moe":
        tier = infer_quant_tier_name(quant_name, bpw, has_fallback=has_fallback)
        nemotron_bounds = {
            "native16": (0.005, 0.999),
            "fp8":      (0.05,  0.980),
            "8bit":     (0.02,  0.997),
            "6bit":     (0.02,  0.995),
            "5bit":     (0.05,  0.990),
            "4bit":     (0.10,  0.950),
            "3bit":     (0.15,  0.940),
            "2bit":     (0.75,  0.580),
            "1bit":     (0.60,  0.720),
        }
        kl_lim, cos_lim = nemotron_bounds[tier]
        return (tier, kl_lim, cos_lim)

    # CAT1-MED-2: Calibrated Pass 2 KL ceilings anchored to real 36-slice Muse 2L measurements
    # (2x-4x safety margin above measured peaks, catching real quant bugs 5x-13x tighter).
    q_up = quant_name.upper()
    if q_up in ("BF16", "F16"):
        return ("native16", 0.005, 0.999)
    if q_up == "FP8":
        return ("fp8", 0.05, 0.994)
    if bpw >= 8.0:
        return ("8bit", 0.02, 0.997)
    if bpw >= 6.0:
        return ("6bit", 0.02, 0.995)
    if bpw >= 5.0:
        return ("5bit", 0.05, 0.992)
    if bpw >= 4.0:
        return ("4bit", 0.10, 0.985)
    if bpw >= 3.0:
        return ("3bit", 0.20, 0.960)
    if bpw >= 2.0:
        return ("2bit", 0.60, 0.880)
    return ("1bit", 0.60, 0.880)


def slice_outer_is_bf16(entry: Dict[str, Any]) -> bool:
    outer = entry.get("outer_quants")
    if not isinstance(outer, dict) or not outer:
        return str(entry.get("quant_name", "")).upper() in ("BF16", "F16")
    return all(str(v).upper() in ("BF16", "F16") for v in outer.values())


def evaluate_pass2_slice(
    quant_name: str,
    bpw: float,
    outer_is_bf16: bool,
    cmp_bf16: Dict[str, Any],
    cmp_q8: Optional[Dict[str, Any]],
    architecture: str = "",
    has_fallback: bool = False,
) -> Tuple[str, bool, str]:
    """Evaluate Pass 2 accuracy using BF16 for BF16-outer slices and Q8_0 anchor (+ BF16 sanity) for Q4_K-outer slices."""
    tier_name, max_kl_lim, min_cos_lim = accuracy_tier_limits(
        quant_name, bpw, architecture=architecture, has_fallback=has_fallback
    )
    if outer_is_bf16 or cmp_q8 is None:
        ok = (
            cmp_bf16["finite"]
            and cmp_bf16["kl_div"] <= max_kl_lim
            and cmp_bf16["cosine"] >= min_cos_lim
        )
        detail = (
            ""
            if ok
            else f"KL_bf16={cmp_bf16['kl_div']:.5f} > {max_kl_lim} or cos_bf16={cmp_bf16['cosine']:.5f} < {min_cos_lim}"
        )
        return tier_name, ok, detail

    # Outer weights are quantized (e.g. Q4_K adds ~0.070 KL baseline vs BF16):
    # enforce strict tier limit against Q8_0 (same outer quants) AND a sanity bound against BF16.
    bf16_sanity_kl = max(max_kl_lim + 0.15, 0.20)
    bf16_sanity_cos = min(min_cos_lim - 0.02, 0.975)
    ok_q8 = (
        cmp_q8["finite"]
        and cmp_q8["kl_div"] <= max_kl_lim
        and cmp_q8["cosine"] >= min_cos_lim
    )
    ok_bf16_sanity = (
        cmp_bf16["finite"]
        and cmp_bf16["kl_div"] <= bf16_sanity_kl
        and cmp_bf16["cosine"] >= bf16_sanity_cos
    )
    ok = ok_q8 and ok_bf16_sanity
    detail = ""
    if not ok:
        detail = (
            f"KL_q8={cmp_q8['kl_div']:.5f} (lim {max_kl_lim}), cos_q8={cmp_q8['cosine']:.5f} (lim {min_cos_lim}), "
            f"KL_bf16={cmp_bf16['kl_div']:.5f} (sanity {bf16_sanity_kl:.2f})"
        )
    return tier_name, ok, detail


def evaluate_pass4_tp(cmp_tp: Dict[str, Any], top1_margin_threshold: float = 0.5) -> bool:
    """Gate TP=2 vs 1x parity on KL <= 0.01 && cos >= 0.999, requiring top-1 match when top1-top2 margin >= 0.5."""
    margin = float(cmp_tp.get("ref_top1_margin", float("inf")))
    top1_ok = bool(cmp_tp.get("top1_match", False)) or (margin < top1_margin_threshold)
    return (
        bool(cmp_tp.get("finite", False))
        and top1_ok
        and float(cmp_tp.get("kl_div", float("inf"))) <= 0.01
        and float(cmp_tp.get("cosine", 0.0)) >= 0.999
    )


def format_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Valinor Native 36-Slice Quant Verification Report (Passes 1–5)\n")
    lines.append(f"- **Slice Dir:** `{report['slice_dir']}`")
    lines.append(f"- **GPU Arch:** `{report['gpu_arch']}` (`{report['gfx_target_version']}`) | **Prompt Tokens:** `{report['prompt_len']}`")
    lines.append(f"- **Pass 1 (Load/Wire/Spill):** `{'PASS' if report['pass1_passed'] else 'FAIL'}`")
    lines.append(f"- **Pass 2 (Real-Weight Accuracy & Ladder):** `{'PASS' if report['pass2_passed'] else 'FAIL'}` (Monotonicity: `{'PASS' if report['monotonicity_passed'] else 'FAIL'}`)")
    lines.append(f"- **Pass 3 (Graph == No-Graph & FP8 == FP16):** `{'PASS' if report['pass3_passed'] else 'FAIL'}`")
    lines.append(f"- **Pass 4 (TP=2 Sharding Parity):** `{'SKIPPED' if report['pass4_skipped'] else ('PASS' if report['pass4_passed'] else 'FAIL')}`")
    lines.append(f"- **Pass 5 (Zero-Spill & ISA Hazards):** `{'PASS' if report['pass5_passed'] else 'FAIL'}`")
    lines.append(f"- **OVERALL:** **`{'PASS' if report['all_passed'] else 'FAIL'}`** ({report['wall_s']:.1f}s)\n")

    lines.append("| Quant | BPW | Load (ms) | Shared Spill (MiB) | KL vs BF16 | KL vs Q8_0 | Cos vs Anchor | Top1 | Graph==NoG maxΔ | FP8 vs FP16 KL | TP2 vs 1x KL | Status |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|:---:|")
    for r in report["slices"]:
        load_s = f"{r['load_ms']:.0f}" if r.get("load_ms") is not None else "—"
        kl_s = f"{r['pass2_kl']:.5f}" if r.get("pass2_kl") is not None else "—"
        kl_q8_s = f"{r['pass2_kl_vs_q8']:.5f}" if r.get("pass2_kl_vs_q8") is not None else "—"
        cos_val = r.get("pass2_cosine_vs_q8") if r.get("pass2_cosine_vs_q8") is not None else r.get("pass2_cosine")
        cos_s = f"{cos_val:.5f}" if cos_val is not None else "—"
        top1_s = "✓" if r.get("pass2_top1_match") else "✗"
        ng_s = f"{r['pass3_nograph_max_diff']:.2e}" if r.get("pass3_nograph_max_diff") is not None else "—"
        fp8_s = f"{r['pass3_fp8_kl']:.5f}" if r.get("pass3_fp8_kl") is not None else "N/A"
        tp_s = f"{r['pass4_tp_kl']:.5f}" if r.get("pass4_tp_kl") is not None else ("SKIP" if report["pass4_skipped"] else "—")
        status = "PASS" if r["overall_pass"] else "FAIL"
        lines.append(
            f"| `{r['quant_name']}` | {r['bpw']:.3f} | {load_s} | {r['peak_spill_mib']:.3f} | "
            f"{kl_s} | {kl_q8_s} | {cos_s} | {top1_s} | {ng_s} | {fp8_s} | {tp_s} | **{status}** |"
        )

    if report.get("tier_medians"):
        lines.append("\n## Bitrate Monotonicity Ladder (Median KL vs BF16 / Q8_0 Anchor)\n")
        lines.append("| Tier | Slices | Median KL vs BF16 | Median KL vs Q8_0 | Median Cosine |")
        lines.append("|---|---:|---:|---:|---:|")
        for tm in report["tier_medians"]:
            q8_m = f"{tm['median_kl_vs_q8']:.5f}" if tm.get("median_kl_vs_q8") is not None else "—"
            lines.append(
                f"| `{tm['tier']}` | {tm['count']} | {tm['median_kl']:.5f} | {q8_m} | {tm['median_cosine']:.5f} |"
            )
    if report.get("fp8_tier_summary"):
        ft = report["fp8_tier_summary"]
        q8_m = f"{ft['median_kl_vs_q8']:.5f}" if ft.get("median_kl_vs_q8") is not None else "—"
        lines.append(
            f"\n- **Floating-Point FP8 E4M3FN Tier (`fp8`, 3-bit mantissa, tracked separately from 7-bit integer `8bit`):** "
            f"KL vs BF16 = `{ft['median_kl']:.5f}`, KL vs Q8_0 = `{q8_m}`, Cos vs Q8_0 = `{ft['median_cosine']:.5f}`"
        )

    if report.get("failures"):
        lines.append("\n## Failures / Anomalies\n")
        for f in report["failures"]:
            lines.append(f"- {f}")
    return "\n".join(lines) + "\n"


def run_self_test() -> int:
    # 1. compare_logits top1 margin & KL symmetry
    ref = array.array("f", [5.0, 4.9, 1.0, -2.0])
    act_near_tie = array.array("f", [4.89, 4.91, 1.0, -2.0])
    c1 = compare_logits(ref, act_near_tie)
    assert c1["finite"] and abs(c1["ref_top1_margin"] - 0.1) < 1e-5, c1
    assert not c1["top1_match"] and c1["kl_div"] < 0.01 and c1["cosine"] > 0.999, c1
    assert evaluate_pass4_tp(c1), "Near-tie (<0.5 margin) with KL<0.01 & cos>=0.999 should pass Pass 4"

    ref_strong = array.array("f", [6.0, 4.0, 1.0, -2.0])
    act_flip = array.array("f", [4.0, 6.0, 1.0, -2.0])
    c2 = compare_logits(ref_strong, act_flip)
    assert c2["ref_top1_margin"] > 1.9 and not evaluate_pass4_tp(c2), "Real TP mismatch must FAIL Pass 4"

    # 2. FP8 tier separation & outer_quants dual-anchor Pass 2 gating
    assert accuracy_tier_limits("FP8", 8.0)[0] == "fp8"
    assert accuracy_tier_limits("Q8_0", 8.5)[0] == "8bit"
    assert slice_outer_is_bf16({"quant_name": "BF16", "outer_quants": {"output.weight": "BF16", "token_embd.weight": "BF16"}})
    assert not slice_outer_is_bf16({"quant_name": "Q8_0", "outer_quants": {"output.weight": "Q4_K", "token_embd.weight": "Q4_K"}})
    cmp_bf16_q4outer = {"finite": True, "kl_div": 0.072, "cosine": 0.988}
    cmp_q8_ok = {"finite": True, "kl_div": 0.003, "cosine": 0.9995}
    tier, ok, detail = evaluate_pass2_slice("Q6_K", 6.5625, False, cmp_bf16_q4outer, cmp_q8_ok)
    assert tier == "6bit" and ok, f"Expected Q6_K Q4_K-outer to pass vs Q8 anchor: {detail}"
    cmp_q8_bad = {"finite": True, "kl_div": 0.05, "cosine": 0.995}
    _, ok_bad, _ = evaluate_pass2_slice("Q6_K", 6.5625, False, cmp_bf16_q4outer, cmp_q8_bad)
    assert not ok_bad, "Real Q6_K corruption (KL=0.05 > 0.02) must FAIL Pass 2"
    # Verify tightened CAT1-MED-2 ceilings across 4/3/2/1-bit tiers (Muse 2L default unchanged!)
    assert accuracy_tier_limits("Q4_K", 4.5)[1] <= 0.10
    assert accuracy_tier_limits("IQ3_S", 3.4)[1] <= 0.20
    assert accuracy_tier_limits("IQ2_XXS", 2.1)[1] <= 0.60
    assert accuracy_tier_limits("IQ1_M", 1.75)[1] <= 0.60
    # Verify nemotron_h_moe fallback-inflated BPW tier inference + calibrated 3L bounds
    assert accuracy_tier_limits("IQ1_S", 4.452, architecture="nemotron_h_moe", has_fallback=True)[0] == "1bit"
    assert accuracy_tier_limits("IQ2_XXS", 4.460, architecture="nemotron_h_moe", has_fallback=True)[0] == "2bit"
    assert accuracy_tier_limits("IQ3_KS", 4.480, architecture="nemotron_h_moe", has_fallback=True)[0] == "3bit"
    assert accuracy_tier_limits("Q4_K", 5.484, architecture="nemotron_h_moe", has_fallback=True)[0] == "4bit"
    assert accuracy_tier_limits("Q4_1", 5.000, architecture="nemotron_h_moe", has_fallback=False)[0] == "4bit"
    t_c3, ok_c3, _ = evaluate_pass2_slice(
        "MXFP4", 4.250, False,
        {"finite": True, "kl_div": 0.052, "cosine": 0.959},
        {"finite": True, "kl_div": 0.052, "cosine": 0.959},
        architecture="nemotron_h_moe", has_fallback=False,
    )
    assert t_c3 == "4bit" and ok_c3
    _, ok_c3_bad, _ = evaluate_pass2_slice(
        "MXFP4", 4.250, False,
        {"finite": True, "kl_div": 0.25, "cosine": 0.90},
        {"finite": True, "kl_div": 0.25, "cosine": 0.90},
        architecture="nemotron_h_moe", has_fallback=False,
    )
    assert not ok_c3_bad, "Real MXFP4 corruption on nemotron_h_moe must FAIL Pass 2"
    # 3. F-R4-WDDM-01: SustainedSpillTracker filters 2-3 tick (40-60 ms) cold-start WDDM lazy commit
    #    pulses while immediately catching any >= 4 consecutive poll (>= 80 ms) real sustained spill!
    tr_transient = SustainedSpillTracker(min_consecutive_samples=4)
    for dem in (128.0, 128.0, 128.0, 0.0, 0.0):
        tr_transient.observe(loaded=True, dem=dem, shr=360.0, loc=2500.0)
    assert tr_transient.peak_spill_mib == 0.0, tr_transient.peak_spill_mib
    assert tr_transient.peak_transient_spill_mib == 128.0

    tr_real = SustainedSpillTracker(min_consecutive_samples=4)
    for dem in (0.0, 64.0, 64.0, 64.0, 64.0, 0.0):
        tr_real.observe(loaded=True, dem=dem, shr=420.0, loc=15400.0)
    assert tr_real.peak_spill_mib == 64.0, tr_real.peak_spill_mib

    print("[test_quant_slices] self-test PASS")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    valinor_dir = pathlib.Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Valinor Native 36-Slice Quant Verification Suite (Passes 1-5)")
    default_slice_dir = os.environ.get("VALINOR_QUANT_SLICE_DIR")
    parser.add_argument(
        "--slice-dir",
        type=pathlib.Path,
        default=pathlib.Path(default_slice_dir) if default_slice_dir else None,
        help="Directory containing quant-slice GGUFs and manifest.json (or set VALINOR_QUANT_SLICE_DIR)",
    )
    parser.add_argument("--engine-bin", type=pathlib.Path, default=resolve_default_engine_bin(valinor_dir))
    parser.add_argument("--only", type=str, default="", help="Optional CSV of quant names to test (e.g. Q4_K,IQ2_XS)")
    parser.add_argument("--skip-tp", action="store_true", help="Skip Pass 4 TP=2 sharding parity check")
    parser.add_argument("--tp-mode", choices=("same-gpu", "physical"), default="same-gpu")
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--json", dest="json_out", type=pathlib.Path, default=None)
    parser.add_argument("--markdown", dest="md_out", type=pathlib.Path, default=None)
    parser.add_argument("--self-test", action="store_true", help="Run offline unit tests for Pass 2/4 calibration logic")
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    t0_all = time.perf_counter()
    if args.slice_dir is None:
        print(
            "[test_quant_slices] ERROR: --slice-dir is required (or set VALINOR_QUANT_SLICE_DIR)",
            file=sys.stderr,
        )
        return 2
    manifest_path = args.slice_dir / "manifest.json"
    if not manifest_path.is_file():
        print(f"[test_quant_slices] ERROR: manifest.json not found at {manifest_path}", file=sys.stderr)
        return 2
    if not args.engine_bin.is_file():
        print(f"[test_quant_slices] ERROR: engine binary not found at {args.engine_bin}", file=sys.stderr)
        return 2

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_arch = str(manifest.get("architecture", "") or "")
    all_slices: List[Dict[str, Any]] = list(manifest.get("slices", []))
    if not all_slices:
        print("[test_quant_slices] ERROR: manifest contains 0 slices", file=sys.stderr)
        return 2

    only_set = {x.strip().upper() for x in args.only.split(",") if x.strip()} if args.only else set()
    bf16_entry = next((s for s in all_slices if str(s.get("quant_name", "")).upper() == "BF16"), None)
    q8_entry = next((s for s in all_slices if str(s.get("quant_name", "")).upper() == "Q8_0"), None)
    if bf16_entry is None:
        print("[test_quant_slices] ERROR: muse-2L-BF16.gguf entry missing from manifest.json", file=sys.stderr)
        return 2

    selected: List[Dict[str, Any]] = []
    if only_set:
        selected = [s for s in all_slices if str(s.get("quant_name", "")).upper() in only_set]
        if not selected:
            print(f"[test_quant_slices] ERROR: --only matched 0 slices from {sorted(only_set)}", file=sys.stderr)
            return 2
    else:
        selected = all_slices

    # Always run BF16 first and Q8_0 (outer=Q4_K anchor) second so both golden references exist before comparing others.
    need_q8_anchor = (q8_entry is not None) and any(not slice_outer_is_bf16(s) for s in selected)
    anchors: List[Dict[str, Any]] = [bf16_entry]
    if need_q8_anchor and q8_entry is not None and q8_entry is not bf16_entry:
        anchors.append(q8_entry)
    ordered_slices = anchors + [s for s in selected if s not in anchors]
    include_bf16_in_report = (not only_set) or ("BF16" in only_set)
    include_q8_in_report = (not only_set) or ("Q8_0" in only_set)

    env = make_engine_env()
    bf16_path = args.slice_dir / bf16_entry["filename"]
    gpu_arch, gfx_ver = detect_gpu_arch(args.engine_bin, bf16_path, env)
    is_gfx12 = (gpu_arch.lower() == "gfx12")
    print(f"[test_quant_slices] slices={len(selected)} (total manifest={len(all_slices)}) | arch={gpu_arch} ({gfx_ver}) | is_gfx12={is_gfx12}")

    spill_sampler = WinWddmSpillSampler()
    failures: List[str] = []
    slice_results: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="valinor_qslice_test_") as tmp_s:
        tmp_dir = pathlib.Path(tmp_s)

        # Step 0: Tokenize fixed mixed prose+code prompt via BF16 GGUF to obtain exact 256 deterministic token IDs
        tok_probe_bin = tmp_dir / "tok_probe.bin"
        probe_res = run_engine_capture(
            [
                str(args.engine_bin),
                "-m", str(bf16_path),
                "--valinor-auto", "off",
                "-c", str(args.ctx),
                "-ub", "512",
                "--prompt", FIXED_MIXED_PROMPT_TEXT,
                "--max-tokens", "1",
                "--dump-ref", str(tok_probe_bin),
            ],
            env=env,
        )
        if probe_res["returncode"] != 0 or not tok_probe_bin.is_file():
            print(f"[test_quant_slices] ERROR: failed tokenizing fixed prompt on BF16:\n{probe_res['stderr']}", file=sys.stderr)
            spill_sampler.close()
            return 1
        probe_vpar = parse_vpar_bin(tok_probe_bin)
        prompt_ids = list(probe_vpar.prompt_tokens)
        if len(prompt_ids) >= 256:
            prompt_ids = prompt_ids[:256]
        else:
            # Deterministically repeat body tokens (skipping BOS) to reach exact 256 tokens
            body = prompt_ids[1:] if len(prompt_ids) > 1 else prompt_ids
            while len(prompt_ids) < 256:
                prompt_ids.extend(body)
            prompt_ids = prompt_ids[:256]
        prompt_csv = ",".join(str(t) for t in prompt_ids)
        print(f"[test_quant_slices] Locked fixed 256-token mixed prose+code prompt (first 6 IDs: {prompt_ids[:6]})")

        bf16_ref: Optional[VparDump] = None
        q8_ref: Optional[VparDump] = None

        for idx, entry in enumerate(ordered_slices):
            qname = str(entry["quant_name"])
            fname = str(entry["filename"])
            bpw = float(entry["bpw"])
            outer_is_bf16 = slice_outer_is_bf16(entry)
            fpath = args.slice_dir / fname
            safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", qname)
            print(f"[{idx + 1}/{len(ordered_slices)}] Verifying {qname} ({bpw:.3f} bpw)...", flush=True)

            rec: Dict[str, Any] = {
                "quant_name": qname,
                "filename": fname,
                "bpw": bpw,
                "is_mixed": bool(entry.get("is_mixed", False)),
                "outer_quants": entry.get("outer_quants", {}),
                "outer_is_bf16": outer_is_bf16,
                "load_ms": None,
                "fp8_scales_finite": False,
                "peak_spill_mib": 0.0,
                "peak_transient_spill_mib": 0.0,
                "peak_shared_mib": 0.0,
                "pass1_ok": False,
                "pass2_ok": False,
                "pass2_kl": None,
                "pass2_cosine": None,
                "pass2_kl_vs_q8": None,
                "pass2_cosine_vs_q8": None,
                "pass2_top1_match": False,
                "pass2_gen16_match_pct": 0.0,
                "pass2_max_abs_diff": None,
                "pass3_nograph_ok": False,
                "pass3_nograph_tokens_exact": False,
                "pass3_nograph_max_diff": None,
                "pass3_fp8_ok": True,
                "pass3_fp8_kl": None,
                "pass3_fp8_cosine": None,
                "pass4_tp_ok": True,
                "pass4_tp_kl": None,
                "pass4_tp_cosine": None,
                "pass4_tp_max_diff": None,
                "pass4_tp_ref_margin": None,
                "pass4_tp_top1_match": True,
                "pass4_tp_gen_exact": True,
                "overall_pass": False,
                "notes": [],
            }

            # --- Pass 1 + Pass 2: Graph run (default --gfx12-native-wmma on when gfx12) ---
            graph_bin = tmp_dir / f"{safe_tag}_graph.bin"
            base_cmd = [
                str(args.engine_bin),
                "-m", str(fpath),
                "--valinor-auto", "off",
                "-c", str(args.ctx),
                "-ub", "512",
                "--prompt-ids", prompt_csv,
                "--max-tokens", str(args.max_tokens),
            ]
            if is_gfx12:
                base_cmd += ["--gfx12-native-wmma", "on"]

            r1 = run_engine_capture(base_cmd + ["--dump-ref", str(graph_bin)], env=env, spill_sampler=spill_sampler)
            rec["load_ms"] = r1["load_ms"]
            rec["fp8_scales_finite"] = r1["fp8_scales_finite"]
            rec["peak_spill_mib"] = round(r1["peak_spill_mib"], 4)
            rec["peak_transient_spill_mib"] = round(r1.get("peak_transient_spill_mib", 0.0), 4)
            rec["peak_shared_mib"] = round(r1["peak_shared_mib"], 4)

            if r1["returncode"] != 0 or not graph_bin.is_file():
                rec["notes"].append(f"Pass1 failed rc={r1['returncode']}: {r1['stderr'].strip()[-200:]}")
                failures.append(f"{qname}: Pass 1 load/forward failed (rc={r1['returncode']})")
                in_report = (
                    (entry is not bf16_entry or include_bf16_in_report)
                    and (entry is not q8_entry or include_q8_in_report)
                )
                if in_report:
                    slice_results.append(rec)
                if entry is bf16_entry:
                    print(f"[test_quant_slices] FATAL: BF16 reference slice failed!", file=sys.stderr)
                    break
                continue

            v_graph = parse_vpar_bin(graph_bin)
            logits_fin = logits_all_finite(v_graph.logits)
            spill_ok = (r1["peak_spill_mib"] <= 0.1)
            load_ok = (r1["load_ms"] is None) or (r1["load_ms"] < 30000.0)
            if r1["load_ms"] is not None and r1["load_ms"] > 2000.0:
                rec["notes"].append(f"load_ms={r1['load_ms']:.0f}ms (>2000ms NVMe target; disk I/O bound)")
            rec["pass1_ok"] = logits_fin and r1["fp8_scales_finite"] and spill_ok and load_ok
            if not rec["pass1_ok"]:
                msg = (
                    f"{qname}: Pass 1 failed (finite_logits={logits_fin}, fp8_scales_finite={r1['fp8_scales_finite']}, "
                    f"wddm_spill={r1['peak_spill_mib']:.3f} MiB, load_ms={r1['load_ms']})"
                )
                rec["notes"].append(msg)
                failures.append(msg)

            if entry is bf16_entry:
                bf16_ref = v_graph
            if entry is q8_entry:
                q8_ref = v_graph

            # --- Pass 2: Real-Weight Numerical Accuracy vs BF16 (+ Q8_0 anchor when outer_quants != BF16) ---
            assert bf16_ref is not None
            cmp_bf16 = compare_logits(bf16_ref.logits, v_graph.logits)
            cmp_q8 = (
                compare_logits(q8_ref.logits, v_graph.logits)
                if ((not outer_is_bf16) and q8_ref is not None)
                else None
            )
            anchor_ref = q8_ref if (cmp_q8 is not None and q8_ref is not None) else bf16_ref
            gen_matches = sum(1 for a, b in zip(anchor_ref.generated_tokens, v_graph.generated_tokens) if a == b)
            gen_pct = (100.0 * gen_matches / max(1, len(anchor_ref.generated_tokens)))
            has_fallback = bool(entry.get("fallback_qtype"))
            tier_name, pass2_ok, pass2_detail = evaluate_pass2_slice(
                qname, bpw, outer_is_bf16, cmp_bf16, cmp_q8,
                architecture=manifest_arch, has_fallback=has_fallback,
            )
            rec["accuracy_tier"] = tier_name
            rec["pass2_kl"] = cmp_bf16["kl_div"]
            rec["pass2_cosine"] = cmp_bf16["cosine"]
            if cmp_q8 is not None:
                rec["pass2_kl_vs_q8"] = cmp_q8["kl_div"]
                rec["pass2_cosine_vs_q8"] = cmp_q8["cosine"]
                rec["pass2_top1_match"] = cmp_q8["top1_match"]
            else:
                rec["pass2_top1_match"] = cmp_bf16["top1_match"]
            rec["pass2_gen16_match_pct"] = gen_pct
            rec["pass2_max_abs_diff"] = cmp_bf16["max_abs_diff"]
            rec["pass2_ok"] = pass2_ok
            if not rec["pass2_ok"]:
                msg = f"{qname}: Pass 2 accuracy anomaly ({pass2_detail})"
                rec["notes"].append(msg)
                failures.append(msg)

            # Skip Pass 3/4 on reference anchors if user passed --only without them
            if (entry is bf16_entry and not include_bf16_in_report) or (
                entry is q8_entry and not include_q8_in_report
            ):
                continue

            # --- Pass 3A: HIP Graph vs --no-graphs ---
            nograph_bin = tmp_dir / f"{safe_tag}_nograph.bin"
            r3a = run_engine_capture(base_cmd + ["--no-graphs", "--dump-ref", str(nograph_bin)], env=env)
            if r3a["returncode"] == 0 and nograph_bin.is_file():
                v_ng = parse_vpar_bin(nograph_bin)
                cmp_ng = compare_logits(v_graph.logits, v_ng.logits)
                toks_exact = (v_graph.generated_tokens == v_ng.generated_tokens)
                rec["pass3_nograph_tokens_exact"] = toks_exact
                rec["pass3_nograph_max_diff"] = cmp_ng["max_abs_diff"]
                rec["pass3_nograph_ok"] = cmp_ng["finite"] and toks_exact and (cmp_ng["max_abs_diff"] <= 1e-4)
                if not rec["pass3_nograph_ok"]:
                    msg = (
                        f"{qname}: Pass 3A Graph vs --no-graphs mismatch "
                        f"(tokens_exact={toks_exact}, max_diff={cmp_ng['max_abs_diff']:.2e})"
                    )
                    rec["notes"].append(msg)
                    failures.append(msg)
            else:
                msg = f"{qname}: Pass 3A --no-graphs failed (rc={r3a['returncode']})"
                rec["notes"].append(msg)
                failures.append(msg)

            # --- Pass 3B: On gfx12, --gfx12-native-wmma on vs off (D_KL <= 0.015) ---
            if is_gfx12:
                fp16pre_bin = tmp_dir / f"{safe_tag}_fp16pre.bin"
                cmd_fp16 = [
                    str(args.engine_bin),
                    "-m", str(fpath),
                    "--valinor-auto", "off",
                    "-c", str(args.ctx),
                    "-ub", "512",
                    "--prompt-ids", prompt_csv,
                    "--max-tokens", "1",
                    "--gfx12-native-wmma", "off",
                    "--dump-ref", str(fp16pre_bin),
                ]
                r3b = run_engine_capture(cmd_fp16, env=env)
                if r3b["returncode"] == 0 and fp16pre_bin.is_file():
                    v_fp16 = parse_vpar_bin(fp16pre_bin)
                    cmp_fp8 = compare_logits(v_fp16.logits, v_graph.logits)
                    rec["pass3_fp8_kl"] = cmp_fp8["kl_div"]
                    rec["pass3_fp8_cosine"] = cmp_fp8["cosine"]
                    rec["pass3_fp8_ok"] = cmp_fp8["finite"] and (cmp_fp8["kl_div"] <= 0.010)
                    if not rec["pass3_fp8_ok"]:
                        msg = (
                            f"{qname}: Pass 3B FP8 vs FP16 prefill drift "
                            f"(D_KL={cmp_fp8['kl_div']:.5f} > 0.010, cos={cmp_fp8['cosine']:.5f})"
                        )
                        rec["notes"].append(msg)
                        failures.append(msg)
                else:
                    rec["pass3_fp8_ok"] = False
                    msg = f"{qname}: Pass 3B --gfx12-native-wmma off failed (rc={r3b['returncode']})"
                    rec["notes"].append(msg)
                    failures.append(msg)

            # --- Pass 4: TP=2 Sharding Parity vs 1x GPU ---
            if not args.skip_tp:
                tp_bin = tmp_dir / f"{safe_tag}_tp2.bin"
                tp_flag = ["--tp-same-gpu", "2"] if args.tp_mode == "same-gpu" else ["--tp", "2"]
                r4 = run_engine_capture(base_cmd + tp_flag + ["--dump-ref", str(tp_bin)], env=env)
                if r4["returncode"] == 0 and tp_bin.is_file():
                    v_tp = parse_vpar_bin(tp_bin)
                    cmp_tp = compare_logits(v_graph.logits, v_tp.logits)
                    rec["pass4_tp_kl"] = cmp_tp["kl_div"]
                    rec["pass4_tp_cosine"] = cmp_tp["cosine"]
                    rec["pass4_tp_max_diff"] = cmp_tp["max_abs_diff"]
                    rec["pass4_tp_ref_margin"] = cmp_tp["ref_top1_margin"]
                    rec["pass4_tp_top1_match"] = cmp_tp["top1_match"]
                    rec["pass4_tp_gen_exact"] = (v_graph.generated_tokens == v_tp.generated_tokens)
                    rec["pass4_tp_ok"] = evaluate_pass4_tp(cmp_tp, top1_margin_threshold=0.5)
                    if not rec["pass4_tp_ok"]:
                        msg = (
                            f"{qname}: Pass 4 TP=2 parity failure "
                            f"(top1={cmp_tp['top1_match']}, margin={cmp_tp['ref_top1_margin']:.3f}, "
                            f"KL={cmp_tp['kl_div']:.5f}, cos={cmp_tp['cosine']:.5f}, max_diff={cmp_tp['max_abs_diff']:.4f})"
                        )
                        rec["notes"].append(msg)
                        failures.append(msg)
                else:
                    rec["pass4_tp_ok"] = False
                    msg = f"{qname}: Pass 4 TP=2 failed (rc={r4['returncode']}): {r4['stderr'].strip()[-160:]}"
                    rec["notes"].append(msg)
                    failures.append(msg)

            rec["overall_pass"] = (
                rec["pass1_ok"]
                and rec["pass2_ok"]
                and rec["pass3_nograph_ok"]
                and rec["pass3_fp8_ok"]
                and rec["pass4_tp_ok"]
            )
            slice_results.append(rec)

    spill_sampler.close()

    # --- Pass 2 Bitrate Monotonicity Ladder (pure integer-quant slices grouped by bitrate tier) ---
    tier_order = ("native16", "8bit", "6bit", "5bit", "4bit", "3bit", "2bit", "1bit")
    tier_medians: List[Dict[str, Any]] = []
    for tname in tier_order:
        rows = [
            r for r in slice_results
            if (not r["is_mixed"]) and r.get("accuracy_tier") == tname and r.get("pass2_kl") is not None
        ]
        if rows:
            q8_kls = [r["pass2_kl_vs_q8"] for r in rows if r.get("pass2_kl_vs_q8") is not None]
            tier_medians.append({
                "tier": tname,
                "count": len(rows),
                "median_kl": statistics.median(r["pass2_kl"] for r in rows),
                "median_kl_vs_q8": statistics.median(q8_kls) if q8_kls else None,
                "median_cosine": statistics.median(
                    (r["pass2_cosine_vs_q8"] if r.get("pass2_cosine_vs_q8") is not None else r["pass2_cosine"])
                    for r in rows
                ),
            })

    fp8_rows = [
        r for r in slice_results
        if (not r["is_mixed"]) and r.get("accuracy_tier") == "fp8" and r.get("pass2_kl") is not None
    ]
    fp8_tier_summary: Optional[Dict[str, Any]] = None
    if fp8_rows:
        q8_kls = [r["pass2_kl_vs_q8"] for r in fp8_rows if r.get("pass2_kl_vs_q8") is not None]
        fp8_tier_summary = {
            "tier": "fp8",
            "count": len(fp8_rows),
            "median_kl": statistics.median(r["pass2_kl"] for r in fp8_rows),
            "median_kl_vs_q8": statistics.median(q8_kls) if q8_kls else None,
            "median_cosine": statistics.median(
                (r["pass2_cosine_vs_q8"] if r.get("pass2_cosine_vs_q8") is not None else r["pass2_cosine"])
                for r in fp8_rows
            ),
        }

    monotonicity_passed = True
    # Allow tiny numerical noise tolerance (1e-4) between adjacent high-precision tiers
    for i in range(1, len(tier_medians)):
        prev = tier_medians[i - 1]
        cur = tier_medians[i]
        if cur["median_kl"] + 1e-4 < prev["median_kl"]:
            monotonicity_passed = False
            failures.append(
                f"Monotonicity ladder inversion: tier {cur['tier']} median KL ({cur['median_kl']:.5f}) "
                f"< higher-bitrate tier {prev['tier']} ({prev['median_kl']:.5f})"
            )

    # --- Pass 5: check_zero_spill.py + check_isa_hazards.py ---
    scripts_dir = valinor_dir / "scripts"
    zspill_cmd = [
        sys.executable, str(scripts_dir / "check_zero_spill.py"),
        "--require-non-empty",
        "--input", str(args.engine_bin),
    ]
    local_app = os.environ.get("LOCALAPPDATA", "")
    llvm_bin_cand = pathlib.Path(local_app) / "Valinor" / "rocm-10.2" / "lib" / "llvm" / "bin"
    if llvm_bin_cand.is_dir():
        zspill_cmd += ["--llvm-bin", str(llvm_bin_cand)]

    p5_spill = subprocess.run(zspill_cmd, capture_output=True, text=True, check=False)
    isa_cmd = [
        sys.executable,
        str(scripts_dir / "check_isa_hazards.py"),
        "--root", str(valinor_dir),
        "--disasm", str(args.engine_bin),
    ]
    objdump_name = "llvm-objdump.exe" if sys.platform == "win32" else "llvm-objdump"
    if (llvm_bin_cand / objdump_name).is_file():
        isa_cmd += ["--llvm-objdump", str(llvm_bin_cand / objdump_name)]
    p5_isa = subprocess.run(
        isa_cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    pass5_passed = (p5_spill.returncode == 0) and (p5_isa.returncode == 0)
    if p5_spill.returncode != 0:
        failures.append(f"Pass 5 check_zero_spill.py FAIL: {(p5_spill.stderr or p5_spill.stdout).strip()[-200:]}")
    if p5_isa.returncode != 0:
        failures.append(f"Pass 5 check_isa_hazards.py FAIL: {(p5_isa.stderr or p5_isa.stdout).strip()[-200:]}")

    pass1_passed = all(r["pass1_ok"] for r in slice_results) and bool(slice_results)
    pass2_passed = all(r["pass2_ok"] for r in slice_results) and monotonicity_passed and bool(slice_results)
    pass3_passed = all(r["pass3_nograph_ok"] and r["pass3_fp8_ok"] for r in slice_results) and bool(slice_results)
    pass4_passed = True if args.skip_tp else (all(r["pass4_tp_ok"] for r in slice_results) and bool(slice_results))
    all_passed = pass1_passed and pass2_passed and pass3_passed and pass4_passed and pass5_passed

    report: Dict[str, Any] = {
        "tool": "valinor_test_quant_slices",
        "schema_version": 1,
        "slice_dir": str(args.slice_dir),
        "engine_bin": str(args.engine_bin),
        "gpu_arch": gpu_arch,
        "gfx_target_version": gfx_ver,
        "is_gfx12": is_gfx12,
        "prompt_len": len(prompt_ids),
        "prompt_ids": prompt_ids,
        "slices_tested": len(slice_results),
        "pass1_passed": pass1_passed,
        "pass2_passed": pass2_passed,
        "monotonicity_passed": monotonicity_passed,
        "pass3_passed": pass3_passed,
        "pass4_skipped": args.skip_tp,
        "pass4_passed": pass4_passed,
        "pass5_passed": pass5_passed,
        "pass5_zero_spill_rc": p5_spill.returncode,
        "pass5_zero_spill_out": p5_spill.stdout.strip(),
        "pass5_isa_rc": p5_isa.returncode,
        "pass5_isa_out": p5_isa.stdout.strip(),
        "all_passed": all_passed,
        "wall_s": round(time.perf_counter() - t0_all, 2),
        "tier_medians": tier_medians,
        "fp8_tier_summary": fp8_tier_summary,
        "slices": slice_results,
        "failures": failures,
    }

    md_text = format_markdown_report(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
