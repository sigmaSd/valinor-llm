#!/usr/bin/env python3
"""
Valinor Ecosystem Synchronization Gate (ADR-0002 / WP-H2).

Stdlib-only static contract verifier across Valinor Launcher, Valinor Native
Server, Valinor Core/Engine, Web Monitor, Updater, and Release Packaging.

Checks 4 cross-component contracts (< 2s) and reports exact file:line citations
on any drift:
  1. CLI Flag Parity          (launcher -> valinor-server, including arity)
  2. Arch & Quant Parity      (gguf.hpp / model_runner / autopilot <-> gguf-scanner / launcher)
  3. Telemetry & Dry-Run JSON (monitor_store / protocol / autopilot <-> monitor web / launcher)
  4. Updater & Release Bundle (updater / CMake build-meta stamping / packaging scripts)

Supports:
  --repo-root <path>   Repository root (default: two levels above this script)
  --selftest           Run isolated synthetic negative drift tests in a temp dir
  --json               Emit machine-readable JSON report
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Diagnostics & File Utilities
# ---------------------------------------------------------------------------
@dataclass
class Finding:
    check: str
    severity: str  # "ERROR" | "WARN"
    location: str  # "relative/path:line"
    message: str


@dataclass
class CheckSummary:
    name: str
    passed: bool
    stats: Dict[str, int] = field(default_factory=dict)
    findings: List[Finding] = field(default_factory=list)


def line_number_at(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


_CPP_COMMENT_OR_STR_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/',
    re.DOTALL,
)


def strip_cpp_comments_preserve_lines(text: str) -> str:
    """Replace C/C++ comments with spaces while preserving newlines & string literals."""
    def _repl(m: re.Match[str]) -> str:
        s = m.group(0)
        if s[0] in ('"', "'"):
            return s
        if s.startswith("//"):
            return " " * len(s)
        return "".join("\n" if ch == "\n" else " " for ch in s)

    return _CPP_COMMENT_OR_STR_RE.sub(_repl, text)


def extract_braced_block(text: str, open_brace_idx: int, clean_text: Optional[str] = None) -> Tuple[str, int]:
    """Return (body_inside_braces, close_brace_idx) respecting strings & comments."""
    clean = clean_text if clean_text is not None else strip_cpp_comments_preserve_lines(text)
    depth = 0
    in_str = False
    in_chr = False
    i = open_brace_idx
    n = len(clean)
    while i < n:
        c = clean[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
            continue
        if c == '"':
            in_str = True
        elif c == "'":
            in_chr = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : i], i
        i += 1
    return text[open_brace_idx + 1 :], n - 1


def find_function_body(text: str, sig_regex: str) -> Optional[Tuple[str, int, int]]:
    """Find C++ function body matching sig_regex -> (body, body_start_offset, body_start_line)."""
    clean = strip_cpp_comments_preserve_lines(text)
    m = re.search(sig_regex, clean, re.MULTILINE | re.DOTALL)
    if not m:
        return None
    brace_pos = clean.find("{", m.end() - 1)
    if brace_pos < 0:
        return None
    body, _ = extract_braced_block(text, brace_pos, clean)
    return body, brace_pos + 1, line_number_at(text, brace_pos + 1)


def read_text(repo_root: Path, rel_path: str, findings: List[Finding], check: str) -> Optional[str]:
    p = repo_root / rel_path
    if not p.is_file():
        findings.append(Finding(check, "ERROR", f"{rel_path}:1", f"Required source file missing: {rel_path}"))
        return None
    return p.read_text(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Check 1: CLI Flag Parity (Launcher -> valinor-server)
# ---------------------------------------------------------------------------
def parse_server_cli_flags(main_cpp: str, rel_path: str, findings: List[Finding]) -> Dict[str, Tuple[str, int]]:
    """Extract every accepted CLI flag and its arity ('bool' | 'value' | 'optional_value') from parse_args()."""
    fn = find_function_body(main_cpp, r"\bbool\s+parse_args\s*\([^{]*\)\s*\{")
    if fn is None:
        findings.append(Finding("cli_parity", "ERROR", f"{rel_path}:1", "Could not locate parse_args() in server main.cpp"))
        return {}
    body, body_start, _ = fn
    clean_body = strip_cpp_comments_preserve_lines(body)

    flags: Dict[str, Tuple[str, int]] = {}
    branch_re = re.compile(r"\b(?:else\s+)?if\s*\(([^)]*arg\s*==[^)]*)\)\s*\{")
    for m in branch_re.finditer(clean_body):
        cond = m.group(1)
        cond_flags = re.findall(r'arg\s*==\s*"(-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*)"', cond)
        if not cond_flags:
            continue
        open_idx = m.end() - 1
        branch_body, _ = extract_braced_block(clean_body, open_idx)
        if "require_next(" in branch_body:
            arity = "value"
        elif re.search(r"argv\s*\[\s*\+\+i\s*\]|argv\s*\[\s*i\s*\+\s*1\s*\]", branch_body):
            arity = "optional_value"
        else:
            arity = "bool"
        ln = line_number_at(main_cpp, body_start + m.start())
        for f in cond_flags:
            flags[f] = (arity, ln)
    return flags


def extract_launcher_emitted_flags(
    launcher_cpp: str, rel_path: str, findings: List[Finding]
) -> List[Tuple[str, str, int, str]]:
    """
    Extract (flag, emitted_arity, line_no, source_fn) emitted by Launcher for Native engine:
      - valinor_append_native_launch_args()
      - build_launch_spec_locked() native branch
      - vram_estimate_loop() dry-run invocation
    """
    emitted: List[Tuple[str, str, int, str]] = []

    def scan_push_backs(full_text: str, block: str, block_start: int, vec_names: Tuple[str, ...], fn_label: str) -> None:
        clean = strip_cpp_comments_preserve_lines(block)
        vec_pat = "|".join(re.escape(v) for v in vec_names)
        # Match every vec.push_back(ARG); in order so we can detect flag + immediate value pair
        pb_re = re.compile(rf"\b({vec_pat})\s*\.\s*push_back\s*\(([^;]+?)\)\s*;")
        matches = list(pb_re.finditer(clean))
        i = 0
        while i < len(matches):
            m = matches[i]
            vec = m.group(1)
            arg_expr = m.group(2).strip()
            flag_m = re.fullmatch(r'"(-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*)"', arg_expr)
            if not flag_m:
                i += 1
                continue
            flag = flag_m.group(1)
            ln = line_number_at(full_text, block_start + m.start())
            emitted_arity = "bool"
            if i + 1 < len(matches):
                nxt = matches[i + 1]
                between = clean[m.end() : nxt.start()].strip()
                nxt_expr = nxt.group(2).strip()
                nxt_is_flag = bool(re.fullmatch(r'"(-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*)"', nxt_expr))
                # Same control-flow block (no braces/if/else between the two push_backs)
                if nxt.group(1) == vec and between == "" and not nxt_is_flag:
                    emitted_arity = "value"
                    i += 2
                    emitted.append((flag, emitted_arity, ln, fn_label))
                    continue
            emitted.append((flag, emitted_arity, ln, fn_label))
            i += 1

    def scan_extra_args_tok_checks(
        full_text: str,
        clean_body: str,
        base_offset: int,
        fn_label: str,
    ) -> None:
        """Extract whitelisted extra_args flags checked via `tok == "--..."` (balanced parens)."""
        idx = 0
        n = len(clean_body)
        if_re = re.compile(r"\b(?:else\s+)?if\s*\(")
        while idx < n:
            m = if_re.search(clean_body, idx)
            if m is None:
                break
            depth = 0
            pos = m.end() - 1
            end_paren = -1
            while pos < n:
                ch = clean_body[pos]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        end_paren = pos
                        break
                pos += 1
            if end_paren < 0:
                idx = m.end()
                continue
            cond = clean_body[m.end() : end_paren]
            brace_pos = end_paren + 1
            while brace_pos < n and clean_body[brace_pos].isspace():
                brace_pos += 1
            if brace_pos >= n or clean_body[brace_pos] != "{":
                idx = end_paren + 1
                continue
            b_body, _ = extract_braced_block(clean_body, brace_pos)
            tok_flags = re.findall(r'tok\s*==\s*"(-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*)"', cond)
            if tok_flags:
                arity = "value" if "extra[++i]" in b_body else "bool"
                ln = line_number_at(full_text, base_offset + m.start())
                for tf in tok_flags:
                    emitted.append((tf, arity, ln, fn_label))
            idx = brace_pos + 1

    # 1. valinor_append_native_launch_args()
    fn_app = find_function_body(launcher_cpp, r"\bvoid\s+valinor_append_native_launch_args\s*\([^{]*\)\s*\{")
    if fn_app is None:
        findings.append(Finding("cli_parity", "ERROR", f"{rel_path}:1", "Could not locate valinor_append_native_launch_args()"))
    else:
        scan_push_backs(launcher_cpp, fn_app[0], fn_app[1], ("args",), "valinor_append_native_launch_args")
        # Also extract value-flag emissions via helper lambdas like append_samp_opt("--temp", ...)
        app_clean = strip_cpp_comments_preserve_lines(fn_app[0])
        for hm in re.finditer(r'\bappend_samp_opt\s*\(\s*"(-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*)"', app_clean):
            ln = line_number_at(launcher_cpp, fn_app[1] + hm.start())
            emitted.append((hm.group(1), "value", ln, "valinor_append_native_launch_args[samp]"))
        # CAT4-R2-03: Scan whitelisted dry-run extra_args flags inside valinor_append_native_launch_args()
        scan_extra_args_tok_checks(
            launcher_cpp, app_clean, fn_app[1], "valinor_append_native_launch_args[extra_args]"
        )

    # 2. build_launch_spec_locked() Native branch only
    fn_spec = find_function_body(
        launcher_cpp,
        r"\bLaunchSpec\s+ValinorLauncherCore::build_launch_spec_locked\s*\([^{]*\)\s*const\s*\{",
    )
    if fn_spec is None:
        findings.append(Finding("cli_parity", "ERROR", f"{rel_path}:1", "Could not locate build_launch_spec_locked()"))
    else:
        spec_clean = strip_cpp_comments_preserve_lines(fn_spec[0])
        nat_if = re.search(r'if\s*\(\s*eff_engine\s*==\s*"valinor-native"\s*\)\s*\{', spec_clean)
        if nat_if:
            nat_body, _ = extract_braced_block(fn_spec[0], nat_if.end() - 1)
            scan_push_backs(
                launcher_cpp,
                nat_body,
                fn_spec[1] + nat_if.end(),
                ("spec.args", "args"),
                "build_launch_spec_locked[native]",
            )

    # 3. vram_estimate_loop() dry-run invocation & extra_args forwarding
    fn_vram = find_function_body(
        launcher_cpp,
        r"\bvoid\s+ValinorLauncherCore::vram_estimate_loop\s*\(\s*\)\s*\{",
    )
    if fn_vram is None:
        findings.append(Finding("cli_parity", "ERROR", f"{rel_path}:1", "Could not locate vram_estimate_loop()"))
    else:
        vbody, vstart, _ = fn_vram
        scan_push_backs(launcher_cpp, vbody, vstart, ("base_args", "run_args"), "vram_estimate_loop")
        vclean = strip_cpp_comments_preserve_lines(vbody)
        # CAT4-04: Enforce shared dry-run/launch helper call so VRAM estimator cannot drift from launch!
        if "valinor_append_native_launch_args(" not in vclean:
            ln_v = line_number_at(launcher_cpp, vstart)
            findings.append(
                Finding(
                    "cli_parity",
                    "ERROR",
                    f"{rel_path}:{ln_v}",
                    "vram_estimate_loop() must call shared valinor_append_native_launch_args(..., /*dry_run=*/true) to prevent dry-run/launch flag drift",
                )
            )
        scan_extra_args_tok_checks(launcher_cpp, vclean, vstart, "vram_estimate_loop[extra_args]")

    return emitted


def check_hot_reload_parity(
    repo_root: Path,
    launcher_cpp: str,
    lnc_rel: str,
    findings: List[Finding],
) -> int:
    """CAT4-04: Verify every key emitted by trigger_hot_reload()[valinor-native] is accepted by RuntimeConfigStore::apply_json()."""
    reconf_rel = "valinor/server/src/reconfigure.cpp"
    reconf_cpp = read_text(repo_root, reconf_rel, findings, "cli_parity")
    if reconf_cpp is None:
        return 0

    fn_apply = find_function_body(reconf_cpp, r"\bRuntimeConfigStore::apply_json\s*\([^{]*\)\s*\{")
    if fn_apply is None:
        findings.append(Finding("cli_parity", "ERROR", f"{reconf_rel}:1", "Could not locate RuntimeConfigStore::apply_json()"))
        return 0
    aclean = strip_cpp_comments_preserve_lines(fn_apply[0])
    server_reconf_keys: Set[str] = set()
    for pat in (
        r'\b(?:body|j|obj)\.contains\s*\(\s*"([A-Za-z0-9_]+)"\s*\)',
        r'\bparse_(?:float|i64|i32|u32|bool)_field\s*\([^,]+,\s*"([A-Za-z0-9_]+)"',
        r'\bread_action_flag\s*\(\s*"([A-Za-z0-9_]+)"',
        r'\b(?:key|k)\s*==\s*"([A-Za-z0-9_]+)"',
        r'\b(?:body|j|obj)\[\s*"([A-Za-z0-9_]+)"\s*\]',
    ):
        for m in re.finditer(pat, aclean):
            server_reconf_keys.add(m.group(1))
    for arr_m in re.finditer(r"kFlatSamplingKeys\s*\[\s*\]\s*=\s*\{([^}]+)\}", aclean):
        for sm in re.finditer(r'"([A-Za-z0-9_]+)"', arr_m.group(1)):
            server_reconf_keys.add(sm.group(1))

    fn_hr = find_function_body(launcher_cpp, r"\bValinorLauncherCore::trigger_hot_reload\s*\([^{]*\)\s*\{")
    if fn_hr is None:
        findings.append(Finding("cli_parity", "ERROR", f"{lnc_rel}:1", "Could not locate ValinorLauncherCore::trigger_hot_reload()"))
        return 0
    hclean = strip_cpp_comments_preserve_lines(fn_hr[0])
    nat_if = re.search(r'if\s*\(\s*launched_engine_\s*==\s*"valinor-native"\s*\)\s*\{', hclean)
    if nat_if is None:
        findings.append(Finding("cli_parity", "ERROR", f"{lnc_rel}:1", "Missing valinor-native branch in trigger_hot_reload()"))
        return 0
    nat_body, _ = extract_braced_block(hclean, nat_if.end() - 1)
    nat_base_off = fn_hr[1] + nat_if.end()

    sent_keys: List[Tuple[str, int]] = []
    for pat in (
        r'\bpayload\[\s*"([A-Za-z0-9_]+)"\s*\]\s*=',
        r'\bset_(?:f|i64)\s*\(\s*"([A-Za-z0-9_]+)"',
    ):
        for m in re.finditer(pat, nat_body):
            ln = line_number_at(launcher_cpp, nat_base_off + m.start())
            sent_keys.append((m.group(1), ln))

    unique_sent: Set[str] = set()
    for k, ln in sent_keys:
        unique_sent.add(k)
        if k not in server_reconf_keys:
            findings.append(
                Finding(
                    "cli_parity",
                    "ERROR",
                    f"{lnc_rel}:{ln}",
                    f"Launcher trigger_hot_reload()[valinor-native] sends /dev/reconfigure key '{k}' "
                    f"which is NOT accepted by RuntimeConfigStore::apply_json() in {reconf_rel}",
                )
            )
    # CAT4-R2-03: Cross-check that every field marked hot via chk_hot(...) in compute_diff_locked()
    # is actually handled in trigger_hot_reload()[valinor-native].
    fn_diff = find_function_body(
        launcher_cpp,
        r"\bValinorLauncherCore::compute_diff_locked\s*\(\s*\)\s*const\s*\{",
    )
    if fn_diff is not None:
        dclean = strip_cpp_comments_preserve_lines(fn_diff[0])
        for hm in re.finditer(r'\bchk_hot\s*\(\s*"([^"]+)"\s*,[^;]*\ba\.([A-Za-z0-9_]+)\b', dclean):
            label, fld = hm.group(1), hm.group(2)
            if f"cfg_.{fld}" not in nat_body:
                ln = line_number_at(launcher_cpp, fn_diff[1] + hm.start())
                findings.append(
                    Finding(
                        "cli_parity",
                        "ERROR",
                        f"{lnc_rel}:{ln}",
                        f"Field '{fld}' ('{label}') is classified hot in compute_diff_locked() "
                        f"but NOT referenced in trigger_hot_reload()[valinor-native]",
                    )
                )

    return len(unique_sent)


def check_cli_parity(repo_root: Path) -> CheckSummary:
    findings: List[Finding] = []
    srv_rel = "valinor/server/src/main.cpp"
    lnc_rel = "tools/valinor-launcher/launcher-core.cpp"
    main_cpp = read_text(repo_root, srv_rel, findings, "cli_parity")
    launcher_cpp = read_text(repo_root, lnc_rel, findings, "cli_parity")
    if main_cpp is None or launcher_cpp is None:
        return CheckSummary("cli_parity", False, {}, findings)

    server_flags = parse_server_cli_flags(main_cpp, srv_rel, findings)
    emitted = extract_launcher_emitted_flags(launcher_cpp, lnc_rel, findings)
    if not emitted:
        findings.append(Finding("cli_parity", "ERROR", f"{lnc_rel}:1", "No Native CLI flags extracted from launcher-core.cpp"))

    unique_checked: Set[str] = set()
    for flag, emitted_arity, ln, fn_label in emitted:
        unique_checked.add(flag)
        if flag not in server_flags:
            findings.append(
                Finding(
                    "cli_parity",
                    "ERROR",
                    f"{lnc_rel}:{ln}",
                    f"Launcher ({fn_label}) emits CLI flag '{flag}' (arity={emitted_arity}) "
                    f"which is NOT accepted by parse_args() in {srv_rel}",
                )
            )
            continue
        srv_arity, srv_ln = server_flags[flag]
        arity_ok = (
            srv_arity == emitted_arity
            or srv_arity == "optional_value"
        )
        if not arity_ok:
            findings.append(
                Finding(
                    "cli_parity",
                    "ERROR",
                    f"{lnc_rel}:{ln}",
                    f"CLI arity mismatch for '{flag}' in {fn_label}: launcher emits {emitted_arity}, "
                    f"but {srv_rel}:{srv_ln} expects {srv_arity}",
                )
            )

    reconf_keys_checked = check_hot_reload_parity(repo_root, launcher_cpp, lnc_rel, findings)

    return CheckSummary(
        "cli_parity",
        passed=not any(f.severity == "ERROR" for f in findings),
        stats={
            "server_flags_parsed": len(server_flags),
            "launcher_emissions_checked": len(emitted),
            "unique_launcher_flags": len(unique_checked),
            "native_reconfigure_keys_verified": reconf_keys_checked,
        },
        findings=findings,
    )


# ---------------------------------------------------------------------------
# Check 2: Model Architecture & Quant Parity
# ---------------------------------------------------------------------------
def check_arch_and_quant_parity(repo_root: Path) -> CheckSummary:
    findings: List[Finding] = []
    gguf_rel = "valinor/core/include/valinor/core/gguf.hpp"
    auto_rel = "valinor/core/src/autopilot.cpp"
    reg_rel = "valinor/engine/src/model_runner.cpp"
    scan_rel = "tools/valinor-launcher/gguf-scanner.cpp"
    lnc_rel = "tools/valinor-launcher/launcher-core.cpp"

    gguf_hpp = read_text(repo_root, gguf_rel, findings, "arch_quant_parity")
    auto_cpp = read_text(repo_root, auto_rel, findings, "arch_quant_parity")
    reg_cpp = read_text(repo_root, reg_rel, findings, "arch_quant_parity")
    scan_cpp = read_text(repo_root, scan_rel, findings, "arch_quant_parity")
    lnc_cpp = read_text(repo_root, lnc_rel, findings, "arch_quant_parity")
    if None in (gguf_hpp, auto_cpp, reg_cpp, scan_cpp, lnc_cpp):
        return CheckSummary("arch_quant_parity", False, {}, findings)
    assert gguf_hpp and auto_cpp and reg_cpp and scan_cpp and lnc_cpp

    # --- 2A. Quant Matrix Parity (gguf.hpp <-> gguf-scanner.cpp) ---
    enum_blk = find_function_body(gguf_hpp, r"\benum\s+class\s+GgufQuantType\s*:\s*uint32_t\s*\{")
    enum_name_to_id: Dict[str, Tuple[int, int]] = {}
    if enum_blk is None:
        findings.append(Finding("arch_quant_parity", "ERROR", f"{gguf_rel}:1", "Missing enum class GgufQuantType"))
    else:
        eclean = strip_cpp_comments_preserve_lines(enum_blk[0])
        for m in re.finditer(r"\b([A-Za-z0-9_]+)\s*=\s*(\d+)\s*,", eclean):
            enum_name_to_id[m.group(1)] = (int(m.group(2)), line_number_at(gguf_hpp, enum_blk[1] + m.start()))

    def extract_quant_array(arr_name: str) -> Dict[int, Tuple[str, int]]:
        arr_blk = find_function_body(gguf_hpp, rf"\b{arr_name}\s*=\s*\{{")
        if arr_blk is None:
            findings.append(Finding("arch_quant_parity", "ERROR", f"{gguf_rel}:1", f"Missing {arr_name} array"))
            return {}
        aclean = strip_cpp_comments_preserve_lines(arr_blk[0])
        out: Dict[int, Tuple[str, int]] = {}
        for m in re.finditer(r"GgufQuantType::([A-Za-z0-9_]+)", aclean):
            qname = m.group(1)
            ln = line_number_at(gguf_hpp, arr_blk[1] + m.start())
            if qname not in enum_name_to_id:
                findings.append(Finding("arch_quant_parity", "ERROR", f"{gguf_rel}:{ln}", f"Quant {qname} not in GgufQuantType enum"))
            else:
                qid, _ = enum_name_to_id[qname]
                out[qid] = (qname, ln)
        return out

    tier_a_quants = extract_quant_array("kActiveTierAQuants")
    dropped_quants = extract_quant_array("kDroppedLegacyQuants")

    fn_scan_q = find_function_body(scan_cpp, r"\bbool\s+is_native_tier_a_weight_quant\s*\([^{]*\)\s*\{")
    scanner_accepted_ids: Dict[int, int] = {}
    if fn_scan_q is None:
        findings.append(Finding("arch_quant_parity", "ERROR", f"{scan_rel}:1", "Missing is_native_tier_a_weight_quant()"))
    else:
        sclean = strip_cpp_comments_preserve_lines(fn_scan_q[0])
        for m in re.finditer(r"\bcase\s+(\d+)\s*:", sclean):
            scanner_accepted_ids[int(m.group(1))] = line_number_at(scan_cpp, fn_scan_q[1] + m.start())

    fn_scan_lbl = find_function_body(scan_cpp, r"\bstd::string\s+gguf_quant_type_label\s*\([^{]*\)\s*\{")
    scanner_labels: Dict[int, Tuple[str, int]] = {}
    if fn_scan_lbl is None:
        findings.append(Finding("arch_quant_parity", "ERROR", f"{scan_rel}:1", "Missing gguf_quant_type_label()"))
    else:
        lclean = strip_cpp_comments_preserve_lines(fn_scan_lbl[0])
        for m in re.finditer(r'\bcase\s+(\d+)\s*:\s*return\s*"([^"]+)"\s*;', lclean):
            scanner_labels[int(m.group(1))] = (m.group(2), line_number_at(scan_cpp, fn_scan_lbl[1] + m.start()))

    scan_fn_line = fn_scan_q[2] if fn_scan_q else 1
    for qid, (qname, core_ln) in sorted(tier_a_quants.items()):
        if qid not in scanner_accepted_ids:
            findings.append(
                Finding(
                    "arch_quant_parity",
                    "ERROR",
                    f"{scan_rel}:{scan_fn_line}",
                    f"Active Tier-A quant {qname} (ID {qid}, defined at {gguf_rel}:{core_ln}) "
                    f"is MISSING from is_native_tier_a_weight_quant() in {scan_rel}",
                )
            )
        if qid not in scanner_labels:
            findings.append(
                Finding(
                    "arch_quant_parity",
                    "ERROR",
                    f"{scan_rel}:{fn_scan_lbl[2] if fn_scan_lbl else 1}",
                    f"Active Tier-A quant {qname} (ID {qid}) missing label in gguf_quant_type_label()",
                )
            )
        elif scanner_labels[qid][0] != qname:
            findings.append(
                Finding(
                    "arch_quant_parity",
                    "ERROR",
                    f"{scan_rel}:{scanner_labels[qid][1]}",
                    f"Quant label mismatch for ID {qid}: gguf-scanner has '{scanner_labels[qid][0]}' vs core '{qname}'",
                )
            )

    for qid, (qname, core_ln) in sorted(dropped_quants.items()):
        if qid in scanner_accepted_ids:
            findings.append(
                Finding(
                    "arch_quant_parity",
                    "ERROR",
                    f"{scan_rel}:{scanner_accepted_ids[qid]}",
                    f"Dropped legacy quant {qname} (ID {qid}, dropped at {gguf_rel}:{core_ln}) "
                    f"must NOT be accepted in is_native_tier_a_weight_quant()",
                )
            )

    # Check for unexpected extra weight IDs in gguf-scanner (excluding non-weight F32=0)
    for qid, sln in sorted(scanner_accepted_ids.items()):
        if qid == 0:
            continue
        if qid not in tier_a_quants:
            findings.append(
                Finding(
                    "arch_quant_parity",
                    "ERROR",
                    f"{scan_rel}:{sln}",
                    f"gguf-scanner accepts unknown/non-Tier-A quant ID {qid} not present in kActiveTierAQuants ({gguf_rel})",
                )
            )

    # --- 2B. Architecture Parity (autopilot <-> model_runner <-> launcher-core) ---
    fn_cls = find_function_body(auto_cpp, r"\bModelSupportTier\s+classify_model_architecture\s*\([^{]*\)\s*(?:noexcept\s*)?\{")
    autopilot_arches: Set[str] = set()
    if fn_cls is None:
        findings.append(Finding("arch_quant_parity", "ERROR", f"{auto_rel}:1", "Missing classify_model_architecture()"))
    else:
        autopilot_arches = set(re.findall(r'"([a-zA-Z0-9_-]+)"', strip_cpp_comments_preserve_lines(fn_cls[0])))

    fn_reg = find_function_body(reg_cpp, r"\bModelRegistry&\s+ModelRegistry::global\s*\(\s*\)\s*\{")
    runnable_arches: Dict[str, int] = {}
    if fn_reg is None:
        findings.append(Finding("arch_quant_parity", "ERROR", f"{reg_rel}:1", "Missing ModelRegistry::global()"))
    else:
        rclean = strip_cpp_comments_preserve_lines(fn_reg[0])
        for m in re.finditer(r'register_architecture\s*\(\s*"([a-zA-Z0-9_-]+)"', rclean):
            runnable_arches[m.group(1)] = line_number_at(reg_cpp, fn_reg[1] + m.start())
        for m in re.finditer(r'\{([^}]*)\}', rclean):
            # Capture initializer list for dense architectures e.g. {"llama", "qwen2", "qwen3", "mistral"}
            if "dense_arch" in rclean[max(0, m.start() - 40) : m.start()]:
                for sm in re.finditer(r'"([a-zA-Z0-9_-]+)"', m.group(1)):
                    runnable_arches[sm.group(1)] = line_number_at(reg_cpp, fn_reg[1] + m.start() + sm.start())

    for arch, rln in sorted(runnable_arches.items()):
        if arch not in autopilot_arches:
            findings.append(
                Finding(
                    "arch_quant_parity",
                    "ERROR",
                    f"{auto_rel}:{fn_cls[2] if fn_cls else 1}",
                    f"Runnable engine architecture '{arch}' ({reg_rel}:{rln}) is not recognized in classify_model_architecture()",
                )
            )

    fn_lnc_arch = find_function_body(lnc_cpp, r"\bbool\s+valinor_is_native_supported_arch\s*\([^{]*\)\s*\{")
    launcher_arches: Dict[str, int] = {}
    if fn_lnc_arch is None:
        findings.append(
            Finding(
                "arch_quant_parity",
                "ERROR",
                f"{lnc_rel}:1",
                "Missing valinor_is_native_supported_arch() in launcher-core.cpp",
            )
        )
    else:
        lclean = strip_cpp_comments_preserve_lines(fn_lnc_arch[0])
        for m in re.finditer(r'==\s*"([a-zA-Z0-9_-]+)"', lclean):
            canon = m.group(1).lower().replace("_", "-") if m.group(1).lower() == "muse_glimmer" else m.group(1).lower()
            launcher_arches[canon] = line_number_at(lnc_cpp, fn_lnc_arch[1] + m.start())

    # Ensure evaluate_native_eligibility_locked actually calls valinor_is_native_supported_arch
    fn_elig = find_function_body(
        lnc_cpp,
        r"\bNativeEngineEligibility\s+ValinorLauncherCore::evaluate_native_eligibility_locked\s*\([^{]*\)\s*const\s*\{",
    )
    if fn_elig is None or "valinor_is_native_supported_arch(" not in strip_cpp_comments_preserve_lines(fn_elig[0]):
        findings.append(
            Finding(
                "arch_quant_parity",
                "ERROR",
                f"{lnc_rel}:{fn_elig[2] if fn_elig else 1}",
                "evaluate_native_eligibility_locked() must delegate architecture check to valinor_is_native_supported_arch()",
            )
        )

    lnc_arch_ln = fn_lnc_arch[2] if fn_lnc_arch else 1
    for arch, rln in sorted(runnable_arches.items()):
        if arch not in launcher_arches:
            findings.append(
                Finding(
                    "arch_quant_parity",
                    "ERROR",
                    f"{lnc_rel}:{lnc_arch_ln}",
                    f"Runnable Native architecture '{arch}' ({reg_rel}:{rln}) is missing from "
                    f"valinor_is_native_supported_arch() in {lnc_rel}",
                )
            )
    for arch, lln in sorted(launcher_arches.items()):
        if arch not in runnable_arches:
            findings.append(
                Finding(
                    "arch_quant_parity",
                    "ERROR",
                    f"{lnc_rel}:{lln}",
                    f"Launcher accepts Native architecture '{arch}', but it is NOT registered in ModelRegistry::global() ({reg_rel})",
                )
            )

    return CheckSummary(
        "arch_quant_parity",
        passed=not any(f.severity == "ERROR" for f in findings),
        stats={
            "tier_a_quants_verified": len(tier_a_quants),
            "dropped_legacy_quants_rejected": len(dropped_quants),
            "runnable_arches_verified": len(runnable_arches),
            "autopilot_arches_classified": len(autopilot_arches),
        },
        findings=findings,
    )


# ---------------------------------------------------------------------------
# Check 3: HTTP/JSON Telemetry & Dry-Run Schema Parity
# ---------------------------------------------------------------------------
def extract_json_object_keys(text: str, base_offset: int, full_text: str) -> Dict[str, int]:
    """Extract JSON keys emitted via {"key", ...} or obj["key"] = ... inside a C++ block."""
    clean = strip_cpp_comments_preserve_lines(text)
    keys: Dict[str, int] = {}
    for m in re.finditer(r'\{\s*"([A-Za-z0-9_]+)"\s*,', clean):
        keys.setdefault(m.group(1), line_number_at(full_text, base_offset + m.start()))
    for m in re.finditer(r'\[\s*"([A-Za-z0-9_]+)"\s*\]\s*=', clean):
        keys.setdefault(m.group(1), line_number_at(full_text, base_offset + m.start()))
    return keys


def extract_json_consumed_keys(
    block: str, base_offset: int, full_text: str, var_names: Tuple[str, ...]
) -> List[Tuple[str, int]]:
    """Extract keys read from specific nlohmann::json variables in C++."""
    clean = strip_cpp_comments_preserve_lines(block)
    vpat = "|".join(re.escape(v) for v in var_names)
    found: List[Tuple[str, int]] = []
    seen: Set[str] = set()
    patterns = [
        rf'\b(?:json_u64|json_int|json_num|json_bool|json_str|parse_task_id_json)\s*\(\s*(?:{vpat})\s*,\s*"([A-Za-z0-9_]+)"',
        rf'\b(?:{vpat})\s*\.\s*(?:contains|value)\s*\(\s*"([A-Za-z0-9_]+)"',
        rf'\b(?:{vpat})\s*\[\s*"([A-Za-z0-9_]+)"\s*\]',
    ]
    for pat in patterns:
        for m in re.finditer(pat, clean):
            k = m.group(1)
            if k not in seen:
                seen.add(k)
                found.append((k, line_number_at(full_text, base_offset + m.start())))
    return found


def check_telemetry_and_dryrun_schema(repo_root: Path) -> CheckSummary:
    findings: List[Finding] = []
    mon_rel = "valinor/server/src/monitor_store.cpp"
    pro_rel = "valinor/server/src/protocol.cpp"
    http_rel = "valinor/server/src/http_server.cpp"
    auto_rel = "valinor/core/src/autopilot.cpp"
    web_rel = "valinor/monitor/web/index.html"
    lnc_rel = "tools/valinor-launcher/launcher-core.cpp"
    app_rel = "tools/valinor-launcher/web/app.js"

    mon_cpp = read_text(repo_root, mon_rel, findings, "schema_parity")
    pro_cpp = read_text(repo_root, pro_rel, findings, "schema_parity")
    http_cpp = read_text(repo_root, http_rel, findings, "schema_parity")
    auto_cpp = read_text(repo_root, auto_rel, findings, "schema_parity")
    web_html = read_text(repo_root, web_rel, findings, "schema_parity")
    lnc_cpp = read_text(repo_root, lnc_rel, findings, "schema_parity")
    app_js = read_text(repo_root, app_rel, findings, "schema_parity")
    if None in (mon_cpp, pro_cpp, http_cpp, auto_cpp, web_html, lnc_cpp, app_js):
        return CheckSummary("schema_parity", False, {}, findings)
    assert mon_cpp and pro_cpp and http_cpp and auto_cpp and web_html and lnc_cpp and app_js

    # --- 3A. Autopilot Dry-Run JSON Producer vs Launcher Consumer ---
    fn_dry = find_function_body(auto_cpp, r"\bstd::string\s+format_autopilot_plan_json\s*\([^{]*\)\s*\{")
    dry_emitted: Dict[str, int] = {}
    if fn_dry is None:
        findings.append(Finding("schema_parity", "ERROR", f"{auto_rel}:1", "Missing format_autopilot_plan_json()"))
    else:
        dry_emitted = extract_json_object_keys(fn_dry[0], fn_dry[1], auto_cpp)

    fn_lnc_dry = find_function_body(lnc_cpp, r"\bbool\s+valinor_parse_native_dry_run_vram_estimate\s*\([^{]*\)\s*\{")
    dry_consumed_count = 0
    if fn_lnc_dry is None:
        findings.append(Finding("schema_parity", "ERROR", f"{lnc_rel}:1", "Missing valinor_parse_native_dry_run_vram_estimate()"))
    else:
        consumed_dry = extract_json_consumed_keys(fn_lnc_dry[0], fn_lnc_dry[1], lnc_cpp, ("dry_json", "r0"))
        dry_consumed_count = len(consumed_dry)
        for k, kln in consumed_dry:
            if k not in dry_emitted:
                findings.append(
                    Finding(
                        "schema_parity",
                        "ERROR",
                        f"{lnc_rel}:{kln}",
                        f"Launcher dry-run parser reads key '{k}' which is NOT emitted by "
                        f"format_autopilot_plan_json() in {auto_rel}:{fn_dry[2] if fn_dry else 1}",
                    )
                )

    # --- 3B. Server /api/snapshot & /api/requests Producer vs Launcher & Monitor Web Consumers ---
    fn_proto_snap = find_function_body(pro_cpp, r"\bnlohmann::json\s+format_snapshot_json\s*\([^{]*\)\s*\{")
    fn_mon_rec = find_function_body(mon_cpp, r"\bnlohmann::json\s+MonitorStore::record_to_json_locked\s*\([^{]*\)\s*const\s*\{")
    fn_mon_snap = find_function_body(mon_cpp, r"\bnlohmann::json\s+MonitorStore::build_snapshot\s*\([^{]*\)\s*\{")
    fn_mon_sum = find_function_body(mon_cpp, r"\bnlohmann::json\s+MonitorStore::compute_summary_locked\s*\([^{]*\)\s*const\s*\{")

    if fn_proto_snap is None:
        findings.append(Finding("schema_parity", "ERROR", f"{pro_rel}:1", "Missing format_snapshot_json()"))
    if fn_mon_rec is None:
        findings.append(Finding("schema_parity", "ERROR", f"{mon_rel}:1", "Missing MonitorStore::record_to_json_locked()"))
    if fn_mon_snap is None:
        findings.append(Finding("schema_parity", "ERROR", f"{mon_rel}:1", "Missing MonitorStore::build_snapshot()"))
    if fn_mon_sum is None:
        findings.append(Finding("schema_parity", "ERROR", f"{mon_rel}:1", "Missing MonitorStore::compute_summary_locked()"))

    proto_snap_keys = extract_json_object_keys(fn_proto_snap[0], fn_proto_snap[1], pro_cpp) if fn_proto_snap else {}
    rec_keys = extract_json_object_keys(fn_mon_rec[0], fn_mon_rec[1], mon_cpp) if fn_mon_rec else {}
    mon_snap_keys = extract_json_object_keys(fn_mon_snap[0], fn_mon_snap[1], mon_cpp) if fn_mon_snap else {}
    sum_keys = extract_json_object_keys(fn_mon_sum[0], fn_mon_sum[1], mon_cpp) if fn_mon_sum else {}
    all_snapshot_keys: Set[str] = set(proto_snap_keys) | set(mon_snap_keys) | set(rec_keys)

    # Verify Launcher valinor_apply_requests_json() keys exist in MonitorStore::record_to_json_locked()
    fn_lnc_req = find_function_body(lnc_cpp, r"\bbool\s+valinor_apply_requests_json\s*\([^{]*\)\s*\{")
    req_consumed_count = 0
    if fn_lnc_req is None:
        findings.append(Finding("schema_parity", "ERROR", f"{lnc_rel}:1", "Missing valinor_apply_requests_json()"))
    else:
        consumed_req = extract_json_consumed_keys(fn_lnc_req[0], fn_lnc_req[1], lnc_cpp, ("r",))
        req_consumed_count = len(consumed_req)
        for k, kln in consumed_req:
            if k not in rec_keys:
                findings.append(
                    Finding(
                        "schema_parity",
                        "ERROR",
                        f"{lnc_rel}:{kln}",
                        f"Launcher valinor_apply_requests_json() consumes key '{k}' which is NOT emitted by "
                        f"MonitorStore::record_to_json_locked() in {mon_rel}:{fn_mon_rec[2] if fn_mon_rec else 1}",
                    )
                )

    # Verify Launcher valinor_apply_snapshot_json() Native keys exist in format_snapshot_json() / build_snapshot() / record_to_json_locked()
    fn_lnc_snap = find_function_body(lnc_cpp, r"\bbool\s+valinor_apply_snapshot_json\s*\([^{]*\)\s*\{")
    snap_consumed_count = 0
    if fn_lnc_snap is None:
        findings.append(Finding("schema_parity", "ERROR", f"{lnc_rel}:1", "Missing valinor_apply_snapshot_json()"))
    else:
        # Keys read on snap, slot (slots[]), slot_j (active_slots[]), last, sp (metrics.spec)
        consumed_snap = extract_json_consumed_keys(
            fn_lnc_snap[0], fn_lnc_snap[1], lnc_cpp, ("snap", "slot", "slot_j", "last", "sp")
        )
        # Keys that are intentional backwards-compat aliases/fallbacks (Classic or legacy) when primary key is checked first
        legacy_fallback_keys = {"draft_mean_len"}  # sp checks mean_len first, falls back to draft_mean_len; last emits draft_mean_len
        snap_consumed_count = len(consumed_snap)
        for k, kln in consumed_snap:
            if k in legacy_fallback_keys and k in rec_keys:
                continue
            if k not in all_snapshot_keys:
                findings.append(
                    Finding(
                        "schema_parity",
                        "ERROR",
                        f"{lnc_rel}:{kln}",
                        f"Launcher valinor_apply_snapshot_json() consumes key '{k}' which is NOT emitted by "
                        f"server /api/snapshot ({pro_rel} / {mon_rel})",
                    )
                )

    # Verify Monitor Web UI (valinor/monitor/web/index.html) required telemetry keys are emitted by server
    monitor_web_required_snapshot_keys = [
        ("active_slots", "snapshot"),
        ("current", "snapshot"),
        ("last", "snapshot"),
        ("phase", "snapshot"),
        ("server", "snapshot"),
        ("context", "snapshot"),
        ("metrics", "snapshot"),
        ("spec", "snapshot"),
        ("acceptance", "snapshot"),
        ("history", "snapshot"),
        ("prefill", "snapshot"),
        ("decode", "snapshot"),
        ("sample", "snapshot"),
        ("ui", "snapshot"),
        ("hardware", "snapshot"),
        ("new_total", "active_slot"),
        ("new_done_est", "active_slot"),
        ("prefill_rate", "active_slot"),
        ("prefill_rate_measured", "active_slot"),
        ("decode_rate", "active_slot"),
        ("decoded", "active_slot"),
        ("ttft_s", "active_slot"),
        ("elapsed_s", "active_slot"),
        ("cached", "active_slot"),
    ]
    monitor_web_required_request_keys = [
        "t_start",
        "t_end",
        "prompt_total",
        "reused",
        "prompt_n",
        "prompt_ms",
        "gen_n",
        "prefill_tps",
        "decode_tps",
        "draft_acceptance",
        "expert_hit_ratio",
        "truncated",
        "has_vision",
        "vision_images",
    ]
    for key, scope in monitor_web_required_snapshot_keys:
        if key not in all_snapshot_keys:
            findings.append(
                Finding(
                    "schema_parity",
                    "ERROR",
                    f"{mon_rel}:{fn_mon_snap[2] if fn_mon_snap else 1}",
                    f"Monitor Web UI ({web_rel}) depends on {scope} key '{key}' which is NOT emitted by {mon_rel}/{pro_rel}",
                )
            )
    for key in monitor_web_required_request_keys:
        if key not in rec_keys:
            findings.append(
                Finding(
                    "schema_parity",
                    "ERROR",
                    f"{mon_rel}:{fn_mon_rec[2] if fn_mon_rec else 1}",
                    f"Monitor Web UI ({web_rel}) depends on /api/requests key '{key}' which is NOT emitted by MonitorStore::record_to_json_locked()",
                )
            )
    # Also confirm index.html actually consumes the core live telemetry contract (catches stale UI drift)
    for js_token in ("d.active_slots", "d.last", "d.metrics", "d.history.prefill", "L.prefill_tps", "L.decode_tps", "L.draft_acceptance"):
        if js_token not in web_html:
            findings.append(
                Finding(
                    "schema_parity",
                    "ERROR",
                    f"{web_rel}:1",
                    f"Monitor Web UI ({web_rel}) missing expected telemetry consumer reference '{js_token}'",
                )
            )

    # Verify /api/summary core keys exist
    fn_mon_get_sum = find_function_body(mon_cpp, r"\bnlohmann::json\s+MonitorStore::get_summary\s*\(\s*\)\s*const\s*\{")
    get_sum_keys = extract_json_object_keys(fn_mon_get_sum[0], fn_mon_get_sum[1], mon_cpp) if fn_mon_get_sum else {}
    for gsk in ("since_restart", "all"):
        if gsk not in get_sum_keys:
            findings.append(
                Finding(
                    "schema_parity",
                    "ERROR",
                    f"{mon_rel}:{fn_mon_get_sum[2] if fn_mon_get_sum else 1}",
                    f"MonitorStore::get_summary() missing expected envelope key '{gsk}'",
                )
            )
    for sk in ("requests", "prefill_tps", "decode_tps", "reused_tokens", "draft_acceptance", "expert_hit_ratio"):
        if sk not in sum_keys:
            findings.append(
                Finding(
                    "schema_parity",
                    "ERROR",
                    f"{mon_rel}:{fn_mon_sum[2] if fn_mon_sum else 1}",
                    f"MonitorStore::compute_summary_locked() missing expected /api/summary key '{sk}'",
                )
            )

    # Verify Launcher /api/vram-estimate & /api/telemetry keys consumed by tools/valinor-launcher/web/app.js
    fn_vram_to_j = find_function_body(lnc_cpp, r"\bnlohmann::json\s+valinor_vram_estimate_to_json\s*\([^{]*\)\s*\{")
    fn_telem_j = find_function_body(lnc_cpp, r"\bjson\s+ValinorLauncherCore::get_telemetry_json\s*\(\s*\)\s*\{")
    vram_out_keys = extract_json_object_keys(fn_vram_to_j[0], fn_vram_to_j[1], lnc_cpp) if fn_vram_to_j else {}
    telem_out_keys = extract_json_object_keys(fn_telem_j[0], fn_telem_j[1], lnc_cpp) if fn_telem_j else {}

    for vk in ("available", "pending", "fits", "source", "total_vram_mib", "budget_vram_mib", "weights_mib", "kv_mib", "scratch_mib", "dynamic_mib", "vision_mib", "lora_mib", "summary"):
        if vk not in vram_out_keys:
            findings.append(
                Finding(
                    "schema_parity",
                    "ERROR",
                    f"{lnc_rel}:{fn_vram_to_j[2] if fn_vram_to_j else 1}",
                    f"Launcher valinor_vram_estimate_to_json() missing key '{vk}' consumed by {app_rel}",
                )
            )
    for tk in ("current_pp_tps", "current_tg_tps", "last_draft_acc_pct", "last_draft_mean_len", "recent_requests", "active_requests"):
        if tk not in telem_out_keys:
            findings.append(
                Finding(
                    "schema_parity",
                    "ERROR",
                    f"{lnc_rel}:{fn_telem_j[2] if fn_telem_j else 1}",
                    f"Launcher get_telemetry_json() missing key '{tk}' consumed by {app_rel}",
                )
            )

    # Verify /dev/reconfigure response schema alignment between valinor-server and launcher trigger_hot_reload()
    if '"generation"' in http_cpp and '"status"' in http_cpp:
        fn_hr = find_function_body(lnc_cpp, r"\bjson\s+ValinorLauncherCore::trigger_hot_reload\s*\([^{]*\)\s*\{")
        if fn_hr is None or ('"status"' not in fn_hr[0] or '"generation"' not in fn_hr[0]):
            findings.append(
                Finding(
                    "schema_parity",
                    "ERROR",
                    f"{lnc_rel}:{fn_hr[2] if fn_hr else 1}",
                    f"Launcher trigger_hot_reload() does not normalize valinor-server /dev/reconfigure response "
                    f"('status' -> 'ok', 'generation' -> 'epoch') emitted by {http_rel}",
                )
            )

    return CheckSummary(
        "schema_parity",
        passed=not any(f.severity == "ERROR" for f in findings),
        stats={
            "dryrun_keys_emitted": len(dry_emitted),
            "dryrun_keys_consumed": dry_consumed_count,
            "snapshot_keys_emitted": len(all_snapshot_keys),
            "snapshot_keys_consumed": snap_consumed_count,
            "request_keys_emitted": len(rec_keys),
            "request_keys_consumed": req_consumed_count,
        },
        findings=findings,
    )


# ---------------------------------------------------------------------------
# Check 4: Updater & Release Bundle Parity
# ---------------------------------------------------------------------------
def check_updater_and_bundle_parity(repo_root: Path) -> CheckSummary:
    findings: List[Finding] = []
    upd_rel = "tools/valinor-launcher/updater.cpp"
    main_rel = "tools/valinor-launcher/valinor-launcher.cpp"
    cmake_rel = "tools/valinor-launcher/CMakeLists.txt"
    stamp_rel = "tools/valinor-launcher/stamp-build-meta.cmake"
    pkg_win_rel = "scripts/package-win.ps1"
    pkg_lin_rel = "scripts/package-linux.sh"

    upd_cpp = read_text(repo_root, upd_rel, findings, "updater_bundle_parity")
    lnc_main = read_text(repo_root, main_rel, findings, "updater_bundle_parity")
    cmake_txt = read_text(repo_root, cmake_rel, findings, "updater_bundle_parity")
    stamp_txt = read_text(repo_root, stamp_rel, findings, "updater_bundle_parity")
    pkg_win = read_text(repo_root, pkg_win_rel, findings, "updater_bundle_parity")
    pkg_lin = read_text(repo_root, pkg_lin_rel, findings, "updater_bundle_parity")
    if None in (upd_cpp, lnc_main, cmake_txt, stamp_txt, pkg_win, pkg_lin):
        return CheckSummary("updater_bundle_parity", False, {}, findings)
    assert upd_cpp and lnc_main and cmake_txt and stamp_txt and pkg_win and pkg_lin

    # 4A. Downgrade-guard implementation in updater.cpp
    required_upd_syms = [
        "valinor_parse_utc_timestamp",
        "valinor_is_remote_release_newer",
        "valinor_can_rollback",
        "valinor_trigger_rollback",
        "VALINOR_GIT_SHA",
        "VALINOR_BUILD_DATE",
    ]
    for sym in required_upd_syms:
        if sym not in upd_cpp:
            findings.append(
                Finding("updater_bundle_parity", "ERROR", f"{upd_rel}:1", f"Missing required updater symbol/macro '{sym}'")
            )

    # 4B. Downgrade-guard unit tests in valinor-launcher.cpp (--self-test)
    cmp_calls = re.findall(r"valinor_is_remote_release_newer\s*\([^)]*\)", lnc_main)
    if len(cmp_calls) < 4:
        findings.append(
            Finding(
                "updater_bundle_parity",
                "ERROR",
                f"{main_rel}:1",
                f"Expected >= 4 valinor_is_remote_release_newer() downgrade-guard test cases in --self-test (found {len(cmp_calls)})",
            )
        )
    if '"can_rollback"' not in lnc_main:
        findings.append(
            Finding("updater_bundle_parity", "ERROR", f"{main_rel}:1", "Missing rollback schema assertion ('can_rollback') in --self-test")
        )
    if "--self-test-live" not in lnc_main:
        findings.append(
            Finding("updater_bundle_parity", "ERROR", f"{main_rel}:1", "Missing --self-test-live integration test entry point")
        )

    # 4C. CMake build metadata stamping (VALINOR_GIT_SHA / VALINOR_BUILD_DATE)
    if "valinor-launcher-build-meta" not in cmake_txt or "stamp-build-meta.cmake" not in cmake_txt:
        findings.append(
            Finding("updater_bundle_parity", "ERROR", f"{cmake_rel}:1", "CMakeLists.txt does not invoke stamp-build-meta.cmake at build time")
        )
    for macro in ("#define VALINOR_GIT_SHA", "#define VALINOR_BUILD_DATE"):
        if macro not in stamp_txt:
            findings.append(
                Finding("updater_bundle_parity", "ERROR", f"{stamp_rel}:1", f"stamp-build-meta.cmake missing '{macro}' generation")
            )

    # 4D. Release packaging scripts stage matching Launcher + Native + Updater binaries
    for bin_name in ("valinor-launcher.exe", "valinor-updater.exe", "valinor-server.exe", "valinor-engine.exe"):
        if bin_name not in pkg_win:
            findings.append(
                Finding("updater_bundle_parity", "ERROR", f"{pkg_win_rel}:1", f"Windows package script missing binary '{bin_name}'")
            )
    for bin_name in ("valinor-launcher", "valinor-server", "valinor-engine"):
        if bin_name not in pkg_lin:
            findings.append(
                Finding("updater_bundle_parity", "ERROR", f"{pkg_lin_rel}:1", f"Linux package script missing binary '{bin_name}'")
            )
    # 4E (CAT4-02): Enforce CPU portability (no non-portable x86-64-v3/v4/native/AVX flags) in release packaging scripts
    forbidden_isa_re = re.compile(r"(?:-march=(?:native|x86-64-v[34])|-mavx\w*|/arch:AVX\w*)")
    for rel_pkg, txt_pkg in ((pkg_win_rel, pkg_win), (pkg_lin_rel, pkg_lin)):
        for m in forbidden_isa_re.finditer(txt_pkg):
            ln = line_number_at(txt_pkg, m.start())
            findings.append(
                Finding(
                    "updater_bundle_parity",
                    "ERROR",
                    f"{rel_pkg}:{ln}",
                    f"Release packaging script contains forbidden non-portable ISA flag '{m.group(0)}' (must use portable -march=x86-64)",
                )
            )

    return CheckSummary(
        "updater_bundle_parity",
        passed=not any(f.severity == "ERROR" for f in findings),
        stats={
            "downgrade_guard_test_cases": len(cmp_calls),
            "updater_symbols_verified": len(required_upd_syms),
        },
        findings=findings,
    )


# ---------------------------------------------------------------------------
# Runner & Isolated Negative Selftest
# ---------------------------------------------------------------------------
INSPECTED_FILES = [
    "valinor/server/src/main.cpp",
    "valinor/server/src/reconfigure.cpp",
    "valinor/server/src/monitor_store.cpp",
    "valinor/server/src/protocol.cpp",
    "valinor/server/src/http_server.cpp",
    "valinor/core/include/valinor/core/gguf.hpp",
    "valinor/core/src/autopilot.cpp",
    "valinor/engine/src/model_runner.cpp",
    "valinor/monitor/web/index.html",
    "tools/valinor-launcher/launcher-core.cpp",
    "tools/valinor-launcher/gguf-scanner.cpp",
    "tools/valinor-launcher/updater.cpp",
    "tools/valinor-launcher/valinor-launcher.cpp",
    "tools/valinor-launcher/CMakeLists.txt",
    "tools/valinor-launcher/stamp-build-meta.cmake",
    "tools/valinor-launcher/web/app.js",
    "scripts/package-win.ps1",
    "scripts/package-linux.sh",
]


def run_all_checks(repo_root: Path) -> Tuple[bool, List[CheckSummary]]:
    summaries = [
        check_cli_parity(repo_root),
        check_arch_and_quant_parity(repo_root),
        check_telemetry_and_dryrun_schema(repo_root),
        check_updater_and_bundle_parity(repo_root),
    ]
    all_ok = all(s.passed for s in summaries)
    return all_ok, summaries


def _synthesize_standalone_monorepo_siblings(valinor_repo_root: Path, dst: Path) -> None:
    """Synthesize minimal clean-room sibling files in a temp sandbox when running --selftest
    inside a standalone /valinor/ checkout lacking parent monorepo tools/ and scripts/."""
    gguf_hpp = (valinor_repo_root / "valinor/core/include/valinor/core/gguf.hpp").read_text(encoding="utf-8")
    reg_cpp = (valinor_repo_root / "valinor/engine/src/model_runner.cpp").read_text(encoding="utf-8")

    # Dynamically extract active Tier-A quant IDs & names from valinor/core/gguf.hpp
    enum_blk = find_function_body(gguf_hpp, r"\benum\s+class\s+GgufQuantType\s*:\s*uint32_t\s*\{")
    enum_map: Dict[str, int] = {}
    if enum_blk is not None:
        for m in re.finditer(r"\b([A-Za-z0-9_]+)\s*=\s*(\d+)\s*,", strip_cpp_comments_preserve_lines(enum_blk[0])):
            enum_map[m.group(1)] = int(m.group(2))
    arr_blk = find_function_body(gguf_hpp, r"\bkActiveTierAQuants\s*=\s*\{")
    tier_a: List[Tuple[int, str]] = []
    if arr_blk is not None:
        for m in re.finditer(r"GgufQuantType::([A-Za-z0-9_]+)", strip_cpp_comments_preserve_lines(arr_blk[0])):
            qn = m.group(1)
            if qn in enum_map:
                tier_a.append((enum_map[qn], qn))
    tier_a.sort()

    # Dynamically extract runnable architectures from valinor/engine/src/model_runner.cpp
    runnable: List[str] = []
    fn_reg = find_function_body(reg_cpp, r"\bModelRegistry&\s+ModelRegistry::global\s*\(\s*\)\s*\{")
    if fn_reg is not None:
        rclean = strip_cpp_comments_preserve_lines(fn_reg[0])
        for m in re.finditer(r'register_architecture\s*\(\s*"([a-zA-Z0-9_-]+)"', rclean):
            if m.group(1) not in runnable:
                runnable.append(m.group(1))
        for m in re.finditer(r"\{([^}]*)\}", rclean):
            if "dense_arch" in rclean[max(0, m.start() - 40) : m.start()]:
                for sm in re.finditer(r'"([a-zA-Z0-9_-]+)"', m.group(1)):
                    if sm.group(1) not in runnable:
                        runnable.append(sm.group(1))

    arch_expr = " ||\n        ".join(f'a == "{a}"' for a in runnable) if runnable else 'a == "muse-glimmer"'
    case_accept = "\n".join(f"        case {qid}: // {qn}" for qid, qn in tier_a)
    case_label = "\n".join(f'        case {qid}: return "{qn}";' for qid, qn in tier_a)

    mock_files: Dict[str, str] = {
        "tools/valinor-launcher/launcher-core.cpp": f"""
void valinor_append_native_launch_args(const LauncherConfig & c, std::vector<std::string> & args) {{
    if (c.no_graphs) {{
        args.push_back("--no-graphs");
    }}
    for (size_t i = 0; i < extra.size(); ++i) {{
        const std::string & tok = extra[i];
        if (tok == "--no-graphs") {{
            args.push_back(tok);
        }} else if ((tok == "--tp") && i + 1 < extra.size()) {{
            args.push_back(tok);
            args.push_back(extra[++i]);
        }}
    }}
}}
LaunchSpec ValinorLauncherCore::build_launch_spec_locked(const LauncherConfig & c) const {{
    LaunchSpec spec;
    if (eff_engine == "valinor-native") {{
        valinor_append_native_launch_args(c, spec.args);
    }}
    return spec;
}}
void ValinorLauncherCore::vram_estimate_loop() {{
    std::vector<std::string> base_args;
    valinor_append_native_launch_args(c, base_args);
}}
bool valinor_is_native_supported_arch(const std::string & a) {{
    return {arch_expr};
}}
NativeEngineEligibility ValinorLauncherCore::evaluate_native_eligibility_locked(const LauncherConfig & c) const {{
    (void)valinor_is_native_supported_arch(c.arch);
    return {{}};
}}
bool valinor_parse_native_dry_run_vram_estimate(const nlohmann::json & dry_json) {{
    return dry_json.contains("planned_total_vram_mib");
}}
bool valinor_apply_requests_json(const nlohmann::json & r) {{
    return r.contains("prefill_tps");
}}
bool valinor_apply_snapshot_json(const nlohmann::json & snap) {{
    return snap.contains("phase");
}}
nlohmann::json valinor_vram_estimate_to_json() {{
    return nlohmann::json{{
        {{"available", true}}, {{"pending", false}}, {{"fits", true}}, {{"source", "native"}},
        {{"total_vram_mib", 0}}, {{"budget_vram_mib", 0}}, {{"weights_mib", 0}}, {{"kv_mib", 0}},
        {{"scratch_mib", 0}}, {{"dynamic_mib", 0}}, {{"vision_mib", 0}}, {{"summary", ""}}
    }};
}}
json ValinorLauncherCore::get_telemetry_json() {{
    return json{{
        {{"current_pp_tps", 0}}, {{"current_tg_tps", 0}}, {{"last_draft_acc_pct", 0}},
        {{"last_draft_mean_len", 0}}, {{"recent_requests", json::array()}}, {{"active_requests", json::array()}}
    }};
}}
ConfigDiff ValinorLauncherCore::compute_diff_locked() const {{
    ConfigDiff diff;
    chk_hot("Thinking", a.reasoning != b.reasoning);
    return diff;
}}
json ValinorLauncherCore::trigger_hot_reload(bool clear_kv, bool clear_prompt_cache) {{
    json payload;
    if (launched_engine_ == "valinor-native") {{
        payload["clear_kv"]           = clear_kv;
        payload["clear_prompt_cache"] = clear_prompt_cache;
        payload["reset_metrics"]      = false;
        if (launched_cfg_.reasoning != cfg_.reasoning) {{
            payload["reasoning"] = cfg_.reasoning;
        }}
    }}
    return json{{ {{"status", "ok"}}, {{"generation", 1}} }};
}}
""",
        "tools/valinor-launcher/gguf-scanner.cpp": f"""
bool is_native_tier_a_weight_quant(uint32_t t) {{
    switch (t) {{
{case_accept}
        case 0:
            return true;
        default:
            return false;
    }}
}}
std::string gguf_quant_type_label(uint32_t t) {{
    switch (t) {{
{case_label}
        default: return "UNKNOWN";
    }}
}}
""",
        "tools/valinor-launcher/updater.cpp": """
// Standalone mock updater symbols
void valinor_parse_utc_timestamp() {}
void valinor_is_remote_release_newer() {}
void valinor_can_rollback() {}
void valinor_trigger_rollback() {}
const char* kSha = VALINOR_GIT_SHA;
const char* kDate = VALINOR_BUILD_DATE;
""",
        "tools/valinor-launcher/valinor-launcher.cpp": """
// Standalone mock launcher self-test
void run_tests() {
    valinor_is_remote_release_newer("a", "b", "c", "d");
    valinor_is_remote_release_newer("a", "b", "c", "d");
    valinor_is_remote_release_newer("a", "b", "c", "d");
    valinor_is_remote_release_newer("a", "b", "c", "d");
    const char* s1 = "can_rollback";
    const char* s2 = "--self-test-live";
}
""",
        "tools/valinor-launcher/CMakeLists.txt": "add_custom_target(valinor-launcher-build-meta COMMAND cmake -P stamp-build-meta.cmake)\n",
        "tools/valinor-launcher/stamp-build-meta.cmake": "#define VALINOR_GIT_SHA \"0000000\"\n#define VALINOR_BUILD_DATE \"2026-01-01T00:00:00Z\"\n",
        "tools/valinor-launcher/web/app.js": "// standalone mock\n",
        "scripts/package-win.ps1": "# -march=x86-64 valinor-launcher.exe valinor-updater.exe valinor-server.exe valinor-engine.exe\n",
        "scripts/package-linux.sh": "# -march=x86-64 valinor-launcher valinor-server valinor-engine\n",
    }
    for rel, content in mock_files.items():
        dst_f = dst / rel
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        dst_f.write_text(content, encoding="utf-8")


def run_selftest(repo_root: Path) -> int:
    t0 = time.perf_counter()

    # Check required in-tree /valinor/ files first; fail cleanly if repo_root is invalid.
    valinor_files = [rel for rel in INSPECTED_FILES if rel.startswith("valinor/")]
    sibling_files = [rel for rel in INSPECTED_FILES if not rel.startswith("valinor/")]
    missing_valinor = [rel for rel in valinor_files if not (repo_root / rel).is_file()]
    if missing_valinor:
        for rel in missing_valinor:
            print(f"[SELFTEST FAIL] Missing required valinor file: {rel}")
        print(f"ECOSYSTEM_SYNC_SELFTEST FAIL (missing {len(missing_valinor)} required file(s))")
        return 1

    missing_siblings = [rel for rel in sibling_files if not (repo_root / rel).is_file()]
    standalone_mode = len(missing_siblings) > 0

    def make_sandbox(base: Path, name: str) -> Path:
        dst = base / name
        for rel in valinor_files:
            src_f = repo_root / rel
            dst_f = dst / rel
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)
        if standalone_mode:
            _synthesize_standalone_monorepo_siblings(repo_root, dst)
        else:
            for rel in sibling_files:
                src_f = repo_root / rel
                dst_f = dst / rel
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, dst_f)
        return dst

    results: List[Tuple[str, bool, str]] = []
    with tempfile.TemporaryDirectory(prefix="valinor_ecosync_selftest_") as tmp:
        tmp_path = Path(tmp)

        # Case 0: Clean repo copy must PASS (exit 0)
        sb_clean = make_sandbox(tmp_path, "clean")
        ok0, sums0 = run_all_checks(sb_clean)
        results.append(("clean_repo_passes", ok0, "expected PASS" if ok0 else f"unexpected errors: {[f.message for s in sums0 for f in s.findings]}"))

        # Case 1: Inject unknown --bogus-launcher-flag in valinor_append_native_launch_args -> MUST FAIL
        sb_cli = make_sandbox(tmp_path, "drift_cli_flag")
        lnc_p = sb_cli / "tools/valinor-launcher/launcher-core.cpp"
        txt = lnc_p.read_text(encoding="utf-8")
        anchor = 'args.push_back("--no-graphs");'
        assert anchor in txt, "selftest anchor missing: --no-graphs"
        lnc_p.write_text(txt.replace(anchor, anchor + '\n        args.push_back("--bogus-launcher-flag");', 1), encoding="utf-8")
        ok1, sums1 = run_all_checks(sb_cli)
        msgs1 = [f.message for s in sums1 for f in s.findings]
        caught1 = (not ok1) and any("--bogus-launcher-flag" in m for m in msgs1)
        results.append(("inject_bogus_cli_flag", caught1, msgs1[0] if msgs1 else "MISSED"))

        # Case 2: Inject CLI arity mismatch (--no-graphs given a value) -> MUST FAIL
        sb_arity = make_sandbox(tmp_path, "drift_cli_arity")
        lnc_p2 = sb_arity / "tools/valinor-launcher/launcher-core.cpp"
        txt2 = lnc_p2.read_text(encoding="utf-8")
        lnc_p2.write_text(txt2.replace(anchor, anchor + '\n        args.push_back("1");', 1), encoding="utf-8")
        ok2, sums2 = run_all_checks(sb_arity)
        msgs2 = [f.message for s in sums2 for f in s.findings]
        caught2 = (not ok2) and any("arity mismatch" in m and "--no-graphs" in m for m in msgs2)
        results.append(("inject_cli_arity_mismatch", caught2, msgs2[0] if msgs2 else "MISSED"))

        # Case 3: Remove Tier-A quant ID 48 (IQ4_KS) from gguf-scanner.cpp -> MUST FAIL
        sb_q = make_sandbox(tmp_path, "drift_quant")
        sc_p = sb_q / "tools/valinor-launcher/gguf-scanner.cpp"
        qtxt = sc_p.read_text(encoding="utf-8")
        q_anchor = "case 48: // IQ4_KS"
        assert q_anchor in qtxt, "selftest anchor missing: case 48: // IQ4_KS"
        sc_p.write_text(qtxt.replace(q_anchor, "// removed case 48", 1), encoding="utf-8")
        ok3, sums3 = run_all_checks(sb_q)
        msgs3 = [f.message for s in sums3 for f in s.findings]
        caught3 = (not ok3) and any("IQ4_KS" in m and "48" in m for m in msgs3)
        results.append(("inject_missing_tier_a_quant", caught3, msgs3[0] if msgs3 else "MISSED"))

        # Case 4: Remove runnable architecture "qwen3" from valinor_is_native_supported_arch -> MUST FAIL
        sb_arch = make_sandbox(tmp_path, "drift_arch")
        lnc_p4 = sb_arch / "tools/valinor-launcher/launcher-core.cpp"
        atxt = lnc_p4.read_text(encoding="utf-8")
        a_anchor = 'a == "qwen3" ||'
        assert a_anchor in atxt, "selftest anchor missing: qwen3"
        lnc_p4.write_text(atxt.replace(a_anchor, "", 1), encoding="utf-8")
        ok4, sums4 = run_all_checks(sb_arch)
        msgs4 = [f.message for s in sums4 for f in s.findings]
        caught4 = (not ok4) and any("qwen3" in m for m in msgs4)
        results.append(("inject_missing_native_arch", caught4, msgs4[0] if msgs4 else "MISSED"))

        # Case 5: Rename JSON key "prefill_tps" in MonitorStore::record_to_json_locked() -> MUST FAIL
        sb_json = make_sandbox(tmp_path, "drift_telemetry_json")
        mon_p = sb_json / "valinor/server/src/monitor_store.cpp"
        mtxt = mon_p.read_text(encoding="utf-8")
        j_anchor = '{"prefill_tps",      (r.has_prompt_timing'
        assert j_anchor in mtxt, "selftest anchor missing: record_to_json_locked prefill_tps"
        mon_p.write_text(mtxt.replace(j_anchor, '{"prefill_speed_renamed", (r.has_prompt_timing', 1), encoding="utf-8")
        ok5, sums5 = run_all_checks(sb_json)
        msgs5 = [f.message for s in sums5 for f in s.findings]
        caught5 = (not ok5) and any("prefill_tps" in m for m in msgs5)
        results.append(("inject_renamed_telemetry_key", caught5, msgs5[0] if msgs5 else "MISSED"))

        # Case 6: Rename dry-run key "planned_total_vram_mib" in autopilot.cpp -> MUST FAIL
        sb_dry = make_sandbox(tmp_path, "drift_dryrun_json")
        au_p = sb_dry / "valinor/core/src/autopilot.cpp"
        autxt = au_p.read_text(encoding="utf-8")
        d_anchor = 'j["planned_total_vram_mib"]'
        assert d_anchor in autxt, "selftest anchor missing: planned_total_vram_mib"
        au_p.write_text(autxt.replace(d_anchor, 'j["planned_vram_renamed"]', 1), encoding="utf-8")
        ok6, sums6 = run_all_checks(sb_dry)
        msgs6 = [f.message for s in sums6 for f in s.findings]
        caught6 = (not ok6) and any("planned_total_vram_mib" in m for m in msgs6)
        results.append(("inject_renamed_dryrun_key", caught6, msgs6[0] if msgs6 else "MISSED"))

        # Case 7 (CAT4-04): Inject bogus /dev/reconfigure key in trigger_hot_reload()[valinor-native] -> MUST FAIL
        sb_hr = make_sandbox(tmp_path, "drift_reconf_key")
        lnc_p7 = sb_hr / "tools/valinor-launcher/launcher-core.cpp"
        htxt = lnc_p7.read_text(encoding="utf-8")
        hr_anchor = 'payload["reset_metrics"]      = false;'
        assert hr_anchor in htxt, "selftest anchor missing: reset_metrics in trigger_hot_reload"
        lnc_p7.write_text(htxt.replace(hr_anchor, hr_anchor + '\n            payload["bogus_native_reconf_key"] = true;', 1), encoding="utf-8")
        ok7, sums7 = run_all_checks(sb_hr)
        msgs7 = [f.message for s in sums7 for f in s.findings]
        caught7 = (not ok7) and any("bogus_native_reconf_key" in m for m in msgs7)
        results.append(("inject_bogus_reconfigure_key", caught7, msgs7[0] if msgs7 else "MISSED"))

        # Case 8 (CAT4-R2-03): Inject bogus flag in extra_args `tok ==` whitelist inside
        # valinor_append_native_launch_args() -> MUST FAIL!
        sb_ex = make_sandbox(tmp_path, "drift_extra_args")
        lnc_p8 = sb_ex / "tools/valinor-launcher/launcher-core.cpp"
        etxt = lnc_p8.read_text(encoding="utf-8")
        ex_anchor = 'tok == "--no-graphs"'
        assert ex_anchor in etxt, "selftest anchor missing: tok == --no-graphs"
        lnc_p8.write_text(etxt.replace(ex_anchor, ex_anchor + ' || tok == "--bogus-extra-flag"', 1), encoding="utf-8")
        ok8, sums8 = run_all_checks(sb_ex)
        msgs8 = [f.message for s in sums8 for f in s.findings]
        caught8 = (not ok8) and any("--bogus-extra-flag" in m for m in msgs8)
        results.append(("inject_bogus_extra_args_flag", caught8, msgs8[0] if msgs8 else "MISSED"))

    elapsed = time.perf_counter() - t0
    all_passed = all(ok for _, ok, _ in results)
    for name, ok, detail in results:
        tag = "PASS" if ok else "FAIL"
        print(f"[SELFTEST {tag}] {name}: {detail}")
    print(f"ECOSYSTEM_SYNC_SELFTEST {'PASS' if all_passed else 'FAIL'} ({sum(1 for _, ok, _ in results if ok)}/{len(results)} cases, {elapsed:.3f}s)")
    return 0 if all_passed else 1


def main() -> int:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Valinor Cross-Component Ecosystem Sync Gate")
    parser.add_argument("--repo-root", type=Path, default=default_root, help="Path to repository/worktree root")
    parser.add_argument("--selftest", action="store_true", help="Run isolated negative drift-injection self-tests")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    if args.selftest:
        return run_selftest(repo_root)

    t0 = time.perf_counter()
    all_ok, summaries = run_all_checks(repo_root)
    elapsed = time.perf_counter() - t0

    if args.json:
        payload = {
            "passed": all_ok,
            "elapsed_s": round(elapsed, 4),
            "checks": [
                {
                    "name": s.name,
                    "passed": s.passed,
                    "stats": s.stats,
                    "findings": [
                        {"severity": f.severity, "location": f.location, "message": f.message}
                        for f in s.findings
                    ],
                }
                for s in summaries
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0 if all_ok else 1

    for s in summaries:
        tag = "PASS" if s.passed else "FAIL"
        stat_str = ", ".join(f"{k}={v}" for k, v in s.stats.items())
        print(f"[{tag}] {s.name} ({stat_str})")
        for f in s.findings:
            print(f"  {f.severity} {f.location}: {f.message}")

    print(f"ECOSYSTEM_SYNC {'PASS' if all_ok else 'FAIL'} ({elapsed:.3f}s)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
