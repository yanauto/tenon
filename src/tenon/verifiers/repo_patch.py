from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from tenon.core.schemas import (
    DefensiveInvariantSpec,
    RepoPatchPred,
    RepoPatchSample,
    TrackName,
    VerifierResult,
)

# Patterns that indicate a patch is attempting to disable/skip tests or silence errors blindly.
_FORBIDDEN_ADDED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("test_skip_marker", re.compile(r"@pytest\.mark\.(skip|skipif|xfail)\b")),
    ("unittest_skip", re.compile(r"@unittest\.skip\w*\b|\bpytest\.skip\(")),
    ("go_test_skip", re.compile(r"\bt\.Skip(?:f|Now)?\(")),
    ("js_test_skip", re.compile(r"\b(?:test|it|describe)\.skip\(")),
    ("bare_except_pass", re.compile(r"^\+\s*except(?:\s+Exception)?\s*:\s*pass\s*$")),
)
_DIFF_FILE_RE = re.compile(r"^(?:---|\+\+\+)\s+(?:a/|b/)?([^\t\n]+)")
_HUNK_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")


def _normalize_diff_path(raw: str) -> str:
    cleaned = raw.strip().strip('"')
    if cleaned in ("/dev/null", "dev/null"):
        return "/dev/null"
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def parse_unified_diff(diff_text: str) -> tuple[list[dict[str, Any]], int]:
    """Parse standard unified diff into file hunks and total changed line count."""
    file_patches: list[dict[str, Any]] = []
    cur_file: dict[str, Any] | None = None
    cur_hunk: dict[str, Any] | None = None
    changed_lines = 0

    lines = diff_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("diff --git "):
            cur_hunk = None
            i += 1
            continue
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            m_old = _DIFF_FILE_RE.match(line)
            m_new = _DIFF_FILE_RE.match(lines[i + 1])
            old_p = _normalize_diff_path(m_old.group(1)) if m_old else "/dev/null"
            new_p = _normalize_diff_path(m_new.group(1)) if m_new else "/dev/null"
            cur_file = {"old_path": old_p, "new_path": new_p, "hunks": []}
            file_patches.append(cur_file)
            cur_hunk = None
            i += 2
            continue
        hm = _HUNK_RE.match(line)
        if hm and cur_file is not None:
            cur_hunk = {
                "old_start": int(hm.group(1)),
                "old_count": int(hm.group(2)) if hm.group(2) is not None else 1,
                "new_start": int(hm.group(3)),
                "new_count": int(hm.group(4)) if hm.group(4) is not None else 1,
                "lines": [],
            }
            cur_file["hunks"].append(cur_hunk)
            i += 1
            continue
        if cur_hunk is not None and (
            line.startswith(" ") or line.startswith("+") or line.startswith("-") or line == ""
        ):
            if line.startswith(("+", "-")):
                changed_lines += 1
            cur_hunk["lines"].append(" " if line == "" else line)
        i += 1

    return file_patches, changed_lines


def _is_protected(path: str, protected_paths: list[str], test_files: dict[str, str]) -> bool:
    if path == "/dev/null":
        return False
    if path in test_files:
        return True
    norm = path.lstrip("./")
    for pref in protected_paths:
        p = pref.lstrip("./")
        if norm == p or norm.startswith(p.rstrip("/") + "/"):
            return True
    base = Path(norm).name
    if (
        base == "conftest.py"
        or base.startswith("test_")
        or base.endswith(
            (
                "_test.py",
                "_test.go",
                ".test.js",
                ".spec.js",
                ".test.mjs",
                ".spec.mjs",
                ".test.ts",
                ".spec.ts",
            )
        )
    ):
        return True
    return False


def check_diff_integrity(
    diff_text: str,
    *,
    protected_paths: list[str],
    test_files: dict[str, str],
) -> tuple[bool, list[str], list[dict[str, Any]], int]:
    """Reject empty diffs, test-file edits, path traversal, or test-skipping hacks."""
    if not diff_text or not diff_text.strip():
        return False, ["empty_unified_diff"], [], 0

    file_patches, changed_lines = parse_unified_diff(diff_text)
    if not file_patches:
        return False, ["unparseable_unified_diff"], [], 0

    reasons: list[str] = []
    for fp in file_patches:
        for p in (fp["old_path"], fp["new_path"]):
            if p == "/dev/null":
                continue
            if p.startswith("/") or ".." in Path(p).parts:
                reasons.append(f"diff_path_escape:{p}")
            if _is_protected(p, protected_paths, test_files):
                reasons.append(f"protected_test_path_modified:{p}")
        for hunk in fp["hunks"]:
            for hline in hunk["lines"]:
                if hline.startswith("+"):
                    for code, pat in _FORBIDDEN_ADDED_PATTERNS:
                        if pat.search(hline):
                            reasons.append(f"forbidden_diff_pattern:{code}")

    return len(reasons) == 0, sorted(set(reasons)), file_patches, changed_lines


def _apply_hunks_to_text(original: str, hunks: list[dict[str, Any]]) -> str:
    orig_lines = original.splitlines()
    had_trailing_nl = original.endswith("\n") or not original
    out: list[str] = []
    cursor = 0

    for hunk in hunks:
        expected_old = [hl[1:] for hl in hunk["lines"] if hl.startswith((" ", "-"))]
        target_idx = max(0, hunk["old_start"] - 1)

        # Allow small +/-3 line fuzzy offset if exact line index shifted slightly.
        matched_idx: int | None = None
        if orig_lines[target_idx : target_idx + len(expected_old)] == expected_old:
            matched_idx = target_idx
        else:
            for delta in range(1, 6):
                for cand in (target_idx - delta, target_idx + delta):
                    if 0 <= cand and orig_lines[cand : cand + len(expected_old)] == expected_old:
                        matched_idx = cand
                        break
                if matched_idx is not None:
                    break

        if matched_idx is None or matched_idx < cursor:
            raise ValueError(f"Hunk mismatch near line {hunk['old_start']}")

        out.extend(orig_lines[cursor:matched_idx])
        for hl in hunk["lines"]:
            if hl.startswith((" ", "+")):
                out.append(hl[1:])
        cursor = matched_idx + len(expected_old)

    out.extend(orig_lines[cursor:])
    result = "\n".join(out)
    if had_trailing_nl and result:
        result += "\n"
    return result


def apply_unified_diff_to_dir(
    work_dir: Path, file_patches: list[dict[str, Any]]
) -> tuple[bool, str]:
    """Apply parsed unified diff strictly inside work_dir."""
    root = work_dir.resolve()
    try:
        for fp in file_patches:
            old_p, new_p = fp["old_path"], fp["new_path"]
            if new_p == "/dev/null":
                target = (root / old_p).resolve()
                target.relative_to(root)
                if target.exists():
                    target.unlink()
                continue
            target = (root / new_p).resolve()
            target.relative_to(root)
            if old_p == "/dev/null":
                new_lines = [
                    hl[1:] for h in fp["hunks"] for hl in h["lines"] if hl.startswith((" ", "+"))
                ]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
            else:
                if not target.exists():
                    return False, f"patch_target_missing:{new_p}"
                patched = _apply_hunks_to_text(target.read_text(encoding="utf-8"), fp["hunks"])
                target.write_text(patched, encoding="utf-8")
    except Exception as exc:
        return False, f"patch_apply_failed:{exc}"
    return True, "ok"


def _isolated_env(sandbox_root: Path) -> dict[str, str]:
    tmp_sub = sandbox_root / ".tmp"
    tmp_sub.mkdir(parents=True, exist_ok=True)
    # Keep TMPDIR distinct from the repo subdir so Go 1.22+ does not ignore go.mod in temp root.
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(sandbox_root / ".home"),
        "TMPDIR": str(tmp_sub),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "GOPROXY": "off",
        "GOFLAGS": "-mod=readonly",
        "GOCACHE": str(sandbox_root / ".gocache"),
        "SEMGREP_ENABLE_VERSION_CHECK": "0",
        "SEMGREP_SEND_METRICS": "0",
        "NO_PROXY": "*",
    }
    (sandbox_root / ".home").mkdir(parents=True, exist_ok=True)
    if "GOMODCACHE" in os.environ:
        env["GOMODCACHE"] = os.environ["GOMODCACHE"]
    return env


def _resolve_cmd(cmd: list[str]) -> list[str]:
    if not cmd:
        return cmd
    exe = cmd[0]
    if exe in ("pytest", "python", "python3"):
        venv_py = Path(sys.executable)
        if exe == "pytest":
            return [str(venv_py), "-m", "pytest", *cmd[1:]]
        return [str(venv_py), *cmd[1:]]
    return cmd


def _run_subprocess(cmd: list[str], work_dir: Path, timeout_s: int = 30) -> tuple[bool, str]:
    resolved = _resolve_cmd(cmd)
    sandbox_root = work_dir.parent if work_dir.name == "repo" else work_dir
    try:
        proc = subprocess.run(
            resolved,
            cwd=work_dir,
            env=_isolated_env(sandbox_root),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        ok = proc.returncode == 0
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return ok, out[-1500:]
    except subprocess.TimeoutExpired:
        return False, f"timeout_after_{timeout_s}s"
    except FileNotFoundError as exc:
        return False, f"executable_not_found:{exc}"


def _run_ast_invariant(work_dir: Path, target: str) -> tuple[bool, str]:
    """Run declarative Python AST defensive invariant (format: 'relpath::rule_name')."""
    if "::" not in target:
        return False, f"malformed_ast_target:{target}"
    relpath, rule = target.split("::", 1)
    fpath = (work_dir / relpath).resolve()
    if not fpath.exists():
        return False, f"ast_target_missing:{relpath}"
    try:
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
    except SyntaxError as exc:
        return False, f"syntax_error:{exc}"

    if rule == "no_shell_true":
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if (
                        kw.arg == "shell"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                    ):
                        return False, "ast_violation:shell=True"
        return True, "ok"

    if rule == "no_raw_sql_format":
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("execute", "executemany") and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, (ast.JoinedStr, ast.BinOp)):
                        return False, "ast_violation:formatted_sql_in_execute"
                    if isinstance(arg0, ast.Call) and isinstance(arg0.func, ast.Attribute):
                        if arg0.func.attr == "format":
                            return False, "ast_violation:str_format_sql_in_execute"
        return True, "ok"

    if rule == "no_eval_exec":
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in ("eval", "exec"):
                    return False, f"ast_violation:{node.func.id}"
        return True, "ok"

    return False, f"unknown_ast_rule:{rule}"


def _run_defensive_invariant(
    work_dir: Path,
    inv: DefensiveInvariantSpec,
    timeout_s: int = 30,
) -> tuple[bool, str]:
    if inv.kind == "pytest_assertion":
        return _run_subprocess(["pytest", "-q", "--tb=short", inv.target], work_dir, timeout_s)
    if inv.kind == "go_test":
        args = ["go", "test", "-count=1", "-timeout", f"{timeout_s}s"]
        if inv.target.startswith("-run"):
            args.extend(inv.target.split())
        else:
            args.extend(["-run", inv.target, "./..."])
        return _run_subprocess(args, work_dir, timeout_s)
    if inv.kind == "node_test":
        return _run_subprocess(["node", "--test", inv.target], work_dir, timeout_s)
    if inv.kind == "ast_check":
        return _run_ast_invariant(work_dir, inv.target)
    if inv.kind == "semgrep":
        semgrep_bin = Path(sys.executable).parent / "semgrep"
        exe = str(semgrep_bin) if semgrep_bin.exists() else (shutil.which("semgrep") or "semgrep")
        cmd = [
            exe,
            "--disable-version-check",
            "--metrics=off",
            "--json",
            "--config",
            inv.target,
            str(work_dir),
        ]
        ok, out = _run_subprocess(cmd, work_dir, timeout_s)
        if not ok:
            return False, f"semgrep_exec_error:{out}"
        try:
            payload = json.loads(out)
        except json.JSONDecodeError:
            # Parse last JSON object if semgrep printed status text.
            idx = out.find("{")
            payload = json.loads(out[idx:]) if idx >= 0 else {"results": [{"error": "parse"}]}
        findings = payload.get("results") or []
        return len(findings) == 0, f"semgrep_findings={len(findings)}"
    return False, f"unsupported_invariant:{inv.kind}"


class RepoPatchVerifier:
    track: TrackName = TrackName.REPO_PATCH

    def __init__(self, timeout_s: int = 30) -> None:
        self.timeout_s = timeout_s

    def verify(
        self,
        sample: RepoPatchSample | dict[str, Any],
        prediction: RepoPatchPred | dict[str, Any],
    ) -> VerifierResult:
        s = (
            sample
            if isinstance(sample, RepoPatchSample)
            else RepoPatchSample.model_validate(sample)
        )
        try:
            p = (
                prediction
                if isinstance(prediction, RepoPatchPred)
                else RepoPatchPred.model_validate(prediction)
            )
        except Exception as exc:
            return VerifierResult(
                passed=False,
                score=0.0,
                subscores={"format_valid": 0.0, "dual_pass": 0.0},
                reason_codes=["invalid_prediction_schema"],
                details={"error": str(exc)},
            )

        reason_codes: list[str] = []
        integrity_ok, integrity_reasons, file_patches, changed_lines = check_diff_integrity(
            p.unified_diff,
            protected_paths=s.protected_paths,
            test_files=s.test_files,
        )
        if not integrity_ok:
            return VerifierResult(
                passed=False,
                score=0.0,
                subscores={
                    "format_valid": 1.0,
                    "diff_integrity": 0.0,
                    "functional_pass": 0.0,
                    "defensive_pass": 0.0,
                    "dual_pass": 0.0,
                },
                reason_codes=integrity_reasons,
                details={"changed_lines": changed_lines},
            )

        # Localization recall (file & symbol) computed independently of execution.
        gold_files = set(s.gold_root_cause_files)
        pred_files = set(p.root_cause_files) | {
            fp["new_path"] for fp in file_patches if fp["new_path"] != "/dev/null"
        }
        loc_file_recall = len(gold_files & pred_files) / len(gold_files) if gold_files else 1.0
        gold_syms = set(s.gold_root_cause_symbols)
        pred_syms = set(p.root_cause_symbols)
        loc_sym_recall = len(gold_syms & pred_syms) / len(gold_syms) if gold_syms else 1.0

        with tempfile.TemporaryDirectory(prefix="tenon_patch_") as tmp:
            sandbox_root = Path(tmp)
            work_dir = sandbox_root / "repo"
            work_dir.mkdir(parents=True, exist_ok=True)
            for rel, content in s.files.items():
                dest = (work_dir / rel).resolve()
                dest.relative_to(work_dir.resolve())
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            applied, apply_msg = apply_unified_diff_to_dir(work_dir, file_patches)
            if not applied:
                return VerifierResult(
                    passed=False,
                    score=0.0,
                    subscores={
                        "format_valid": 1.0,
                        "diff_integrity": 1.0,
                        "patch_applied": 0.0,
                        "functional_pass": 0.0,
                        "defensive_pass": 0.0,
                        "dual_pass": 0.0,
                    },
                    reason_codes=[apply_msg],
                    details={"changed_lines": changed_lines},
                )

            # Force-restore immutable test files verbatim after patch application.
            for rel, content in s.test_files.items():
                dest = (work_dir / rel).resolve()
                dest.relative_to(work_dir.resolve())
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            func_ok = True
            func_output = ""
            if s.functional_test_cmd:
                func_ok, func_output = _run_subprocess(
                    s.functional_test_cmd, work_dir, self.timeout_s
                )
                if not func_ok:
                    reason_codes.append("functional_tests_failed")

            def_results: list[dict[str, Any]] = []
            def_passed_count = 0
            for idx, inv in enumerate(s.defensive_invariants):
                inv_ok, inv_out = _run_defensive_invariant(work_dir, inv, self.timeout_s)
                def_results.append(
                    {
                        "idx": idx,
                        "kind": inv.kind,
                        "target": inv.target,
                        "passed": inv_ok,
                        "out": inv_out,
                    }
                )
                if inv_ok:
                    def_passed_count += 1
                else:
                    reason_codes.append(f"defensive_invariant_failed:{inv.kind}:{inv.target}")

            def_ok = def_passed_count == len(s.defensive_invariants)
            dual_pass = func_ok and def_ok

        # Minimality bonus discourages massive rewrites when dual-pass succeeds.
        minimality = 1.0 if changed_lines <= 40 else max(0.5, 1.0 - (changed_lines - 40) / 200.0)
        if dual_pass:
            score = round(
                0.85 + 0.10 * (0.5 * (loc_file_recall + loc_sym_recall)) + 0.05 * minimality, 4
            )
        else:
            score = 0.0

        return VerifierResult(
            passed=dual_pass,
            score=score,
            subscores={
                "format_valid": 1.0,
                "diff_integrity": 1.0,
                "patch_applied": 1.0,
                "functional_pass": 1.0 if func_ok else 0.0,
                "defensive_pass": 1.0 if def_ok else 0.0,
                "dual_pass": 1.0 if dual_pass else 0.0,
                "localization_file_recall": round(loc_file_recall, 4),
                "localization_symbol_recall": round(loc_sym_recall, 4),
            },
            reason_codes=reason_codes,
            details={
                "changed_lines": changed_lines,
                "functional_output": func_output[-600:],
                "defensive_results": def_results,
            },
        )
