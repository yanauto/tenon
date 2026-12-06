from __future__ import annotations

import ast
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from tenon.core.schemas import (
    CallChainNode,
    CodeSpan,
    RepoPatchPred,
    SastTriagePred,
    SemgrepRulePred,
    VexReachabilityPred,
)
from tenon.verifiers.repo_patch import apply_unified_diff_to_dir, check_diff_integrity
from tenon.verifiers.semgrep_rules import _semgrep_env, _semgrep_exe

_FILE_BLOCK_HEADER_RE = re.compile(r"^--- FILE: (.+?) ---$", re.MULTILINE)
_NUMBERED_LINE_RE = re.compile(r"^\d+:\s?(.*)$")


class StaticCheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    check_name: str
    errors: list[str] = Field(default_factory=list)
    feedback_prompt: str | None = None


def extract_input_files_from_messages(messages: list[dict[str, object]]) -> dict[str, str]:
    """Recover prompt-provided `--- FILE: <path> ---` snapshots if input_files was not passed."""
    files: dict[str, str] = {}
    for msg in messages:
        content = str(msg.get("content") or "")
        matches = list(_FILE_BLOCK_HEADER_RE.finditer(content))
        if not matches:
            continue
        for idx, match in enumerate(matches):
            path = match.group(1).strip()
            start = match.end() + 1
            end = matches[idx + 1].start() if (idx + 1) < len(matches) else len(content)
            body = content[start:end]
            for stop_tag in ("</untrusted_codebase>", "<task_instructions>"):
                cut = body.find(stop_tag)
                if cut >= 0:
                    body = body[:cut]
            lines = []
            for raw_ln in body.strip("\n").splitlines():
                m_ln = _NUMBERED_LINE_RE.match(raw_ln)
                lines.append(m_ln.group(1) if m_ln else raw_ln)
            files[path] = "\n".join(lines)
    return files


def _resolve_input_file(
    rel_path: str, input_files: dict[str, str]
) -> tuple[str | None, str | None]:
    if rel_path in input_files:
        return rel_path, input_files[rel_path]
    matches = [k for k in input_files if k.endswith("/" + rel_path) or k == rel_path]
    if len(matches) == 1:
        return matches[0], input_files[matches[0]]
    return None, None


_MAX_QUOTED_LINE_CHARS = 240
_MAX_WINDOW_PREVIEW_CHARS = 1200


def _format_bounded_window(lines: list[str], start_idx: int, end_idx: int) -> str:
    """Format a bounded numbered line preview so minified 50k-char lines never overflow context."""
    parts: list[str] = []
    total = 0
    for idx in range(start_idx, end_idx):
        raw_line = lines[idx]
        if len(raw_line) > _MAX_QUOTED_LINE_CHARS:
            raw_line = raw_line[:_MAX_QUOTED_LINE_CHARS] + "... [truncated]"
        entry = f"  {idx + 1}: {raw_line}"
        if total + len(entry) > _MAX_WINDOW_PREVIEW_CHARS and parts:
            parts.append("  ... [additional lines truncated]")
            break
        parts.append(entry)
        total += len(entry) + 1
    return "\n".join(parts)


def _ground_span_static(span: CodeSpan, input_files: dict[str, str]) -> str | None:
    resolved_path, content = _resolve_input_file(span.file, input_files)
    if content is None or resolved_path is None:
        avail = ", ".join(sorted(input_files)[:8])
        return f"File '{span.file}' is not in the input snapshot (available: {avail})."
    lines = content.splitlines()
    if not lines:
        return f"File '{resolved_path}' is empty."
    if span.start_line < 1 or span.end_line > len(lines):
        return (
            f"Line range {span.start_line}-{span.end_line} is out of bounds for "
            f"'{resolved_path}' (total lines: {len(lines)})."
        )
    win_start = max(0, span.start_line - 2)
    win_end = min(len(lines), span.end_line + 1)
    window_text = "\n".join(lines[win_start:win_end])
    numbered = _format_bounded_window(lines, win_start, win_end)
    if span.symbol and span.symbol.strip() and span.symbol.strip() not in window_text:
        return (
            f"Symbol '{span.symbol.strip()}' does not appear verbatim near "
            f"{resolved_path}:{span.start_line}-{span.end_line}. Actual lines:\n{numbered}"
        )
    if span.snippet and span.snippet.strip() and span.snippet.strip() not in window_text:
        return (
            f"Snippet does not appear verbatim near "
            f"{resolved_path}:{span.start_line}-{span.end_line}. Actual lines:\n{numbered}"
        )
    return None


def check_sast_triage_grounding(
    pred: SastTriagePred,
    input_files: dict[str, str] | None,
) -> StaticCheckResult:
    """Zero-oracle-peeking static check verifying SAST spans exist verbatim in prompt files."""
    if not input_files:
        return StaticCheckResult(passed=True, check_name="sast_grounding")

    cited = [sp for sp in (pred.source_span, pred.sink_span, pred.sanitizer_span) if sp is not None]
    errors: list[str] = []
    if not cited:
        errors.append(
            "At least one non-null grounded CodeSpan is mandatory for every verdict (including "
            "FP). Cite the alerted line or mitigating check in sink_span or sanitizer_span."
        )
    else:
        for sp in cited:
            err = _ground_span_static(sp, input_files)
            if err is not None:
                errors.append(err)

    if not errors:
        return StaticCheckResult(passed=True, check_name="sast_grounding")
    feedback = (
        "Your JSON verdict failed static grounding against the input source files:\n- "
        + "\n- ".join(errors)
        + "\nFix ONLY the cited file/line/symbol/snippet so every cited span appears verbatim in "
        "the provided snapshot (or set symbol/snippet to null). Emit ONLY the corrected JSON."
    )
    return StaticCheckResult(
        passed=False,
        check_name="sast_grounding",
        errors=errors,
        feedback_prompt=feedback,
    )


def _ground_call_node_static(node: CallChainNode, input_files: dict[str, str]) -> str | None:
    resolved_path, content = _resolve_input_file(node.file, input_files)
    if content is None or resolved_path is None:
        avail = ", ".join(sorted(input_files)[:8])
        return f"call_chain file '{node.file}' is not in the input snapshot (available: {avail})."
    lines = content.splitlines()
    if node.line < 1 or node.line > len(lines):
        return (
            f"call_chain line {node.line} is out of bounds for '{resolved_path}' "
            f"(total lines: {len(lines)})."
        )
    start = max(0, node.line - 3)
    end = min(len(lines), node.line + 2)
    window = "\n".join(lines[start:end])
    sym = node.symbol.strip()
    short_sym = sym.split(".")[-1].split("::")[-1]
    if sym not in window and short_sym not in window:
        numbered = _format_bounded_window(lines, start, end)
        return (
            f"call_chain symbol '{sym}' does not appear verbatim near "
            f"{resolved_path}:{node.line}. Actual lines:\n{numbered}"
        )
    return None


def check_vex_reachability_grounding(
    pred: VexReachabilityPred,
    input_files: dict[str, str] | None,
) -> StaticCheckResult:
    """Zero-oracle-peeking static check verifying VEX call_chain nodes against input files."""
    if not input_files:
        return StaticCheckResult(passed=True, check_name="vex_grounding")

    errors: list[str] = []
    if pred.exploitable and not pred.call_chain:
        errors.append(
            "When category is 'vulnerable' (exploitable=true), call_chain must contain at least "
            "one grounded {file, line, symbol} node present in the input repository snapshot."
        )
    for node in pred.call_chain:
        err = _ground_call_node_static(node, input_files)
        if err is not None:
            errors.append(err)

    if not errors:
        return StaticCheckResult(passed=True, check_name="vex_grounding")
    feedback = (
        "Your VEX JSON failed static grounding against the input repository snapshot:\n- "
        + "\n- ".join(errors)
        + "\nFix the call_chain file/line/symbol entries so every symbol appears verbatim at "
        "file:line in the provided snapshot. Emit ONLY the corrected JSON."
    )
    return StaticCheckResult(
        passed=False,
        check_name="vex_grounding",
        errors=errors,
        feedback_prompt=feedback,
    )


def _check_file_language_syntax(file_path: Path, *, timeout_s: int = 10) -> str | None:
    suffix = file_path.suffix.lower()
    if suffix == ".py":
        src = file_path.read_text(encoding="utf-8", errors="replace")
        try:
            ast.parse(src, filename=file_path.name)
            compile(src, file_path.name, "exec")
        except SyntaxError as exc:
            return f"Python syntax error in {file_path.name}:{exc.lineno}: {exc.msg}"
        return None

    if suffix == ".go":
        gofmt = shutil.which("gofmt")
        if gofmt:
            try:
                proc = subprocess.run(
                    [gofmt, "-e", str(file_path)],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return f"Go syntax check timed out after {timeout_s}s on {file_path.name}"
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout).strip()[:500]
                return f"Go syntax error in {file_path.name}: {err}"
        return None

    if suffix in (".js", ".mjs", ".cjs"):
        node = shutil.which("node")
        if node:
            try:
                proc = subprocess.run(
                    [node, "--check", str(file_path)],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return f"JavaScript syntax check timed out after {timeout_s}s on {file_path.name}"
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout).strip()[:500]
                return f"JavaScript syntax error in {file_path.name}: {err}"
        return None

    return None


def check_repo_patch_static(
    pred: RepoPatchPred,
    input_files: dict[str, str] | None,
    *,
    timeout_s: int = 15,
) -> StaticCheckResult:
    """Zero-oracle-peeking static apply + syntax check strictly on prompt input_files."""
    ok_int, int_reasons, file_patches, _ = check_diff_integrity(
        pred.unified_diff,
        protected_paths=["tests/", "test/"],
        test_files={},
    )
    if not ok_int:
        feedback = (
            "Your unified_diff failed static diff integrity checks:\n- "
            + "\n- ".join(int_reasons)
            + "\nProvide a valid unified diff modifying only non-test source files without "
            "empty exception handlers. Emit ONLY the corrected JSON."
        )
        return StaticCheckResult(
            passed=False,
            check_name="repo_patch_static",
            errors=int_reasons,
            feedback_prompt=feedback,
        )

    if not input_files:
        return StaticCheckResult(passed=True, check_name="repo_patch_static")

    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="tenon_h3_patch_") as tmp:
        work_dir = Path(tmp)
        for rel, content in input_files.items():
            dst = work_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")

        applied, apply_msg = apply_unified_diff_to_dir(work_dir, file_patches)
        if not applied:
            errors.append(apply_msg)
        else:
            for fp in file_patches:
                new_p = fp["new_path"]
                if new_p == "/dev/null":
                    continue
                target = work_dir / new_p
                if target.is_file():
                    syn_err = _check_file_language_syntax(target, timeout_s=timeout_s)
                    if syn_err is not None:
                        errors.append(syn_err)

    if not errors:
        return StaticCheckResult(passed=True, check_name="repo_patch_static")
    feedback = (
        "Your unified_diff failed static patch-apply or language syntax checks against the "
        "input files:\n- "
        + "\n- ".join(errors)
        + "\nFix the diff hunks and syntax errors (do NOT modify test files). "
        "Emit ONLY the corrected JSON."
    )
    return StaticCheckResult(
        passed=False,
        check_name="repo_patch_static",
        errors=errors,
        feedback_prompt=feedback,
    )


def check_semgrep_rule_syntax(
    pred: SemgrepRulePred,
    *,
    timeout_s: int = 20,
) -> StaticCheckResult:
    """Zero-oracle-peeking offline `semgrep --validate` syntax check on candidate YAML only."""
    try:
        parsed = yaml.safe_load(pred.rule_yaml)
    except yaml.YAMLError as exc:
        err = f"YAML parse error: {exc}"
        return StaticCheckResult(
            passed=False,
            check_name="semgrep_validate",
            errors=[err],
            feedback_prompt=(
                f"Your rule_yaml failed YAML parsing:\n{err}\n"
                "Fix the YAML syntax and emit ONLY the corrected JSON."
            ),
        )
    if (
        not isinstance(parsed, dict)
        or not isinstance(parsed.get("rules"), list)
        or not parsed["rules"]
    ):
        err = "rule_yaml must define a top-level non-empty 'rules:' list."
        return StaticCheckResult(
            passed=False,
            check_name="semgrep_validate",
            errors=[err],
            feedback_prompt=(
                f"Your rule_yaml failed schema validation: {err}\n"
                "Provide a valid Semgrep YAML rule and emit ONLY the corrected JSON."
            ),
        )

    exe = _semgrep_exe()
    if not (Path(exe).exists() or shutil.which(exe)):
        return StaticCheckResult(passed=True, check_name="semgrep_validate")

    with tempfile.TemporaryDirectory(prefix="tenon_h3_sg_") as tmp:
        work_dir = Path(tmp)
        rule_file = work_dir / "rule.yaml"
        rule_file.write_text(pred.rule_yaml, encoding="utf-8")
        env = _semgrep_env(work_dir)
        # semgrep 1.188+ requires SEMGREP_SEND_METRICS in {'on','off','auto'} (not '0').
        env["SEMGREP_SEND_METRICS"] = "off"
        try:
            proc = subprocess.run(
                [
                    exe,
                    "--disable-version-check",
                    "--metrics=off",
                    "--validate",
                    "--config",
                    str(rule_file),
                ],
                cwd=str(work_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            err = f"semgrep --validate timed out after {timeout_s}s."
            return StaticCheckResult(
                passed=False,
                check_name="semgrep_validate",
                errors=[err],
                feedback_prompt=(
                    f"{err} Simplify the rule syntax and emit ONLY the corrected JSON."
                ),
            )

    if proc.returncode == 0:
        return StaticCheckResult(passed=True, check_name="semgrep_validate")

    raw_detail = (proc.stderr or proc.stdout).strip()
    # Redact host temporary directory prefix so feedback stays portable and clean.
    detail = raw_detail.replace(str(work_dir), "<tmp>").replace(
        str(work_dir.resolve()), "<tmp>"
    )[-900:]
    return StaticCheckResult(
        passed=False,
        check_name="semgrep_validate",
        errors=[detail or f"semgrep --validate exited with rc={proc.returncode}"],
        feedback_prompt=(
            "Your rule_yaml failed offline `semgrep --validate` syntax/schema checking:\n"
            f"{detail}\n"
            "Fix ONLY the Semgrep rule syntax/schema errors and emit ONLY the corrected JSON."
        ),
    )


def run_static_self_check(
    pred_obj: BaseModel,
    *,
    input_files: dict[str, str] | None = None,
) -> StaticCheckResult:
    """Dispatch zero-oracle-peeking Harness v3 static self-checks by prediction model type."""
    if isinstance(pred_obj, SemgrepRulePred):
        return check_semgrep_rule_syntax(pred_obj)
    if isinstance(pred_obj, RepoPatchPred):
        return check_repo_patch_static(pred_obj, input_files)
    if isinstance(pred_obj, SastTriagePred):
        return check_sast_triage_grounding(pred_obj, input_files)
    if isinstance(pred_obj, VexReachabilityPred):
        return check_vex_reachability_grounding(pred_obj, input_files)
    return StaticCheckResult(passed=True, check_name="noop")
