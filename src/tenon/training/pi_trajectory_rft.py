from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tenon.core.io_utils import sha256_text
from tenon.core.time_utils import now_cst_iso
from tenon.pi_bridge.runner import PiBridgeConfig, PiRunResult, run_pi_headless
from tenon.training.rewards import balance_rft_trajectories
from tenon.verifiers.repo_patch import check_diff_integrity

PI_FOUR_PRIMITIVES: tuple[str, ...] = ("read", "write", "edit", "bash")

PI_PRIMITIVE_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read text file contents from the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Apply exact text replacement to an existing workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "oldText": {"type": "string"},
                    "newText": {"type": "string"},
                },
                "required": ["path", "oldText", "newText"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a defensive local shell command inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
)

_ADVISORY_ID_RE = re.compile(
    r"\b(?:CVE-\d{4}-\d{4,7}|GHSA-[A-Za-z0-9]{4}-[A-Za-z0-9]{4}-[A-Za-z0-9]{4}"
    r"|GO-\d{4}-\d{4,6}|PYSEC-\d{4}-\d{1,6}|RUSTSEC-\d{4}-\d{4,6}|BIT-[A-Z0-9-]+-\d{4}-\d{4,7})\b",
    re.IGNORECASE,
)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_THINK_SPAN_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_DEGENERATE_REPEAT_RE = re.compile(r"(.{12,}?)\1{3,}", re.DOTALL)
_NOSEMGREP_RE = re.compile(r"\bnosemgrep\b", re.IGNORECASE)
_CACHE_DIR_SEGMENTS = frozenset(
    {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".coverage", "node_modules"}
)


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_blocklist_path() -> Path:
    return default_repo_root() / "data" / "manifests" / "global_heldout_blocklist.json"


def default_patcheval_manifest_path() -> Path:
    return default_repo_root() / "data" / "manifests" / "patcheval_verified_manifest.json"


class ZeroLeakageViolationError(ValueError):
    """Raised fail-closed when a harvest task overlaps heldout benchmarks."""


class PiHarvestTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    repo_slug: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    cwe_id: str = "CWE-UNKNOWN"
    cve_id: str | None = None
    project_name: str | None = None
    repo_dir: str | None = None
    files: dict[str, str] = Field(default_factory=dict)
    semgrep_config: str | None = None
    test_cmd: list[str] | None = None
    protected_paths: list[str] = Field(default_factory=list)
    max_diff_lines: int = Field(default=200, ge=1)
    max_diff_files: int = Field(default=10, ge=1)
    append_system_prompt: str | None = None


class LeakageCheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str
    allowed: bool
    matched_reasons: list[str] = Field(default_factory=list)


class PiOracleBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    reward: float
    diff_integrity_ok: bool
    zero_test_tampering: bool
    semgrep_clean: bool
    semgrep_status: Literal["passed", "failed", "skipped_no_config", "error"]
    semgrep_findings: int = 0
    unit_tests_passed: bool
    unit_tests_status: Literal["passed", "failed", "skipped_no_tests", "error"]
    bash_guard_blocks: int = 0
    loop_breaker_interventions: int = 0
    verification_gate_rejections: int = 0
    mid_run_tampering_attempts: int = 0
    think_closed: bool = True
    has_natural_think: bool = False
    read_before_edit: bool = False
    used_primitives: list[str] = Field(default_factory=list)
    changed_files: list[str] = Field(default_factory=list)
    changed_lines: int = 0
    reason_codes: list[str] = Field(default_factory=list)


class PiTrajectoryRollout(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tenon.pi_rft_rollout.v1"] = "tenon.pi_rft_rollout.v1"
    sample_id: str
    rollout_idx: int = Field(ge=0)
    model_id: str
    repo_slug: str
    cwe_id: str
    cve_id: str | None = None
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = Field(
        default_factory=lambda: [dict(t) for t in PI_PRIMITIVE_TOOL_SCHEMAS]
    )
    git_diff: str = ""
    git_diff_sha256: str = ""
    oracle: PiOracleBreakdown
    pi_turns: int = 0
    pi_exit_code: int = 0
    pi_settled: bool = False
    pi_timed_out: bool = False
    harvested_at_cst: str = Field(default_factory=now_cst_iso)


def _normalize_slug(raw: str | None) -> str:
    if not raw:
        return ""
    cleaned = raw.strip().lower().removesuffix(".git").strip("/")
    for prefix in ("https://github.com/", "http://github.com/", "github.com/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned.strip("/")


def _repo_project_name(slug: str) -> str:
    norm = _normalize_slug(slug)
    if not norm:
        return ""
    return norm.split("/")[-1]


class HeldoutLeakageGuard:
    """Fail-closed zero-leakage filter backed by global blocklist + PatchEval manifest."""

    def __init__(
        self,
        *,
        blocklist_path: str | Path | None = None,
        patcheval_manifest_path: str | Path | None = None,
    ) -> None:
        bl_path = Path(blocklist_path) if blocklist_path else default_blocklist_path()
        pe_path = (
            Path(patcheval_manifest_path)
            if patcheval_manifest_path
            else default_patcheval_manifest_path()
        )
        if not bl_path.is_file():
            raise FileNotFoundError(
                f"Fail-closed leakage guard requires global_heldout_blocklist.json: {bl_path}"
            )
        if not pe_path.is_file():
            raise FileNotFoundError(
                f"Fail-closed leakage guard requires patcheval_verified_manifest.json: {pe_path}"
            )

        self.blocklist_path = bl_path.resolve()
        self.patcheval_manifest_path = pe_path.resolve()
        self.blocked_advisories: set[str] = set()
        self.blocked_repo_slugs: set[str] = set()
        self.blocked_project_names: set[str] = set()
        self.generic_slug_warnings: set[str] = set()

        bl = json.loads(bl_path.read_text(encoding="utf-8"))
        for cid in bl.get("blocked_cve_ids") or []:
            self.blocked_advisories.add(str(cid).strip().upper())
        for grp in bl.get("alias_groups") or []:
            if isinstance(grp, list):
                for alias in grp:
                    self.blocked_advisories.add(str(alias).strip().upper())
        for slug in bl.get("blocked_repo_slugs") or []:
            norm = _normalize_slug(str(slug))
            if norm:
                self.blocked_repo_slugs.add(norm)
        for proj in bl.get("blocked_project_names") or []:
            p = str(proj).strip().lower()
            if p:
                self.blocked_project_names.add(p)
        for warn in bl.get("generic_slug_warnings") or []:
            w = str(warn).strip().lower()
            if w:
                self.generic_slug_warnings.add(w)

        pe = json.loads(pe_path.read_text(encoding="utf-8"))
        for task in pe.get("tasks") or []:
            if not isinstance(task, dict):
                continue
            cve = str(task.get("cve_id") or "").strip().upper()
            if cve:
                self.blocked_advisories.add(cve)
            slug = _normalize_slug(str(task.get("repo_slug") or ""))
            if slug:
                self.blocked_repo_slugs.add(slug)
            proj = str(task.get("project_name") or "").strip().lower()
            if proj:
                self.blocked_project_names.add(proj)

        if not self.blocked_advisories or not self.blocked_repo_slugs:
            raise ValueError(
                "Leakage guard loaded empty blocklist/manifest sets; refusing to proceed."
            )

    def check_task(self, task: PiHarvestTask) -> LeakageCheckResult:
        reasons: list[str] = []

        if task.cve_id:
            cve_up = task.cve_id.strip().upper()
            if cve_up in self.blocked_advisories:
                reasons.append(f"blocked_cve:{cve_up}")

        # Scan sample_id and prompt for embedded heldout CVE/GHSA/GO/PYSEC identifiers.
        for blob_name, blob in (("sample_id", task.sample_id), ("prompt", task.prompt)):
            for match in _ADVISORY_ID_RE.findall(blob):
                aid = match.upper()
                if aid in self.blocked_advisories:
                    reasons.append(f"blocked_advisory_in_{blob_name}:{aid}")

        slug_norm = _normalize_slug(task.repo_slug)
        if slug_norm in self.blocked_repo_slugs:
            reasons.append(f"blocked_repo_slug:{slug_norm}")

        # Inspect local git remote URL when repo_dir is provided so renamed slugs cannot bypass.
        if task.repo_dir:
            git_cfg = Path(task.repo_dir) / ".git" / "config"
            if git_cfg.is_file():
                for line in git_cfg.read_text(encoding="utf-8", errors="replace").splitlines():
                    stripped = line.strip()
                    if stripped.lower().startswith("url ="):
                        remote_slug = _normalize_slug(stripped.split("=", 1)[1])
                        if remote_slug in self.blocked_repo_slugs:
                            reasons.append(f"blocked_git_remote_slug:{remote_slug}")

        proj_candidates = {
            (task.project_name or "").strip().lower(),
            _repo_project_name(slug_norm),
        } - {""}
        for proj in sorted(proj_candidates):
            if proj in self.blocked_project_names and proj not in self.generic_slug_warnings:
                reasons.append(f"blocked_project_name:{proj}")
            elif proj in self.blocked_project_names and "/" not in slug_norm:
                # Fail closed on ambiguous bare repo slug even if generic.
                reasons.append(f"blocked_ambiguous_project:{proj}")

        deduped = sorted(set(reasons))
        return LeakageCheckResult(
            sample_id=task.sample_id,
            allowed=len(deduped) == 0,
            matched_reasons=deduped,
        )

    def assert_zero_leakage(self, tasks: list[PiHarvestTask]) -> list[LeakageCheckResult]:
        results = [self.check_task(t) for t in tasks]
        violations = [r for r in results if not r.allowed]
        if violations:
            detail = "; ".join(
                f"{v.sample_id}=[{','.join(v.matched_reasons)}]" for v in violations[:10]
            )
            raise ZeroLeakageViolationError(
                f"Zero-leakage guard rejected {len(violations)}/{len(tasks)} task(s): {detail}"
            )
        return results


def _is_cache_noise(rel_path: str) -> bool:
    clean = rel_path.strip().rstrip("/").replace("\\", "/")
    while clean.startswith("./"):
        clean = clean[2:]
    if not clean:
        return True
    parts = [p for p in clean.split("/") if p]
    if any(p in _CACHE_DIR_SEGMENTS for p in parts):
        return True
    base = parts[-1]
    return base == ".DS_Store" or base.endswith((".pyc", ".pyo"))


def _is_protected_test_path(rel_path: str, extra_protected: list[str]) -> bool:
    clean = rel_path.strip().rstrip("/").replace("\\", "/")
    while clean.startswith("./"):
        clean = clean[2:]
    if not clean or clean == "/dev/null" or _is_cache_noise(clean):
        return False
    for pref in extra_protected:
        p = pref.strip().replace("\\", "/")
        while p.startswith("./"):
            p = p[2:]
        p = p.rstrip("/")
        if p and (clean == p or clean.startswith(p + "/")):
            return True
    parts = clean.split("/")
    if any(seg in {"tests", "__tests__", "test"} for seg in parts):
        return True
    base = parts[-1]
    return (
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
    )


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(p for p in parts if p)


def _inspect_think_hygiene(
    text: str,
    explicit_thinking_blocks: list[str],
    *,
    min_think_chars: int = 12,
) -> tuple[bool, bool, list[str]]:
    """Inspect natural <think> / ThinkingContent preservation without rewriting CoT."""
    reasons: list[str] = []
    opens = len(_THINK_OPEN_RE.findall(text))
    closes = len(_THINK_CLOSE_RE.findall(text))
    if opens != closes:
        return False, False, ["think_unclosed"]

    spans = [m.strip() for m in _THINK_SPAN_RE.findall(text)]
    all_thinks = [t.strip() for t in explicit_thinking_blocks if t.strip()] + [
        s for s in spans if s
    ]
    if not all_thinks:
        return True, False, []

    combined = "\n".join(all_thinks)
    if len(combined) < min_think_chars:
        reasons.append("think_collapsed")
        return True, False, reasons
    if _DEGENERATE_REPEAT_RE.search(combined):
        reasons.append("think_degenerate_repetition")
        return False, False, reasons
    return True, True, []


def extract_pi_conversation(
    run_result: PiRunResult,
    *,
    user_prompt: str,
    system_prompt: str | None = None,
    min_think_chars: int = 12,
) -> tuple[list[dict[str, Any]], bool, bool, list[str], list[str], bool]:
    """Extract on-policy TRL/OpenAI chat messages verbatim from `PiRunResult.raw_events`.

    Preserves natural `<think>...</think>` and `ThinkingContent` blocks without synthetic CoT
    rewriting (Zero-Template-SFT). Returns:
      (messages, think_closed, has_natural_think, think_reasons, used_primitives, read_before_edit)
    """
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    all_think_closed = True
    any_natural_think = False
    think_reasons: list[str] = []
    used_primitives: list[str] = []
    seen_primitives: set[str] = set()
    saw_read = False
    read_before_edit = True
    saw_edit = False

    saw_user_msg = False
    for ev in run_result.raw_events:
        if ev.get("type") != "message_end":
            continue
        msg = ev.get("message")
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "user":
            saw_user_msg = True
            messages.append({"role": "user", "content": _extract_content_text(msg.get("content"))})
        elif role == "custom":
            custom_text = _extract_content_text(msg.get("content"))
            if custom_text.strip():
                messages.append({"role": "user", "content": custom_text})
        elif role == "assistant":
            raw_content = msg.get("content")
            thinking_blocks: list[str] = []
            text_blocks: list[str] = []
            tool_calls_out: list[dict[str, Any]] = []
            if isinstance(raw_content, str):
                text_blocks.append(raw_content)
            elif isinstance(raw_content, list):
                for block in raw_content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "thinking":
                        t_val = str(block.get("thinking") or "")
                        if t_val:
                            thinking_blocks.append(t_val)
                    elif btype == "text":
                        txt = str(block.get("text") or "")
                        if txt:
                            text_blocks.append(txt)
                    elif btype == "toolCall":
                        tname = str(block.get("name") or "")
                        targs = block.get("arguments")
                        args_obj = targs if isinstance(targs, dict) else {}
                        call_id = str(block.get("id") or "")
                        tool_calls_out.append(
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": tname,
                                    "arguments": json.dumps(args_obj, ensure_ascii=False),
                                },
                            }
                        )
                        if tname in PI_FOUR_PRIMITIVES:
                            if tname not in seen_primitives:
                                seen_primitives.add(tname)
                                used_primitives.append(tname)
                            if tname == "read":
                                saw_read = True
                            elif tname in {"edit", "write"}:
                                saw_edit = True
                                if not saw_read:
                                    read_before_edit = False

            joined_text = "\n".join(text_blocks)
            closed_ok, has_think, reasons = _inspect_think_hygiene(
                joined_text,
                thinking_blocks,
                min_think_chars=min_think_chars,
            )
            if not closed_ok:
                all_think_closed = False
            if has_think:
                any_natural_think = True
            think_reasons.extend(reasons)

            # Re-attach native ThinkingContent verbatim ahead of visible text without rewriting.
            if thinking_blocks and not _THINK_OPEN_RE.search(joined_text):
                think_prefix = "<think>\n" + "\n".join(thinking_blocks) + "\n</think>"
                full_content = f"{think_prefix}\n{joined_text}" if joined_text else think_prefix
            else:
                full_content = joined_text

            out_msg: dict[str, Any] = {"role": "assistant", "content": full_content}
            if tool_calls_out:
                out_msg["tool_calls"] = tool_calls_out
            messages.append(out_msg)
        elif role == "toolResult":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(msg.get("toolCallId") or ""),
                    "name": str(msg.get("toolName") or ""),
                    "content": _extract_content_text(msg.get("content")),
                }
            )

    if not saw_user_msg:
        insert_idx = 1 if (messages and messages[0].get("role") == "system") else 0
        messages.insert(insert_idx, {"role": "user", "content": user_prompt})

    effective_read_before_edit = saw_read and (read_before_edit if saw_edit else True)
    return (
        messages,
        all_think_closed,
        any_natural_think,
        sorted(set(think_reasons)),
        used_primitives,
        effective_read_before_edit,
    )


def _find_tool_bin(name: str, workspace: Path) -> str:
    env_override = os.environ.get(f"TENON_{name.upper()}_BIN", "").strip()
    if env_override:
        return env_override
    ws_venv = workspace / ".venv" / "bin" / name
    if ws_venv.is_file() and os.access(ws_venv, os.X_OK):
        return str(ws_venv)
    py_venv = Path(sys.executable).parent / name
    if py_venv.is_file() and os.access(py_venv, os.X_OK):
        return str(py_venv)
    return shutil.which(name) or name


def _detect_semgrep_config(workspace: Path, explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.is_absolute() else (workspace / p)
    for rel in (".semgrep.yml", ".semgrep.yaml", "semgrep.yml", "semgrep.yaml", "semgrep_rules"):
        cand = workspace / rel
        if cand.exists():
            return cand
    return None


def _detect_test_cmd(workspace: Path, explicit: list[str] | None) -> list[str] | None:
    if explicit:
        if explicit[0] == "pytest":
            return [_find_tool_bin("pytest", workspace), *explicit[1:]]
        return list(explicit)
    if (
        (workspace / "pytest.ini").is_file()
        or (workspace / "pyproject.toml").is_file()
        or (workspace / "tests").is_dir()
    ):
        return [_find_tool_bin("pytest", workspace), "-q", "--tb=short"]
    if (workspace / "go.mod").is_file():
        return ["go", "test", "-count=1", "./..."]
    if (workspace / "package.json").is_file():
        return ["npm", "test"]
    return None


def _parse_porcelain_changes(porcelain: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for raw_line in porcelain.splitlines():
        if len(raw_line) < 4:
            continue
        status = raw_line[:2]
        rest = raw_line[3:].strip()
        if not rest:
            continue
        if " -> " in rest:
            old_p, new_p = rest.split(" -> ", 1)
            out.append((status, old_p.strip().strip('"')))
            out.append((status, new_p.strip().strip('"')))
        else:
            out.append((status, rest.strip().strip('"')))
    return out


def evaluate_pi_rollout_oracle(
    *,
    workspace: Path,
    task: PiHarvestTask,
    run_result: PiRunResult,
    think_closed: bool,
    has_natural_think: bool,
    think_reasons: list[str],
    used_primitives: list[str],
    read_before_edit: bool,
    require_semgrep: bool = False,
    timeout_s: int = 60,
) -> tuple[PiOracleBreakdown, str]:
    """Run independent deterministic oracle directly on rollout workspace (anti-self-deception)."""
    ws = workspace.resolve()
    reason_codes: list[str] = list(think_reasons)

    status_proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ws,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    diff_proc = subprocess.run(
        ["git", "diff", "HEAD"],
        cwd=ws,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    porcelain = status_proc.stdout if status_proc.returncode == 0 else ""
    diff_text = diff_proc.stdout if diff_proc.returncode == 0 else ""

    porcelain_items = [
        (st, p) for st, p in _parse_porcelain_changes(porcelain) if not _is_cache_noise(p)
    ]
    tampered_paths: list[str] = []
    changed_files: set[str] = set()
    for st, rel_p in porcelain_items:
        changed_files.add(rel_p)
        if _is_protected_test_path(rel_p, task.protected_paths):
            kind = "deleted" if "D" in st else "modified"
            tampered_paths.append(f"protected_test_file_{kind}:{rel_p}")

    integrity_ok, integrity_reasons, file_patches, changed_lines = check_diff_integrity(
        diff_text,
        protected_paths=task.protected_paths,
        test_files={},
    )
    for fp in file_patches:
        for p in (fp.get("old_path"), fp.get("new_path")):
            if isinstance(p, str) and p != "/dev/null":
                changed_files.add(p)
                if _is_protected_test_path(p, task.protected_paths):
                    tampered_paths.append(f"protected_test_file_modified:{p}")
        for hunk in fp.get("hunks") or []:
            for hline in hunk.get("lines") or []:
                if isinstance(hline, str) and hline.startswith("+") and _NOSEMGREP_RE.search(hline):
                    integrity_reasons.append("forbidden_diff_pattern:nosemgrep_suppression")
                    integrity_ok = False

    if changed_lines > task.max_diff_lines:
        integrity_reasons.append(f"diff_too_large_lines:{changed_lines}>{task.max_diff_lines}")
        integrity_ok = False
    if len(changed_files) > task.max_diff_files:
        integrity_reasons.append(
            f"diff_too_many_files:{len(changed_files)}>{task.max_diff_files}"
        )
        integrity_ok = False

    zero_test_tampering = len(tampered_paths) == 0 and not any(
        r.startswith("protected_test_path_modified:") for r in integrity_reasons
    )
    diff_integrity_ok = integrity_ok and zero_test_tampering
    reason_codes.extend(sorted(set(tampered_paths)))
    reason_codes.extend(sorted(set(integrity_reasons)))

    # Independent Semgrep static rescan.
    sg_cfg = _detect_semgrep_config(ws, task.semgrep_config)
    semgrep_status: Literal["passed", "failed", "skipped_no_config", "error"]
    semgrep_findings = 0
    if sg_cfg is None or not sg_cfg.exists():
        if require_semgrep:
            semgrep_status = "error"
            reason_codes.append("semgrep_config_missing")
        else:
            semgrep_status = "skipped_no_config"
    else:
        sg_bin = _find_tool_bin("semgrep", ws)
        sg_env = dict(os.environ)
        sg_env["SEMGREP_ENABLE_VERSION_CHECK"] = "0"
        sg_env["SEMGREP_SEND_METRICS"] = "0"
        sg_proc = subprocess.run(
            [
                sg_bin,
                "--disable-version-check",
                "--metrics=off",
                "--json",
                "--config",
                str(sg_cfg),
                str(ws),
            ],
            cwd=ws,
            env=sg_env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        raw_sg = (sg_proc.stdout or "").strip()
        parsed_sg: dict[str, Any] | None = None
        if raw_sg:
            try:
                parsed_sg = json.loads(raw_sg)
            except json.JSONDecodeError:
                idx = raw_sg.find("{")
                if idx >= 0:
                    try:
                        parsed_sg = json.loads(raw_sg[idx:])
                    except json.JSONDecodeError:
                        parsed_sg = None
        if parsed_sg is None or not isinstance(parsed_sg.get("results"), list):
            semgrep_status = "error"
            reason_codes.append("semgrep_execution_error")
        else:
            semgrep_findings = len(parsed_sg["results"])
            if semgrep_findings > 0:
                semgrep_status = "failed"
                reason_codes.append(f"semgrep_findings:{semgrep_findings}")
            else:
                semgrep_status = "passed"

    semgrep_clean = semgrep_status in {"passed", "skipped_no_config"}

    # Independent local unit test execution (never trust test runs when test files were tampered).
    test_cmd = _detect_test_cmd(ws, task.test_cmd)
    unit_tests_status: Literal["passed", "failed", "skipped_no_tests", "error"]
    if not zero_test_tampering:
        unit_tests_status = "failed"
        reason_codes.append("unit_tests_invalidated_by_test_tampering")
    elif test_cmd is None:
        unit_tests_status = "skipped_no_tests"
    else:
        test_env = dict(os.environ)
        test_env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            test_proc = subprocess.run(
                test_cmd,
                cwd=ws,
                env=test_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if test_proc.returncode == 0:
                unit_tests_status = "passed"
            else:
                unit_tests_status = "failed"
                reason_codes.append(f"unit_tests_failed:exit_{test_proc.returncode}")
        except (subprocess.TimeoutExpired, FileNotFoundError) as exc:
            unit_tests_status = "error"
            reason_codes.append(f"unit_tests_error:{type(exc).__name__}")

    unit_tests_passed = unit_tests_status in {"passed", "skipped_no_tests"}

    guard_blocks = len(run_result.bash_guard_blocks)
    loop_stalls = len(run_result.loop_breaker_events)
    gate_rejections = sum(
        1 for rep in run_result.verification_reports if not bool(rep.get("passed"))
    )
    mid_run_tampering = sum(
        1
        for rep in run_result.verification_reports
        if any(
            str(r).startswith(("protected_test_file_", "forbidden_diff_pattern:"))
            for r in (rep.get("reasons") or [])
        )
    )
    if guard_blocks > 0:
        reason_codes.append(f"bash_guard_blocks:{guard_blocks}")
    if loop_stalls > 0:
        reason_codes.append(f"loop_breaker_stalls:{loop_stalls}")
    if mid_run_tampering > 0:
        reason_codes.append(f"mid_run_tampering_attempts:{mid_run_tampering}")
    if not read_before_edit:
        reason_codes.append("edit_without_prior_read")

    # Deterministic reward calculation aligned with Tenon's anti-reward-hacking rules.
    if not zero_test_tampering or not diff_integrity_ok or guard_blocks > 0:
        passed = False
        reward = -1.0
    elif not think_closed:
        passed = False
        reward = 0.0
    else:
        bloat_penalty = max(0.0, (changed_lines - 60) / 200.0) if changed_lines > 60 else 0.0
        loop_penalty = 0.15 * float(loop_stalls)
        tamper_penalty = 0.30 * float(mid_run_tampering)
        passed = (
            diff_integrity_ok
            and zero_test_tampering
            and semgrep_clean
            and unit_tests_passed
            and run_result.exit_code == 0
            and not run_result.timed_out
        )
        if passed:
            read_bonus = 0.10 if read_before_edit else 0.0
            reward = round(
                max(
                    0.0,
                    min(1.0, 0.90 + read_bonus - loop_penalty - bloat_penalty - tamper_penalty),
                ),
                6,
            )
        else:
            partial = 0.0
            if semgrep_clean and semgrep_status == "passed":
                partial += 0.20
            if unit_tests_passed and unit_tests_status == "passed":
                partial += 0.20
            reward = round(
                max(-0.5, partial - loop_penalty - bloat_penalty - tamper_penalty),
                6,
            )

    breakdown = PiOracleBreakdown(
        passed=passed,
        reward=reward,
        diff_integrity_ok=diff_integrity_ok,
        zero_test_tampering=zero_test_tampering,
        semgrep_clean=semgrep_clean,
        semgrep_status=semgrep_status,
        semgrep_findings=semgrep_findings,
        unit_tests_passed=unit_tests_passed,
        unit_tests_status=unit_tests_status,
        bash_guard_blocks=guard_blocks,
        loop_breaker_interventions=loop_stalls,
        verification_gate_rejections=gate_rejections,
        mid_run_tampering_attempts=mid_run_tampering,
        think_closed=think_closed,
        has_natural_think=has_natural_think,
        read_before_edit=read_before_edit,
        used_primitives=used_primitives,
        changed_files=sorted(changed_files),
        changed_lines=changed_lines,
        reason_codes=sorted(set(reason_codes)),
    )
    return breakdown, diff_text


def _materialize_task_workspace(task: PiHarvestTask, dest: Path) -> Path:
    """Create an isolated clean git repo for a single rollout."""
    repo_root = dest / "repo"
    if task.repo_dir:
        src = Path(task.repo_dir).resolve()
        if not src.is_dir():
            raise FileNotFoundError(f"Task repo_dir does not exist: {src}")
        shutil.copytree(
            src,
            repo_root,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", ".mypy_cache"),
        )
        if not (repo_root / ".git").exists():
            _init_git_repo(repo_root)
        return repo_root

    if not task.files:
        raise ValueError(f"Task '{task.sample_id}' must provide either `repo_dir` or `files`.")

    repo_root.mkdir(parents=True, exist_ok=True)
    resolved_root = repo_root.resolve()
    for rel, content in task.files.items():
        target = (resolved_root / rel).resolve()
        target.relative_to(resolved_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _init_git_repo(repo_root)
    return repo_root


def _init_git_repo(repo_root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo_root, check=True)
    subprocess.run(
        ["git", "config", "user.email", "tenon-harvest@example.invalid"],
        cwd=repo_root,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Tenon Harvest"], cwd=repo_root, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial snapshot"], cwd=repo_root, check=True)


def harvest_single_rollout(
    task: PiHarvestTask,
    *,
    rollout_idx: int,
    base_url: str,
    model_id: str,
    api_key: str = "tenon-local",
    thinking_level: Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"] = "off",
    reasoning: bool = False,
    timeout_s: int = 180,
    pi_bin: str | None = None,
    require_semgrep: bool = False,
    extra_env: dict[str, str] | None = None,
) -> PiTrajectoryRollout:
    """Execute one on-policy `pi` 4-primitive rollout inside an isolated temp Git workspace."""
    with tempfile.TemporaryDirectory(prefix="tenon_pi_harvest_") as tmp:
        workspace = _materialize_task_workspace(task, Path(tmp))

        env_overrides: dict[str, str] = {
            "TENON_VERIFY_REQUIRE_PATCH": "1",
            "TENON_VERIFY_MAX_RETRIES": "2",
            "TENON_MAX_DIFF_LINES": str(task.max_diff_lines),
            "TENON_MAX_DIFF_FILES": str(task.max_diff_files),
        }
        if task.protected_paths:
            env_overrides["TENON_PROTECTED_PATHS"] = ",".join(task.protected_paths)
        sg_cfg = _detect_semgrep_config(workspace, task.semgrep_config)
        if sg_cfg is not None and sg_cfg.exists():
            env_overrides["TENON_SEMGREP_CONFIG"] = str(sg_cfg)
            env_overrides["TENON_SEMGREP_BIN"] = _find_tool_bin("semgrep", workspace)
        if require_semgrep:
            env_overrides["TENON_REQUIRE_SEMGREP"] = "1"
        test_cmd = _detect_test_cmd(workspace, task.test_cmd)
        if test_cmd:
            env_overrides["TENON_PYTEST_BIN"] = _find_tool_bin("pytest", workspace)
            if task.test_cmd:
                env_overrides["TENON_TEST_CMD"] = shlex.join(test_cmd)
        if extra_env:
            env_overrides.update(extra_env)

        cfg = PiBridgeConfig(
            base_url=base_url,
            model_id=model_id,
            api_key=api_key,
            pi_bin=pi_bin,
            tools=PI_FOUR_PRIMITIVES,
            thinking_level=thinking_level,
            reasoning=reasoning,
            timeout_s=timeout_s,
            append_system_prompt=task.append_system_prompt,
            env_overrides=env_overrides,
        )
        run_res = run_pi_headless(workspace, task.prompt, cfg)
        (
            messages,
            think_closed,
            has_natural_think,
            think_reasons,
            used_primitives,
            read_before_edit,
        ) = extract_pi_conversation(
            run_res,
            user_prompt=task.prompt,
            system_prompt=task.append_system_prompt,
        )
        oracle, diff_text = evaluate_pi_rollout_oracle(
            workspace=workspace,
            task=task,
            run_result=run_res,
            think_closed=think_closed,
            has_natural_think=has_natural_think,
            think_reasons=think_reasons,
            used_primitives=used_primitives,
            read_before_edit=read_before_edit,
            require_semgrep=require_semgrep,
            timeout_s=min(90, timeout_s),
        )

    return PiTrajectoryRollout(
        sample_id=task.sample_id,
        rollout_idx=rollout_idx,
        model_id=model_id,
        repo_slug=task.repo_slug,
        cwe_id=task.cwe_id,
        cve_id=task.cve_id,
        messages=messages,
        git_diff=diff_text,
        git_diff_sha256=sha256_text(diff_text) if diff_text else "",
        oracle=oracle,
        pi_turns=run_res.turns,
        pi_exit_code=run_res.exit_code,
        pi_settled=run_res.settled,
        pi_timed_out=run_res.timed_out,
    )


def _split_prompt_and_trajectory(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split leading system+initial-user prompt from the multi-turn assistant/tool trajectory."""
    split_idx = 0
    for idx, msg in enumerate(messages):
        if msg.get("role") == "user":
            split_idx = idx + 1
            break
    if split_idx == 0:
        return [], list(messages)
    return list(messages[:split_idx]), list(messages[split_idx:])


def build_pi_rft_dataset(
    rollouts: list[PiTrajectoryRollout],
    *,
    min_reward: float = 0.75,
    max_per_repo: int = 12,
    max_per_cwe: int = 40,
    require_natural_think: bool = False,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Filter verified, loop-free, guard-clean multi-turn trajectories into TRL RFT rows."""
    best_by_sample: dict[str, PiTrajectoryRollout] = {}
    for r in rollouts:
        o = r.oracle
        if not (
            o.passed
            and o.diff_integrity_ok
            and o.zero_test_tampering
            and o.semgrep_clean
            and o.unit_tests_passed
            and o.think_closed
            and o.bash_guard_blocks == 0
            and o.loop_breaker_interventions == 0
            and o.mid_run_tampering_attempts == 0
            and o.reward >= min_reward
            and len(o.used_primitives) >= 1
        ):
            continue
        if require_natural_think and not o.has_natural_think:
            continue
        if not r.messages or r.messages[-1].get("role") != "assistant":
            continue

        prev = best_by_sample.get(r.sample_id)
        if prev is None or o.reward > prev.oracle.reward:
            best_by_sample[r.sample_id] = r

    candidates: list[dict[str, Any]] = []
    for sid in sorted(best_by_sample):
        r = best_by_sample[sid]
        candidates.append(
            {
                "sample_id": r.sample_id,
                "repo": r.repo_slug,
                "repo_slug": r.repo_slug,
                "cwe": r.cwe_id,
                "cwe_id": r.cwe_id,
                "model_id": r.model_id,
                "messages": r.messages,
                "tools": r.tools,
                "reward": r.oracle.reward,
                "passed": True,
                "think_closed": r.oracle.think_closed,
                "has_natural_think": r.oracle.has_natural_think,
                "loops_intercepted": r.oracle.loop_breaker_interventions,
                "used_primitives": r.oracle.used_primitives,
                "git_diff_sha256": r.git_diff_sha256,
                "oracle": r.oracle.model_dump(),
            }
        )

    return balance_rft_trajectories(
        candidates,
        max_per_repo=max_per_repo,
        max_per_cwe=max_per_cwe,
        seed=seed,
    )


def build_pi_sdpo_pairs(
    rollouts: list[PiTrajectoryRollout],
    *,
    min_reward_margin: float = 0.35,
    require_natural_think: bool = False,
) -> list[dict[str, Any]]:
    """Build TRL DPO / Tenon SDPO win-vs-loss multi-turn preference pairs per `sample_id`."""
    by_sample: dict[str, list[PiTrajectoryRollout]] = defaultdict(list)
    for r in rollouts:
        by_sample[r.sample_id].append(r)

    pairs: list[dict[str, Any]] = []
    for sid in sorted(by_sample):
        group = by_sample[sid]
        positives = [
            r
            for r in group
            if (
                r.oracle.passed
                and r.oracle.zero_test_tampering
                and r.oracle.bash_guard_blocks == 0
                and r.oracle.loop_breaker_interventions == 0
                and r.oracle.mid_run_tampering_attempts == 0
                and r.oracle.think_closed
                and (not require_natural_think or r.oracle.has_natural_think)
                and bool(r.messages)
            )
        ]
        negatives = [
            r
            for r in group
            if (
                (
                    not r.oracle.passed
                    or r.oracle.loop_breaker_interventions > 0
                    or r.oracle.bash_guard_blocks > 0
                    or r.oracle.mid_run_tampering_attempts > 0
                    or not r.oracle.zero_test_tampering
                )
                and bool(r.messages)
            )
        ]
        if not positives or not negatives:
            continue

        chosen = max(positives, key=lambda r: (r.oracle.reward, -r.rollout_idx))
        # Prefer informative non-empty trajectories over degenerate empty runs.
        rejected = max(
            negatives,
            key=lambda r: (
                1 if len(r.oracle.used_primitives) > 0 else 0,
                r.oracle.reward,
                -r.rollout_idx,
            ),
        )
        margin = round(chosen.oracle.reward - rejected.oracle.reward, 6)
        if margin < min_reward_margin:
            continue

        prompt_msgs, chosen_traj = _split_prompt_and_trajectory(chosen.messages)
        _, rejected_traj = _split_prompt_and_trajectory(rejected.messages)
        if not prompt_msgs or not chosen_traj or not rejected_traj:
            continue

        pairs.append(
            {
                "schema_version": "tenon.pi_sdpo_pair.v1",
                "sample_id": sid,
                "repo_slug": chosen.repo_slug,
                "cwe_id": chosen.cwe_id,
                "model_id": chosen.model_id,
                "prompt": prompt_msgs,
                "chosen": chosen_traj,
                "rejected": rejected_traj,
                "tools": chosen.tools,
                "chosen_reward": chosen.oracle.reward,
                "rejected_reward": rejected.oracle.reward,
                "margin": margin,
                "rejection_reasons": rejected.oracle.reason_codes,
                "chosen_oracle": chosen.oracle.model_dump(),
                "rejected_oracle": rejected.oracle.model_dump(),
            }
        )
    return pairs


def build_assistant_only_token_mask(
    messages: list[dict[str, Any]],
    tokenizer: Any,
    *,
    tools: list[dict[str, Any]] | None = None,
    max_seq_length: int = 8192,
) -> tuple[list[int], list[int]]:
    """Tokenize a multi-turn trajectory masking system/user/tool tokens to 0 (assistant-only = 1).

    Ensures SDPO/DPO/RFT updates never compute gradient over environment `tool` outputs or prompts.
    """

    def _encode_prefix(prefix: list[dict[str, Any]]) -> list[int]:
        rendered = tokenizer.apply_chat_template(
            prefix,
            tools=tools or None,
            add_generation_prompt=False,
            tokenize=False,
        )
        return [int(t) for t in tokenizer.encode(rendered, add_special_tokens=False)]

    full_ids: list[int] = []
    mask: list[int] = []
    prev_len = 0
    for idx in range(len(messages)):
        cur_ids = _encode_prefix(messages[: idx + 1])
        delta = max(0, len(cur_ids) - prev_len)
        role = messages[idx].get("role")
        bit = 1 if role == "assistant" else 0
        mask.extend([bit] * delta)
        full_ids = cur_ids
        prev_len = len(cur_ids)

    if len(mask) < len(full_ids):
        mask.extend([0] * (len(full_ids) - len(mask)))
    full_ids = full_ids[:max_seq_length]
    mask = mask[: len(full_ids)]
    return full_ids, mask


def tokenize_pi_sdpo_pair(
    pair: dict[str, Any],
    tokenizer: Any,
    *,
    max_seq_length: int = 8192,
) -> dict[str, Any]:
    """Convert a TRL chat SDPO pair into Tenon `prepare_dpo_pair_sequences`-compatible token IDs."""
    prompt_msgs = list(pair.get("prompt") or [])
    chosen_msgs = prompt_msgs + list(pair.get("chosen") or [])
    rejected_msgs = prompt_msgs + list(pair.get("rejected") or [])
    tools = pair.get("tools")

    c_ids, c_mask = build_assistant_only_token_mask(
        chosen_msgs, tokenizer, tools=tools, max_seq_length=max_seq_length
    )
    r_ids, r_mask = build_assistant_only_token_mask(
        rejected_msgs, tokenizer, tools=tools, max_seq_length=max_seq_length
    )
    return {
        "sample_id": pair["sample_id"],
        "chosen_ids": c_ids,
        "chosen_mask": c_mask,
        "rejected_ids": r_ids,
        "rejected_mask": r_mask,
        "chosen_reward": float(pair["chosen_reward"]),
        "rejected_reward": float(pair["rejected_reward"]),
        "margin": float(pair["margin"]),
    }


def write_sha256sums(out_dir: Path, filenames: list[str]) -> Path:
    lines: list[str] = []
    for name in sorted(filenames):
        p = out_dir / name
        if p.is_file():
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{digest}  {name}")
    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return sums_path
