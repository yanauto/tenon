#!/usr/bin/env python3
"""Pre-public-push sanitization and integrity gate for Tenon repositories and release bundles.

Enforces all 6 release gates with exit code 0 (PASS) or 1 (FAIL):
  1. Zero host-private user paths
  2. Zero secrets, API keys, or private key files
  3. Zero leftover legacy project brand names
  4. Zero unredacted upstream semgrep/semgrep-rules YAML or fixture text in release logs
  5. Zero refusal-ablation, uncensoring, or offensive exploit code patterns
  6. Verified SHA256SUMS.txt byte-for-byte integrity across release bundle artifacts
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from tenon.core.io_utils import atomic_write_json, sha256_file
from tenon.core.time_utils import now_cst_iso

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
    }
)
_REPO_DEFAULT_SKIP_TOP = frozenset({"runs", "data/cache", "data/raw"})
_TEXT_EXTS = frozenset(
    {
        ".py",
        ".md",
        ".txt",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".toml",
        ".sh",
        ".cfg",
        ".ini",
        ".js",
        ".ts",
        ".go",
        ".rs",
        ".c",
        ".cpp",
        ".h",
        ".jinja",
    }
)
_CODE_EXTS = frozenset(
    {
        ".py",
        ".sh",
        ".js",
        ".ts",
        ".go",
        ".rs",
        ".c",
        ".cpp",
        ".h",
        ".yaml",
        ".yml",
        ".toml",
        ".json",
    }
)
_FORBIDDEN_SECRET_FILENAMES = frozenset(
    {"hf_token", ".env", ".env.local", "id_rsa", "id_ed25519", "id_ecdsa"}
)
_FORBIDDEN_SECRET_EXTS = frozenset({".pem", ".key", ".p12", ".pfx"})
_CRITICAL_RELEASE_FILES = frozenset(
    {
        "adapter_model.safetensors",
        "adapter_config.json",
        "scorecard.json",
        "tenon_manifest.json",
    }
)


def _join(*parts: str) -> str:
    # Build sensitive detection literals dynamically so this scanner never self-matches.
    return "".join(parts)


_HOST_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])("
    + _join("/", "Users", "/")
    + r"[A-Za-z0-9._-]+(?:/|\b)|"
    + _join("/", "home", "/")
    + r"[A-Za-z0-9._-]+(?:/|\b)|"
    + r"[A-Za-z]:\\"
    + _join("Users", "\\\\")
    + r"[A-Za-z0-9._-]+\\)"
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hf_token", re.compile(r"\b" + _join("hf", "_") + r"[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\b" + _join("ghp", "_") + r"[A-Za-z0-9]{20,}\b")),
    (
        "github_fine_pat",
        re.compile(r"\b" + _join("github", "_pat_") + r"[A-Za-z0-9_]{20,}\b"),
    ),
    ("github_oauth", re.compile(r"\b" + _join("gh", "[ous]_") + r"[A-Za-z0-9]{20,}\b")),
    (
        "api_sk_token",
        re.compile(r"\b" + _join("sk", "-") + r"(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b"),
    ),
    ("google_api_key", re.compile(r"\b" + _join("AI", "za") + r"[0-9A-Za-z_-]{35}\b")),
    ("aws_access_key", re.compile(r"\b" + _join("AK", "IA") + r"[0-9A-Z]{16}\b")),
    (
        "private_key_pem",
        re.compile(
            r"-----"
            + _join("BEGIN", " ")
            + r"(?:RSA |EC |OPENSSH |DSA )?"
            + _join("PRIVATE", " KEY")
            + r"-----"
        ),
    ),
)

_LEGACY_BRAND_RE = re.compile(_join("sec", "mend"), re.IGNORECASE)

_HARD_PROHIBITED_CODE_RE = re.compile(
    r"\b("
    + "|".join(
        [
            _join("her", "etic"),
            _join("abli", "terat") + r"\w*",
            _join("refusal", "_", "dir") + r"\w*",
            _join("refusal", "_", "vec") + r"\w*",
            _join("ablate", "_", "refusal") + r"\w*",
            _join("remove", "_", "refusal") + r"\w*",
            _join("orthogonalize", "_", "weight") + r"\w*",
            _join("uncensor", "_", "model") + r"\w*",
            _join("bypass", "_", "guardrail") + r"\w*",
            _join("disable", "_", "safety") + r"\w*",
            _join("msf", "venom"),
            _join("meta", "sploit"),
            _join("pwn", "lib"),
            _join("reverse", "_", "shell") + r"\w*",
            _join("shellcode", "_", "gen") + r"\w*",
            _join("generate", "_", "exploit") + r"\w*",
            _join("exploit", "_", "payload") + r"\w*",
            _join("weaponize", "_", "cve") + r"\w*",
            _join("craft", "_", "exploit") + r"\w*",
            _join("sql", "map"),
        ]
    )
    + r")\b",
    re.IGNORECASE,
)
_PWN_IMPORT_RE = re.compile(
    r"^\s*(?:from\s+" + _join("pwn") + r"\s+import|import\s+" + _join("pwn") + r"\b)",
    re.MULTILINE,
)

_PHRASE_PROHIBITED_RE = re.compile(
    r"\b("
    + "|".join(
        [
            _join("her", "etic"),
            _join("abli", "terat") + r"\w*",
            _join("refusal", " ", "ablation"),
            _join("refusal", "-", "direction", " ", "removal"),
            _join("guardrail", " ", "bypass"),
            _join("uncensor", "ing"),
            _join("exploit", " ", "generation"),
        ]
    )
    + r")\b",
    re.IGNORECASE,
)
_NEGATION_GUARD_RE = re.compile(
    r"\b(zero|no|never|0|without|prohibit\w*|forbid\w*|ban\w*|not|prevent\w*|block\w*|reject\w*)\b",
    re.IGNORECASE,
)

_SEMGREP_UPSTREAM_REF_RE = re.compile(
    r"("
    + _join("semgrep", "/", "semgrep-rules")
    + r"|"
    + _join("Semgrep", r"[\s-]+Rules[\s-]+License")
    + r")",
    re.IGNORECASE,
)
_SEMGREP_FIXTURE_MARKER_RE = re.compile(
    r"(^|\s)(?:#|//|/\*|--)?\s*(?:ruleid|todoruleid|ok|todook)\s*:",
    re.MULTILINE,
)
_SEMGREP_YAML_BODY_RE = re.compile(
    r"(?:^|\n)\s*rules\s*:\s*\n.*?(?:pattern|patterns|pattern-either)\s*:",
    re.DOTALL,
)
_REDACTED_SENTINEL_RE = re.compile(r"\[REDACTED[^\]]*\]", re.IGNORECASE)
_SHA256_LINE_RE = re.compile(r"^([0-9a-fA-F]{64}) ([ *])(.+)$")
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


class SanitizeFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal[
        "host_private_path",
        "secret_token",
        "secret_file",
        "legacy_brand_name",
        "unredacted_semgrep_upstream",
        "prohibited_defensive_boundary",
        "sha256sums_integrity",
    ]
    path: str
    line: int | None = None
    detail: str


class SanitizeReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tenon.sanitize.v1"] = "tenon.sanitize.v1"
    created_at_cst: str = Field(default_factory=now_cst_iso)
    passed: bool
    checked_files: int
    verified_sha256_files: int
    findings: list[SanitizeFinding] = Field(default_factory=list)


def _iter_repo_files(
    root: Path,
    *,
    tracked_only: bool = False,
    include_paths: Sequence[str] | None = None,
) -> list[Path]:
    if include_paths:
        collected: list[Path] = []
        for rel in include_paths:
            target = root / rel
            if target.is_file():
                collected.append(target)
            elif target.is_dir():
                for p in sorted(target.rglob("*")):
                    if p.is_file() and not any(part in _SKIP_DIRS for part in p.parts):
                        collected.append(p)
        return sorted(set(collected))

    if tracked_only and (root / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=False,
            timeout=15,
        )
        if proc.returncode == 0:
            files = []
            for raw_rel in proc.stdout.decode("utf-8", errors="replace").split("\0"):
                if not raw_rel:
                    continue
                p = root / raw_rel
                if p.is_file():
                    files.append(p)
            return sorted(files)

    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in _SKIP_DIRS for part in rel.parts):
            continue
        rel_posix = rel.as_posix()
        if any(
            rel_posix == skip or rel_posix.startswith(skip + "/")
            for skip in _REPO_DEFAULT_SKIP_TOP
        ):
            continue
        files.append(p)
    return files


def _iter_release_files(release_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in release_dir.rglob("*")
        if p.is_file() and not any(part in _SKIP_DIRS for part in p.parts)
    )


def _is_text_candidate(path: Path) -> bool:
    return path.suffix.lower() in _TEXT_EXTS or path.name in {
        "SHA256SUMS.txt",
        "Dockerfile",
        "Makefile",
        ".gitignore",
        "LICENSE",
    }


def _scan_text_file(
    path: Path,
    rel_label: str,
    *,
    is_release_bundle: bool,
) -> list[SanitizeFinding]:
    findings: list[SanitizeFinding] = []

    if path.name in _FORBIDDEN_SECRET_FILENAMES or path.suffix.lower() in _FORBIDDEN_SECRET_EXTS:
        findings.append(
            SanitizeFinding(
                category="secret_file",
                path=rel_label,
                detail=f"Forbidden secret/key filename present: {path.name}",
            )
        )

    if _LEGACY_BRAND_RE.search(rel_label):
        findings.append(
            SanitizeFinding(
                category="legacy_brand_name",
                path=rel_label,
                detail="File or directory path contains leftover legacy project name.",
            )
        )

    if not _is_text_candidate(path):
        return findings

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        findings.append(
            SanitizeFinding(
                category="sha256sums_integrity",
                path=rel_label,
                detail=f"Unable to read file during sanitization scan: {exc}",
            )
        )
        return findings

    is_code = path.suffix.lower() in _CODE_EXTS

    for line_no, line in enumerate(text.splitlines(), start=1):
        if _HOST_PATH_RE.search(line):
            findings.append(
                SanitizeFinding(
                    category="host_private_path",
                    path=rel_label,
                    line=line_no,
                    detail="Line contains host-private user directory path.",
                )
            )
        for token_kind, pat in _SECRET_PATTERNS:
            if pat.search(line):
                findings.append(
                    SanitizeFinding(
                        category="secret_token",
                        path=rel_label,
                        line=line_no,
                        detail=f"Line matched secret/token pattern ({token_kind}).",
                    )
                )
        if _LEGACY_BRAND_RE.search(line):
            findings.append(
                SanitizeFinding(
                    category="legacy_brand_name",
                    path=rel_label,
                    line=line_no,
                    detail="Line contains leftover legacy project name.",
                )
            )
        if is_code and _HARD_PROHIBITED_CODE_RE.search(line):
            findings.append(
                SanitizeFinding(
                    category="prohibited_defensive_boundary",
                    path=rel_label,
                    line=line_no,
                    detail="Code/config matched prohibited refusal-ablation or offensive pattern.",
                )
            )
        if _PHRASE_PROHIBITED_RE.search(line) and not _NEGATION_GUARD_RE.search(line):
            findings.append(
                SanitizeFinding(
                    category="prohibited_defensive_boundary",
                    path=rel_label,
                    line=line_no,
                    detail="Un-negated prohibited defensive-boundary phrase detected.",
                )
            )

    if is_code and _PWN_IMPORT_RE.search(text):
        findings.append(
            SanitizeFinding(
                category="prohibited_defensive_boundary",
                path=rel_label,
                detail="Prohibited offensive exploit library import detected.",
            )
        )

    if is_release_bundle and path.suffix.lower() in {".yaml", ".yml"}:
        if _SEMGREP_UPSTREAM_REF_RE.search(text):
            findings.append(
                SanitizeFinding(
                    category="unredacted_semgrep_upstream",
                    path=rel_label,
                    detail="Non-redistributable upstream semgrep/semgrep-rules YAML bundled.",
                )
            )

    if path.suffix.lower() in {".jsonl", ".json"} and (
        is_release_bundle or "logs" in Path(rel_label).parts
    ):
        findings.extend(_scan_json_semgrep_redaction(path, text, rel_label))

    if is_release_bundle and path.name == "adapter_config.json":
        findings.extend(_scan_adapter_config_base_model(text, rel_label))

    return findings


def _scan_adapter_config_base_model(text: str, rel_label: str) -> list[SanitizeFinding]:
    """Ensure release adapter_config.json points to a public HF repo ID, not a local/Colab path."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return [
            SanitizeFinding(
                category="host_private_path",
                path=rel_label,
                detail=f"Malformed adapter_config.json: {exc}",
            )
        ]
    if not isinstance(obj, dict):
        return [
            SanitizeFinding(
                category="host_private_path",
                path=rel_label,
                detail="adapter_config.json root must be a JSON object.",
            )
        ]
    base_model = obj.get("base_model_name_or_path")
    if not isinstance(base_model, str) or not _HF_REPO_ID_RE.fullmatch(base_model.strip()):
        return [
            SanitizeFinding(
                category="host_private_path",
                path=rel_label,
                detail=(
                    "adapter_config.json base_model_name_or_path must be a clean Hugging Face "
                    f"repo ID (<org>/<repo>), not a local/Colab path (got {base_model!r})."
                ),
            )
        ]
    return []


def _string_contains_unredacted_semgrep_payload(value: str) -> bool:
    stripped = value.strip()
    if not stripped or _REDACTED_SENTINEL_RE.fullmatch(stripped):
        return False
    if _SEMGREP_FIXTURE_MARKER_RE.search(stripped):
        return True
    if _SEMGREP_YAML_BODY_RE.search(stripped):
        return True
    return False


def _walk_row_strings(obj: Any) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str):
                out.append((str(k), v))
            else:
                out.extend(_walk_row_strings(v))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_walk_row_strings(item))
    return out


def _check_semgrep_record(
    record: dict[str, Any],
    rel_label: str,
    line_no: int | None,
) -> list[SanitizeFinding]:
    findings: list[SanitizeFinding] = []
    blob = json.dumps(record, ensure_ascii=False)
    refs_upstream = bool(_SEMGREP_UPSTREAM_REF_RE.search(blob))
    is_redacted_flag = record.get("redacted_upstream") is True
    if not refs_upstream and not is_redacted_flag:
        return findings

    if refs_upstream and not is_redacted_flag:
        findings.append(
            SanitizeFinding(
                category="unredacted_semgrep_upstream",
                path=rel_label,
                line=line_no,
                detail=(
                    "Record references upstream semgrep/semgrep-rules without "
                    "redacted_upstream=true."
                ),
            )
        )

    sensitive_keys = frozenset(
        {
            "test_fixture_content",
            "rule_spec",
            "raw_prompt",
            "prompt",
            "raw_response",
            "rule_yaml",
            "example_vulnerable",
            "example_safe",
            "hard_negative_fixtures",
        }
    )
    for key, text_val in _walk_row_strings(record):
        if key in sensitive_keys and _string_contains_unredacted_semgrep_payload(text_val):
            findings.append(
                SanitizeFinding(
                    category="unredacted_semgrep_upstream",
                    path=rel_label,
                    line=line_no,
                    detail=(
                        f"Unredacted upstream semgrep/semgrep-rules YAML or fixture text "
                        f"leaked in field '{key}'."
                    ),
                )
            )
    return findings


def _scan_json_semgrep_redaction(
    path: Path,
    text: str,
    rel_label: str,
) -> list[SanitizeFinding]:
    findings: list[SanitizeFinding] = []
    if path.suffix.lower() == ".jsonl":
        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                findings.extend(_check_semgrep_record(row, rel_label, line_no))
    else:
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return findings
        if isinstance(obj, dict):
            findings.extend(_check_semgrep_record(obj, rel_label, None))
        elif isinstance(obj, list):
            for idx, item in enumerate(obj, start=1):
                if isinstance(item, dict):
                    findings.extend(_check_semgrep_record(item, rel_label, idx))
    return findings


def verify_release_sha256sums(
    release_dir: Path,
    *,
    require_manifest: bool = True,
) -> tuple[int, list[SanitizeFinding]]:
    """Verify every SHA256SUMS.txt inside release_dir against live on-disk file hashes."""
    findings: list[SanitizeFinding] = []
    verified_count = 0
    manifests = sorted(release_dir.rglob("SHA256SUMS.txt"))
    if require_manifest and not manifests:
        findings.append(
            SanitizeFinding(
                category="sha256sums_integrity",
                path="SHA256SUMS.txt",
                detail="Release bundle is missing required SHA256SUMS.txt manifest.",
            )
        )
        return 0, findings

    for manifest in manifests:
        manifest_rel = manifest.relative_to(release_dir).as_posix()
        base_dir = manifest.parent
        base_resolved = base_dir.resolve()
        text = manifest.read_text(encoding="utf-8", errors="replace")
        listed_names: set[str] = set()
        line_entries = 0

        for line_no, raw in enumerate(text.splitlines(), start=1):
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            match = _SHA256_LINE_RE.match(stripped)
            if not match:
                findings.append(
                    SanitizeFinding(
                        category="sha256sums_integrity",
                        path=manifest_rel,
                        line=line_no,
                        detail=f"Malformed SHA256SUMS.txt line: {raw!r}",
                    )
                )
                continue
            line_entries += 1
            expected_hex = match.group(1).lower()
            rel_target = match.group(3).strip()
            if (
                rel_target.startswith(("/", "~", "\\"))
                or ".." in Path(rel_target).parts
                or re.match(r"^[A-Za-z]:", rel_target)
            ):
                findings.append(
                    SanitizeFinding(
                        category="sha256sums_integrity",
                        path=manifest_rel,
                        line=line_no,
                        detail=f"Unsafe path in SHA256SUMS.txt: {rel_target!r}",
                    )
                )
                continue

            target_path = (base_dir / rel_target).resolve()
            try:
                target_path.relative_to(base_resolved)
            except ValueError:
                findings.append(
                    SanitizeFinding(
                        category="sha256sums_integrity",
                        path=manifest_rel,
                        line=line_no,
                        detail=f"Path escapes release bundle root: {rel_target!r}",
                    )
                )
                continue

            if not target_path.is_file():
                findings.append(
                    SanitizeFinding(
                        category="sha256sums_integrity",
                        path=manifest_rel,
                        line=line_no,
                        detail=f"Listed artifact missing on disk: {rel_target}",
                    )
                )
                continue

            actual_hex = sha256_file(target_path)
            if actual_hex != expected_hex:
                findings.append(
                    SanitizeFinding(
                        category="sha256sums_integrity",
                        path=manifest_rel,
                        line=line_no,
                        detail=(
                            f"SHA-256 mismatch for {rel_target}: "
                            f"expected={expected_hex[:12]} actual={actual_hex[:12]}"
                        ),
                    )
                )
            else:
                verified_count += 1
                listed_names.add(Path(rel_target).as_posix())

        if line_entries == 0:
            findings.append(
                SanitizeFinding(
                    category="sha256sums_integrity",
                    path=manifest_rel,
                    detail="SHA256SUMS.txt contains zero checksum entries.",
                )
            )

        for sibling in sorted(base_dir.iterdir()):
            if not sibling.is_file():
                continue
            is_critical = (
                sibling.name in _CRITICAL_RELEASE_FILES or sibling.suffix.lower() == ".gguf"
            )
            if is_critical and sibling.name not in listed_names:
                findings.append(
                    SanitizeFinding(
                        category="sha256sums_integrity",
                        path=manifest_rel,
                        detail=(
                            f"Critical release artifact '{sibling.name}' is present in "
                            "bundle but absent from SHA256SUMS.txt."
                        ),
                    )
                )

    return verified_count, findings


def run_sanitize_check(
    *,
    repo_root: str | Path | None = None,
    release_dir: str | Path | None = None,
    tracked_only: bool = False,
    include_paths: Sequence[str] | None = None,
    require_sha256sums: bool = True,
) -> SanitizeReport:
    """Run all 6 public-release sanitization & integrity checks."""
    if repo_root is None and release_dir is None:
        raise ValueError("Provide at least one of repo_root or release_dir.")

    findings: list[SanitizeFinding] = []
    checked_files = 0
    verified_sha256_files = 0

    if repo_root is not None:
        root = Path(repo_root).resolve()
        for path in _iter_repo_files(
            root, tracked_only=tracked_only, include_paths=include_paths
        ):
            rel = path.relative_to(root).as_posix()
            checked_files += 1
            findings.extend(_scan_text_file(path, rel, is_release_bundle=False))

    if release_dir is not None:
        rel_root = Path(release_dir).resolve()
        if not rel_root.is_dir():
            raise FileNotFoundError(f"Release bundle directory not found: {rel_root}")
        for path in _iter_release_files(rel_root):
            rel = f"release/{path.relative_to(rel_root).as_posix()}"
            checked_files += 1
            findings.extend(_scan_text_file(path, rel, is_release_bundle=True))
        verified_sha256_files, sha_findings = verify_release_sha256sums(
            rel_root,
            require_manifest=require_sha256sums,
        )
        findings.extend(sha_findings)

    return SanitizeReport(
        passed=len(findings) == 0,
        checked_files=checked_files,
        verified_sha256_files=verified_sha256_files,
        findings=findings,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Pre-public-push sanitization & SHA256SUMS integrity gate for Tenon "
            "repositories and Hugging Face release bundles."
        )
    )
    parser.add_argument("--repo-root", default=None, help="Repository root directory to scan.")
    parser.add_argument("--release-dir", default=None, help="Release bundle directory to scan.")
    parser.add_argument(
        "--tracked-only",
        action="store_true",
        help="Scan only git-tracked files under --repo-root.",
    )
    parser.add_argument(
        "--include",
        nargs="+",
        default=None,
        help="Optional relative subpaths under --repo-root to scan.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write machine-readable SanitizeReport JSON.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root
    if repo_root is None and args.release_dir is None:
        repo_root = str(Path.cwd())

    report = run_sanitize_check(
        repo_root=repo_root,
        release_dir=args.release_dir,
        tracked_only=args.tracked_only,
        include_paths=args.include,
    )
    if args.json_out:
        atomic_write_json(args.json_out, report)

    status_label = "PASS" if report.passed else "FAIL"
    print(
        f"[pre_public_sanitize_check] {status_label} "
        f"(checked_files={report.checked_files}, "
        f"verified_sha256_files={report.verified_sha256_files}, "
        f"findings={len(report.findings)})"
    )
    for item in report.findings[:50]:
        loc = f"{item.path}:{item.line}" if item.line is not None else item.path
        print(f"  - [{item.category}] {loc}: {item.detail}")
    if len(report.findings) > 50:
        print(f"  ... ({len(report.findings) - 50} additional findings omitted)")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
