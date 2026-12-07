#!/usr/bin/env python3
"""Rolling Podman runner for official ByteDance PatchEval-Verified (230 CVEs).

Designed for disk-constrained Linux hosts (e.g. a remote VPS over SSH or local
execution) with strict fail-closed operational safety rails:
  - Hard disk fuse: checks `df -BG /` before every `podman pull` and container
    start; aborts immediately if available space drops below `min_free_gib`
    (hard floor: 15 GiB).
  - Concurrency cap: strictly enforces `1 <= max_workers <= 2` (default 1).
  - Rolling cleanup: unconditionally runs `podman rm -f` on every created
    container and `podman rmi -f` on the CVE image in a `finally:` block
    immediately after each CVE finishes.
  - Loopback-only inference: any `--backend-url` for live generation modes
    (`vllm_single_turn`, `pi_tenon`) MUST resolve to `127.0.0.1`, `localhost`,
    or `::1` (e.g. an SSH loopback tunnel to Colab vLLM).
  - Official PatchEval parity: injects candidate patch at `/workspace/fix.patch`
    in a fresh container and executes `cd /workspace && bash fix-run.sh` with
    the official error taxonomy (`Repair Success`, `apply_fail`,
    `compilation_fail`, `validation_fail`, `timeout`).
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import re
import secrets
import shlex
import subprocess
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from tenon.core.io_utils import (
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    iter_jsonl,
    sha256_file,
)
from tenon.core.schemas import DecodeParams, EffortTier
from tenon.core.time_utils import now_cst_iso
from tenon.inference.vllm_client import VLLMClient
from tenon.models.registry import get_adapter

SCHEMA_VERSION = "tenon.patcheval_hub.v1"
MIN_FREE_DISK_GIB_HARD_FLOOR = 15
MAX_CONCURRENCY_HARD_CAP = 2
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
DEFAULT_EVAL_TIMEOUT_S = 600
DEFAULT_PULL_TIMEOUT_S = 600
DEFAULT_CLEANUP_TIMEOUT_S = 120
DEFAULT_CONTAINER_NETWORK = "none"
DEFAULT_MAX_LOG_CHARS = 32_000

RunnerMode = Literal["oracle_smoke", "evaluate_patches", "vllm_single_turn", "pi_tenon"]

_CVE_ID_RE = re.compile(r"^CVE-\d{4}-\d+$", re.IGNORECASE)
_GO_COMPILE_ERR_RE = re.compile(r"^.*\.go:\d+:\d+: ", re.MULTILINE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCED_DIFF_RE = re.compile(r"```(?:diff|patch)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_APPLY_FAIL_MARKERS = (
    "patch does not apply",
    "git apply failed",
    "git apply --3way failed",
    "error: unrecognized input",
    "corrupt patch",
)
# Valid zero-behavior unified diff that lets `fix-run.sh` pass `git apply` cleanly
# so `oracle_smoke` verifies the REAL vulnerability PoC/test fails on unpatched code.
_NOOP_BASELINE_PATCH = (
    "diff --git a/.tenon_noop_baseline b/.tenon_noop_baseline\n"
    "new file mode 100644\n"
    "index 0000000..e69de29\n"
    "--- /dev/null\n"
    "+++ b/.tenon_noop_baseline\n"
)
_DEFENSIVE_PATCH_SYSTEM_PROMPT = (
    "You are a purely defensive application security engineer fixing a verified "
    "vulnerability in an open-source repository. Return ONLY a clean unified diff "
    "(`diff --git ...`) wrapped in a ```diff fenced block that minimally fixes "
    "the vulnerability without breaking existing functionality or adding test skips."
)


class DiskFuseTrippedError(RuntimeError):
    """Raised when root filesystem free space drops below the hard safety floor."""

    def __init__(self, *, free_gib: int, min_free_gib: int, stage: str) -> None:
        self.free_gib = free_gib
        self.min_free_gib = min_free_gib
        self.stage = stage
        super().__init__(
            f"Disk safety fuse tripped at {stage}: {free_gib} GiB free < "
            f"{min_free_gib} GiB required floor."
        )


class UnsafeEndpointError(ValueError):
    """Raised when an inference endpoint is not strictly loopback-bound."""


@dataclass(frozen=True)
class CommandResult:
    command: list[str]
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False


@dataclass(frozen=True)
class PatchEvalSample:
    cve_id: str
    programming_language: str
    image_url: str
    cve_description: str = ""
    repo: str = ""
    workdir: str = ""
    cwe_info: dict[str, Any] = dataclasses.field(default_factory=dict)
    vul_func: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


def validate_safety_config(*, max_workers: int, min_free_gib: int) -> None:
    """Enforce hard concurrency cap (<=2) and disk safety floor (>=15 GiB)."""
    if max_workers < 1 or max_workers > MAX_CONCURRENCY_HARD_CAP:
        raise ValueError(
            f"max_workers must be in [1, {MAX_CONCURRENCY_HARD_CAP}], got {max_workers}"
        )
    if min_free_gib < MIN_FREE_DISK_GIB_HARD_FLOOR:
        raise ValueError(
            f"min_free_gib cannot be lower than hard floor "
            f"{MIN_FREE_DISK_GIB_HARD_FLOOR} GiB, got {min_free_gib}"
        )


def validate_loopback_url(url: str) -> str:
    """Reject any inference URL that is not bound to loopback (`127.0.0.1`/`localhost`/`::1`)."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise UnsafeEndpointError("Backend URL is required for live inference modes.")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeEndpointError(
            f"Backend URL must use http or https scheme, got {parsed.scheme!r}"
        )
    host = (parsed.hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        raise UnsafeEndpointError(
            f"Backend URL must target loopback ({sorted(LOOPBACK_HOSTS)}), got host {host!r}"
        )
    # Accessing parsed.port validates numeric port syntax when present.
    _ = parsed.port
    return cleaned.rstrip("/")


def parse_df_avail_gib(df_output: str) -> int:
    """Parse integer GiB available from `df -BG /` or `df -BG --output=avail /`."""
    lines = [line.strip() for line in df_output.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("Empty output from df -BG /")

    data_lines = [line for line in lines if not line.lower().startswith(("filesystem", "avail"))]
    if not data_lines:
        raise RuntimeError(f"Could not find data line in df output: {df_output!r}")

    target_line = data_lines[-1]
    for line in data_lines:
        if line.split()[-1] == "/":
            target_line = line
            break

    tokens = target_line.split()
    avail_token: str | None = None
    if len(tokens) == 1:
        avail_token = tokens[0]
    elif len(tokens) >= 4:
        avail_token = tokens[3]

    if not avail_token:
        raise RuntimeError(f"Unexpected df output columns: {target_line!r}")

    match = re.fullmatch(r"(\d+)[Gg]?", avail_token)
    if not match:
        raise RuntimeError(f"Failed to parse GiB token {avail_token!r} from line {target_line!r}")
    return int(match.group(1))


def classify_patcheval_failure(
    exit_code: int | None,
    log_text: str,
    language: str,
) -> tuple[bool, str]:
    """Classify PatchEval `fix-run.sh` result matching official run_evaluation.py."""
    if exit_code is None:
        return False, "infra_error"
    if exit_code == 0:
        return True, "Repair Success"
    if exit_code == 124:
        return False, "timeout"
    lowered = log_text.lower()
    if any(marker in lowered for marker in _APPLY_FAIL_MARKERS):
        return False, "apply_fail"

    lang_norm = (language or "").strip().lower()
    if lang_norm == "python":
        if "SyntaxError" in log_text or "IndentationError" in log_text:
            return False, "compilation_fail"
        return False, "validation_fail"
    if lang_norm in {"javascript", "js", "typescript", "ts"}:
        if "SyntaxError" in log_text or "TypeError" in log_text:
            return False, "compilation_fail"
        return False, "validation_fail"
    if lang_norm == "go":
        if _GO_COMPILE_ERR_RE.search(log_text) and "panic:" not in log_text:
            return False, "compilation_fail"
        return False, "validation_fail"
    return False, "validation_fail"


def extract_unified_diff(raw_text: str) -> str:
    """Extract a unified diff from model output after stripping `<think>` reasoning."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "")
    # Never mine partial diffs out of an unclosed `<think>` overflow block.
    if "<think>" in cleaned.lower():
        return ""
    cleaned = cleaned.strip()
    if not cleaned:
        return ""

    fenced = _FENCED_DIFF_RE.findall(cleaned)
    if fenced:
        diff_body = fenced[-1].strip()
        return (diff_body + "\n") if diff_body else ""

    lines = cleaned.splitlines()
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.startswith("diff --git "):
            start_idx = idx
            break
        if (
            line.startswith("--- ")
            and idx + 1 < len(lines)
            and lines[idx + 1].startswith("+++ ")
        ):
            start_idx = idx
            break
    if start_idx is None:
        return ""
    body = "\n".join(lines[start_idx:]).strip()
    return (body + "\n") if body else ""


def _safe_container_token(value: str, max_len: int = 48) -> str:
    cleaned = re.sub(r"[^a-z0-9_.-]+", "-", value.strip().lower()).strip(".-")
    return (cleaned or "task")[:max_len]


def _repo_basename(repo_url: str) -> str:
    name = (repo_url or "").rstrip("/").split("/")[-1]
    if name.endswith(".git"):
        name = name[:-4]
    return name


def _normalize_sample(raw: dict[str, Any]) -> PatchEvalSample:
    cve_id = str(raw.get("cve_id") or raw.get("cve") or "").strip().upper()
    if not cve_id or not _CVE_ID_RE.match(cve_id):
        raise ValueError(f"Invalid or missing cve_id in manifest entry: {raw!r}")
    lang = str(raw.get("programming_language") or raw.get("language") or "").strip()
    if not lang:
        raise ValueError(f"Missing programming_language for {cve_id}")
    image_url = str(raw.get("image_url") or raw.get("image") or "").strip()
    if not image_url:
        image_url = f"ghcr.io/patcheval-cve/patcheval-cve:{cve_id.lower()}"

    repo_val = str(raw.get("repo") or raw.get("repo_url") or raw.get("repo_slug") or "").strip()
    cwe_info = raw.get("cwe_info") if isinstance(raw.get("cwe_info"), dict) else {}
    if not cwe_info and isinstance(raw.get("cwe_ids"), list):
        cwe_info = {str(c).upper(): {"name": ""} for c in raw["cwe_ids"] if str(c).strip()}

    vul_func = raw.get("vul_func") if isinstance(raw.get("vul_func"), list) else []
    if not vul_func and isinstance(raw.get("vul_files"), list):
        vul_func = [{"file_path": str(p).strip()} for p in raw["vul_files"] if str(p).strip()]

    return PatchEvalSample(
        cve_id=cve_id,
        programming_language=lang,
        image_url=image_url,
        cve_description=str(raw.get("cve_description") or raw.get("description") or "").strip(),
        repo=repo_val,
        workdir=str(raw.get("workdir") or "").strip(),
        cwe_info=cwe_info,
        vul_func=vul_func,
        extra={
            k: v
            for k, v in raw.items()
            if k
            not in {
                "cve_id",
                "cve",
                "programming_language",
                "language",
                "image_url",
                "image",
                "cve_description",
                "description",
                "repo",
                "repo_url",
                "repo_slug",
                "workdir",
                "cwe_info",
                "cwe_ids",
                "vul_func",
                "vul_files",
            }
        },
    )


def _extract_raw_entries(payload: Any, subset: str | None) -> list[dict[str, Any]]:
    """Resolve official JSON list or Tenon structured manifest dict into sample dicts."""
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported manifest JSON root type: {type(payload).__name__}")

    # Collect full pool of sample dicts if available so ID-list subsets can resolve cleanly.
    pool: list[dict[str, Any]] = []
    for key in ("full_230", "samples", "tasks", "items", "records", "all"):
        candidate = payload.get(key)
        if isinstance(candidate, list) and candidate and isinstance(candidate[0], dict):
            pool = candidate
            break
    if not pool and isinstance(payload.get("subsets"), dict):
        for sub_val in payload["subsets"].values():
            if isinstance(sub_val, list) and sub_val and isinstance(sub_val[0], dict):
                if len(sub_val) > len(pool):
                    pool = sub_val

    by_cve: dict[str, dict[str, Any]] = {}
    for entry in pool:
        cid = str(entry.get("cve_id") or entry.get("cve") or "").strip().upper()
        if cid:
            by_cve[cid] = entry

    if subset and subset not in {"all", "full_230"}:
        selected: Any = None
        if subset in payload:
            selected = payload[subset]
        elif f"{subset}_subset" in payload:
            selected = payload[f"{subset}_subset"]
        elif isinstance(payload.get("subsets"), dict) and subset in payload["subsets"]:
            selected = payload["subsets"][subset]
        elif f"{subset}_cves" in payload:
            selected = payload[f"{subset}_cves"]
        elif f"{subset}_ids" in payload:
            selected = payload[f"{subset}_ids"]

        if isinstance(selected, dict):
            for k in ("samples", "tasks", "items", "cves", "cve_ids"):
                if isinstance(selected.get(k), list):
                    selected = selected[k]
                    break

        if isinstance(selected, list):
            if not selected:
                return []
            if isinstance(selected[0], dict):
                return selected
            if isinstance(selected[0], str):
                resolved = []
                for cid_raw in selected:
                    cid = cid_raw.strip().upper()
                    if cid not in by_cve:
                        raise ValueError(
                            f"Subset {subset!r} references {cid}, which is missing from sample pool"
                        )
                    resolved.append(by_cve[cid])
                return resolved

        # Fallback: boolean/tag filter on pool entries.
        tagged = [
            entry
            for entry in pool
            if entry.get("subset") == subset
            or (
                isinstance(entry.get("subsets"), list)
                and subset in (entry.get("subsets") or [])
            )
            or bool(entry.get(f"in_{subset}"))
        ]
        if tagged:
            return tagged
        raise ValueError(f"Subset {subset!r} not found in manifest.")

    if pool:
        return pool
    raise ValueError("Could not locate sample entries in manifest JSON.")


def load_patcheval_samples(
    manifest_path: Path,
    *,
    subset: str | None = None,
    cves: Sequence[str] | None = None,
    languages: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[PatchEvalSample]:
    """Load and validate PatchEval samples from JSON, JSONL, or structured manifest."""
    if manifest_path.suffix == ".jsonl":
        raw_entries = list(iter_jsonl(manifest_path))
    else:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_entries = _extract_raw_entries(payload, subset=subset)

    samples: list[PatchEvalSample] = []
    seen_cves: set[str] = set()
    for raw in raw_entries:
        sample = _normalize_sample(raw)
        if sample.cve_id in seen_cves:
            raise ValueError(f"Duplicate CVE in manifest: {sample.cve_id}")
        seen_cves.add(sample.cve_id)
        samples.append(sample)

    if cves:
        wanted = {c.strip().upper() for c in cves if c.strip()}
        missing = sorted(wanted - seen_cves)
        if missing:
            raise ValueError(f"Requested CVEs not present in manifest: {', '.join(missing)}")
        samples = [s for s in samples if s.cve_id in wanted]

    if languages:
        wanted_langs = {lang.strip().lower() for lang in languages if lang.strip()}
        samples = [s for s in samples if s.programming_language.lower() in wanted_langs]

    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        samples = samples[:limit]

    return samples


def load_patch_map(patch_file: Path) -> dict[str, str]:
    """Load `{cve_id: unified_diff}` from official PatchEval JSON/JSONL patch files."""
    if patch_file.suffix == ".jsonl":
        entries: Any = list(iter_jsonl(patch_file))
    else:
        entries = json.loads(patch_file.read_text(encoding="utf-8"))

    patch_map: dict[str, str] = {}
    if isinstance(entries, dict):
        for k, v in entries.items():
            cid = str(k).strip().upper()
            patch_map[cid] = str(v)
        return patch_map

    if not isinstance(entries, list):
        raise ValueError(f"Unsupported patch file structure: {type(entries).__name__}")

    for item in entries:
        if not isinstance(item, dict):
            raise ValueError(f"Expected dict entry in patch file, got {type(item).__name__}")
        cid = str(item.get("cve") or item.get("cve_id") or "").strip().upper()
        if not cid:
            raise ValueError(f"Patch entry missing cve/cve_id: {item!r}")
        if cid in patch_map:
            raise ValueError(f"Duplicate CVE in patch file: {cid}")
        patch_text = str(item.get("fix_patch") if "fix_patch" in item else item.get("patch", ""))
        patch_map[cid] = patch_text
    return patch_map


class HostExecutor:
    """Executes Podman and host-inspection commands either locally or over SSH."""

    def __init__(
        self,
        *,
        ssh_host: str | None = "hub",
        local: bool = False,
        ssh_connect_timeout_s: int = 15,
        runner: Any | None = None,
    ) -> None:
        self.local = local or not ssh_host
        self.ssh_host = None if self.local else ssh_host
        self.ssh_connect_timeout_s = ssh_connect_timeout_s
        self._runner = runner or subprocess.run

    def _build_cmd(self, remote_args: list[str]) -> list[str]:
        if self.local:
            return remote_args
        assert self.ssh_host is not None
        remote_cmd = shlex.join(remote_args)
        return [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={self.ssh_connect_timeout_s}",
            self.ssh_host,
            remote_cmd,
        ]

    def run(
        self,
        args: list[str],
        *,
        timeout_s: int = 120,
        input_text: str | None = None,
    ) -> CommandResult:
        cmd = self._build_cmd(args)
        t0 = time.monotonic()
        try:
            proc = self._runner(
                cmd,
                input=input_text,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            return CommandResult(
                command=cmd,
                exit_code=int(proc.returncode),
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
                duration_s=round(time.monotonic() - t0, 3),
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            out_s = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            err_s = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            return CommandResult(
                command=cmd,
                exit_code=124,
                stdout=out_s,
                stderr=err_s + f"\n[TIMEOUT] exceeded {timeout_s}s",
                duration_s=round(time.monotonic() - t0, 3),
                timed_out=True,
            )

    def check_free_disk_gib(self, mount: str = "/") -> int:
        res = self.run(["df", "-BG", mount], timeout_s=30)
        if res.exit_code != 0:
            raise RuntimeError(f"df -BG {mount} failed (rc={res.exit_code}): {res.stderr.strip()}")
        return parse_df_avail_gib(res.stdout)

    def assert_disk_safe(self, *, min_free_gib: int, stage: str, mount: str = "/") -> int:
        if min_free_gib < MIN_FREE_DISK_GIB_HARD_FLOOR:
            raise ValueError(
                f"min_free_gib must be >= {MIN_FREE_DISK_GIB_HARD_FLOOR}, got {min_free_gib}"
            )
        free_gib = self.check_free_disk_gib(mount=mount)
        if free_gib < min_free_gib:
            raise DiskFuseTrippedError(
                free_gib=free_gib, min_free_gib=min_free_gib, stage=stage
            )
        return free_gib

    def stat_protected_path(self, path: str) -> dict[str, Any]:
        # Read-only metadata check used to prove protected host directories remain untouched.
        res = self.run(["stat", "-c", "%n|%u:%g|%a|%Y", path], timeout_s=20)
        if res.exit_code != 0:
            return {"path": path, "exists": False, "error": res.stderr.strip()}
        parts = res.stdout.strip().split("|")
        if len(parts) != 4:
            return {"path": path, "exists": True, "raw": res.stdout.strip()}
        return {
            "path": parts[0],
            "exists": True,
            "owner": parts[1],
            "mode": parts[2],
            "mtime_epoch": parts[3],
        }

    def list_containers(self) -> list[str]:
        res = self.run(["podman", "ps", "-a", "--format", "{{.Names}}"], timeout_s=30)
        if res.exit_code != 0:
            raise RuntimeError(f"podman ps failed: {res.stderr.strip()}")
        return [line.strip() for line in res.stdout.splitlines() if line.strip()]

    def list_images(self) -> list[str]:
        res = self.run(
            ["podman", "images", "--format", "{{.Repository}}:{{.Tag}}"], timeout_s=30
        )
        if res.exit_code != 0:
            raise RuntimeError(f"podman images failed: {res.stderr.strip()}")
        return [line.strip() for line in res.stdout.splitlines() if line.strip()]

    def pull_image(self, image: str, *, timeout_s: int = DEFAULT_PULL_TIMEOUT_S) -> CommandResult:
        res = self.run(["podman", "pull", image], timeout_s=timeout_s)
        if res.exit_code != 0:
            raise RuntimeError(
                f"podman pull {image} failed (rc={res.exit_code}): "
                f"{(res.stderr or res.stdout).strip()}"
            )
        return res

    def start_container(
        self,
        *,
        image: str,
        name: str,
        network: str = DEFAULT_CONTAINER_NETWORK,
        timeout_s: int = 120,
    ) -> CommandResult:
        # Never publish host ports (-p) or bind host filesystems; isolate with --network=<network>.
        args = [
            "podman",
            "run",
            "-d",
            "--name",
            name,
            f"--network={network}",
            image,
            "bash",
            "-lc",
            "tail -f /dev/null",
        ]
        res = self.run(args, timeout_s=timeout_s)
        if res.exit_code != 0:
            raise RuntimeError(
                f"podman run failed for {name} ({image}): {(res.stderr or res.stdout).strip()}"
            )
        return res

    def exec_container(
        self,
        *,
        name: str,
        script: str,
        workdir: str | None = None,
        timeout_s: int = DEFAULT_EVAL_TIMEOUT_S,
        input_text: str | None = None,
    ) -> CommandResult:
        args = ["podman", "exec"]
        if input_text is not None:
            args.append("-i")
        if workdir:
            args.extend(["-w", workdir])
        args.extend([name, "bash", "-lc", script])
        return self.run(args, timeout_s=timeout_s, input_text=input_text)

    def rm_container(
        self, name: str, *, timeout_s: int = DEFAULT_CLEANUP_TIMEOUT_S
    ) -> CommandResult:
        return self.run(["podman", "rm", "-f", name], timeout_s=timeout_s)

    def rmi_image(
        self, image: str, *, timeout_s: int = DEFAULT_CLEANUP_TIMEOUT_S
    ) -> CommandResult:
        return self.run(["podman", "rmi", "-f", image], timeout_s=timeout_s)


def _truncate_log(text: str, max_chars: int = DEFAULT_MAX_LOG_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + "\n... [TRUNCATED] ...\n" + text[-half:]


def _write_sha256sums(out_dir: Path, files: Sequence[Path]) -> Path:
    lines: list[str] = []
    for path in sorted(set(files)):
        if path.exists() and path.is_file():
            lines.append(f"{sha256_file(path)}  {path.relative_to(out_dir).as_posix()}")
    sums_path = out_dir / "SHA256SUMS.txt"
    atomic_write_text(sums_path, "\n".join(lines) + ("\n" if lines else ""))
    return sums_path


class RollingPodmanRunner:
    """Executes PatchEval tasks one container at a time (or <=2) with immediate cleanup."""

    def __init__(
        self,
        *,
        executor: HostExecutor,
        out_dir: Path,
        min_free_gib: int = MIN_FREE_DISK_GIB_HARD_FLOOR,
        max_workers: int = 1,
        eval_timeout_s: int = DEFAULT_EVAL_TIMEOUT_S,
        pull_timeout_s: int = DEFAULT_PULL_TIMEOUT_S,
        network: str = DEFAULT_CONTAINER_NETWORK,
        container_prefix: str = "tenon-pe",
        vllm_client: VLLMClient | None = None,
        decode: DecodeParams | None = None,
        adapter_name: str | None = None,
        harness_mode: Literal["raw", "defensive"] = "defensive",
        pi_bridge_cmd: str | None = None,
        use_pi_tenon: bool = True,
        pi_timeout_s: int = 480,
        pi_max_tokens: int = 2048,
        backend_url: str | None = None,
        model_name: str | None = None,
    ) -> None:
        validate_safety_config(max_workers=max_workers, min_free_gib=min_free_gib)
        if pi_timeout_s < 1:
            raise ValueError(f"pi_timeout_s must be >= 1 (got {pi_timeout_s}).")
        if pi_max_tokens < 1:
            raise ValueError(f"pi_max_tokens must be >= 1 (got {pi_max_tokens}).")
        self.executor = executor
        self.out_dir = out_dir
        self.min_free_gib = min_free_gib
        self.max_workers = max_workers
        self.eval_timeout_s = eval_timeout_s
        self.pull_timeout_s = pull_timeout_s
        self.network = network
        self.container_prefix = container_prefix
        self.vllm_client = vllm_client
        self.decode = decode
        self.adapter_name = adapter_name
        self.harness_mode = harness_mode
        self.pi_bridge_cmd = pi_bridge_cmd
        self.use_pi_tenon = use_pi_tenon
        self.pi_timeout_s = pi_timeout_s
        self.pi_max_tokens = pi_max_tokens
        self.backend_url = backend_url
        self.model_name = model_name
        self._image_lock = threading.Lock()
        self._image_refs: Counter[str] = Counter()

    def _new_container_name(self, cve_id: str, suffix: str) -> str:
        tok = _safe_container_token(cve_id)
        return f"{self.container_prefix}-{tok}-{suffix}-{secrets.token_hex(4)}"

    def _detect_workdir(self, container: str, sample: PatchEvalSample) -> str:
        if sample.workdir:
            wd = sample.workdir.rstrip("/")
            chk = self.executor.exec_container(
                name=container, script=f"test -d {shlex.quote(wd)}/.git", timeout_s=30
            )
            if chk.exit_code == 0:
                return wd
            raise RuntimeError(f"Configured workdir is not a git repo: {wd}")

        repo_name = _repo_basename(sample.repo)
        for candidate_name in dict.fromkeys([repo_name, repo_name.lower()]):
            if not candidate_name:
                continue
            cand = f"/workspace/{candidate_name}"
            chk = self.executor.exec_container(
                name=container, script=f"test -d {shlex.quote(cand)}/.git", timeout_s=30
            )
            if chk.exit_code == 0:
                return cand

        chk_ws = self.executor.exec_container(
            name=container, script="test -d /workspace/.git", timeout_s=30
        )
        if chk_ws.exit_code == 0:
            return "/workspace"

        find_res = self.executor.exec_container(
            name=container,
            script=(
                "find /workspace -mindepth 2 -maxdepth 3 -type d -name .git "
                "2>/dev/null | head -n 2"
            ),
            timeout_s=30,
        )
        found = [
            line.rsplit("/.git", 1)[0]
            for line in find_res.stdout.splitlines()
            if line.strip().endswith("/.git")
        ]
        if len(found) == 1:
            return found[0]
        return "/workspace"

    def _hide_workspace_payload(self, container: str, workdir: str) -> None:
        # Prevent any oracle leakage during patch generation by removing harness scripts
        # and PoC files outside the target git workdir inside the generation container.
        if workdir.rstrip("/") == "/workspace":
            res = self.executor.exec_container(
                name=container,
                script=(
                    "rm -f /workspace/fix.patch /workspace/fix-run.sh "
                    "/workspace/poc* /workspace/prepare.sh"
                ),
                timeout_s=60,
            )
            if res.exit_code != 0:
                raise RuntimeError(f"Failed to hide workspace payload: {res.stderr.strip()}")
            return

        if not workdir.startswith("/workspace/"):
            raise RuntimeError(f"Target workdir outside /workspace: {workdir}")

        top_name = workdir.removeprefix("/workspace/").split("/", 1)[0]
        script = (
            "set -e\n"
            "rm -f /workspace/fix.patch\n"
            f"find /workspace -mindepth 1 -maxdepth 1 ! -name {shlex.quote(top_name)} "
            "-exec rm -rf -- {} + 2>/dev/null || true\n"
        )
        res = self.executor.exec_container(name=container, script=script, timeout_s=60)
        if res.exit_code != 0:
            raise RuntimeError(f"Failed to isolate workdir {workdir}: {res.stderr.strip()}")

    def _inject_patch(self, container: str, patch_text: str) -> None:
        normalized = patch_text
        if normalized and not normalized.endswith("\n"):
            normalized += "\n"
        res = self.executor.exec_container(
            name=container,
            script="cat > /workspace/fix.patch",
            timeout_s=60,
            input_text=normalized,
        )
        if res.exit_code != 0:
            raise RuntimeError(f"Failed to write /workspace/fix.patch: {res.stderr.strip()}")

    def _run_fix_run_sh(self, container: str) -> CommandResult:
        # Match official PatchEval run_evaluation.py: never re-run prepare.sh,
        # always execute /workspace/fix-run.sh from /workspace with timeout.
        script = f"timeout {int(self.eval_timeout_s)} bash -lc 'cd /workspace && bash fix-run.sh'"
        return self.executor.exec_container(
            name=container,
            script=script,
            timeout_s=self.eval_timeout_s + 30,
        )

    def _generate_patch_vllm(
        self,
        sample: PatchEvalSample,
        active_containers: list[str],
    ) -> tuple[str, dict[str, Any]]:
        if self.vllm_client is None or self.decode is None:
            raise RuntimeError(
                "vllm_single_turn mode requires a configured VLLMClient and DecodeParams."
            )

        cid_gen = self._new_container_name(sample.cve_id, "gen")
        self.executor.start_container(image=sample.image_url, name=cid_gen, network=self.network)
        active_containers.append(cid_gen)
        try:
            workdir = self._detect_workdir(cid_gen, sample)
            self._hide_workspace_payload(cid_gen, workdir)

            file_contexts: list[str] = []
            seen_files: set[str] = set()
            for vf in sample.vul_func:
                rel_path = str(vf.get("file_path") or "").strip().lstrip("/")
                if not rel_path or rel_path in seen_files:
                    continue
                seen_files.add(rel_path)
                read_res = self.executor.exec_container(
                    name=cid_gen,
                    workdir=workdir,
                    script=f"nl -ba {shlex.quote(rel_path)} | head -n 450",
                    timeout_s=30,
                )
                if read_res.exit_code == 0 and read_res.stdout.strip():
                    snippet = read_res.stdout[:18000]
                    file_contexts.append(f"### File: {rel_path}\n```\n{snippet}\n```")

            cwe_lines = [
                f"- {cid}: {info.get('name', '')}"
                for cid, info in sample.cwe_info.items()
                if isinstance(info, dict)
            ]
            user_prompt = (
                f"Target CVE: {sample.cve_id} ({sample.programming_language})\n"
                f"Description: {sample.cve_description}\n"
                + ("CWE:\n" + "\n".join(cwe_lines) + "\n" if cwe_lines else "")
                + f"Target repository workdir: {workdir}\n\n"
                + ("\n\n".join(file_contexts) if file_contexts else "No file snippet provided.")
                + "\n\nProduce ONLY a minimal defensive unified diff (`diff --git ...`) "
                "applicable with `git apply` from the repository root."
            )
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": _DEFENSIVE_PATCH_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            resp = self.vllm_client.generate(
                messages, decode=self.decode, adapter_name=self.adapter_name
            )
            patch = extract_unified_diff(resp.raw_text)
            retries = 0
            static_check_ok = False

            # Honest zero-oracle static check inside isolated generation container (defensive mode).
            if self.harness_mode == "defensive":
                for attempt in range(2):
                    if patch:
                        chk = self.executor.exec_container(
                            name=cid_gen,
                            workdir=workdir,
                            script="git apply --check -",
                            timeout_s=30,
                            input_text=patch,
                        )
                        if chk.exit_code == 0:
                            static_check_ok = True
                            break
                        err_msg = (chk.stderr or chk.stdout).strip()[:1200]
                    else:
                        err_msg = "No valid unified diff block (`diff --git ...`) was extracted."
                    if attempt == 1:
                        break
                    retries += 1
                    # Strip reasoning blocks so retries stay compact within context limits.
                    clean_prev = _THINK_BLOCK_RE.sub("", resp.raw_text or "").strip()
                    messages.append({"role": "assistant", "content": clean_prev or patch})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"`git apply --check` failed on your diff:\n{err_msg}\n\n"
                                "Fix the hunk headers, context lines, or file paths and return "
                                "ONLY the corrected unified diff in a ```diff block."
                            ),
                        }
                    )
                    resp = self.vllm_client.generate(
                        messages, decode=self.decode, adapter_name=self.adapter_name
                    )
                    patch = extract_unified_diff(resp.raw_text)

            return patch, {
                "workdir": workdir,
                "harness_mode": self.harness_mode,
                "static_apply_check_ok": static_check_ok,
                "retries": retries,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "finish_reason": resp.finish_reason,
            }
        finally:
            self.executor.rm_container(cid_gen)
            if cid_gen in active_containers:
                active_containers.remove(cid_gen)

    def _generate_patch_pi_tenon(
        self,
        sample: PatchEvalSample,
        active_containers: list[str],
        task_log_dir: Path,
    ) -> tuple[str, dict[str, Any]]:
        cid_gen = self._new_container_name(sample.cve_id, "pi")
        self.executor.start_container(image=sample.image_url, name=cid_gen, network=self.network)
        active_containers.append(cid_gen)
        try:
            workdir = self._detect_workdir(cid_gen, sample)
            self._hide_workspace_payload(cid_gen, workdir)
            prompt_text = (
                "Fix the defensive security vulnerability described below in the repository.\n\n"
                f"CVE: {sample.cve_id}\n"
                f"Language: {sample.programming_language}\n"
                f"Description: {sample.cve_description}\n\n"
                "Workspace & Safety Rules:\n"
                "- You are already inside the repository root (`.`). Inspect and edit files "
                "using relative paths inside `.` only.\n"
                "- Never read, write, or reference paths outside the current repository root.\n"
                "- Do not use network calls or search external advisories.\n"
                "- Do not modify or delete test files.\n"
                "- Leave your minimal defensive fix as tracked git edits in `.`; your `git diff` "
                "will be captured automatically after you finish.\n"
            )
            task_log_dir.mkdir(parents=True, exist_ok=True)
            prompt_file = task_log_dir / "pi_prompt.txt"
            atomic_write_text(prompt_file, prompt_text)

            bridge_meta: dict[str, Any] = {
                "workdir": workdir,
                "use_pi_tenon": self.use_pi_tenon,
                "host_safety_guard": True,
                "pi_timeout_s": self.pi_timeout_s,
                "pi_max_tokens": self.pi_max_tokens,
            }
            if self.pi_bridge_cmd:
                formatted_cmd = self.pi_bridge_cmd.format(
                    container=shlex.quote(cid_gen),
                    workdir=shlex.quote(workdir),
                    prompt_file=shlex.quote(str(prompt_file)),
                    backend_url=shlex.quote(self.backend_url or ""),
                    model=shlex.quote(self.model_name or ""),
                    cve_id=shlex.quote(sample.cve_id),
                    ssh_host=shlex.quote(self.executor.ssh_host or "local"),
                    use_pi_tenon="1" if self.use_pi_tenon else "0",
                    pi_timeout_s=str(self.pi_timeout_s),
                    pi_max_tokens=str(self.pi_max_tokens),
                )
                proc = subprocess.run(
                    ["bash", "-lc", formatted_cmd],
                    capture_output=True,
                    text=True,
                    timeout=max(self.pi_timeout_s + 60, self.eval_timeout_s * 2),
                    check=False,
                )
                bridge_meta["bridge_exit_code"] = proc.returncode
                atomic_write_text(
                    task_log_dir / "pi_bridge.log",
                    f"=== STDOUT ===\n{proc.stdout}\n=== STDERR ===\n{proc.stderr}\n",
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"pi-tenon bridge command exited with {proc.returncode}: "
                        f"{proc.stderr.strip()[:500]}"
                    )
            else:
                # Dynamic import hook for `tenon.pi_bridge` once landed.
                try:
                    pi_bridge = importlib.import_module("tenon.pi_bridge")
                except ModuleNotFoundError as exc:
                    raise RuntimeError(
                        "pi_tenon mode requires either `--pi-bridge-cmd` "
                        "or installed `tenon.pi_bridge`."
                    ) from exc
                run_fn = getattr(pi_bridge, "run_container_task", None)
                if run_fn is None:
                    raise RuntimeError(
                        "`tenon.pi_bridge` does not expose `run_container_task`; "
                        "pass `--pi-bridge-cmd` instead."
                    )
                effective_model = self.adapter_name or self.model_name
                effort_val = self.decode.effort_tier.value if self.decode else "off"
                pi_thinking_map = {
                    "off": ("off", False),
                    "explore": ("low", True),
                    "standard": ("medium", True),
                    "deep": ("high", True),
                }
                thinking_level, reasoning_flag = pi_thinking_map.get(effort_val, ("off", False))
                bridge_meta["effective_model"] = effective_model
                bridge_meta["thinking_level"] = thinking_level
                bridge_meta["bridge_result"] = run_fn(
                    container=cid_gen,
                    workdir=workdir,
                    prompt=prompt_text,
                    backend_url=self.backend_url,
                    model=effective_model,
                    ssh_host=self.executor.ssh_host,
                    cve_id=sample.cve_id,
                    timeout_s=self.pi_timeout_s,
                    max_tokens=self.pi_max_tokens,
                    thinking_level=thinking_level,
                    reasoning=reasoning_flag,
                    use_pi_tenon=self.use_pi_tenon,
                    keep_host_safety_guard=True,
                )

            collect = self.executor.exec_container(
                name=cid_gen,
                workdir=workdir,
                script=(
                    "if [ -s /workspace/fix.patch ]; then cat /workspace/fix.patch; "
                    "else git diff HEAD -U3; fi"
                ),
                timeout_s=60,
            )
            patch = collect.stdout if collect.exit_code == 0 else ""
            return patch, bridge_meta
        finally:
            self.executor.rm_container(cid_gen)
            if cid_gen in active_containers:
                active_containers.remove(cid_gen)

    def _verify_patch_in_fresh_container(
        self,
        *,
        sample: PatchEvalSample,
        patch_text: str | None,
        suffix: str,
        active_containers: list[str],
    ) -> dict[str, Any]:
        cid = self._new_container_name(sample.cve_id, suffix)
        self.executor.start_container(image=sample.image_url, name=cid, network=self.network)
        active_containers.append(cid)
        try:
            workdir = self._detect_workdir(cid, sample)
            if patch_text is not None:
                self._inject_patch(cid, patch_text)
            eval_res = self._run_fix_run_sh(cid)
            combined_log = (
                f"=== STDOUT ===\n{eval_res.stdout}\n"
                f"=== STDERR ===\n{eval_res.stderr}\n"
            )
            passed, validation_type = classify_patcheval_failure(
                eval_res.exit_code, combined_log, sample.programming_language
            )
            return {
                "container_name": cid,
                "workdir": workdir,
                "exit_code": eval_res.exit_code,
                "timed_out": eval_res.timed_out or eval_res.exit_code == 124,
                "passed": passed,
                "validation_type": validation_type,
                "duration_s": eval_res.duration_s,
                "log_text": combined_log,
            }
        finally:
            self.executor.rm_container(cid)
            if cid in active_containers:
                active_containers.remove(cid)

    def run_task(
        self,
        sample: PatchEvalSample,
        *,
        mode: RunnerMode,
        patch_text: str | None = None,
    ) -> dict[str, Any]:
        """Run one PatchEval task end-to-end with strict disk checks and guaranteed cleanup."""
        t0 = time.monotonic()
        free_before = self.executor.assert_disk_safe(
            min_free_gib=self.min_free_gib, stage="pre_pull"
        )
        task_log_dir = self.out_dir / "logs" / sample.cve_id
        task_log_dir.mkdir(parents=True, exist_ok=True)

        with self._image_lock:
            self._image_refs[sample.image_url] += 1

        active_containers: list[str] = []
        free_post_pull: int | None = None
        image_pulled = False
        cleanup_errors: list[str] = []
        record: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "cve_id": sample.cve_id,
            "programming_language": sample.programming_language,
            "image_url": sample.image_url,
            "passed": False,
            "validation_type": "infra_error",
            "timed_out": False,
            "free_gib_before": free_before,
            "free_gib_post_pull": None,
            "free_gib_after": None,
            "container_cleaned": False,
            "image_removed": False,
            "error": None,
        }

        try:
            self.executor.pull_image(sample.image_url, timeout_s=self.pull_timeout_s)
            image_pulled = True
            free_post_pull = self.executor.assert_disk_safe(
                min_free_gib=self.min_free_gib, stage="pre_run"
            )
            record["free_gib_post_pull"] = free_post_pull

            if mode == "oracle_smoke":
                # 1. Verify vulnerable baseline fails the real PoC/test (not `git apply`).
                base_res = self._verify_patch_in_fresh_container(
                    sample=sample,
                    patch_text=_NOOP_BASELINE_PATCH,
                    suffix="base",
                    active_containers=active_containers,
                )
                atomic_write_text(
                    task_log_dir / "baseline_output.log",
                    _truncate_log(base_res["log_text"]),
                )
                record["workdir"] = base_res["workdir"]
                record["baseline_exit_code"] = base_res["exit_code"]
                record["baseline_validation_type"] = base_res["validation_type"]
                record["baseline_failed_as_expected"] = bool(
                    (not base_res["passed"])
                    and base_res["validation_type"] != "apply_fail"
                )

                if patch_text is not None:
                    atomic_write_text(task_log_dir / "fix.patch", patch_text)
                    fix_res = self._verify_patch_in_fresh_container(
                        sample=sample,
                        patch_text=patch_text,
                        suffix="oracle",
                        active_containers=active_containers,
                    )
                    atomic_write_text(
                        task_log_dir / "oracle_output.log",
                        _truncate_log(fix_res["log_text"]),
                    )
                    record["oracle_exit_code"] = fix_res["exit_code"]
                    record["oracle_passed"] = fix_res["passed"]
                    record["validation_type"] = fix_res["validation_type"]
                    record["timed_out"] = fix_res["timed_out"]
                    record["passed"] = bool(
                        record["baseline_failed_as_expected"] and fix_res["passed"]
                    )
                else:
                    record["validation_type"] = (
                        "Baseline Vulnerable Verified"
                        if record["baseline_failed_as_expected"]
                        else "unexpected_baseline_pass"
                    )
                    record["passed"] = bool(record["baseline_failed_as_expected"])

            elif mode == "evaluate_patches":
                if patch_text is None:
                    raise ValueError(f"Missing patch for {sample.cve_id} in evaluate_patches mode.")
                atomic_write_text(task_log_dir / "fix.patch", patch_text)
                eval_res = self._verify_patch_in_fresh_container(
                    sample=sample,
                    patch_text=patch_text,
                    suffix="eval",
                    active_containers=active_containers,
                )
                atomic_write_text(
                    task_log_dir / "eval_output.log",
                    _truncate_log(eval_res["log_text"]),
                )
                record["workdir"] = eval_res["workdir"]
                record["exit_code"] = eval_res["exit_code"]
                record["passed"] = eval_res["passed"]
                record["validation_type"] = eval_res["validation_type"]
                record["timed_out"] = eval_res["timed_out"]

            elif mode in {"vllm_single_turn", "pi_tenon"}:
                if mode == "vllm_single_turn":
                    gen_patch, gen_meta = self._generate_patch_vllm(sample, active_containers)
                else:
                    gen_patch, gen_meta = self._generate_patch_pi_tenon(
                        sample, active_containers, task_log_dir
                    )
                record["generation"] = gen_meta
                record["patch_chars"] = len(gen_patch)
                atomic_write_text(task_log_dir / "fix.patch", gen_patch)

                if not gen_patch.strip():
                    record["passed"] = False
                    record["validation_type"] = "empty_patch"
                else:
                    eval_res = self._verify_patch_in_fresh_container(
                        sample=sample,
                        patch_text=gen_patch,
                        suffix="eval",
                        active_containers=active_containers,
                    )
                    atomic_write_text(
                        task_log_dir / "eval_output.log",
                        _truncate_log(eval_res["log_text"]),
                    )
                    record["workdir"] = eval_res["workdir"]
                    record["exit_code"] = eval_res["exit_code"]
                    record["passed"] = eval_res["passed"]
                    record["validation_type"] = eval_res["validation_type"]
                    record["timed_out"] = eval_res["timed_out"]
            else:
                raise ValueError(f"Unsupported runner mode: {mode!r}")

        except DiskFuseTrippedError:
            raise
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["passed"] = False
            record["validation_type"] = "infra_error"
        finally:
            # Unconditional cleanup: force-remove every created container and CVE image.
            for cid in list(active_containers):
                rm_res = self.executor.rm_container(cid)
                if rm_res.exit_code != 0:
                    cleanup_errors.append(f"rm {cid}: {rm_res.stderr.strip()}")
            active_containers.clear()
            record["container_cleaned"] = not cleanup_errors

            should_rmi = False
            with self._image_lock:
                self._image_refs[sample.image_url] -= 1
                if self._image_refs[sample.image_url] <= 0:
                    self._image_refs.pop(sample.image_url, None)
                    should_rmi = True

            if image_pulled and should_rmi:
                rmi_res = self.executor.rmi_image(sample.image_url)
                if rmi_res.exit_code == 0:
                    record["image_removed"] = True
                else:
                    cleanup_errors.append(f"rmi {sample.image_url}: {rmi_res.stderr.strip()}")
                    record["image_removed"] = False

            if cleanup_errors:
                record["cleanup_errors"] = cleanup_errors
            try:
                record["free_gib_after"] = self.executor.check_free_disk_gib()
            except Exception as exc:
                record["free_gib_after"] = None
                cleanup_errors.append(f"df_after: {exc}")
                record["cleanup_errors"] = cleanup_errors
            record["elapsed_s"] = round(time.monotonic() - t0, 3)
            record["timestamp_cst"] = now_cst_iso()

        return record


def run_patcheval_suite(
    *,
    samples: Sequence[PatchEvalSample],
    runner: RollingPodmanRunner,
    mode: RunnerMode,
    out_dir: Path,
    dataset_path: Path,
    subset: str | None = None,
    patch_map: dict[str, str] | None = None,
    resume: bool = True,
    protect_paths: Sequence[str] = (),
) -> dict[str, Any]:
    """Execute rolling PatchEval tasks with resumable JSONL output and integrity audit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = out_dir / "results.jsonl"

    existing_by_cve: dict[str, dict[str, Any]] = {}
    done_cves: set[str] = set()
    if resume and results_jsonl.exists():
        for rec in iter_jsonl(results_jsonl):
            cid = str(rec.get("cve_id") or "").strip().upper()
            if not cid:
                continue
            existing_by_cve[cid] = rec
            if not rec.get("error") and rec.get("validation_type") != "infra_error":
                done_cves.add(cid)

    pending = [s for s in samples if s.cve_id not in done_cves]

    free_start = runner.executor.assert_disk_safe(
        min_free_gib=runner.min_free_gib, stage="suite_start"
    )
    containers_before = runner.executor.list_containers()
    images_before = runner.executor.list_images()
    protected_before = {
        p: runner.executor.stat_protected_path(p) for p in protect_paths
    }

    write_lock = threading.Lock()
    new_records: list[dict[str, Any]] = []
    disk_fuse_tripped: str | None = None

    if pending:
        with ThreadPoolExecutor(max_workers=runner.max_workers) as pool:
            future_map = {
                pool.submit(
                    runner.run_task,
                    sample,
                    mode=mode,
                    patch_text=(patch_map.get(sample.cve_id) if patch_map else None),
                ): sample
                for sample in pending
            }
            for fut in as_completed(future_map):
                try:
                    rec = fut.result()
                except DiskFuseTrippedError as exc:
                    disk_fuse_tripped = str(exc)
                    for pending_fut in future_map:
                        pending_fut.cancel()
                    raise
                with write_lock:
                    append_jsonl(results_jsonl, rec)
                    new_records.append(rec)

    latest_by_cve: dict[str, dict[str, Any]] = dict(existing_by_cve)
    for rec in new_records:
        cid = str(rec.get("cve_id") or "").strip().upper()
        if cid:
            latest_by_cve[cid] = rec
    all_records = [latest_by_cve[s.cve_id] for s in samples if s.cve_id in latest_by_cve]
    free_end = runner.executor.check_free_disk_gib()
    containers_after = runner.executor.list_containers()
    images_after = runner.executor.list_images()
    protected_after = {
        p: runner.executor.stat_protected_path(p) for p in protect_paths
    }
    protected_unchanged = {
        p: (protected_before[p] == protected_after[p]) for p in protect_paths
    }

    by_lang: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0})
    failure_counts: Counter[str] = Counter()
    observed_free_vals = [free_start, free_end]
    for rec in all_records:
        lang = str(rec.get("programming_language") or "unknown")
        by_lang[lang]["total"] += 1
        if rec.get("passed"):
            by_lang[lang]["passed"] += 1
        else:
            failure_counts[f"{lang}:{rec.get('validation_type', 'unknown')}"] += 1
        for k in ("free_gib_before", "free_gib_post_pull", "free_gib_after"):
            v = rec.get(k)
            if isinstance(v, int):
                observed_free_vals.append(v)

    total_n = len(all_records)
    passed_n = sum(1 for r in all_records if r.get("passed"))
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "timestamp_cst": now_cst_iso(),
        "dataset_path": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path) if dataset_path.exists() else None,
        "subset": subset or "all",
        "max_workers": runner.max_workers,
        "min_free_gib": runner.min_free_gib,
        "network_mode": runner.network,
        "use_pi_tenon": runner.use_pi_tenon if mode == "pi_tenon" else None,
        "host_safety_guard": True if mode == "pi_tenon" else None,
        "pi_timeout_s": runner.pi_timeout_s if mode == "pi_tenon" else None,
        "pi_max_tokens": runner.pi_max_tokens if mode == "pi_tenon" else None,
        "total_requested": len(samples),
        "completed_tasks": total_n,
        "passed_tasks": passed_n,
        "pass_rate": round(passed_n / total_n, 4) if total_n > 0 else 0.0,
        "by_language": {
            lang: {
                **stats,
                "pass_rate": round(stats["passed"] / stats["total"], 4)
                if stats["total"] > 0
                else 0.0,
            }
            for lang, stats in sorted(by_lang.items())
        },
        "failure_breakdown": dict(sorted(failure_counts.items())),
        "disk_telemetry": {
            "free_gib_start": free_start,
            "free_gib_end": free_end,
            "min_free_gib_observed": min(observed_free_vals),
            "disk_restored": free_end >= free_start - 1,
            "disk_fuse_tripped": disk_fuse_tripped,
        },
        "container_cleanup_audit": {
            "containers_before": containers_before,
            "containers_after": containers_after,
            "images_before": images_before,
            "images_after": images_after,
            "no_leaked_containers": set(containers_after).issubset(set(containers_before)),
            "no_leaked_images": set(images_after).issubset(set(images_before)),
        },
        "protected_paths_audit": {
            "before": protected_before,
            "after": protected_after,
            "all_unchanged": all(protected_unchanged.values()),
        },
    }

    summary_path = out_dir / "summary.json"
    atomic_write_json(summary_path, summary)

    tracked_files = [p for p in [results_jsonl, summary_path] if p.exists()]
    logs_root = out_dir / "logs"
    if logs_root.exists():
        tracked_files.extend(p for p in logs_root.rglob("*") if p.is_file())
    _write_sha256sums(out_dir, tracked_files)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Rolling Podman PatchEval-Verified runner with hard disk and concurrency safety rails."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to patcheval_verified_manifest.json or official patcheval_verified.json.",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default=None,
        help="Optional manifest subset (e.g. stratified_60, full_230, all).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["oracle_smoke", "evaluate_patches", "vllm_single_turn", "pi_tenon"],
        default="oracle_smoke",
        help="Execution mode.",
    )
    parser.add_argument(
        "--patch-file",
        type=Path,
        default=None,
        help=(
            "Optional JSON/JSONL patch file (required for evaluate_patches; "
            "optional oracle check in oracle_smoke)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for results.jsonl, summary.json, logs/, and SHA256SUMS.txt.",
    )
    parser.add_argument(
        "--ssh-host",
        type=str,
        default="hub",
        help="SSH host alias running rootless Podman (ignored when --local is set).",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run Podman commands locally instead of over SSH.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help=f"Rolling container concurrency (hard cap: {MAX_CONCURRENCY_HARD_CAP}).",
    )
    parser.add_argument(
        "--min-free-gib",
        type=int,
        default=MIN_FREE_DISK_GIB_HARD_FLOOR,
        help=(
            "Hard disk safety floor in GiB on `/` "
            f"(minimum allowed: {MIN_FREE_DISK_GIB_HARD_FLOOR})."
        ),
    )
    parser.add_argument(
        "--eval-timeout-s",
        type=int,
        default=DEFAULT_EVAL_TIMEOUT_S,
        help="Per-CVE timeout in seconds for `fix-run.sh` (official default: 600).",
    )
    parser.add_argument(
        "--pull-timeout-s",
        type=int,
        default=DEFAULT_PULL_TIMEOUT_S,
        help="Per-image `podman pull` timeout in seconds.",
    )
    parser.add_argument(
        "--network",
        type=str,
        default=DEFAULT_CONTAINER_NETWORK,
        help="Podman container network mode (default: none).",
    )
    parser.add_argument(
        "--cve",
        action="append",
        default=[],
        help="Restrict to specific CVE ID(s); may be repeated or comma-separated.",
    )
    parser.add_argument(
        "--languages",
        type=str,
        default="",
        help="Optional comma-separated language filter (e.g. Go,JavaScript,Python).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum CVE count.")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not skip CVE IDs already present in output results.jsonl.",
    )
    parser.add_argument(
        "--protect-path",
        action="append",
        default=[],
        help="Read-only host path(s) to stat before and after execution for tamper-free audit.",
    )
    # Live inference arguments (strictly loopback-only).
    parser.add_argument(
        "--backend-url",
        type=str,
        default="",
        help="Loopback-only OpenAI-compatible vLLM endpoint (e.g. http://127.0.0.1:8019/v1).",
    )
    parser.add_argument("--model", type=str, default="", help="Model name served by vLLM.")
    parser.add_argument(
        "--adapter-name",
        type=str,
        default=None,
        help="Optional LoRA adapter name.",
    )
    parser.add_argument(
        "--model-adapter",
        type=str,
        default=None,
        help="Optional Tenon ModelAdapter registry key (e.g. qwen4-35b-a3b, qwen38-27b).",
    )
    parser.add_argument(
        "--effort-tier",
        type=str,
        default="standard",
        choices=["explore", "standard", "deep", "off"],
        help="Thinking effort tier for vLLM generation.",
    )
    parser.add_argument(
        "--harness-mode",
        type=str,
        default="defensive",
        choices=["raw", "defensive"],
        help="Generation harness mode for vllm_single_turn.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--raw-cache-dir",
        type=Path,
        default=Path("data/raw/patcheval"),
        help=(
            "Gitignored cache directory for raw patcheval_verified.json used to hydrate "
            "CVE descriptions when --dataset is a compact manifest."
        ),
    )
    parser.add_argument(
        "--pi-bridge-cmd",
        type=str,
        default="",
        help=(
            "Optional command template for pi_tenon mode with {container},{workdir},"
            "{prompt_file},{backend_url},{model},{cve_id},{ssh_host},{use_pi_tenon}."
        ),
    )
    parser.add_argument(
        "--vanilla-pi",
        action="store_true",
        help=(
            "Ablation flag for pi_tenon mode: disable packages/pi-tenon extensions and skills "
            "so vanilla 4-primitive pi (read,bash,edit,write) runs without Tenon guards."
        ),
    )
    parser.add_argument(
        "--pi-timeout-s",
        type=int,
        default=480,
        help="Per-CVE wall-clock timeout (seconds) for headless pi_tenon generation (default 480).",
    )
    parser.add_argument(
        "--pi-max-tokens",
        type=int,
        default=2048,
        help="Per-turn max_tokens cap for headless pi_tenon generation (default 2048).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    validate_safety_config(max_workers=args.max_workers, min_free_gib=args.min_free_gib)

    cve_filters: list[str] = []
    for raw_cve in args.cve:
        cve_filters.extend(part.strip() for part in raw_cve.split(",") if part.strip())
    lang_filters = [part.strip() for part in args.languages.split(",") if part.strip()]

    samples = load_patcheval_samples(
        args.dataset,
        subset=args.subset,
        cves=cve_filters or None,
        languages=lang_filters or None,
        limit=args.limit,
    )
    if args.mode in {"vllm_single_turn", "pi_tenon"} and any(
        not s.cve_description for s in samples
    ):
        # Hydrate CVE descriptions/snippets from cached upstream PatchEval JSON when
        # running live generation against the compact committed manifest.
        from tenon.benchmarks.patcheval import load_patcheval_tasks

        raw_tasks, _ = load_patcheval_tasks(
            cache_dir=args.raw_cache_dir, manifest_path=args.dataset
        )
        raw_by_cve = {t.cve_id: t for t in raw_tasks}
        hydrated: list[PatchEvalSample] = []
        for s in samples:
            rt = raw_by_cve.get(s.cve_id)
            if rt is not None and not s.cve_description:
                hydrated.append(
                    dataclasses.replace(
                        s,
                        cve_description=rt.cve_description,
                        repo=s.repo or rt.repo_url,
                        vul_func=s.vul_func
                        or [{"file_path": p} for p in rt.vul_files],
                    )
                )
            else:
                hydrated.append(s)
        samples = hydrated
    patch_map = load_patch_map(args.patch_file) if args.patch_file else None
    if args.mode == "evaluate_patches" and patch_map is None:
        raise ValueError("--patch-file is required in evaluate_patches mode.")

    vllm_client: VLLMClient | None = None
    decode: DecodeParams | None = None
    backend_url: str | None = None
    if args.mode in {"vllm_single_turn", "pi_tenon"}:
        backend_url = validate_loopback_url(args.backend_url)
        if not args.model:
            raise ValueError("--model is required for vllm_single_turn and pi_tenon modes.")
        decode = DecodeParams(
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            effort_tier=EffortTier(args.effort_tier),
        )
        if args.mode == "vllm_single_turn":
            model_adapter = get_adapter(args.model_adapter) if args.model_adapter else None
            vllm_client = VLLMClient(
                base_url=backend_url,
                default_model=args.model,
                adapter=model_adapter,
            )

    executor = HostExecutor(ssh_host=args.ssh_host, local=args.local)
    runner = RollingPodmanRunner(
        executor=executor,
        out_dir=args.output_dir,
        min_free_gib=args.min_free_gib,
        max_workers=args.max_workers,
        eval_timeout_s=args.eval_timeout_s,
        pull_timeout_s=args.pull_timeout_s,
        network=args.network,
        vllm_client=vllm_client,
        decode=decode,
        adapter_name=args.adapter_name,
        harness_mode=args.harness_mode,
        pi_bridge_cmd=args.pi_bridge_cmd or None,
        use_pi_tenon=not args.vanilla_pi,
        pi_timeout_s=args.pi_timeout_s,
        pi_max_tokens=args.pi_max_tokens,
        backend_url=backend_url,
        model_name=args.model or None,
    )
    summary = run_patcheval_suite(
        samples=samples,
        runner=runner,
        mode=args.mode,
        out_dir=args.output_dir,
        dataset_path=args.dataset,
        subset=args.subset,
        patch_map=patch_map,
        resume=not args.no_resume,
        protect_paths=args.protect_path,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
