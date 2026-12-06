from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tenon.core.io_utils import atomic_write_json
from tenon.core.time_utils import now_cst_compact, now_cst_iso

HIGH_MEM_SUPPORTED_GPUS: frozenset[str] = frozenset({"A100", "T4"})
SINGLE_SHAPE_GPUS: frozenset[str] = frozenset({"G4", "H100", "L4"})

_RSH_RUNNER = """import subprocess, sys
_p = subprocess.Popen(
    ["bash", "-lc", _CMD],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)
for _raw in iter(_p.stdout.readline, b""):
    sys.stdout.write(_raw.decode("utf-8", "replace"))
    sys.stdout.flush()
print("\\n__RSH_RC__=%d" % _p.wait())
sys.stdout.flush()
"""

_PROBE_HW_CMD = """q=$(nvidia-smi --query-gpu=name,memory.total \\
  --format=csv,noheader,nounits 2>/dev/null | head -1)
echo "GPU_NAME=${q%%,*}"
mib=${q##*,}
echo "GPU_MIB=${mib// /}"
echo "GPU_COUNT=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
echo "RAM_KIB=$(awk '/MemTotal/{print $2}' /proc/meminfo)"
echo "DISK_FREE_KIB=$(df -Pk /content | awk 'NR==2{print $4}')"
echo "MODELS_PRESENT=$(ls -1 /content/models 2>/dev/null | paste -sd, - || true)"
"""


class ColabUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    balance_units: float | None = None
    usage_rate_per_hr: float | None = None
    active_assignments: int = 0
    raw_output: str = ""


class ColabSession(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    raw_line: str


class HardwareProbe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpu_name: str = ""
    gpu_mib: int = 0
    gpu_count: int = 0
    ram_gib: float = 0.0
    disk_free_gib: float = 0.0
    models_present: list[str] = Field(default_factory=list)


class RshResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    returncode: int
    output: str
    sentinel_received: bool


class ColabError(RuntimeError):
    pass


class DiskBudgetError(ColabError):
    pass


def resolve_colab_ca_bundle(colab_bin: str = "colab") -> str | None:
    """Resolve certifi CA bundle inside google-colab-cli's own venv to bypass proxy CA errors."""
    candidates: list[Path] = []
    resolved = shutil.which(colab_bin)
    if resolved:
        try:
            first_line = Path(resolved).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            if first_line.startswith("#!"):
                interp = first_line[2:].strip().split()[0]
                if interp and Path(interp).is_file():
                    candidates.append(Path(interp))
        except (OSError, IndexError):
            pass
    uv_tool_py = (
        Path.home() / ".local" / "share" / "uv" / "tools" / "google-colab-cli" / "bin" / "python"
    )
    candidates.append(uv_tool_py)

    for py_path in candidates:
        if not py_path.is_file():
            continue
        try:
            proc = subprocess.run(
                [str(py_path), "-c", "import certifi; print(certifi.where())"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            ca_path = proc.stdout.strip()
            if proc.returncode == 0 and ca_path and Path(ca_path).is_file():
                return ca_path
        except OSError:
            continue
    return None


def parse_usage_output(output: str) -> ColabUsage:
    bal_match = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", output)
    rate_match = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", output)
    active_match = re.search(r"Active assignments:\s*(\d+)", output)
    return ColabUsage(
        balance_units=float(bal_match.group(1)) if bal_match else None,
        usage_rate_per_hr=float(rate_match.group(1)) if rate_match else None,
        active_assignments=int(active_match.group(1)) if active_match else 0,
        raw_output=output,
    )


def parse_sessions_output(output: str) -> list[ColabSession]:
    sessions: list[ColabSession] = []
    for line in output.splitlines():
        m = re.match(r"^\[([^\]]+)\].*Hardware:", line.strip())
        if m:
            sessions.append(ColabSession(name=m.group(1), raw_line=line.strip()))
    return sessions


def parse_hardware_probe(output: str) -> HardwareProbe:
    kv: dict[str, str] = {}
    for line in output.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    ram_kib = int(kv.get("RAM_KIB", "0") or "0")
    disk_kib = int(kv.get("DISK_FREE_KIB", "0") or "0")
    models_raw = kv.get("MODELS_PRESENT", "")
    models = [m.strip() for m in models_raw.split(",") if m.strip()]
    return HardwareProbe(
        gpu_name=kv.get("GPU_NAME", ""),
        gpu_mib=int(kv.get("GPU_MIB", "0") or "0"),
        gpu_count=int(kv.get("GPU_COUNT", "0") or "0"),
        ram_gib=round(ram_kib / (1024 * 1024), 2),
        disk_free_gib=round(disk_kib / (1024 * 1024), 2),
        models_present=models,
    )


def build_new_session_args(
    colab_bin: str,
    session: str,
    gpu: str,
    *,
    high_mem: bool | None = None,
) -> list[str]:
    gpu_upper = gpu.upper()
    if high_mem is True and gpu_upper in SINGLE_SHAPE_GPUS:
        raise ValueError(
            f"GPU '{gpu_upper}' is a single-shape machine; passing --high-mem returns HTTP 400."
        )
    use_high_mem = (gpu_upper in HIGH_MEM_SUPPORTED_GPUS) if high_mem is None else high_mem
    cmd = [colab_bin, "new", "-s", session, "--gpu", gpu_upper]
    if use_high_mem:
        cmd.append("--high-mem")
    return cmd


def validate_disk_budget(
    probe: HardwareProbe,
    *,
    target_model_dir: str,
    required_free_gib: float,
) -> None:
    existing = set(probe.models_present)
    # Never allow co-resident large base checkpoints (e.g. Qwen4 BF16 + FP8 = 174 GB -> disk full).
    conflicting = [
        m
        for m in existing
        if m != target_model_dir and any(tok in m.lower() for tok in ("qwen4", "qwen3.8", "qwen38"))
    ]
    if conflicting:
        raise DiskBudgetError(
            f"Conflicting large base model(s) already on /content/models: {conflicting}. "
            f"Remove them before downloading '{target_model_dir}' to prevent filling /content."
        )
    if target_model_dir not in existing and probe.disk_free_gib < required_free_gib:
        raise DiskBudgetError(
            f"Insufficient /content disk space: {probe.disk_free_gib:.1f} GiB free < "
            f"{required_free_gib:.1f} GiB required for '{target_model_dir}'."
        )


class ColabClient:
    """Safe, non-interactive Google Colab CLI controller with sentinel exit codes & auto-stop."""

    def __init__(
        self,
        *,
        colab_bin: str = "colab",
        ca_bundle: str | None = None,
        auto_resolve_ca: bool = True,
    ) -> None:
        self.colab_bin = colab_bin
        self._ca_bundle = (
            ca_bundle
            if ca_bundle is not None
            else (resolve_colab_ca_bundle(colab_bin) if auto_resolve_ca else None)
        )

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        if self._ca_bundle:
            env["REQUESTS_CA_BUNDLE"] = self._ca_bundle
            env["SSL_CERT_FILE"] = self._ca_bundle
        env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
        return env

    def _run(
        self,
        args: list[str],
        *,
        input_text: str | None = None,
        timeout: int = 300,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            args,
            input=input_text,
            capture_output=True,
            text=True,
            env=self._env(),
            timeout=timeout,
            check=False,
        )

    def usage(self) -> ColabUsage:
        proc = self._run([self.colab_bin, "usage"], timeout=60)
        combined = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0:
            raise ColabError(f"colab usage failed (rc={proc.returncode}): {combined.strip()}")
        return parse_usage_output(combined)

    def sessions(self) -> list[ColabSession]:
        proc = self._run([self.colab_bin, "sessions"], timeout=60)
        combined = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0:
            raise ColabError(f"colab sessions failed (rc={proc.returncode}): {combined.strip()}")
        return parse_sessions_output(combined)

    def rsh(
        self,
        session: str,
        cmd: str,
        *,
        idle_timeout: int = 600,
    ) -> RshResult:
        # Wrap bash in Python via `colab exec` to avoid rate-limited SSH and capture true rc.
        payload = f"_CMD = {json.dumps(cmd)}\n{_RSH_RUNNER}\n"
        proc_timeout = None if idle_timeout <= 0 else idle_timeout + 120
        proc = subprocess.run(
            [self.colab_bin, "exec", "-s", session, "--timeout", str(idle_timeout)],
            input=payload,
            capture_output=True,
            text=True,
            env=self._env(),
            timeout=proc_timeout,
            check=False,
        )
        raw = (proc.stdout or "") + (proc.stderr or "")
        sentinel_rc: int | None = None
        cleaned_lines: list[str] = []
        for line in raw.splitlines():
            m = re.match(r"^__RSH_RC__=(\d+)\s*$", line.strip())
            if m:
                sentinel_rc = int(m.group(1))
            else:
                cleaned_lines.append(line)
        if sentinel_rc is None:
            return RshResult(
                returncode=255, output="\n".join(cleaned_lines), sentinel_received=False
            )
        return RshResult(
            returncode=sentinel_rc,
            output="\n".join(cleaned_lines),
            sentinel_received=True,
        )

    def probe_hardware(
        self, session: str, *, retries: int = 3, retry_sleep: float = 5.0
    ) -> HardwareProbe:
        last_output = ""
        for attempt in range(retries):
            res = self.rsh(session, _PROBE_HW_CMD, idle_timeout=120)
            last_output = res.output
            if res.sentinel_received and res.returncode == 0:
                probe = parse_hardware_probe(res.output)
                if probe.gpu_mib > 0:
                    return probe
            if attempt + 1 < retries:
                time.sleep(retry_sleep)
        raise ColabError(f"Hardware probe failed on session '{session}': {last_output.strip()}")

    def start(
        self,
        session: str,
        gpu: str,
        *,
        min_vram_mib: int = 0,
        high_mem: bool | None = None,
        fallback_gpus: list[str] | None = None,
        max_rounds: int = 3,
        warmup_seconds: float = 6.0,
        retry_sleep: float = 10.0,
        reuse_existing: bool = False,
    ) -> HardwareProbe:
        if any(s.name == session for s in self.sessions()):
            if reuse_existing:
                probe = self.probe_hardware(session, retries=3, retry_sleep=2.0)
                if probe.gpu_mib < min_vram_mib:
                    raise ColabError(
                        f"Existing session '{session}' has {probe.gpu_mib} MiB < "
                        f"min_vram_mib={min_vram_mib}."
                    )
                return probe
            raise ColabError(
                f"Session '{session}' already exists; pass reuse_existing=True to reuse it "
                f"or stop it via `colab stop -s {session}`."
            )
        gpu_order = [gpu, *(fallback_gpus or [])]
        last_err = ""
        for _round in range(1, max_rounds + 1):
            for candidate_gpu in gpu_order:
                hm = high_mem if candidate_gpu.upper() == gpu.upper() else None
                cmd = build_new_session_args(self.colab_bin, session, candidate_gpu, high_mem=hm)
                proc = self._run(cmd, timeout=180)
                if proc.returncode != 0:
                    last_err = ((proc.stdout or "") + (proc.stderr or "")).strip()
                    continue
                if warmup_seconds > 0:
                    time.sleep(warmup_seconds)
                try:
                    probe = self.probe_hardware(
                        session, retries=3, retry_sleep=max(1.0, warmup_seconds)
                    )
                except ColabError as exc:
                    last_err = str(exc)
                    self.stop(session, verify_stopped=False)
                    continue
                if probe.gpu_mib >= min_vram_mib:
                    return probe
                last_err = (
                    f"Session '{session}' got {probe.gpu_name} ({probe.gpu_mib} MiB) "
                    f"< min_vram_mib={min_vram_mib}"
                )
                self.stop(session, verify_stopped=False)
            if _round < max_rounds and retry_sleep > 0:
                time.sleep(retry_sleep)
        raise ColabError(
            f"Failed to provision session '{session}' with {gpu_order} "
            f"after {max_rounds} rounds: {last_err}"
        )

    def stop(self, session: str, *, verify_stopped: bool = True) -> None:
        proc = self._run([self.colab_bin, "stop", "-s", session], timeout=120)
        if proc.returncode != 0:
            combined = ((proc.stdout or "") + (proc.stderr or "")).strip()
            if "not found" not in combined.lower() and "no active" not in combined.lower():
                raise ColabError(
                    f"colab stop -s {session} failed (rc={proc.returncode}): {combined}"
                )
        if verify_stopped:
            remaining = [s.name for s in self.sessions() if s.name == session]
            if remaining:
                raise ColabError(f"Session '{session}' still active after stop!")

    def upload(self, session: str, local_path: str | Path, remote_path: str) -> None:
        proc = self._run(
            [self.colab_bin, "upload", "-s", session, str(local_path), remote_path],
            timeout=600,
        )
        if proc.returncode != 0:
            combined = ((proc.stdout or "") + (proc.stderr or "")).strip()
            raise ColabError(f"colab upload failed (rc={proc.returncode}): {combined}")

    def download(self, session: str, remote_path: str, local_path: str | Path) -> Path:
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        proc = self._run(
            [self.colab_bin, "download", "-s", session, remote_path, str(dst)],
            timeout=600,
        )
        if proc.returncode != 0:
            combined = ((proc.stdout or "") + (proc.stderr or "")).strip()
            raise ColabError(f"colab download failed (rc={proc.returncode}): {combined}")
        return dst

    def check_disk_headroom(
        self,
        session: str,
        *,
        target_model_dir: str,
        required_free_gib: float,
    ) -> HardwareProbe:
        probe = self.probe_hardware(session, retries=1, retry_sleep=0.0)
        validate_disk_budget(
            probe,
            target_model_dir=target_model_dir,
            required_free_gib=required_free_gib,
        )
        return probe

    def sync_code(
        self,
        session: str,
        repo_root: str | Path,
        *,
        remote_dir: str = "/content/tenon",
    ) -> None:
        root = Path(repo_root)
        include_paths = ["pyproject.toml", "README.md", "src", "tests", "scripts"]
        exclude_parts = {
            ".git",
            ".venv",
            "__pycache__",
            ".pytest_cache",
            "runs",
            "hf_token",
        }
        with tempfile.NamedTemporaryFile(
            prefix="tenon_sync_", suffix=".tar.gz", delete=False
        ) as tf:
            tar_path = Path(tf.name)
        try:
            with tarfile.open(tar_path, "w:gz") as tar:
                for rel in include_paths:
                    full = root / rel
                    if not full.exists():
                        continue

                    def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
                        parts = set(Path(ti.name).parts)
                        if parts & exclude_parts or ti.name.endswith(
                            (".pyc", ".safetensors", ".pt", ".bin")
                        ):
                            return None
                        return ti

                    tar.add(full, arcname=rel, filter=_filter)
            remote_tar = "/content/tenon_sync.tar.gz"
            self.upload(session, tar_path, remote_tar)
            res = self.rsh(
                session,
                (
                    f"set -euo pipefail; mkdir -p {remote_dir}; "
                    f"tar -xzf {remote_tar} -C {remote_dir}; rm -f {remote_tar}; "
                    f"chmod +x {remote_dir}/scripts/colab/*.sh 2>/dev/null || true"
                ),
                idle_timeout=180,
            )
            if res.returncode != 0:
                raise ColabError(f"Failed to unpack code on Colab: {res.output}")
        finally:
            tar_path.unlink(missing_ok=True)

    def pull_artifacts(
        self,
        session: str,
        remote_dir: str,
        local_dir: str | Path,
    ) -> Path:
        dst = Path(local_dir)
        dst.mkdir(parents=True, exist_ok=True)
        remote_tar = f"/content/tenon_pull_{now_cst_compact()}.tar.gz"
        res = self.rsh(
            session,
            f"set -euo pipefail; tar -czf {remote_tar} -C {remote_dir} .",
            idle_timeout=300,
        )
        if res.returncode != 0:
            raise ColabError(f"Failed to pack remote artifacts from {remote_dir}: {res.output}")
        local_tar = dst / "pull_bundle.tar.gz"
        try:
            self.download(session, remote_tar, local_tar)
            with tarfile.open(local_tar, "r:gz") as tar:
                tar.extractall(dst, filter="data")
        finally:
            local_tar.unlink(missing_ok=True)
            self.rsh(session, f"rm -f {remote_tar}", idle_timeout=60)
        return dst

    @contextlib.contextmanager
    def session_context(
        self,
        session: str,
        gpu: str,
        *,
        min_vram_mib: int = 0,
        high_mem: bool | None = None,
        fallback_gpus: list[str] | None = None,
        billing_output_path: str | Path | None = None,
        warmup_seconds: float = 6.0,
        stop_on_exit: bool = False,
        reuse_existing: bool = True,
    ) -> Iterator[HardwareProbe]:
        """Acquire or reuse a Colab session; default stop_on_exit=False keeps G4/A100/H100 alive.

        Pass `stop_on_exit=True` for ephemeral T4/L4 smoke VMs so they release their slot promptly.
        """
        usage_before = self.usage()
        started_cst = now_cst_iso()
        probe = self.start(
            session,
            gpu,
            min_vram_mib=min_vram_mib,
            high_mem=high_mem,
            fallback_gpus=fallback_gpus,
            warmup_seconds=warmup_seconds,
            reuse_existing=reuse_existing,
        )
        usage_running = self.usage()
        try:
            yield probe
        finally:
            try:
                if stop_on_exit:
                    self.stop(session, verify_stopped=True)
            finally:
                usage_after = self.usage()
                if billing_output_path is not None:
                    delta = None
                    if (
                        usage_before.balance_units is not None
                        and usage_after.balance_units is not None
                    ):
                        delta = round(usage_before.balance_units - usage_after.balance_units, 4)
                    record: dict[str, Any] = {
                        "session": session,
                        "gpu_requested": gpu,
                        "gpu_assigned": probe.gpu_name,
                        "gpu_mib": probe.gpu_mib,
                        "ram_gib": probe.ram_gib,
                        "disk_free_gib": probe.disk_free_gib,
                        "started_at_cst": started_cst,
                        "stopped_at_cst": now_cst_iso() if stop_on_exit else None,
                        "kept_alive": not stop_on_exit,
                        "balance_before": usage_before.balance_units,
                        "balance_after": usage_after.balance_units,
                        "rate_per_hr": usage_running.usage_rate_per_hr,
                        "compute_units_spent": delta,
                    }
                    atomic_write_json(billing_output_path, record)

    def run_job(
        self,
        *,
        session: str,
        gpu: str,
        script_path: str | Path,
        pull_dir: str | Path = Path("runs"),
        stop_on_exit: bool = False,
        repo_root: str | Path | None = None,
        remote_work_dir: str = "/content/work",
    ) -> int:
        """Provision or reuse a Colab session, sync code, execute script, and pull artifacts."""
        local_script = Path(script_path)
        if not local_script.is_file():
            raise FileNotFoundError(f"Colab job script not found: {local_script}")
        out_dir = Path(pull_dir) / f"{session}-{now_cst_compact()}"
        out_dir.mkdir(parents=True, exist_ok=True)
        root = Path(repo_root) if repo_root is not None else Path.cwd()
        with self.session_context(
            session,
            gpu,
            billing_output_path=out_dir / "billing.json",
            stop_on_exit=stop_on_exit,
            reuse_existing=True,
        ):
            self.sync_code(session, root, remote_dir="/content/tenon")
            remote_script = f"/content/work/{local_script.name}"
            self.rsh(session, f"mkdir -p {remote_work_dir}", idle_timeout=60)
            self.upload(session, local_script, remote_script)
            runner = "python3" if local_script.suffix == ".py" else "bash"
            res = self.rsh(
                session,
                f"set -euo pipefail; cd /content/tenon; {runner} {remote_script}",
                idle_timeout=1800,
            )
            (out_dir / "job.log").write_text(res.output, encoding="utf-8")
            try:
                self.pull_artifacts(session, remote_work_dir, out_dir)
            except ColabError:
                pass
            return res.returncode
