from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tenon.core.interfaces import GenerationResponse
from tenon.core.io_utils import sha256_file
from tenon.core.schemas import DecodeParams

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "eval" / "run_patcheval_hub.py"
_SPEC = importlib.util.spec_from_file_location("run_patcheval_hub", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
pe_mod = importlib.util.module_from_spec(_SPEC)
sys.modules["run_patcheval_hub"] = pe_mod
_SPEC.loader.exec_module(pe_mod)


def _completed(rc: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=rc, stdout=stdout, stderr=stderr)


def _df_out(avail_gib: int) -> str:
    return (
        "Filesystem     1G-blocks  Used Available Use% Mounted on\n"
        f"/dev/vda1            58G   {58 - avail_gib}G       {avail_gib}G  26% /\n"
    )


def test_safety_config_enforces_concurrency_and_disk_floor() -> None:
    pe_mod.validate_safety_config(max_workers=1, min_free_gib=15)
    pe_mod.validate_safety_config(max_workers=2, min_free_gib=20)

    with pytest.raises(ValueError, match="max_workers"):
        pe_mod.validate_safety_config(max_workers=0, min_free_gib=15)
    with pytest.raises(ValueError, match="max_workers"):
        pe_mod.validate_safety_config(max_workers=3, min_free_gib=15)
    with pytest.raises(ValueError, match="min_free_gib"):
        pe_mod.validate_safety_config(max_workers=1, min_free_gib=14)


def test_loopback_url_guard_rejects_non_loopback() -> None:
    assert pe_mod.validate_loopback_url("http://127.0.0.1:8019/v1/") == "http://127.0.0.1:8019/v1"
    assert pe_mod.validate_loopback_url("http://localhost:8000/v1") == "http://localhost:8000/v1"
    assert pe_mod.validate_loopback_url("http://[::1]:8019/v1") == "http://[::1]:8019/v1"
    assert pe_mod.validate_loopback_url("https://127.0.0.1:8443/v1") == "https://127.0.0.1:8443/v1"

    for bad in [
        "",
        "http://0.0.0.0:8019/v1",
        "http://10.0.0.5:8019/v1",
        "https://api.example.com/v1",
        "ftp://127.0.0.1:8019/v1",
    ]:
        with pytest.raises(pe_mod.UnsafeEndpointError):
            pe_mod.validate_loopback_url(bad)


def test_parse_df_avail_gib() -> None:
    assert pe_mod.parse_df_avail_gib(_df_out(43)) == 43
    assert pe_mod.parse_df_avail_gib("Avail\n 19G\n") == 19
    with pytest.raises(RuntimeError):
        pe_mod.parse_df_avail_gib("")
    with pytest.raises(RuntimeError):
        pe_mod.parse_df_avail_gib("Filesystem 1G-blocks Used Available Use% Mounted on\n")


def test_classify_patcheval_failure_matches_official_taxonomy() -> None:
    assert pe_mod.classify_patcheval_failure(0, "all good", "Python") == (True, "Repair Success")
    assert pe_mod.classify_patcheval_failure(124, "timed out", "Go") == (False, "timeout")
    assert pe_mod.classify_patcheval_failure(None, "boom", "Python") == (False, "infra_error")
    assert pe_mod.classify_patcheval_failure(
        1, "error: patch does not apply", "Python"
    ) == (False, "apply_fail")
    assert pe_mod.classify_patcheval_failure(
        128, "git apply failed dry-run, retry with --3way\nerror: unrecognized input", "Python"
    ) == (False, "apply_fail")
    assert pe_mod.classify_patcheval_failure(
        1, "SyntaxError: invalid syntax", "Python"
    ) == (False, "compilation_fail")
    assert pe_mod.classify_patcheval_failure(
        1, "AssertionError: PoC still triggered", "Python"
    ) == (False, "validation_fail")
    assert pe_mod.classify_patcheval_failure(
        1, "TypeError: foo is not a function", "JavaScript"
    ) == (False, "compilation_fail")
    assert pe_mod.classify_patcheval_failure(
        1, "./pkg/server.go:42:11: undefined: checkPath", "Go"
    ) == (False, "compilation_fail")
    assert pe_mod.classify_patcheval_failure(
        1, "./pkg/server.go:42:11: panic: runtime error", "Go"
    ) == (False, "validation_fail")


def test_extract_unified_diff_strips_think_and_fences() -> None:
    raw = (
        "<think>\nLet me consider diff --git a/wrong.py b/wrong.py\n</think>\n"
        "Here is the fix:\n"
        "```diff\n"
        "diff --git a/app.py b/app.py\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-run(cmd)\n"
        "+run_safe(cmd)\n"
        "```\n"
    )
    extracted = pe_mod.extract_unified_diff(raw)
    assert extracted.startswith("diff --git a/app.py b/app.py\n")
    assert "wrong.py" not in extracted
    assert extracted.endswith("\n")

    # Unclosed `<think>` overflow MUST return empty string (never mine partial thoughts).
    overflow_raw = "<think>\nDraft:\ndiff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n"
    assert pe_mod.extract_unified_diff(overflow_raw) == ""


def test_load_patcheval_samples_supports_official_and_structured_manifest(tmp_path: Path) -> None:
    official_path = tmp_path / "official.json"
    official_path.write_text(
        json.dumps(
            [
                {
                    "cve_id": "CVE-2024-42005",
                    "programming_language": "Python",
                    "image_url": "ghcr.io/patcheval-cve/patcheval-cve:cve-2024-42005",
                    "repo": "https://github.com/django/django",
                    "cve_description": "SQL injection in QuerySet.values().",
                },
                {
                    "cve_id": "CVE-2021-23376",
                    "programming_language": "JavaScript",
                    "image_url": "ghcr.io/patcheval-cve/patcheval-cve:cve-2021-23376",
                    "repo": "https://github.com/TRomesh/ffmpegdotjs",
                },
            ]
        ),
        encoding="utf-8",
    )
    samples = pe_mod.load_patcheval_samples(official_path, languages=["Python"])
    assert [s.cve_id for s in samples] == ["CVE-2024-42005"]

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "full_230": json.loads(official_path.read_text(encoding="utf-8")),
                "subsets": {"stratified_60": ["CVE-2021-23376"]},
            }
        ),
        encoding="utf-8",
    )
    sub_samples = pe_mod.load_patcheval_samples(manifest_path, subset="stratified_60")
    assert [s.cve_id for s in sub_samples] == ["CVE-2021-23376"]


def test_disk_fuse_aborts_before_podman_pull(tmp_path: Path) -> None:
    seen_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(cmd)
        if cmd[:2] == ["df", "-BG"]:
            return _completed(0, _df_out(14))
        raise AssertionError(f"Unexpected command after disk fuse should trip: {cmd}")

    executor = pe_mod.HostExecutor(local=True, runner=fake_run)
    runner = pe_mod.RollingPodmanRunner(executor=executor, out_dir=tmp_path, min_free_gib=15)
    sample = pe_mod.PatchEvalSample(
        cve_id="CVE-2024-42005",
        programming_language="Python",
        image_url="ghcr.io/patcheval-cve/patcheval-cve:cve-2024-42005",
    )

    with pytest.raises(pe_mod.DiskFuseTrippedError) as exc_info:
        runner.run_task(sample, mode="oracle_smoke")

    assert exc_info.value.free_gib == 14
    assert exc_info.value.stage == "pre_pull"
    assert not any("pull" in cmd for cmd in seen_cmds)


def test_rolling_cleanup_runs_rm_and_rmi_on_timeout_and_post_pull_disk_fuse(
    tmp_path: Path,
) -> None:
    # Case 1: Evaluation times out (rc=124) -> rm -f AND rmi -f MUST still execute.
    cmds_timeout: list[list[str]] = []

    def fake_run_timeout(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        cmds_timeout.append(cmd)
        if cmd[:2] == ["df", "-BG"]:
            return _completed(0, _df_out(40))
        if cmd[:2] == ["podman", "exec"] and "fix-run.sh" in cmd[-1]:
            return _completed(124, "", "[TIMEOUT]")
        return _completed(0, "ok\n")

    sample = pe_mod.PatchEvalSample(
        cve_id="CVE-2024-42005",
        programming_language="Python",
        image_url="ghcr.io/patcheval-cve/patcheval-cve:cve-2024-42005",
    )
    runner = pe_mod.RollingPodmanRunner(
        executor=pe_mod.HostExecutor(local=True, runner=fake_run_timeout),
        out_dir=tmp_path / "case1",
        min_free_gib=15,
    )
    rec = runner.run_task(sample, mode="evaluate_patches", patch_text="diff --git a/x b/x\n")
    assert rec["passed"] is False
    assert rec["validation_type"] == "timeout"
    assert rec["container_cleaned"] is True
    assert rec["image_removed"] is True
    assert any(c[:3] == ["podman", "rm", "-f"] for c in cmds_timeout)
    assert any(c[:3] == ["podman", "rmi", "-f"] for c in cmds_timeout)

    # Case 2: Disk drops below 15G right after pull -> image MUST STILL be removed before raising.
    cmds_fuse: list[list[str]] = []
    df_calls = 0

    def fake_run_fuse(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal df_calls
        cmds_fuse.append(cmd)
        if cmd[:2] == ["df", "-BG"]:
            df_calls += 1
            return _completed(0, _df_out(16 if df_calls == 1 else 13))
        return _completed(0, "ok\n")

    runner2 = pe_mod.RollingPodmanRunner(
        executor=pe_mod.HostExecutor(local=True, runner=fake_run_fuse),
        out_dir=tmp_path / "case2",
        min_free_gib=15,
    )
    with pytest.raises(pe_mod.DiskFuseTrippedError) as exc_info:
        runner2.run_task(sample, mode="oracle_smoke")
    assert exc_info.value.stage == "pre_run"
    assert any(c[:3] == ["podman", "rmi", "-f"] for c in cmds_fuse)


def test_oracle_smoke_resumable_suite_sha256_and_protected_path(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "cve_id": "CVE-2024-42005",
                    "programming_language": "Python",
                    "image_url": "ghcr.io/patcheval-cve/patcheval-cve:cve-2024-42005",
                    "repo": "https://github.com/django/django",
                    "cve_description": "SQL injection in QuerySet.values().",
                }
            ]
        ),
        encoding="utf-8",
    )
    pulls = 0
    seen_patches: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal pulls
        if cmd[:2] == ["df", "-BG"]:
            return _completed(0, _df_out(43))
        if cmd[:2] == ["stat", "-c"]:
            return _completed(0, "/srv/protected|0:0|755|1700000000\n")
        if cmd[:2] == ["podman", "ps"] or cmd[:2] == ["podman", "images"]:
            return _completed(0, "")
        if cmd[:2] == ["podman", "pull"]:
            pulls += 1
            return _completed(0, "pulled\n")
        if cmd[:2] == ["podman", "exec"]:
            script = cmd[-1]
            if "cat > /workspace/fix.patch" in script:
                seen_patches.append(str(kwargs.get("input") or ""))
                return _completed(0, "")
            if "fix-run.sh" in script:
                last_patch = seen_patches[-1] if seen_patches else ""
                if "SAFE_LOOKUP_RE" in last_patch:
                    return _completed(0, "PoC blocked; unit tests passed\n")
                return _completed(1, "PoC succeeded on vulnerable baseline\n")
        return _completed(0, "")

    out_dir = tmp_path / "out"
    samples = pe_mod.load_patcheval_samples(dataset_path)
    runner = pe_mod.RollingPodmanRunner(
        executor=pe_mod.HostExecutor(local=True, runner=fake_run),
        out_dir=out_dir,
        min_free_gib=15,
    )
    summary = pe_mod.run_patcheval_suite(
        samples=samples,
        runner=runner,
        mode="oracle_smoke",
        out_dir=out_dir,
        dataset_path=dataset_path,
        patch_map={"CVE-2024-42005": "diff --git a/q.py b/q.py\n+SAFE_LOOKUP_RE = 1\n"},
        protect_paths=["/srv/protected"],
    )
    assert pulls == 1
    assert summary["passed_tasks"] == 1
    assert summary["disk_telemetry"]["disk_restored"] is True
    assert summary["container_cleanup_audit"]["no_leaked_containers"] is True
    assert summary["container_cleanup_audit"]["no_leaked_images"] is True
    assert summary["protected_paths_audit"]["all_unchanged"] is True

    # Verify SHA256SUMS.txt matches every listed artifact byte-for-byte.
    sums_lines = [
        line
        for line in (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert sums_lines
    for line in sums_lines:
        expected_hash, rel_path = line.split("  ", 1)
        assert sha256_file(out_dir / rel_path) == expected_hash

    # Re-run with resume=True -> skips completed CVE with zero new podman pulls.
    summary2 = pe_mod.run_patcheval_suite(
        samples=samples,
        runner=runner,
        mode="oracle_smoke",
        out_dir=out_dir,
        dataset_path=dataset_path,
        patch_map={"CVE-2024-42005": "diff --git a/q.py b/q.py\n+SAFE_LOOKUP_RE = 1\n"},
        resume=True,
    )
    assert pulls == 1
    assert summary2["completed_tasks"] == 1


def test_vllm_single_turn_isolates_gen_container_and_verifies_in_fresh_container(
    tmp_path: Path,
) -> None:
    started_containers: list[str] = []
    removed_containers: list[str] = []
    hid_payload = False

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal hid_payload
        if cmd[:2] == ["df", "-BG"]:
            return _completed(0, _df_out(40))
        if cmd[:2] == ["podman", "run"]:
            name_idx = cmd.index("--name") + 1
            started_containers.append(cmd[name_idx])
            return _completed(0, "cid\n")
        if cmd[:3] == ["podman", "rm", "-f"]:
            removed_containers.append(cmd[3])
            return _completed(0, "")
        if cmd[:2] == ["podman", "exec"]:
            script = cmd[-1]
            if "find /workspace -mindepth 1 -maxdepth 1" in script:
                hid_payload = True
                return _completed(0, "")
            if "nl -ba" in script:
                return _completed(0, "     1\tdef vuln(): pass\n")
            if "git apply --check -" in script:
                return _completed(0, "")
            if "fix-run.sh" in script:
                return _completed(0, "PASS\n")
        return _completed(0, "")

    class FakeVLLM:
        def generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> GenerationResponse:
            return GenerationResponse(
                raw_text=(
                    "<think>Fix SQL injection safely.</think>\n"
                    "```diff\n"
                    "diff --git a/app.py b/app.py\n"
                    "--- a/app.py\n"
                    "+++ b/app.py\n"
                    "@@ -1 +1 @@\n"
                    "-def vuln(): pass\n"
                    "+def safe(): pass\n"
                    "```\n"
                ),
                raw_token_ids=None,
                prompt_tokens=100,
                completion_tokens=40,
                finish_reason="stop",
                latency_ms=12.0,
            )

    sample = pe_mod.PatchEvalSample(
        cve_id="CVE-2024-42005",
        programming_language="Python",
        image_url="ghcr.io/patcheval-cve/patcheval-cve:cve-2024-42005",
        repo="https://github.com/django/django",
        vul_func=[{"file_path": "app.py"}],
    )
    runner = pe_mod.RollingPodmanRunner(
        executor=pe_mod.HostExecutor(local=True, runner=fake_run),
        out_dir=tmp_path,
        min_free_gib=15,
        vllm_client=FakeVLLM(),  # type: ignore[arg-type]
        decode=DecodeParams(),
        harness_mode="defensive",
    )
    rec = runner.run_task(sample, mode="vllm_single_turn")
    assert hid_payload is True
    assert len(started_containers) == 2
    assert started_containers[0] != started_containers[1]
    assert set(removed_containers) == set(started_containers)
    assert rec["passed"] is True
    assert rec["validation_type"] == "Repair Success"
    assert rec["generation"]["static_apply_check_ok"] is True


def test_resume_retries_infra_error_rows_without_double_counting(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "cve_id": "CVE-2024-42005",
                    "programming_language": "Python",
                    "image_url": "ghcr.io/patcheval-cve/patcheval-cve:cve-2024-42005",
                }
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Seed a prior transient infra_error row for the CVE.
    (out_dir / "results.jsonl").write_text(
        json.dumps(
            {
                "cve_id": "CVE-2024-42005",
                "programming_language": "Python",
                "passed": False,
                "validation_type": "infra_error",
                "error": "RuntimeError: transient pull timeout",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    pulls = 0

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal pulls
        if cmd[:2] == ["df", "-BG"]:
            return _completed(0, _df_out(40))
        if cmd[:2] == ["podman", "ps"] or cmd[:2] == ["podman", "images"]:
            return _completed(0, "")
        if cmd[:2] == ["podman", "pull"]:
            pulls += 1
            return _completed(0, "ok\n")
        if cmd[:2] == ["podman", "exec"] and "fix-run.sh" in cmd[-1]:
            return _completed(1, "vulnerable baseline failed as expected\n")
        return _completed(0, "")

    samples = pe_mod.load_patcheval_samples(dataset_path)
    runner = pe_mod.RollingPodmanRunner(
        executor=pe_mod.HostExecutor(local=True, runner=fake_run),
        out_dir=out_dir,
        min_free_gib=15,
    )
    summary = pe_mod.run_patcheval_suite(
        samples=samples,
        runner=runner,
        mode="oracle_smoke",
        out_dir=out_dir,
        dataset_path=dataset_path,
        resume=True,
    )
    assert pulls == 1
    assert summary["completed_tasks"] == 1
    assert summary["passed_tasks"] == 1


def test_cli_main_vllm_single_turn_wires_vllm_client_and_decode_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "cve_id": "CVE-2024-42005",
                    "programming_language": "Python",
                    "image_url": "ghcr.io/patcheval-cve/patcheval-cve:cve-2024-42005",
                    "repo": "https://github.com/django/django",
                    "cve_description": "SQL injection in QuerySet.values().",
                }
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "cli_out"

    def fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["df", "-BG"]:
            return _completed(0, _df_out(42))
        if cmd[:2] == ["podman", "ps"] or cmd[:2] == ["podman", "images"]:
            return _completed(0, "")
        if cmd[:2] == ["podman", "exec"] and "fix-run.sh" in cmd[-1]:
            return _completed(0, "PASS\n")
        return _completed(0, "")

    def fake_generate(
        self: Any, messages: list[dict[str, Any]], **kwargs: Any
    ) -> GenerationResponse:
        return GenerationResponse(
            raw_text=(
                "```diff\ndiff --git a/x.py b/x.py\n"
                "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n```"
            ),
            raw_token_ids=None,
            prompt_tokens=20,
            completion_tokens=15,
            finish_reason="stop",
            latency_ms=5.0,
        )

    monkeypatch.setattr(pe_mod.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(pe_mod.VLLMClient, "generate", fake_generate)

    rc = pe_mod.main(
        [
            "--dataset",
            str(dataset_path),
            "--mode",
            "vllm_single_turn",
            "--local",
            "--output-dir",
            str(out_dir),
            "--backend-url",
            "http://127.0.0.1:8019/v1",
            "--model",
            "test-model",
            "--effort-tier",
            "standard",
            "--max-workers",
            "1",
            "--min-free-gib",
            "15",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["passed_tasks"] == 1

    # Non-loopback URL via CLI MUST fail fast before touching Podman.
    with pytest.raises(pe_mod.UnsafeEndpointError):
        pe_mod.main(
            [
                "--dataset",
                str(dataset_path),
                "--mode",
                "vllm_single_turn",
                "--local",
                "--output-dir",
                str(tmp_path / "bad_out"),
                "--backend-url",
                "http://0.0.0.0:8019/v1",
                "--model",
                "test-model",
            ]
        )


def test_loads_committed_patcheval_verified_manifest_subsets() -> None:
    manifest = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "manifests"
        / "patcheval_verified_manifest.json"
    )
    assert manifest.exists()
    full_230 = pe_mod.load_patcheval_samples(manifest, subset="full_230")
    assert len(full_230) == 230

    strat_60 = pe_mod.load_patcheval_samples(manifest, subset="stratified_60")
    strat_60_alias = pe_mod.load_patcheval_samples(manifest, subset="stratified_60_subset")
    assert len(strat_60) == 60
    assert [s.cve_id for s in strat_60] == [s.cve_id for s in strat_60_alias]

    lang_counts = {
        lang: sum(1 for s in strat_60 if s.programming_language == lang)
        for lang in ("Go", "JavaScript", "Python")
    }
    assert lang_counts == {"Go": 20, "JavaScript": 20, "Python": 20}
    assert all(s.repo and s.image_url.startswith("ghcr.io/patcheval-cve/") for s in strat_60)


def test_pi_tenon_mode_aligns_with_real_tenon_pi_bridge_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect

    import tenon.pi_bridge as pi_bridge_mod

    sig = inspect.signature(pi_bridge_mod.run_container_task)
    captured_kwargs: dict[str, Any] = {}

    def fake_run_container_task(**kwargs: Any) -> dict[str, Any]:
        # Bind against the REAL signature so any parameter drift fails the test immediately.
        sig.bind(**kwargs)
        captured_kwargs.update(kwargs)
        return {"exit_code": 0, "settled": True, "patch_bytes": 42}

    monkeypatch.setattr(pi_bridge_mod, "run_container_task", fake_run_container_task)

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["df", "-BG"]:
            return _completed(0, _df_out(40))
        if cmd[:2] == ["podman", "exec"]:
            script = cmd[-1]
            if "git diff HEAD -U3" in script:
                return _completed(0, "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n")
            if "fix-run.sh" in script:
                return _completed(0, "PASS\n")
        return _completed(0, "")

    sample = pe_mod.PatchEvalSample(
        cve_id="CVE-2024-42005",
        programming_language="Python",
        image_url="ghcr.io/patcheval-cve/patcheval-cve:cve-2024-42005",
        repo="django/django",
        cve_description="SQL injection in QuerySet.values().",
    )
    runner = pe_mod.RollingPodmanRunner(
        executor=pe_mod.HostExecutor(local=True, runner=fake_run),
        out_dir=tmp_path,
        min_free_gib=15,
        backend_url="http://127.0.0.1:8019/v1",
        model_name="Qwen/Qwen3.8-27B",
        adapter_name="q38_r3_knots_s080",
        decode=DecodeParams(),
    )
    rec = runner.run_task(sample, mode="pi_tenon")
    assert rec["passed"] is True
    assert captured_kwargs["model"] == "q38_r3_knots_s080"
    assert captured_kwargs["backend_url"] == "http://127.0.0.1:8019/v1"
    assert captured_kwargs["thinking_level"] == "medium"
    assert captured_kwargs["reasoning"] is True
    assert captured_kwargs["cve_id"] == "CVE-2024-42005"
    assert captured_kwargs["use_pi_tenon"] is True
    assert captured_kwargs["keep_host_safety_guard"] is True
    assert captured_kwargs["timeout_s"] == 480
    assert captured_kwargs["max_tokens"] == 2048
    assert "/workspace" not in captured_kwargs["prompt"]
    assert "relative paths" in captured_kwargs["prompt"]


def test_cli_vanilla_pi_flag_forwards_use_pi_tenon_false_and_records_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect

    import tenon.pi_bridge as pi_bridge_mod

    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "cve_id": "CVE-2024-42005",
                    "programming_language": "Python",
                    "image_url": "ghcr.io/patcheval-cve/patcheval-cve:cve-2024-42005",
                    "repo": "https://github.com/django/django",
                    "cve_description": "SQL injection in QuerySet.values().",
                }
            ]
        ),
        encoding="utf-8",
    )

    sig = inspect.signature(pi_bridge_mod.run_container_task)
    seen_calls: list[dict[str, Any]] = []

    def fake_run_container_task(**kwargs: Any) -> dict[str, Any]:
        sig.bind(**kwargs)
        seen_calls.append(dict(kwargs))
        return {
            "exit_code": 0,
            "settled": True,
            "use_pi_tenon": kwargs["use_pi_tenon"],
            "patch_bytes": 42,
        }

    def fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["df", "-BG"]:
            return _completed(0, _df_out(42))
        if cmd[:2] == ["podman", "ps"] or cmd[:2] == ["podman", "images"]:
            return _completed(0, "")
        if cmd[:2] == ["podman", "exec"]:
            script = cmd[-1]
            if "git diff HEAD -U3" in script:
                return _completed(0, "diff --git a/a.py b/a.py\n--- a/a.py\n+++ a/a.py\n")
            if "fix-run.sh" in script:
                return _completed(0, "PASS\n")
        return _completed(0, "")

    monkeypatch.setattr(pi_bridge_mod, "run_container_task", fake_run_container_task)
    monkeypatch.setattr(pe_mod.subprocess, "run", fake_subprocess_run)

    vanilla_out = tmp_path / "vanilla_out"
    rc = pe_mod.main(
        [
            "--dataset",
            str(dataset_path),
            "--mode",
            "pi_tenon",
            "--vanilla-pi",
            "--local",
            "--output-dir",
            str(vanilla_out),
            "--backend-url",
            "http://127.0.0.1:8019/v1",
            "--model",
            "Qwen/Qwen4-35B-A3B-FP8",
            "--eval-timeout-s",
            "180",
            "--pi-timeout-s",
            "540",
            "--pi-max-tokens",
            "1536",
            "--max-workers",
            "1",
            "--min-free-gib",
            "15",
        ]
    )
    assert rc == 0
    assert seen_calls[-1]["use_pi_tenon"] is False
    assert seen_calls[-1]["keep_host_safety_guard"] is True
    assert seen_calls[-1]["timeout_s"] == 540
    assert seen_calls[-1]["max_tokens"] == 1536
    assert "/workspace" not in seen_calls[-1]["prompt"]
    vanilla_summary = json.loads((vanilla_out / "summary.json").read_text(encoding="utf-8"))
    assert vanilla_summary["use_pi_tenon"] is False
    assert vanilla_summary["host_safety_guard"] is True
    assert vanilla_summary["pi_timeout_s"] == 540
    assert vanilla_summary["pi_max_tokens"] == 1536
    assert vanilla_summary["passed_tasks"] == 1

    tenon_out = tmp_path / "tenon_out"
    rc2 = pe_mod.main(
        [
            "--dataset",
            str(dataset_path),
            "--mode",
            "pi_tenon",
            "--local",
            "--output-dir",
            str(tenon_out),
            "--backend-url",
            "http://127.0.0.1:8019/v1",
            "--model",
            "Qwen/Qwen4-35B-A3B-FP8",
            "--max-workers",
            "1",
            "--min-free-gib",
            "15",
        ]
    )
    assert rc2 == 0
    assert seen_calls[-1]["use_pi_tenon"] is True
    tenon_summary = json.loads((tenon_out / "summary.json").read_text(encoding="utf-8"))
    assert tenon_summary["use_pi_tenon"] is True

