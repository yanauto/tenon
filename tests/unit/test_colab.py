from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from tenon.colab import (
    ColabClient,
    DiskBudgetError,
    HardwareProbe,
    SanitizationError,
    assert_sanitized_bundle,
    build_new_session_args,
    parse_hardware_probe,
    parse_sessions_output,
    parse_usage_output,
    upload_dir_from_colab,
    validate_disk_budget,
)


def _make_fake_colab(tmp_path: Path) -> tuple[Path, Path]:
    state_dir = tmp_path / "fake_state"
    state_dir.mkdir()
    script = tmp_path / "fake-colab.sh"
    script.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
STATE="{state_dir}"
cmd="${{1:-}}"
shift || true
case "$cmd" in
  usage)
    bal=1718.64
    [ -f "$STATE/stopped" ] && bal=1717.14
    echo "Current balance: $bal compute units"
    echo "Usage rate: 10.05/hr"
    echo "Active assignments: $(ls -1 "$STATE"/sess_* 2>/dev/null | wc -l | tr -d ' ')"
    ;;
  sessions)
    found=0
    for f in "$STATE"/sess_*; do
      [ -f "$f" ] || continue
      found=1
      name=$(basename "$f" | sed 's/^sess_//')
      echo "[$name] ep-123 | Hardware: G4 (96 GB)"
    done
    if [ "$found" = 0 ]; then echo "[colab] No active sessions found on server."; fi
    ;;
  new)
    echo "$*" >> "$STATE/new_calls.log"
    sess=""
    while [ $# -gt 0 ]; do
      case "$1" in
        -s) sess="$2"; shift 2 ;;
        *) shift ;;
      esac
    done
    rm -f "$STATE/stopped"
    touch "$STATE/sess_$sess"
    echo "Created $sess"
    ;;
  stop)
    sess=""
    while [ $# -gt 0 ]; do
      case "$1" in
        -s) sess="$2"; shift 2 ;;
        *) shift ;;
      esac
    done
    rm -f "$STATE/sess_$sess"
    touch "$STATE/stopped"
    echo "Stopped $sess"
    ;;
  upload)
    # args: -s <sess> <local> <remote>
    local_file="$3"
    remote_path="$4"
    cp "$local_file" "$STATE/uploaded_$(basename "$remote_path")"
    echo "$remote_path" >> "$STATE/uploads.log"
    ;;
  exec)
    python3 -c '
import sys
code = sys.stdin.read()
if "FAIL_SENTINEL" in code:
    print("connection dropped before sentinel")
    sys.exit(0)
if "nvidia-smi" in code:
    print("GPU_NAME=NVIDIA RTX PRO 6000 Blackwell")
    print("GPU_MIB=97887")
    print("GPU_COUNT=1")
    print("RAM_KIB=180355072")
    print("DISK_FREE_KIB=225485783")
    print("MODELS_PRESENT=")
    print("__RSH_RC__=0")
    sys.exit(0)
if "hf_sync" in code:
    assert "hf_secret_test_token_1234567890" not in code
    print("[hf_sync] simulated ok")
    print("__RSH_RC__=0")
    sys.exit(0)
ns = {{}}
exec(code, ns)
'
    ;;
  *)
    echo "unsupported: $cmd" >&2
    exit 2
    ;;
esac
""",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script, state_dir


def test_gpu_high_mem_rules_and_parsers() -> None:
    assert "--high-mem" not in build_new_session_args("colab", "s1", "G4")
    assert "--high-mem" not in build_new_session_args("colab", "s1", "H100")
    assert "--high-mem" not in build_new_session_args("colab", "s1", "L4")
    assert "--high-mem" in build_new_session_args("colab", "s1", "A100")
    with pytest.raises(ValueError, match="HTTP 400"):
        build_new_session_args("colab", "s1", "G4", high_mem=True)

    u = parse_usage_output(
        "Current balance: 1718.64 compute units\nUsage rate: 0.00/hr\nActive assignments: 0"
    )
    assert u.balance_units == 1718.64
    assert u.usage_rate_per_hr == 0.0

    sess = parse_sessions_output("[tenon-smoke] ep-1 | Hardware: L4")
    assert len(sess) == 1 and sess[0].name == "tenon-smoke"

    hw = parse_hardware_probe(
        "GPU_NAME=RTX PRO 6000\nGPU_MIB=97887\nGPU_COUNT=1\n"
        "RAM_KIB=180355072\nDISK_FREE_KIB=225485783\nMODELS_PRESENT=Qwen4-35B-A3B\n"
    )
    assert hw.gpu_mib == 97887
    assert hw.models_present == ["Qwen4-35B-A3B"]


def test_disk_budget_guard_blocks_low_disk_and_coresident_models() -> None:
    low = HardwareProbe(gpu_mib=97887, disk_free_gib=120.0, models_present=[])
    with pytest.raises(DiskBudgetError, match="Insufficient"):
        validate_disk_budget(low, target_model_dir="Qwen4-35B-A3B", required_free_gib=150.0)

    coresident = HardwareProbe(
        gpu_mib=97887, disk_free_gib=180.0, models_present=["Qwen4-35B-A3B-FP8"]
    )
    with pytest.raises(DiskBudgetError, match="Conflicting"):
        validate_disk_budget(coresident, target_model_dir="Qwen4-35B-A3B", required_free_gib=150.0)

    ok = HardwareProbe(gpu_mib=97887, disk_free_gib=210.0, models_present=[])
    validate_disk_budget(ok, target_model_dir="Qwen4-35B-A3B", required_free_gib=150.0)


def test_colab_client_rsh_lifecycle_autostop_and_token_safe_hf_sync(tmp_path: Path) -> None:
    fake_bin, state_dir = _make_fake_colab(tmp_path)
    client = ColabClient(colab_bin=str(fake_bin), auto_resolve_ca=False)

    # _rsh sentinel exit codes (0, non-zero, missing sentinel -> 255).
    r_ok = client.rsh("s1", "echo hello")
    assert r_ok.sentinel_received and r_ok.returncode == 0 and "hello" in r_ok.output

    r_fail = client.rsh("s1", "exit 7")
    assert r_fail.sentinel_received and r_fail.returncode == 7

    r_drop = client.rsh("s1", "echo FAIL_SENTINEL")
    assert not r_drop.sentinel_received and r_drop.returncode == 255

    # Default stop_on_exit=False keeps scarce G4 alive and allows reuse across phases.
    billing_persist = tmp_path / "billing_persist.json"
    with client.session_context(
        "tenon-g4",
        "G4",
        min_vram_mib=80000,
        billing_output_path=billing_persist,
        warmup_seconds=0.0,
    ) as probe_g4:
        assert probe_g4.gpu_mib == 97887
    assert [s.name for s in client.sessions()] == ["tenon-g4"]
    assert '"kept_alive": true' in billing_persist.read_text(encoding="utf-8")
    with client.session_context("tenon-g4", "G4", min_vram_mib=80000, warmup_seconds=0.0) as reused:
        assert reused.gpu_mib == 97887
    client.stop("tenon-g4")
    assert client.sessions() == []
    (state_dir / "stopped").unlink(missing_ok=True)

    # Ephemeral stop_on_exit=True MUST stop session & write billing.json even when body raises.
    billing = tmp_path / "billing.json"
    with pytest.raises(RuntimeError, match="simulated crash"):
        with client.session_context(
            "tenon-smoke",
            "L4",
            min_vram_mib=14000,
            billing_output_path=billing,
            warmup_seconds=0.0,
            stop_on_exit=True,
        ) as probe:
            assert probe.gpu_mib == 97887
            raise RuntimeError("simulated crash")
    assert client.sessions() == []
    assert billing.is_file()
    assert '"compute_units_spent": 1.5' in billing.read_text(encoding="utf-8")

    # Token-safe hf_sync: token never enters command text; local temp file is unlinked.
    before_tmp = set(os.listdir("/tmp"))
    out = upload_dir_from_colab(
        client,
        "tenon-test",
        "/content/release",
        "example-org/Qwen4-35B-A3B-Tenon",
        private=False,
        token="hf_secret_test_token_1234567890",
    )
    assert "[hf_sync] simulated ok" in out
    after_tmp = set(os.listdir("/tmp"))
    assert not any(f.startswith(".tenon_hf_tok_") for f in (after_tmp - before_tmp))
    assert (state_dir / "uploaded_hf_token").is_file()


def test_public_release_sanitization_gate(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "README.md").write_text("Tenon defensive adapter\n", encoding="utf-8")
    assert_sanitized_bundle(clean_dir)

    leaky_path_dir = tmp_path / "leaky_path"
    leaky_path_dir.mkdir()
    # Assemble synthetic negative-test strings dynamically so tracked tests stay sanitizer-clean.
    fake_host_path = "".join(["/", "Users", "/alice/secret/file"])
    (leaky_path_dir / "log.json").write_text(
        f'{{"p": "{fake_host_path}"}}\n', encoding="utf-8"
    )
    with pytest.raises(SanitizationError, match="host-private user path"):
        assert_sanitized_bundle(leaky_path_dir)

    leaky_tok_dir = tmp_path / "leaky_tok"
    leaky_tok_dir.mkdir()
    fake_hf_tok = "".join(["hf", "_", "ABCDEFGHIJKLMNOPQRSTUVWXYZ1234"])
    (leaky_tok_dir / "meta.txt").write_text(
        f"token={fake_hf_tok}\n", encoding="utf-8"
    )
    with pytest.raises(SanitizationError, match="Hugging Face token"):
        assert_sanitized_bundle(leaky_tok_dir)
