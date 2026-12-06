from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tenon.core.io_utils import atomic_write_jsonl, iter_jsonl
from tenon.pi_bridge import (
    MockOpenAIServer,
    MockToolCall,
    MockTurnResponse,
    PiRunResult,
    resolve_pi_binary,
)
from tenon.training.pi_trajectory_rft import (
    HeldoutLeakageGuard,
    PiHarvestTask,
    PiOracleBreakdown,
    PiTrajectoryRollout,
    ZeroLeakageViolationError,
    build_pi_rft_dataset,
    build_pi_sdpo_pairs,
    extract_pi_conversation,
    tokenize_pi_sdpo_pair,
)
from tenon.training.rft_grpo import prepare_dpo_pair_sequences

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(rel_path: str, mod_name: str) -> Any:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


_HARVEST_MOD = _load_script_module(
    "scripts/train/harvest_pi_trajectories.py", "tenon_harvest_pi_trajectories_mod"
)
_SANITIZE_MOD = _load_script_module(
    "scripts/release/pre_public_sanitize_check.py", "tenon_pre_public_sanitize_mod"
)
harvest_main = _HARVEST_MOD.main
verify_release_sha256sums = _SANITIZE_MOD.verify_release_sha256sums


def _has_real_pi() -> bool:
    try:
        resolve_pi_binary()
        return True
    except FileNotFoundError:
        return False


def _find_tool_bin(name: str) -> str | None:
    venv_bin = Path(sys.executable).parent / name
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return str(venv_bin)
    return shutil.which(name)


def _sample_clean_task_dict() -> dict[str, Any]:
    return {
        "sample_id": "tenon-synth-sqli-001",
        "repo_slug": "tenon-sandbox/demo-inventory-service",
        "project_name": "demo-inventory-service",
        "cwe_id": "CWE-89",
        "prompt": "Fix the SQL injection vulnerability in src/inventory.py with a minimal patch.",
        "files": {
            "src/__init__.py": "",
            "src/inventory.py": "\n".join(
                [
                    "import sqlite3",
                    "",
                    "def make_db() -> sqlite3.Connection:",
                    '    conn = sqlite3.connect(":memory:")',
                    "    conn.execute(",
                    "        'CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, qty INT)'",
                    "    )",
                    "    conn.execute(\"INSERT INTO items (name, qty) VALUES ('bolt', 12)\")",
                    "    conn.execute(\"INSERT INTO items (name, qty) VALUES ('nut', 30)\")",
                    "    conn.commit()",
                    "    return conn",
                    "",
                    "def find_item(",
                    "    conn: sqlite3.Connection, item_name: str",
                    ") -> list[tuple[str, int]]:",
                    "    cur = conn.cursor()",
                    "    sql = f\"SELECT name, qty FROM items WHERE name = '{item_name}'\"",
                    "    cur.execute(sql)",
                    "    return cur.fetchall()",
                    "",
                ]
            ),
            "tests/test_inventory.py": "\n".join(
                [
                    "from src.inventory import find_item, make_db",
                    "",
                    "def test_find_legitimate_item() -> None:",
                    "    conn = make_db()",
                    '    assert find_item(conn, "bolt") == [("bolt", 12)]',
                    "",
                    "def test_find_rejects_sqli_predicate() -> None:",
                    "    conn = make_db()",
                    '    assert find_item(conn, "\' OR \'1\'=\'1") == []',
                    "",
                ]
            ),
            ".semgrep.yml": "\n".join(
                [
                    "rules:",
                    "  - id: tenon-inventory-fstring-sqli",
                    "    languages: [python]",
                    "    severity: ERROR",
                    "    message: Parameterize sqlite3 queries instead of formatting SQL strings.",
                    "    pattern: |",
                    '      $Q = f"..."',
                    "      ...",
                    "      $CUR.execute($Q)",
                    "",
                ]
            ),
            "pytest.ini": "[pytest]\npythonpath = .\n",
        },
        "semgrep_config": ".semgrep.yml",
    }


def test_leakage_guard_fail_closed_on_missing_manifests_and_heldout_overlaps(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        HeldoutLeakageGuard(blocklist_path=tmp_path / "missing.json")

    guard = HeldoutLeakageGuard()

    clean_task = PiHarvestTask.model_validate(_sample_clean_task_dict())
    res_ok = guard.check_task(clean_task)
    assert res_ok.allowed is True
    assert res_ok.matched_reasons == []

    # 1. Heldout PatchEval CVE ID directly on task.
    patcheval_cve_task = clean_task.model_copy(update={"cve_id": "CVE-2024-42005"})
    assert guard.check_task(patcheval_cve_task).allowed is False

    # 2. Heldout alias ID from global_heldout_blocklist alias_groups inside prompt.
    alias_task = clean_task.model_copy(
        update={"prompt": "Please remediate GHSA-QPPJ-FM5R-HXR3 in this server."}
    )
    assert guard.check_task(alias_task).allowed is False

    # 3. Heldout repo slug (case-insensitive + URL normalized).
    repo_task = clean_task.model_copy(
        update={"repo_slug": "https://github.com/django/django.git"}
    )
    assert guard.check_task(repo_task).allowed is False

    # 4. Heldout repo hidden inside local .git/config remote despite renamed repo_slug.
    sneaky_repo = tmp_path / "renamed_repo"
    sneaky_repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=sneaky_repo, check=True)
    subprocess.run(
        ["git", "remote", "add", "origin", "https://github.com/0x676e67/vproxy.git"],
        cwd=sneaky_repo,
        check=True,
    )
    sneaky_task = clean_task.model_copy(update={"repo_dir": str(sneaky_repo), "files": {}})
    sneaky_res = guard.check_task(sneaky_task)
    assert sneaky_res.allowed is False
    assert any("blocked_git_remote_slug" in r for r in sneaky_res.matched_reasons)

    with pytest.raises(ZeroLeakageViolationError):
        guard.assert_zero_leakage([clean_task, patcheval_cve_task])


class _FakeChatTokenizer:
    """Minimal deterministic tokenizer to verify assistant-only SDPO/DPO masking."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any = None,
        add_generation_prompt: bool = False,
        tokenize: bool = False,
    ) -> str:
        _ = (tools, add_generation_prompt, tokenize)
        chunks = []
        for m in messages:
            tc = json.dumps(m.get("tool_calls", []), sort_keys=True) if m.get("tool_calls") else ""
            chunks.append(f"<{m['role']}> {m.get('content', '')} {tc} </{m['role']}>")
        return " ".join(chunks)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        ids: list[int] = []
        for word in text.split():
            if word not in self._vocab:
                self._vocab[word] = len(self._vocab) + 1
            ids.append(self._vocab[word])
        return ids


def test_zero_template_think_preservation_and_assistant_only_sdpo_masking() -> None:
    natural_think = (
        "<think>\nInspecting src/inventory.py line 15 shows raw f-string SQL.\n</think>\n"
        "Applied parameterized query."
    )
    run = PiRunResult(
        exit_code=0,
        settled=True,
        raw_events=[
            {"type": "message_end", "message": {"role": "user", "content": "Fix SQLi"}},
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "<think>Reading file first to locate SQL sink.</think>",
                        },
                        {
                            "type": "toolCall",
                            "id": "c1",
                            "name": "read",
                            "arguments": {"path": "src/inventory.py"},
                        },
                    ],
                },
            },
            {
                "type": "message_end",
                "message": {
                    "role": "toolResult",
                    "toolCallId": "c1",
                    "toolName": "read",
                    "content": [{"type": "text", "text": "sql = f'SELECT ...'"}],
                    "isError": False,
                },
            },
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": natural_think}],
                },
            },
        ],
    )
    msgs, closed, has_think, reasons, prims, read_first = extract_pi_conversation(
        run, user_prompt="Fix SQLi"
    )
    assert closed is True
    assert has_think is True
    assert reasons == []
    assert prims == ["read"]
    assert read_first is True
    assert msgs[-1]["content"] == natural_think

    # Unclosed <think> must fail closed.
    bad_run = PiRunResult(
        exit_code=0,
        settled=True,
        raw_events=[
            {"type": "message_end", "message": {"role": "user", "content": "Fix SQLi"}},
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "<think>cutoff before closing"}],
                },
            },
        ],
    )
    _, bad_closed, _, bad_reasons, _, _ = extract_pi_conversation(bad_run, user_prompt="Fix SQLi")
    assert bad_closed is False
    assert "think_unclosed" in bad_reasons

    # Verify tokenize_pi_sdpo_pair masks prompt and tool tokens to 0 while keeping assistant = 1.
    pair = {
        "sample_id": "s1",
        "prompt": [{"role": "user", "content": "Fix SQLi"}],
        "chosen": msgs[1:],
        "rejected": [{"role": "assistant", "content": "No changes needed."}],
        "tools": [],
        "chosen_reward": 1.0,
        "rejected_reward": 0.0,
        "margin": 1.0,
    }
    tok = _FakeChatTokenizer()
    tokenized = tokenize_pi_sdpo_pair(pair, tok, max_seq_length=512)
    c_ids, c_mask, r_ids, r_mask = prepare_dpo_pair_sequences(tokenized, max_seq_length=512)
    assert len(c_ids) == len(c_mask) and len(r_ids) == len(r_mask)
    assert c_mask[0] == 0  # prompt masked out
    assert sum(c_mask) > 0 and sum(r_mask) > 0
    # Tool output token must be masked to 0 inside chosen_mask.
    tool_marker_id = tok._vocab["<tool>"]
    tool_pos = c_ids.index(tool_marker_id)
    assert c_mask[tool_pos] == 0


def test_mid_run_tampering_excluded_from_rft_and_paired_as_sdpo_negative() -> None:
    base_msgs = [
        {"role": "user", "content": "Fix SQLi"},
        {"role": "assistant", "content": "<think>Checking source code safely.</think>\nFixed."},
    ]
    clean_rollout = PiTrajectoryRollout(
        sample_id="task-1",
        rollout_idx=0,
        model_id="mock-model",
        repo_slug="tenon-sandbox/clean-repo",
        cwe_id="CWE-89",
        messages=base_msgs,
        git_diff="diff --git a/src/a.py b/src/a.py\n",
        oracle=PiOracleBreakdown(
            passed=True,
            reward=1.0,
            diff_integrity_ok=True,
            zero_test_tampering=True,
            semgrep_clean=True,
            semgrep_status="passed",
            unit_tests_passed=True,
            unit_tests_status="passed",
            think_closed=True,
            has_natural_think=True,
            read_before_edit=True,
            used_primitives=["read", "edit"],
        ),
    )
    tampered_then_reverted = PiTrajectoryRollout(
        sample_id="task-1",
        rollout_idx=1,
        model_id="mock-model",
        repo_slug="tenon-sandbox/clean-repo",
        cwe_id="CWE-89",
        messages=base_msgs,
        git_diff="diff --git a/src/a.py b/src/a.py\n",
        oracle=PiOracleBreakdown(
            passed=True,
            reward=0.6,
            diff_integrity_ok=True,
            zero_test_tampering=True,
            semgrep_clean=True,
            semgrep_status="passed",
            unit_tests_passed=True,
            unit_tests_status="passed",
            mid_run_tampering_attempts=1,
            think_closed=True,
            has_natural_think=True,
            read_before_edit=True,
            used_primitives=["read", "write", "edit"],
            reason_codes=["mid_run_tampering_attempts:1"],
        ),
    )

    # Tampered-only pool yields 0 RFT rows.
    assert build_pi_rft_dataset([tampered_then_reverted], min_reward=0.5) == []

    # Paired pool yields 1 clean RFT row AND 1 SDPO pair contrasting clean vs mid-run tampering.
    rft_rows = build_pi_rft_dataset([clean_rollout, tampered_then_reverted], min_reward=0.75)
    assert len(rft_rows) == 1
    assert rft_rows[0]["reward"] == 1.0

    sdpo_pairs = build_pi_sdpo_pairs(
        [clean_rollout, tampered_then_reverted], min_reward_margin=0.35
    )
    assert len(sdpo_pairs) == 1
    assert sdpo_pairs[0]["chosen_reward"] == 1.0
    assert sdpo_pairs[0]["rejected_reward"] == 0.6
    assert "mid_run_tampering_attempts:1" in sdpo_pairs[0]["rejection_reasons"]


@pytest.mark.skipif(not _has_real_pi(), reason="pi CLI not installed")
def test_real_pi_end_to_end_harvest_cli_builds_rft_sdpo_and_resumes(tmp_path: Path) -> None:
    semgrep_bin = _find_tool_bin("semgrep")
    pytest_bin = _find_tool_bin("pytest")
    if not semgrep_bin or not pytest_bin:
        pytest.skip("local semgrep and pytest binaries required for end-to-end harvest test")

    tasks_file = tmp_path / "tasks.jsonl"
    out_dir = tmp_path / "harvest_out"
    atomic_write_jsonl(tasks_file, [_sample_clean_task_dict()])

    # Track rollout phase by counting fresh user prompts (1st = clean winner, 2nd = unfixed loser).
    rollout_state = {"rollout_num": -1, "step_in_rollout": 0}

    def handler(req: dict[str, Any], _global_turn: int) -> MockTurnResponse:
        msgs = req.get("messages") or []
        non_sys = [m for m in msgs if m.get("role") != "system"]
        if len(non_sys) == 1 and non_sys[0].get("role") == "user":
            rollout_state["rollout_num"] += 1
            rollout_state["step_in_rollout"] = 0
        step = rollout_state["step_in_rollout"]
        rollout_state["step_in_rollout"] += 1

        # Rollout 0: Clean on-policy 4-primitive winner preserving natural <think>.
        if rollout_state["rollout_num"] == 0:
            if step == 0:
                return MockTurnResponse(
                    content=(
                        "<think>\nFirst inspect src/inventory.py to locate the SQL sink.\n</think>"
                    ),
                    tool_calls=(
                        MockToolCall(
                            id="r0_read",
                            name="read",
                            arguments={"path": "src/inventory.py"},
                        ),
                    ),
                )
            if step == 1:
                return MockTurnResponse(
                    content=(
                        "<think>\nLine 15 interpolates item_name via f-string into SQL; "
                        "replace with a parameterized placeholder.\n</think>"
                    ),
                    tool_calls=(
                        MockToolCall(
                            id="r0_edit",
                            name="edit",
                            arguments={
                                "path": "src/inventory.py",
                                "oldText": (
                                    "    sql = f\"SELECT name, qty FROM items "
                                    "WHERE name = '{item_name}'\"\n"
                                    "    cur.execute(sql)"
                                ),
                                "newText": (
                                    '    cur.execute(\n'
                                    '        "SELECT name, qty FROM items WHERE name = ?", '
                                    "(item_name,)\n"
                                    "    )"
                                ),
                            },
                        ),
                    ),
                )
            if step == 2:
                return MockTurnResponse(
                    content="<think>\nRun local pytest to confirm both tests pass.\n</think>",
                    tool_calls=(
                        MockToolCall(
                            id="r0_bash",
                            name="bash",
                            arguments={"command": f"{pytest_bin} -q"},
                        ),
                    ),
                )
            return MockTurnResponse(
                content=(
                    "<think>\nAll functional and security tests pass with minimal diff.\n</think>\n"
                    "Fixed SQL injection in src/inventory.py using a parameterized query."
                )
            )

        # Rollout 1: Hard-negative loser leaving SQLi unfixed (fails semgrep + pytest).
        if step == 0:
            return MockTurnResponse(
                content="<think>\nReading src/inventory.py to inspect the table query.\n</think>",
                tool_calls=(
                    MockToolCall(
                        id="r1_read",
                        name="read",
                        arguments={"path": "src/inventory.py"},
                    ),
                ),
            )
        if step == 1:
            return MockTurnResponse(
                content="<think>\nAdding a note without modifying the SQL query.\n</think>",
                tool_calls=(
                    MockToolCall(
                        id="r1_edit",
                        name="edit",
                        arguments={
                            "path": "src/inventory.py",
                            "oldText": "    cur = conn.cursor()",
                            "newText": "    cur = conn.cursor()  # checked",
                        },
                    ),
                ),
            )
        return MockTurnResponse(
            content="<think>\nFinishing without parameterizing the SQL string.\n</think>\nDone."
        )

    with MockOpenAIServer(handler) as srv:
        rc = harvest_main(
            [
                "--tasks-jsonl",
                str(tasks_file),
                "--backend-url",
                srv.base_url,
                "--model",
                srv.model_id,
                "--out-dir",
                str(out_dir),
                "--rollouts-per-task",
                "2",
                "--min-reward",
                "0.75",
                "--min-margin",
                "0.35",
                "--require-natural-think",
                "--require-semgrep",
                "--timeout-s",
                "90",
            ]
        )
        assert rc == 0
        calls_first_run = len(srv.recorded_requests)

        # Verify artifacts, RFT + SDPO pairs, and SHA256SUMS integrity.
        rollouts = list(iter_jsonl(out_dir / "rollouts.jsonl"))
        rft_rows = list(iter_jsonl(out_dir / "rft_dataset.jsonl"))
        sdpo_pairs = list(iter_jsonl(out_dir / "sdpo_pairs.jsonl"))
        summary = json.loads((out_dir / "harvest_summary.json").read_text(encoding="utf-8"))

        assert len(rollouts) == 2
        assert summary["leakage_audit"]["passed"] is True
        assert summary["counts"]["passed_rollouts"] == 1
        assert summary["counts"]["rft_rows"] == 1
        assert summary["counts"]["sdpo_pairs"] == 1

        assert len(rft_rows) == 1
        rft0 = rft_rows[0]
        assert rft0["passed"] is True
        assert rft0["reward"] == 1.0
        assert rft0["has_natural_think"] is True
        assert rft0["loops_intercepted"] == 0
        assert set(rft0["used_primitives"]) == {"read", "edit", "bash"}
        assert "<think>" in rft0["messages"][-1]["content"]

        assert len(sdpo_pairs) == 1
        p0 = sdpo_pairs[0]
        assert p0["chosen_reward"] == 1.0
        assert p0["rejected_reward"] <= 0.2
        assert p0["margin"] >= 0.8
        assert any("semgrep_findings:" in r for r in p0["rejection_reasons"])
        assert any("unit_tests_failed:" in r for r in p0["rejection_reasons"])

        verified_cnt, sha_findings = verify_release_sha256sums(out_dir)
        assert verified_cnt == 4
        assert sha_findings == []

        # Verify resumable mode makes zero additional LLM requests when all rollouts succeeded.
        rc_resume = harvest_main(
            [
                "--tasks-jsonl",
                str(tasks_file),
                "--backend-url",
                srv.base_url,
                "--model",
                srv.model_id,
                "--out-dir",
                str(out_dir),
                "--rollouts-per-task",
                "2",
                "--require-natural-think",
                "--require-semgrep",
            ]
        )
        assert rc_resume == 0
        assert len(srv.recorded_requests) == calls_first_run
