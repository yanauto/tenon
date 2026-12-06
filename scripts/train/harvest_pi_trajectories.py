#!/usr/bin/env python3
"""Harvest on-policy multi-turn `pi` 4-primitive trajectories and build RFT + SDPO datasets.

Enforces fail-closed zero-leakage against `global_heldout_blocklist.json` and
`patcheval_verified_manifest.json`, preserves natural `<think>` verbatim (Zero-Template-SFT),
runs an independent deterministic sandbox oracle (`git diff` integrity, zero test tampering,
`semgrep`, local unit tests, loop-breaker/guard counts), and emits resumable JSONL artifacts
plus `SHA256SUMS.txt`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tenon.core.io_utils import atomic_write_json, atomic_write_jsonl, iter_jsonl
from tenon.core.time_utils import now_cst_iso
from tenon.training.pi_trajectory_rft import (
    HeldoutLeakageGuard,
    PiHarvestTask,
    PiTrajectoryRollout,
    build_pi_rft_dataset,
    build_pi_sdpo_pairs,
    harvest_single_rollout,
    write_sha256sums,
)


def load_harvest_tasks(tasks_jsonl: str | Path) -> list[PiHarvestTask]:
    path = Path(tasks_jsonl)
    if not path.is_file():
        raise FileNotFoundError(f"Tasks JSONL file not found: {path}")
    return [PiHarvestTask.model_validate(row) for row in iter_jsonl(path)]


def _load_existing_rollouts(rollouts_path: Path) -> list[PiTrajectoryRollout]:
    if not rollouts_path.is_file():
        return []
    loaded: list[PiTrajectoryRollout] = []
    for row in iter_jsonl(rollouts_path):
        try:
            rollout = PiTrajectoryRollout.model_validate(row)
        except Exception:
            continue
        # Retry timed-out or nonzero-exit infra crashes on resume.
        if rollout.pi_timed_out or rollout.pi_exit_code != 0:
            continue
        loaded.append(rollout)
    return loaded


def run_harvest_pipeline(
    *,
    tasks: list[PiHarvestTask],
    backend_url: str,
    model_id: str,
    out_dir: str | Path,
    rollouts_per_task: int = 2,
    api_key: str = "tenon-local",
    thinking_level: str = "off",
    reasoning: bool = False,
    timeout_s: int = 180,
    min_reward: float = 0.75,
    min_margin: float = 0.35,
    max_per_repo: int = 12,
    max_per_cwe: int = 40,
    require_natural_think: bool = False,
    require_semgrep: bool = False,
    seed: int = 42,
    resume: bool = True,
    blocklist_path: str | Path | None = None,
    patcheval_manifest_path: str | Path | None = None,
    pi_bin: str | None = None,
) -> dict[str, Any]:
    """Run fail-closed leakage check, harvest rollouts, and write RFT + SDPO datasets."""
    if not tasks:
        raise ValueError("Cannot harvest trajectories from an empty task list.")
    if rollouts_per_task < 1:
        raise ValueError(f"rollouts_per_task must be >= 1 (got {rollouts_per_task}).")

    guard = HeldoutLeakageGuard(
        blocklist_path=blocklist_path,
        patcheval_manifest_path=patcheval_manifest_path,
    )
    leakage_checks = guard.assert_zero_leakage(tasks)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rollouts_path = out_path / "rollouts.jsonl"

    existing: list[PiTrajectoryRollout] = (
        _load_existing_rollouts(rollouts_path) if resume else []
    )
    done_keys: set[tuple[str, int]] = {(r.sample_id, r.rollout_idx) for r in existing}
    all_rollouts: list[PiTrajectoryRollout] = list(existing)

    # Compact existing clean rollouts on resume so retried failures never leave duplicate rows.
    if resume and rollouts_path.is_file():
        atomic_write_jsonl(rollouts_path, [r.model_dump() for r in all_rollouts])

    for task in tasks:
        for r_idx in range(rollouts_per_task):
            if (task.sample_id, r_idx) in done_keys:
                continue
            rollout = harvest_single_rollout(
                task,
                rollout_idx=r_idx,
                base_url=backend_url,
                model_id=model_id,
                api_key=api_key,
                thinking_level=thinking_level,  # type: ignore[arg-type]
                reasoning=reasoning,
                timeout_s=timeout_s,
                pi_bin=pi_bin,
                require_semgrep=require_semgrep,
            )
            all_rollouts.append(rollout)
            done_keys.add((task.sample_id, r_idx))
            atomic_write_jsonl(rollouts_path, [r.model_dump() for r in all_rollouts])

    rft_rows = build_pi_rft_dataset(
        all_rollouts,
        min_reward=min_reward,
        max_per_repo=max_per_repo,
        max_per_cwe=max_per_cwe,
        require_natural_think=require_natural_think,
        seed=seed,
    )
    sdpo_pairs = build_pi_sdpo_pairs(
        all_rollouts,
        min_reward_margin=min_margin,
        require_natural_think=require_natural_think,
    )

    rft_path = out_path / "rft_dataset.jsonl"
    sdpo_path = out_path / "sdpo_pairs.jsonl"
    atomic_write_jsonl(rft_path, rft_rows)
    atomic_write_jsonl(sdpo_path, sdpo_pairs)

    passed_rollouts = sum(1 for r in all_rollouts if r.oracle.passed)
    summary: dict[str, Any] = {
        "schema_version": "tenon.pi_harvest_summary.v1",
        "created_at_cst": now_cst_iso(),
        "model_id": model_id,
        "backend_url": backend_url,
        "leakage_audit": {
            "passed": True,
            "tasks_checked": len(leakage_checks),
            "blocklist_path": str(guard.blocklist_path.name),
            "patcheval_manifest_path": str(guard.patcheval_manifest_path.name),
            "blocked_advisories_count": len(guard.blocked_advisories),
            "blocked_repo_slugs_count": len(guard.blocked_repo_slugs),
        },
        "counts": {
            "tasks": len(tasks),
            "rollouts_per_task": rollouts_per_task,
            "total_rollouts": len(all_rollouts),
            "passed_rollouts": passed_rollouts,
            "rft_rows": len(rft_rows),
            "sdpo_pairs": len(sdpo_pairs),
            "total_bash_guard_blocks": sum(r.oracle.bash_guard_blocks for r in all_rollouts),
            "total_loop_stalls": sum(r.oracle.loop_breaker_interventions for r in all_rollouts),
        },
        "filters": {
            "min_reward": min_reward,
            "min_margin": min_margin,
            "max_per_repo": max_per_repo,
            "max_per_cwe": max_per_cwe,
            "require_natural_think": require_natural_think,
            "require_semgrep": require_semgrep,
            "seed": seed,
        },
        "artifacts": {
            "rollouts_jsonl": "rollouts.jsonl",
            "rft_dataset_jsonl": "rft_dataset.jsonl",
            "sdpo_pairs_jsonl": "sdpo_pairs.jsonl",
        },
    }
    summary_path = out_path / "harvest_summary.json"
    atomic_write_json(summary_path, summary)
    write_sha256sums(
        out_path,
        ["rollouts.jsonl", "rft_dataset.jsonl", "sdpo_pairs.jsonl", "harvest_summary.json"],
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Harvest on-policy multi-turn `pi` 4-primitive trajectories and build "
            "sandbox-verified RFT + SDPO/DPO datasets."
        )
    )
    parser.add_argument("--tasks-jsonl", required=True, help="Input tasks JSONL path.")
    parser.add_argument(
        "--backend-url", required=True, help="OpenAI-compatible vLLM/mock base URL."
    )
    parser.add_argument("--model", required=True, help="Model or adapter ID served by backend.")
    parser.add_argument("--out-dir", required=True, help="Output directory for JSONL & manifest.")
    parser.add_argument("--api-key", default="tenon-local", help="API key for OpenAI endpoint.")
    parser.add_argument("--rollouts-per-task", type=int, default=2, help="Rollouts per task.")
    parser.add_argument(
        "--thinking-level",
        default="off",
        choices=("off", "minimal", "low", "medium", "high", "xhigh", "max"),
    )
    parser.add_argument("--reasoning", action="store_true", help="Enable model reasoning flag.")
    parser.add_argument("--timeout-s", type=int, default=180, help="Per-rollout timeout seconds.")
    parser.add_argument("--min-reward", type=float, default=0.75, help="RFT min reward filter.")
    parser.add_argument("--min-margin", type=float, default=0.35, help="SDPO min reward margin.")
    parser.add_argument("--max-per-repo", type=int, default=12, help="Max RFT rows per repo.")
    parser.add_argument("--max-per-cwe", type=int, default=40, help="Max RFT rows per CWE.")
    parser.add_argument(
        "--require-natural-think",
        action="store_true",
        help="Require non-collapsed natural <think> in RFT & SDPO positive trajectories.",
    )
    parser.add_argument(
        "--require-semgrep",
        action="store_true",
        help="Fail oracle closed if Semgrep rule config is missing.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic balancing seed.")
    parser.add_argument("--no-resume", action="store_true", help="Disable resumable rollout mode.")
    parser.add_argument("--blocklist-path", default=None, help="Override global blocklist path.")
    parser.add_argument(
        "--patcheval-manifest-path", default=None, help="Override PatchEval manifest path."
    )
    parser.add_argument("--pi-bin", default=None, help="Explicit path to `pi` binary.")
    args = parser.parse_args(argv)

    tasks = load_harvest_tasks(args.tasks_jsonl)
    summary = run_harvest_pipeline(
        tasks=tasks,
        backend_url=args.backend_url,
        model_id=args.model,
        out_dir=args.out_dir,
        rollouts_per_task=args.rollouts_per_task,
        api_key=args.api_key,
        thinking_level=args.thinking_level,
        reasoning=args.reasoning,
        timeout_s=args.timeout_s,
        min_reward=args.min_reward,
        min_margin=args.min_margin,
        max_per_repo=args.max_per_repo,
        max_per_cwe=args.max_per_cwe,
        require_natural_think=args.require_natural_think,
        require_semgrep=args.require_semgrep,
        seed=args.seed,
        resume=not args.no_resume,
        blocklist_path=args.blocklist_path,
        patcheval_manifest_path=args.patcheval_manifest_path,
        pi_bin=args.pi_bin,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
