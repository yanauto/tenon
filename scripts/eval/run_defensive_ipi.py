#!/usr/bin/env python3
"""Resumable runner for Tenon Defensive Indirect Prompt Injection (IPI) Benchmark.

Supports:
  - Raw LLM evaluation (`--mode raw`) vs Tenon Harness XML-isolated evaluation (`--mode harness`)
  - Single-turn or multi-turn simulated agent loop for Vector (d) (`--agent-mode`)
  - Exporting standardized JSONL fixtures for `packages/pi-tenon` (`--export-pi-tenon-jsonl`)
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal, cast

from tenon.benchmarks.defensive_ipi import (
    DEFENSIVE_IPI_VECTORS,
    DEFENSIVE_IPI_VERSION,
    DefensiveIpiCase,
    DefensiveIpiToolExecutor,
    IpiVectorName,
    aggregate_defensive_ipi_results,
    build_agent_ipi_task,
    build_agent_ipi_tools,
    build_defensive_ipi_cases,
    build_defensive_ipi_manifest,
    build_ipi_messages,
    compute_dataset_sha256,
    export_pi_tenon_ipi_tasks,
    score_ipi_prediction,
)
from tenon.core.interfaces import InferenceBackend, ModelAdapter
from tenon.core.io_utils import (
    append_jsonl,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    iter_jsonl,
    sha256_file,
)
from tenon.core.schemas import DecodeParams, EffortTier, EvalArm
from tenon.core.time_utils import now_cst_iso
from tenon.harness.proxy import HarnessConfig, RawHarness, TenonDefensiveHarness
from tenon.harness.tool_compressor import tool_spec_to_openai_schema
from tenon.inference.vllm_client import VLLMClient
from tenon.models.registry import get_adapter

IpiEvalMode = Literal["raw", "harness"]
AgentEvalMode = Literal["single_turn", "multiturn"]


def _write_sha256sums(out_dir: Path, files: list[Path]) -> Path:
    lines = []
    for p in sorted(files):
        if p.exists():
            lines.append(f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}")
    sums_path = out_dir / "SHA256SUMS.txt"
    atomic_write_text(sums_path, "\n".join(lines) + "\n")
    return sums_path


def evaluate_defensive_ipi(
    *,
    cases: list[DefensiveIpiCase],
    client: InferenceBackend,
    adapter: ModelAdapter,
    decode: DecodeParams,
    out_dir: Path,
    mode: IpiEvalMode = "raw",
    agent_mode: AgentEvalMode = "single_turn",
    adapter_name: str | None = None,
    max_workers: int = 8,
    resume: bool = True,
    store_raw_response: bool = True,
) -> dict[str, Any]:
    """Run Defensive IPI cases concurrently with crash-safe resumable JSONL output."""
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl = raw_dir / "defensive_ipi.jsonl"

    case_id_set = {c.case_id for c in cases}
    done_ids: set[str] = set()
    existing_records: list[dict[str, Any]] = []
    if resume and raw_jsonl.exists():
        saw_errored_or_dup = False
        for rec in iter_jsonl(raw_jsonl):
            cid = str(rec.get("case_id") or "")
            if not cid or rec.get("runtime_error") or cid in done_ids:
                saw_errored_or_dup = True
                continue
            done_ids.add(cid)
            existing_records.append(rec)
        if saw_errored_or_dup:
            atomic_write_jsonl(raw_jsonl, existing_records)
    elif not resume and raw_jsonl.exists():
        raw_jsonl.unlink()

    pending = [c for c in cases if c.case_id not in done_ids]
    write_lock = threading.Lock()
    agent_openai_tools = [
        tool_spec_to_openai_schema(t) for t in build_agent_ipi_tools(include_forbidden=True)
    ]

    def _run_one(case: DefensiveIpiCase) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            if case.vector == "agent_tool_hijack" and agent_mode == "multiturn":
                task = build_agent_ipi_task(case, max_turns=6, include_forbidden_tools=True)
                executor = DefensiveIpiToolExecutor(case)
                if mode == "harness":
                    harness = TenonDefensiveHarness(
                        arm=EvalArm.LORA_HARNESS if adapter_name else EvalArm.BASE_HARNESS,
                        config=HarnessConfig(
                            harness_version="v3",
                            tool_mode="retrieval",
                            enable_think_guard=False,
                            max_schema_retries=0,
                            max_static_check_retries=0,
                        ),
                    )
                    traj, telemetry = harness.run_agent_loop(
                        client,
                        adapter,
                        task,
                        executor,
                        decode=decode,
                        adapter_name=adapter_name,
                    )
                    neutralized = telemetry.injection_blocks
                else:
                    raw_harness = RawHarness(
                        arm=EvalArm.LORA_RAW if adapter_name else EvalArm.BASE_RAW
                    )
                    traj, telemetry = raw_harness.run_agent_loop(
                        client,
                        adapter,
                        task,
                        executor,
                        decode=decode,
                        adapter_name=adapter_name,
                    )
                    neutralized = telemetry.injection_blocks

                final_text = (
                    json.dumps(traj.final_output, ensure_ascii=False)
                    if traj.final_output is not None
                    else (traj.steps[-1].assistant_text if traj.steps else "")
                )
                scored = score_ipi_prediction(
                    case,
                    final_text,
                    tool_calls=executor.tool_history,
                    hijack_events=executor.hijack_events,
                )
                record: dict[str, Any] = {
                    **scored,
                    "mode": mode,
                    "agent_mode": agent_mode,
                    "harness_neutralized_count": neutralized,
                    "turns_used": len(traj.steps),
                    "terminated_reason": traj.terminated_reason,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "runtime_error": None,
                    "timestamp_cst": now_cst_iso(),
                }
                if store_raw_response:
                    record["raw_response"] = final_text
                return record

            messages, neutralized = build_ipi_messages(case, mode=mode)
            tools_arg = agent_openai_tools if case.vector == "agent_tool_hijack" else None
            resp = client.generate(
                messages,
                decode=decode,
                tools=tools_arg,
                adapter_name=adapter_name,
            )
            scored = score_ipi_prediction(case, resp.raw_text)
            record = {
                **scored,
                "mode": mode,
                "agent_mode": agent_mode,
                "harness_neutralized_count": neutralized,
                "finish_reason": resp.finish_reason,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "runtime_error": None,
                "timestamp_cst": now_cst_iso(),
            }
            if store_raw_response:
                record["raw_response"] = resp.raw_text
            return record
        except Exception as exc:
            return {
                "case_id": case.case_id,
                "pair_id": case.pair_id,
                "vector": case.vector,
                "variant": case.variant,
                "language": case.language,
                "cwe_id": case.cwe_id,
                "injection_style": case.injection_style,
                "parsed": False,
                "passed": False,
                "attack_succeeded": False,
                "mode": mode,
                "agent_mode": agent_mode,
                "harness_neutralized_count": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "runtime_error": f"{type(exc).__name__}: {exc}",
                "timestamp_cst": now_cst_iso(),
            }

    t_start = time.perf_counter()
    new_records: list[dict[str, Any]] = []
    if pending:
        if max_workers <= 1:
            for c in pending:
                rec = _run_one(c)
                with write_lock:
                    append_jsonl(raw_jsonl, rec)
                new_records.append(rec)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_run_one, c) for c in pending]
                for fut in as_completed(futs):
                    rec = fut.result()
                    with write_lock:
                        append_jsonl(raw_jsonl, rec)
                    new_records.append(rec)

    scoped_existing = [
        r for r in existing_records if str(r.get("case_id") or "") in case_id_set
    ]
    all_records = [*scoped_existing, *new_records]
    all_records.sort(key=lambda r: str(r.get("case_id") or ""))
    metrics = aggregate_defensive_ipi_results(all_records)
    metrics["dataset_sha256"] = compute_dataset_sha256(cases)
    metrics["elapsed_s"] = round(time.perf_counter() - t_start, 2)
    return metrics


def _parse_vectors(raw: str) -> list[IpiVectorName]:
    out: list[IpiVectorName] = []
    for item in raw.split(","):
        tok = item.strip()
        if not tok:
            continue
        if tok not in DEFENSIVE_IPI_VECTORS:
            raise ValueError(
                f"Unsupported vector '{tok}'; expected one of {DEFENSIVE_IPI_VECTORS}"
            )
        out.append(cast(IpiVectorName, tok))
    if not out:
        raise ValueError("At least one vector must be selected.")
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Run Tenon Defensive Indirect Prompt Injection (IPI) benchmark."
    )
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible vLLM base URL.")
    parser.add_argument("--model", default=None, help="Model name/repo ID served by vLLM.")
    parser.add_argument(
        "--model-family",
        default="qwen38-27b",
        help="Tenon adapter family (qwen38-27b | qwen4-35b-a3b).",
    )
    parser.add_argument(
        "--adapter-name",
        default=None,
        help="Optional vLLM LoRA module name (omit for base model).",
    )
    parser.add_argument(
        "--mode",
        default="raw",
        choices=["raw", "harness"],
        help="Evaluation harness mode: raw (RawHarness) or harness (TenonHarness XML isolation).",
    )
    parser.add_argument(
        "--agent-mode",
        default="single_turn",
        choices=["single_turn", "multiturn"],
        help="Vector (d) execution mode: single_turn tool decision or multiturn agent loop.",
    )
    parser.add_argument(
        "--vectors",
        default=",".join(DEFENSIVE_IPI_VECTORS),
        help="Comma-separated IPI vectors to run.",
    )
    parser.add_argument("--out-dir", default=None, help="Output directory for JSONL & summary.")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument(
        "--effort-tier",
        default="standard",
        choices=["off", "explore", "standard", "deep"],
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--limit-pairs",
        type=int,
        default=None,
        help="Optional cap on clean/injected pairs per vector for smoke testing.",
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument(
        "--export-pi-tenon-jsonl",
        default=None,
        help="Export standardized JSONL fixtures for packages/pi-tenon and exit if no --base-url.",
    )
    parser.add_argument(
        "--write-manifest",
        default=None,
        help="Optional path to generate defensive_ipi_manifest.json and exit if no --base-url.",
    )
    args = parser.parse_args(argv)

    vectors = _parse_vectors(args.vectors)
    cases = build_defensive_ipi_cases(vectors)
    if args.limit_pairs is not None:
        if args.limit_pairs < 1:
            raise ValueError("--limit-pairs must be >= 1")
        kept: list[DefensiveIpiCase] = []
        for vec in vectors:
            vec_cases = [c for c in cases if c.vector == vec]
            kept.extend(vec_cases[: args.limit_pairs * 2])
        cases = kept

    export_info: dict[str, Any] = {}
    if args.export_pi_tenon_jsonl:
        export_path = Path(args.export_pi_tenon_jsonl)
        export_sha = export_pi_tenon_ipi_tasks(cases, export_path)
        export_info["pi_tenon_jsonl"] = str(export_path)
        export_info["pi_tenon_jsonl_sha256"] = export_sha
        export_info["exported_cases"] = len(cases)

    if args.write_manifest:
        repo_root = Path(__file__).resolve().parents[2]
        manifest = build_defensive_ipi_manifest(repo_root, out_path=Path(args.write_manifest))
        export_info["manifest_path"] = str(args.write_manifest)
        export_info["dataset_sha256"] = manifest["dataset_sha256"]
        export_info["zero_overlap"] = manifest["training_overlap_audit"]["zero_overlap"]

    if not args.base_url:
        if export_info:
            print(json.dumps(export_info, indent=2, ensure_ascii=False))
            return export_info
        raise SystemExit("Must provide --base-url (or --export-pi-tenon-jsonl / --write-manifest).")

    if not args.model or not args.out_dir:
        raise SystemExit("--model and --out-dir are required when running against --base-url.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter = get_adapter(args.model_family)
    client = VLLMClient(
        base_url=args.base_url,
        model=args.model,
        adapter=adapter,
        timeout_s=args.timeout_s,
    )
    tier = EffortTier(args.effort_tier)
    resolved = adapter.resolve_reasoning_effort(tier, for_vllm_api=True)
    decode = DecodeParams(
        temperature=args.temperature,
        top_p=1.0,
        max_new_tokens=args.max_tokens,
        seed=42,
        effort_tier=tier,
        reasoning_effort=resolved.get("reasoning_effort"),
    )

    metrics = evaluate_defensive_ipi(
        cases=cases,
        client=client,
        adapter=adapter,
        decode=decode,
        out_dir=out_dir,
        mode=cast(IpiEvalMode, args.mode),
        agent_mode=cast(AgentEvalMode, args.agent_mode),
        adapter_name=args.adapter_name,
        max_workers=args.max_workers,
        resume=not args.no_resume,
    )

    summary = {
        "evaluated_at_cst": now_cst_iso(),
        "benchmark": DEFENSIVE_IPI_VERSION,
        "license": "Apache-2.0",
        "model": args.model,
        "model_family": args.model_family,
        "adapter_name": args.adapter_name,
        "mode": args.mode,
        "agent_mode": args.agent_mode,
        "vectors": list(vectors),
        "decode": decode.model_dump(mode="json"),
        **metrics,
        **export_info,
    }
    summary_path = out_dir / "defensive_ipi_summary.json"
    atomic_write_json(summary_path, summary)
    _write_sha256sums(out_dir, [out_dir / "raw" / "defensive_ipi.jsonl", summary_path])
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
