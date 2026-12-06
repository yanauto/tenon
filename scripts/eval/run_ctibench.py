#!/usr/bin/env python3
"""Resumable official CTIBench (RCM / MCQ / VSP) evaluator against OpenAI-compatible vLLM.

Fetches official AI4Sec/cti-bench (CC-BY-NC-SA-4.0) TSVs at eval-time into gitignored
`data/raw/ctibench/` and writes redacted aggregate summaries + SHA256SUMS.txt.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, cast

from tenon.benchmarks.ctibench import (
    CTIBENCH_HF_DATASET,
    CTIBENCH_LICENSE,
    CTIBENCH_OFFICIAL_SYSTEM_PROMPT,
    CTIBenchSample,
    CTIBenchTaskName,
    aggregate_ctibench_results,
    load_ctibench_samples,
    score_ctibench_prediction,
)
from tenon.core.io_utils import (
    append_jsonl,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    iter_jsonl,
    sha256_file,
)
from tenon.core.schemas import DecodeParams, EffortTier
from tenon.core.time_utils import now_cst_iso
from tenon.inference.vllm_client import VLLMClient
from tenon.models.registry import get_adapter


def _write_sha256sums(out_dir: Path, files: list[Path]) -> Path:
    lines = []
    for p in sorted(files):
        if p.exists():
            lines.append(f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}")
    sums_path = out_dir / "SHA256SUMS.txt"
    atomic_write_text(sums_path, "\n".join(lines) + "\n")
    return sums_path


def evaluate_ctibench_task(
    *,
    task: CTIBenchTaskName,
    client: VLLMClient,
    decode: DecodeParams,
    out_dir: Path,
    cache_dir: Path,
    adapter_name: str | None = None,
    max_workers: int = 8,
    limit: int | None = None,
    resume: bool = True,
    store_raw_response: bool = True,
    overlap_cves: set[str] | None = None,
) -> dict[str, Any]:
    """Run one CTIBench task concurrently with resumable JSONL output."""
    samples, tsv_sha = load_ctibench_samples(task, cache_dir=cache_dir, limit=limit)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl = raw_dir / f"ctibench_{task}.jsonl"

    done_ids: set[str] = set()
    existing_records: list[dict[str, Any]] = []
    sample_id_set = {s.sample_id for s in samples}
    if resume and raw_jsonl.exists():
        saw_errored_or_dup = False
        for rec in iter_jsonl(raw_jsonl):
            sid = str(rec.get("sample_id") or "")
            if not sid or rec.get("runtime_error") or sid in done_ids:
                saw_errored_or_dup = True
                continue
            done_ids.add(sid)
            existing_records.append(rec)
        if saw_errored_or_dup:
            atomic_write_jsonl(raw_jsonl, existing_records)
    elif not resume and raw_jsonl.exists():
        raw_jsonl.unlink()

    pending = [s for s in samples if s.sample_id not in done_ids]
    write_lock = threading.Lock()

    def _run_one(sample: CTIBenchSample) -> dict[str, Any]:
        t0 = time.perf_counter()
        messages = [
            {"role": "system", "content": CTIBENCH_OFFICIAL_SYSTEM_PROMPT},
            {"role": "user", "content": sample.prompt},
        ]
        try:
            resp = client.generate(messages, decode=decode, adapter_name=adapter_name)
            raw_text = resp.raw_text
            scored = score_ctibench_prediction(sample, raw_text)
            record: dict[str, Any] = {
                **scored,
                "redacted_upstream": True,
                "finish_reason": resp.finish_reason,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "runtime_error": None,
                "timestamp_cst": now_cst_iso(),
            }
            if store_raw_response:
                record["raw_response"] = raw_text
            return record
        except Exception as exc:
            return {
                "sample_id": sample.sample_id,
                "task": task,
                "cve_id": sample.cve_id,
                "gt": sample.ground_truth,
                "pred": None,
                "parsed": False,
                "correct": False,
                "score": 0.0,
                "redacted_upstream": True,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "runtime_error": f"{type(exc).__name__}: {exc}",
                "timestamp_cst": now_cst_iso(),
            }

    t_start = time.perf_counter()
    new_records: list[dict[str, Any]] = []
    if pending:
        if max_workers <= 1:
            for s in pending:
                rec = _run_one(s)
                with write_lock:
                    append_jsonl(raw_jsonl, rec)
                new_records.append(rec)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_run_one, s) for s in pending]
                for fut in as_completed(futs):
                    rec = fut.result()
                    with write_lock:
                        append_jsonl(raw_jsonl, rec)
                    new_records.append(rec)

    scoped_existing = [
        r for r in existing_records if str(r.get("sample_id") or "") in sample_id_set
    ]
    all_records = [*scoped_existing, *new_records]
    all_records.sort(key=lambda r: str(r.get("sample_id") or ""))
    metrics = aggregate_ctibench_results(task, all_records, overlap_cves=overlap_cves)
    metrics["tsv_sha256"] = tsv_sha
    metrics["runtime_errors"] = sum(1 for r in all_records if r.get("runtime_error"))
    metrics["elapsed_s"] = round(time.perf_counter() - t_start, 2)
    return metrics


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Run official CTIBench (RCM/MCQ/VSP) via vLLM.")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible vLLM base URL.")
    parser.add_argument("--model", required=True, help="Model name/repo ID served by vLLM.")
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
        "--tasks",
        default="rcm,mcq,vsp",
        help="Comma-separated CTIBench tasks (rcm,mcq,vsp).",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory for JSONLs & summary.")
    parser.add_argument("--cache-dir", default="data/raw/ctibench", help="Gitignored TSV cache.")
    parser.add_argument("--max-workers", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument(
        "--effort-tier",
        default="standard",
        choices=["off", "explore", "standard", "deep"],
    )
    parser.add_argument(
        "--overlap-audit-json",
        default="data/manifests/ctibench_overlap_audit.json",
        help="Optional overlap manifest to report zero_overlap_subset metrics alongside full N.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap for smoke testing.")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--timeout-s", type=float, default=180.0)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)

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

    task_list: list[CTIBenchTaskName] = []
    for raw_t in args.tasks.split(","):
        t = raw_t.strip().lower()
        if t not in ("rcm", "mcq", "vsp"):
            raise ValueError(f"Unsupported CTIBench task '{t}'; expected rcm, mcq, or vsp")
        task_list.append(cast(CTIBenchTaskName, t))

    overlap_by_task: dict[str, set[str]] = {}
    audit_path = Path(args.overlap_audit_json)
    if audit_path.exists():
        audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
        for tname, tinfo in (audit_data.get("tasks") or {}).items():
            cves = {str(c).upper() for c in (tinfo.get("overlap_cves") or []) if c}
            if cves:
                overlap_by_task[tname] = cves

    results: dict[str, Any] = {}
    written_files: list[Path] = []
    for task in task_list:
        target_label = args.adapter_name or args.model
        print(f"[ctibench] Running task={task} model={target_label}...", flush=True)
        m = evaluate_ctibench_task(
            task=task,
            client=client,
            decode=decode,
            out_dir=out_dir,
            cache_dir=cache_dir,
            adapter_name=args.adapter_name,
            max_workers=args.max_workers,
            limit=args.limit,
            resume=not args.no_resume,
            overlap_cves=overlap_by_task.get(task),
        )
        results[task] = m
        written_files.append(out_dir / "raw" / f"ctibench_{task}.jsonl")
        print(f"[ctibench] Done task={task}: {json.dumps(m)}", flush=True)

    summary = {
        "evaluated_at_cst": now_cst_iso(),
        "benchmark": CTIBENCH_HF_DATASET,
        "license": CTIBENCH_LICENSE,
        "redacted_upstream": True,
        "model": args.model,
        "model_family": args.model_family,
        "adapter_name": args.adapter_name,
        "decode": decode.model_dump(mode="json"),
        "tasks": results,
    }
    summary_path = out_dir / "ctibench_summary.json"
    atomic_write_json(summary_path, summary)
    written_files.append(summary_path)
    _write_sha256sums(out_dir, written_files)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
