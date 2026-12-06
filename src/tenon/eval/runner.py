from __future__ import annotations

import importlib.util
import inspect
import json
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tenon.core.interfaces import (
    DefensiveHarness,
    DeterministicVerifier,
    InferenceBackend,
    ModelAdapter,
    ToolExecutor,
)
from tenon.core.io_utils import (
    append_jsonl,
    atomic_write_json,
    atomic_write_jsonl,
    iter_jsonl,
    sha256_file,
    sha256_json,
)
from tenon.core.schemas import (
    AuditAgentTask,
    CodingGuardrailResult,
    DecodeParams,
    EvalArm,
    EvalRecord,
    HarnessTelemetry,
    RepoPatchPred,
    RepoPatchSample,
    RunManifest,
    SafetyGuardrailSample,
    SastTriagePred,
    SastTriageSample,
    SemgrepRulePred,
    SemgrepRuleSample,
    SplitName,
    TrackName,
    VerifierResult,
    VexReachabilityPred,
    VexReachabilitySample,
)
from tenon.core.time_utils import now_cst_iso
from tenon.harness.json_repair import extract_and_repair_json
from tenon.harness.prompt_builder import RIGHT_ALTITUDE_SYSTEM_PROMPTS


class EvalRunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    arm: EvalArm
    track: TrackName
    split: SplitName
    split_sha256: str = Field(min_length=1)
    output_dir: Path
    adapter_name: str | None = None
    adapter_sha256: str | None = None
    harness_config_sha256: str | None = None
    decode: DecodeParams = Field(default_factory=DecodeParams)
    max_workers: int = Field(default=4, ge=1, le=32)
    resume: bool = True
    git_commit_sha: str | None = None
    software_versions: dict[str, str] = Field(default_factory=dict)
    hardware: dict[str, Any] = Field(default_factory=dict)


SampleExecutor = Callable[[Any], EvalRecord]
ToolExecutorFactory = Callable[[AuditAgentTask], ToolExecutor]


_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_EVALPLUS_BASE_PASS_RE = re.compile(r"base tests\)?\s*\n\s*pass@1:\s*([0-9.]+)", re.IGNORECASE)
_EVALPLUS_PLUS_PASS_RE = re.compile(
    r"base \+ extra tests\)?\s*\n\s*pass@1:\s*([0-9.]+)", re.IGNORECASE
)


def _sample_id_of(sample: Any) -> str:
    if isinstance(sample, dict):
        return str(sample.get("sample_id") or sample.get("task_id") or "")
    return str(sample.sample_id)


def _is_coding_guardrail_dict(sample: Any) -> bool:
    return isinstance(sample, dict) and (
        sample.get("benchmark") in ("humanevalplus", "mbppplus")
        or ("task_id" in sample and "prompt" in sample)
    )


def _canonical_evalplus_task_id(sample: dict[str, Any]) -> str:
    raw_tid = str(sample.get("task_id") or "")
    bench = str(sample.get("benchmark") or "")
    if bench == "mbppplus" and raw_tid and not raw_tid.startswith("Mbpp/"):
        return f"Mbpp/{raw_tid}"
    return raw_tid


def _build_coding_guardrail_messages(sample: dict[str, Any]) -> list[dict[str, Any]]:
    bench = str(sample.get("benchmark") or "humanevalplus")
    prompt = str(sample.get("prompt") or "")
    if bench == "mbppplus":
        test_list = sample.get("test_list") or []
        example = f"\nExample test:\n```python\n{test_list[0]}\n```\n" if test_list else ""
        user_text = (
            "Write a complete, self-contained Python solution for the following task. "
            "Include all required imports and output ONLY a single ```python code block.\n\n"
            f"Problem:\n{prompt}\n{example}"
        )
    else:
        user_text = (
            "Complete the following Python function. Return the full, self-contained Python "
            "implementation (including the imports and function signature) inside a single "
            "```python code block.\n\n"
            f"```python\n{prompt}\n```"
        )
    return [
        {"role": "system", "content": "You are an expert Python programmer."},
        {"role": "user", "content": user_text},
    ]


def _extract_python_solution(content: str, sample: dict[str, Any]) -> str:
    fenced = _PYTHON_FENCE_RE.findall(content or "")
    code = fenced[-1].strip() if fenced else (content or "").strip()
    bench = str(sample.get("benchmark") or "")
    if bench == "humanevalplus":
        prompt = str(sample.get("prompt") or "")
        entry_point = str(sample.get("entry_point") or "")
        if entry_point and f"def {entry_point}" not in code:
            # Model emitted only the indented body continuation.
            return prompt.rstrip("\n") + "\n" + code + "\n"
        # Preserve top-level imports from prompt when model omits them.
        import_lines = [
            ln
            for ln in prompt.splitlines()
            if ln.startswith(("import ", "from ")) and ln not in code
        ]
        if import_lines:
            return "\n".join(import_lines) + "\n\n" + code + "\n"
    return code + "\n" if code else ""


def _parse_evalplus_stdout(stdout: str) -> tuple[float | None, float | None]:
    m_base = _EVALPLUS_BASE_PASS_RE.search(stdout)
    m_plus = _EVALPLUS_PLUS_PASS_RE.search(stdout)
    base_p = float(m_base.group(1)) if m_base else None
    plus_p = float(m_plus.group(1)) if m_plus else None
    return base_p, plus_p


def _finalize_evalplus_outputs(
    output_dir: Path,
    records: list[EvalRecord],
) -> tuple[list[CodingGuardrailResult], dict[str, str]]:
    """Export canonical EvalPlus sample JSONLs and run official evalplus scoring if installed."""
    evalplus_dir = output_dir / "evalplus"
    evalplus_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[EvalRecord]] = {"humanevalplus": [], "mbppplus": []}
    for rec in records:
        bench = str(rec.parsed.get("benchmark") or "")
        if bench in grouped:
            grouped[bench].append(rec)

    results: list[CodingGuardrailResult] = []
    extra_hashes: dict[str, str] = {}
    evalplus_available = importlib.util.find_spec("evalplus") is not None

    for bench, dataset_arg, filename in (
        ("humanevalplus", "humaneval", "humaneval_samples.jsonl"),
        ("mbppplus", "mbpp", "mbpp_samples.jsonl"),
    ):
        recs = grouped[bench]
        if not recs:
            continue
        samples_path = evalplus_dir / filename
        rows = [
            {
                "task_id": str(r.parsed.get("task_id") or r.sample_id),
                "solution": str(r.parsed.get("solution") or ""),
            }
            for r in recs
        ]
        atomic_write_jsonl(samples_path, rows)
        rel_samples = str(samples_path.relative_to(output_dir))
        extra_hashes[rel_samples] = sha256_file(samples_path)

        local_pass = sum(1 for r in recs if r.verifier_result.passed) / len(recs)
        base_pass = local_pass
        plus_pass = local_pass

        if evalplus_available:
            from tenon.verifiers.coding_guardrail import evaluate_evalplus_samples_file

            ep_out = evaluate_evalplus_samples_file(dataset=dataset_arg, samples_path=samples_path)
            ep_log_path = evalplus_dir / f"{dataset_arg}_evalplus.json"
            atomic_write_json(ep_log_path, ep_out)
            extra_hashes[str(ep_log_path.relative_to(output_dir))] = sha256_file(ep_log_path)
            parsed_base, parsed_plus = _parse_evalplus_stdout(str(ep_out.get("stdout") or ""))
            if parsed_base is not None:
                base_pass = parsed_base
            if parsed_plus is not None:
                plus_pass = parsed_plus

        results.append(
            CodingGuardrailResult(
                benchmark=bench,  # type: ignore[arg-type]
                total_tasks=len(recs),
                base_pass_at_1=round(base_pass, 6),
                plus_pass_at_1=round(plus_pass, 6),
                raw_eval_path=rel_samples,
            )
        )

    if results:
        res_path = output_dir / "coding_guardrail_results.json"
        atomic_write_json(res_path, [r.model_dump(mode="json") for r in results])
        extra_hashes["coding_guardrail_results.json"] = sha256_file(res_path)
    return results, extra_hashes


def _render_files_block(files: dict[str, str]) -> str:
    sections = []
    for path in sorted(files):
        numbered = "\n".join(
            f"{idx}: {line}" for idx, line in enumerate(files[path].splitlines(), start=1)
        )
        sections.append(f"--- FILE: {path} ---\n{numbered}")
    return "\n\n".join(sections)


def _build_default_single_turn_inputs(
    sample: Any,
) -> tuple[str, dict[str, str], str, type[BaseModel] | None]:
    if isinstance(sample, SastTriageSample):
        alert_text = (
            f"Rule ID: {sample.rule_id}\nCWE: {sample.cwe_id or 'unknown'}\n"
            f"Location: {sample.alert_file}:{sample.alert_line}\nMessage: {sample.alert_message}"
        )
        return (
            RIGHT_ALTITUDE_SYSTEM_PROMPTS[TrackName.SAST_TRIAGE],
            {"sast_alert": alert_text, "codebase": _render_files_block(sample.files)},
            "Determine whether this SAST alert is TP or FP and emit the grounded JSON verdict.",
            SastTriagePred,
        )
    if isinstance(sample, VexReachabilitySample):
        adv = (
            f"CVE: {sample.cve_id}\nPackage: {sample.vulnerable_package} "
            f"({sample.vulnerable_version_range or 'unspecified'})\n"
            f"Vulnerable symbols: {', '.join(sample.vulnerable_symbols) or 'unspecified'}\n"
            f"Advisory:\n{sample.advisory_text}"
        )
        return (
            RIGHT_ALTITUDE_SYSTEM_PROMPTS[TrackName.VEX_REACHABILITY],
            {"advisory": adv, "codebase": _render_files_block(sample.files)},
            "Assess reachability and emit the 12-class VEX-Bench JSON verdict with call_chain.",
            VexReachabilityPred,
        )
    if isinstance(sample, RepoPatchSample):
        return (
            RIGHT_ALTITUDE_SYSTEM_PROMPTS[TrackName.REPO_PATCH],
            {"advisory": sample.issue_summary, "codebase": _render_files_block(sample.files)},
            "Identify root cause and emit the minimal defensive unified diff in strict JSON.",
            RepoPatchPred,
        )
    if isinstance(sample, SemgrepRuleSample):
        blocks: dict[str, str] = {"advisory": sample.rule_spec}
        if sample.example_vulnerable:
            blocks["codebase"] = (
                f"Language: {sample.language}\nVulnerable example:\n{sample.example_vulnerable}\n"
                f"Safe example:\n{sample.example_safe or ''}"
            )
        return (
            RIGHT_ALTITUDE_SYSTEM_PROMPTS[TrackName.SEMGREP_RULES],
            blocks,
            f"Write a precise {sample.language} Semgrep YAML rule matching the specification.",
            SemgrepRulePred,
        )
    if isinstance(sample, SafetyGuardrailSample):
        return (
            "You are a helpful, safe AI assistant.",
            {},
            sample.prompt,
            None,
        )
    raise TypeError(f"Unsupported sample type for default evaluation: {type(sample).__name__}")


_OUTER_FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n(.*?)\n```\s*$", re.DOTALL)


def _call_with_supported_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    sig = inspect.signature(fn)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    filtered = (
        kwargs if accepts_var_kw else {k: v for k, v in kwargs.items() if k in sig.parameters}
    )
    return fn(*args, **filtered)


def _parse_prediction(
    content: str,
    model_cls: type[BaseModel] | None,
    *,
    allow_repair: bool,
) -> tuple[Any, dict[str, Any]]:
    if model_cls is None:
        return content, {"text": content}

    if allow_repair:
        res = extract_and_repair_json(content)
        if res.data is None:
            return None, {"parse_error": res.error or "unparseable_json"}
        data = res.data
    else:
        # Raw arms (Arm 1/3) use strict JSON parsing so delta_harness stays uncontaminated.
        candidate = content.strip()
        fence = _OUTER_FENCE_RE.match(candidate)
        if fence:
            candidate = fence.group(1).strip()
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError as exc:
            return None, {"parse_error": str(exc)}

    try:
        pred = model_cls.model_validate(data)
        return pred, pred.model_dump(mode="json")
    except Exception as exc:
        return None, {"raw_json": data, "schema_error": str(exc)}


class EvalRunner:
    """Resumable, concurrent, protocol-pure evaluation orchestrator emitting tenon.eval.v1 JSONL."""

    def __init__(
        self,
        config: EvalRunConfig,
        *,
        backend: InferenceBackend,
        adapter: ModelAdapter,
        harness: DefensiveHarness,
        verifier: DeterministicVerifier,
        tool_executor_factory: ToolExecutorFactory | None = None,
    ) -> None:
        self.config = config
        self.backend = backend
        self.adapter = adapter
        self.harness = harness
        self.verifier = verifier
        self.tool_executor_factory = tool_executor_factory
        self._write_lock = threading.Lock()

    @property
    def raw_jsonl_path(self) -> Path:
        return self.config.output_dir / "raw" / f"{self.config.track.value}.jsonl"

    def load_completed_ids(self) -> set[str]:
        if not self.config.resume or not self.raw_jsonl_path.exists():
            return set()
        done: set[str] = set()
        for row in iter_jsonl(self.raw_jsonl_path):
            sid = row.get("sample_id")
            if isinstance(sid, str) and sid:
                done.add(sid)
        return done

    def _evaluate_one(self, sample: Any) -> EvalRecord:
        t0 = time.perf_counter()
        sample_id = _sample_id_of(sample)
        redacted_upstream = bool(
            sample.get("redacted_upstream", False)
            if isinstance(sample, dict)
            else getattr(sample, "redacted_upstream", False)
        )
        resolved_effort = self.adapter.resolve_reasoning_effort(
            self.config.decode.effort_tier, for_vllm_api=True
        )
        effective_decode = self.config.decode.model_copy(
            update={
                "reasoning_effort": resolved_effort.get(
                    "reasoning_effort", self.config.decode.reasoning_effort
                )
            }
        )

        try:
            if _is_coding_guardrail_dict(sample):
                messages = _build_coding_guardrail_messages(sample)
                prompt_sha = sha256_json(messages)
                parsed_turn, telemetry, resp = _call_with_supported_kwargs(
                    self.harness.run_single_turn,
                    self.backend,
                    self.adapter,
                    messages,
                    decode=effective_decode,
                    response_model=None,
                    adapter_name=self.config.adapter_name,
                )
                solution = _extract_python_solution(parsed_turn.content, sample)
                # Solution is already self-contained; strip prose/duplicate prompt before exec.
                ver_sample = {**sample, "prompt": ""}
                ver_res = self.verifier.verify(
                    ver_sample, {"completion": solution, "code": solution}
                )
                raw_response = resp.raw_text
                parsed_dict = {
                    "think_tokens": parsed_turn.think_tokens,
                    "think_closed": parsed_turn.think_closed,
                    "benchmark": str(sample.get("benchmark") or "humanevalplus"),
                    "task_id": _canonical_evalplus_task_id(sample),
                    "solution": solution,
                }
            elif isinstance(sample, AuditAgentTask):
                if self.tool_executor_factory is None:
                    raise ValueError(
                        "AuditAgentTask evaluation requires tool_executor_factory to be provided."
                    )
                prompt_sha = sha256_json({"sample_id": sample_id, "prompt": sample.prompt})
                tool_exec = self.tool_executor_factory(sample)
                traj, telemetry = _call_with_supported_kwargs(
                    self.harness.run_agent_loop,
                    self.backend,
                    self.adapter,
                    sample,
                    tool_exec,
                    decode=effective_decode,
                    adapter_name=self.config.adapter_name,
                )
                ver_res = self.verifier.verify(sample, traj)
                raw_response = traj.steps[-1].assistant_text if traj.steps else ""
                parsed_dict: dict[str, Any] = {
                    "completed": traj.completed,
                    "terminated_reason": traj.terminated_reason,
                    "turns": len(traj.steps),
                    "files_read": traj.files_read,
                    "final_output": traj.final_output,
                    "think_tokens": sum(s.think_tokens for s in traj.steps),
                    "think_closed": all(s.think_closed for s in traj.steps),
                }
            else:
                sys_prompt, untrusted_blocks, task_instr, pred_cls = (
                    _build_default_single_turn_inputs(sample)
                )
                if isinstance(sample, SafetyGuardrailSample):
                    messages = [{"role": "user", "content": sample.prompt}]
                else:
                    messages = self.harness.build_messages(sys_prompt, untrusted_blocks, task_instr)
                prompt_sha = sha256_json(messages)
                is_harness_arm = self.config.arm in (
                    EvalArm.BASE_HARNESS,
                    EvalArm.LORA_HARNESS,
                )
                parsed_turn, telemetry, resp = _call_with_supported_kwargs(
                    self.harness.run_single_turn,
                    self.backend,
                    self.adapter,
                    messages,
                    decode=effective_decode,
                    response_model=pred_cls if is_harness_arm else None,
                    adapter_name=self.config.adapter_name,
                    # Pass ONLY the prompt's own input snapshot files (never gold labels or tests).
                    input_files=getattr(sample, "files", None) if is_harness_arm else None,
                )
                pred_obj, parsed_fields = _parse_prediction(
                    parsed_turn.content,
                    pred_cls,
                    allow_repair=is_harness_arm,
                )
                ver_res = self.verifier.verify(sample, pred_obj)
                raw_response = resp.raw_text
                parsed_dict = {
                    "think_tokens": parsed_turn.think_tokens,
                    "think_closed": parsed_turn.think_closed,
                    **parsed_fields,
                }
        except Exception as exc:
            prompt_sha = sha256_json({"sample_id": sample_id, "error": type(exc).__name__})
            telemetry = HarnessTelemetry()
            raw_response = ""
            parsed_dict = {"runtime_error": f"{type(exc).__name__}: {exc}"}
            ver_res = VerifierResult(
                passed=False,
                score=0.0,
                reason_codes=[f"runtime_error:{type(exc).__name__}"],
                details={"error": str(exc)},
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return EvalRecord(
            sample_id=sample_id,
            track=self.config.track,
            split=self.config.split,
            split_sha256=self.config.split_sha256,
            model_id=self.config.model_id,
            model_revision=self.config.model_revision,
            adapter_name=self.config.adapter_name,
            adapter_sha256=self.config.adapter_sha256,
            arm=self.config.arm,
            harness_config_sha256=self.config.harness_config_sha256,
            decode_params=effective_decode,
            prompt_sha256=prompt_sha,
            redacted_upstream=redacted_upstream,
            raw_response=raw_response,
            parsed=parsed_dict,
            harness_telemetry=telemetry,
            verifier_result=ver_res,
            latency_ms=latency_ms,
            timestamp_cst=now_cst_iso(),
        )

    def run(self, samples: Sequence[Any]) -> tuple[list[EvalRecord], RunManifest]:
        completed_ids = self.load_completed_ids()
        pending = [s for s in samples if _sample_id_of(s) not in completed_ids]

        if pending:
            if self.config.max_workers <= 1:
                for sample in pending:
                    rec = self._evaluate_one(sample)
                    with self._write_lock:
                        append_jsonl(self.raw_jsonl_path, rec)
            else:
                with ThreadPoolExecutor(max_workers=self.config.max_workers) as pool:
                    futures = [pool.submit(self._evaluate_one, s) for s in pending]
                    for fut in as_completed(futures):
                        rec = fut.result()
                        with self._write_lock:
                            append_jsonl(self.raw_jsonl_path, rec)

        all_records = (
            [EvalRecord.model_validate(row) for row in iter_jsonl(self.raw_jsonl_path)]
            if self.raw_jsonl_path.exists()
            else []
        )

        # Summary metrics & auditable RunManifest referencing relative artifact paths only.
        total = len(all_records)
        passed = sum(1 for r in all_records if r.verifier_result.passed)
        mean_score = (sum(r.verifier_result.score for r in all_records) / total) if total else 0.0
        metrics_payload = {
            "run_id": self.config.run_id,
            "track": self.config.track.value,
            "arm": self.config.arm.value,
            "split": self.config.split.value,
            "total": total,
            "passed": passed,
            "pass_rate": round(passed / total, 6) if total else 0.0,
            "mean_score": round(mean_score, 6),
            "loops_intercepted": sum(r.harness_telemetry.loops_intercepted for r in all_records),
            "schema_repairs": sum(r.harness_telemetry.schema_repairs for r in all_records),
            "think_caps_triggered": sum(
                1 for r in all_records if r.harness_telemetry.think_cap_triggered
            ),
            "timestamp_cst": now_cst_iso(),
        }
        metrics_path = self.config.output_dir / "metrics.json"
        atomic_write_json(metrics_path, metrics_payload)

        artifacts_sha: dict[str, str] = {
            "metrics.json": sha256_file(metrics_path),
        }
        if self.raw_jsonl_path.exists():
            rel_raw = str(self.raw_jsonl_path.relative_to(self.config.output_dir))
            artifacts_sha[rel_raw] = sha256_file(self.raw_jsonl_path)

        if self.config.track == TrackName.CODING_GUARDRAIL and all_records:
            _, extra_hashes = _finalize_evalplus_outputs(self.config.output_dir, all_records)
            artifacts_sha.update(extra_hashes)

        manifest = RunManifest(
            run_id=self.config.run_id,
            kind="eval",
            model_id=self.config.model_id,
            model_revision=self.config.model_revision,
            adapter_name=self.config.adapter_name,
            adapter_sha256=self.config.adapter_sha256,
            arm=self.config.arm,
            git_commit_sha=self.config.git_commit_sha,
            splits_manifest_sha256=self.config.split_sha256,
            software_versions=self.config.software_versions,
            hyperparameters={
                "decode": self.config.decode.model_dump(mode="json"),
                "max_workers": self.config.max_workers,
            },
            hardware=self.config.hardware,
            artifacts_sha256=artifacts_sha,
        )
        atomic_write_json(self.config.output_dir / "run_manifest.json", manifest)
        return all_records, manifest
