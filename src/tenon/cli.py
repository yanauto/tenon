from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console

from tenon import __version__
from tenon.core.io_utils import iter_jsonl, sha256_file, sha256_json
from tenon.core.schemas import (
    CodingGuardrailResult,
    DecodeParams,
    EffortTier,
    EvalArm,
    SafetyGuardrailResult,
    SplitName,
    TrackName,
)
from tenon.core.time_utils import now_cst_compact
from tenon.eval.runner import EvalRunConfig, EvalRunner
from tenon.harness.proxy import (
    HarnessConfig,
    RawHarness,
    TenonDefensiveHarness,
    create_openai_harness_proxy,
)
from tenon.harness.think_guard import ThinkBudgetConfig
from tenon.reporting.failure_attribution import write_diagnosis_artifacts
from tenon.reporting.scorecard import build_four_arm_scorecard, write_scorecard_artifacts

console = Console()

app = typer.Typer(
    name="tenon",
    help=(
        "Tenon: purely defensive, model-agnostic AppSec evaluation, runtime harness, "
        "and LoRA post-training CLI."
    ),
    no_args_is_help=True,
)

colab_app = typer.Typer(
    name="colab",
    help="Manage Google Colab GPU lifecycle, remote sync, disk checks, and HF uploads.",
    no_args_is_help=True,
)
app.add_typer(colab_app, name="colab")


def _lazy_import(module_path: str, hint: str) -> Any:
    try:
        return importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        console.print(f"[red]Missing module '{module_path}' ({hint}): {exc}[/red]")
        raise typer.Exit(code=2) from exc


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"tenon {__version__}")
        raise typer.Exit(code=0)


@app.callback()
def _root_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Print tenon version and exit.",
        ),
    ] = False,
) -> None:
    return


@app.command("audit-splits")
def audit_splits_cmd(
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", help="Directory containing split JSONL files to audit."),
    ] = Path("data/cache/splits"),
    out_manifest: Annotated[
        Path,
        typer.Option("--out-manifest", help="Output path for SplitManifest JSON."),
    ] = Path("data/manifests/splits_manifest.json"),
    jaccard_threshold: Annotated[
        float,
        typer.Option("--jaccard-threshold", help="128-perm MinHash Jaccard near-duplicate cutoff."),
    ] = 0.80,
    fail_on_warn: Annotated[
        bool,
        typer.Option("--fail-on-warn", help="Return non-zero if any audit warnings are recorded."),
    ] = False,
) -> None:
    """Run the 5-layer zero-leakage and license hygiene audit across train/calib/heldout splits."""
    mod = _lazy_import(
        "tenon.datasets.audit_splits",
        "dataset split auditor from the datasets slice",
    )
    audit_fn = getattr(mod, "run_split_audit", None) or getattr(mod, "audit_splits", None)
    if audit_fn is None:
        console.print("[red]tenon.datasets.audit_splits exposes no audit entrypoint.[/red]")
        raise typer.Exit(code=2)

    manifest = audit_fn(
        data_dir=data_dir,
        out_manifest=out_manifest,
        jaccard_threshold=jaccard_threshold,
    )
    passed = getattr(manifest, "audit_passed", False)
    findings = getattr(manifest, "audit_findings", [])
    console.print(f"Split audit passed={passed} -> {out_manifest}")
    if not passed or (fail_on_warn and findings):
        raise typer.Exit(code=1)


@app.command("eval")
def eval_cmd(
    model: Annotated[str, typer.Option("--model", help="Registered model name (e.g. qwen38-27b).")],
    arm: Annotated[EvalArm, typer.Option("--arm", help="Evaluation arm (Arm 1-4).")],
    track: Annotated[TrackName, typer.Option("--track", help="Benchmark track to evaluate.")],
    dataset_jsonl: Annotated[Path, typer.Option("--dataset", help="Path to split JSONL file.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Run output directory.")],
    split: Annotated[
        SplitName, typer.Option("--split", help="Dataset split.")
    ] = SplitName.CALIBRATION,
    backend_url: Annotated[
        str,
        typer.Option(
            "--backend-url",
            help="OpenAI-compatible vLLM backend URL (running on Colab GPU).",
        ),
    ] = "http://127.0.0.1:8000/v1",
    adapter_name: Annotated[
        str | None, typer.Option("--adapter-name", help="vLLM LoRA adapter name.")
    ] = None,
    adapter_sha256: Annotated[
        str | None, typer.Option("--adapter-sha256", help="Adapter SHA-256.")
    ] = None,
    tool_mode: Annotated[
        str, typer.Option("--tool-mode", help="retrieval or codemode.")
    ] = "retrieval",
    effort_tier: Annotated[EffortTier, typer.Option("--effort-tier")] = EffortTier.STANDARD,
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens")] = 4096,
    max_workers: Annotated[int, typer.Option("--max-workers")] = 4,
    resume: Annotated[bool, typer.Option("--resume/--no-resume")] = True,
) -> None:
    """Run resumable deterministic evaluation for one model, arm, and benchmark track."""
    reg_mod = _lazy_import("tenon.models.registry", "model adapter registry")
    vllm_mod = _lazy_import("tenon.inference.vllm_client", "vLLM OpenAI inference client")
    bench_mod = _lazy_import("tenon.benchmarks", "benchmark dataset loaders")
    ver_mod = _lazy_import("tenon.verifiers", "deterministic track verifiers")

    adapter = reg_mod.get_model_adapter(model)
    backend = vllm_mod.VLLMClient(
        base_url=backend_url,
        model=adapter.spec.repo_id,
        adapter=adapter,
    )
    samples = bench_mod.load_track_samples(track, dataset_jsonl)
    verifier = ver_mod.get_verifier(track)
    tool_factory = getattr(bench_mod, "get_tool_executor_factory", lambda _t: None)(track)

    harness: RawHarness | TenonDefensiveHarness
    harness_sha: str | None = None
    if arm in (EvalArm.BASE_RAW, EvalArm.LORA_RAW):
        harness = RawHarness(arm=arm)
    else:
        mode_lit = "codemode" if tool_mode == "codemode" else "retrieval"
        h_cfg = HarnessConfig(
            tool_mode=mode_lit,
            think_budget=ThinkBudgetConfig(max_new_tokens=max_new_tokens),
        )
        harness = TenonDefensiveHarness(arm=arm, config=h_cfg)
        harness_sha = sha256_json(h_cfg)

    run_cfg = EvalRunConfig(
        run_id=f"{model}-{arm.value}-{track.value}-{now_cst_compact()}",
        model_id=adapter.spec.repo_id,
        model_revision=adapter.spec.revision_sha,
        arm=arm,
        track=track,
        split=split,
        split_sha256=sha256_file(dataset_jsonl),
        output_dir=output_dir,
        adapter_name=adapter_name,
        adapter_sha256=adapter_sha256,
        harness_config_sha256=harness_sha,
        decode=DecodeParams(effort_tier=effort_tier, max_new_tokens=max_new_tokens),
        max_workers=max_workers,
        resume=resume,
    )
    runner = EvalRunner(
        run_cfg,
        backend=backend,
        adapter=adapter,
        harness=harness,
        verifier=verifier,
        tool_executor_factory=tool_factory,
    )
    records, manifest = runner.run(samples)
    console.print(
        f"Completed {len(records)} records for {track.value} ({arm.value}) -> "
        f"{output_dir / 'run_manifest.json'} (run_id={manifest.run_id})"
    )


@app.command("diagnose")
def diagnose_cmd(
    eval_dir: Annotated[Path, typer.Option("--eval-dir", help="Eval output dir with raw/*.jsonl.")],
    out_dir: Annotated[
        Path | None,
        typer.Option(
            "--out-dir",
            help="Directory to write diagnosis.json and DIAGNOSIS.md (defaults to --eval-dir).",
        ),
    ] = None,
    compare_dir: Annotated[
        Path | None,
        typer.Option(
            "--compare-dir",
            help="Optional Arm 2 harness eval dir to measure harness lift.",
        ),
    ] = None,
) -> None:
    """Aggregate raw tenon.eval.v1 logs into failure buckets and actionable iteration guidance."""
    target_out = out_dir or eval_dir
    report = write_diagnosis_artifacts(eval_dir, target_out, compare_dir=compare_dir)
    console.print(
        f"Diagnosed {report.total_records} records across {len(report.per_track)} track(s); "
        f"{len(report.recommendations)} recommendation(s) -> {target_out / 'DIAGNOSIS.md'}"
    )


@app.command("train")
def train_cmd(
    model: Annotated[str, typer.Option("--model", help="Target base model (e.g. qwen38-27b).")],
    config: Annotated[Path, typer.Option("--config", help="Training YAML/JSON config file.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", help="Adapter output directory.")],
    stage: Annotated[
        str, typer.Option("--stage", help="Training stage: sft | rft | grpo | dpo.")
    ] = "sft",
    splits_manifest: Annotated[
        Path,
        typer.Option("--splits-manifest", help="Audited zero-leakage SplitManifest JSON."),
    ] = Path("data/manifests/splits_manifest.json"),
    resume_from: Annotated[
        Path | None, typer.Option("--resume-from", help="Checkpoint directory.")
    ] = None,
) -> None:
    """Run purely defensive LoRA post-training (Colab GPU only — forbidden on local Mac)."""
    # Hard execution boundary: zero local model training on macOS.
    if sys.platform == "darwin":
        console.print(
            "[red]Refusing to run model training locally on macOS. "
            "Dispatch training to Google Colab GPU via `tenon colab run`.[/red]"
        )
        raise typer.Exit(code=2)

    if stage == "sft":
        mod = _lazy_import("tenon.training.sft", "Stage 1 restrained cold-start LoRA SFT")
        mod.run_sft(
            model=model,
            config_path=config,
            splits_manifest=splits_manifest,
            output_dir=output_dir,
            resume_from=resume_from,
        )
    elif stage in ("rft", "grpo", "dpo"):
        mod = _lazy_import("tenon.training.rft_grpo", "Stage 2 deterministic verifier RFT/GRPO/DPO")
        mod.run_stage2(
            model=model,
            mode=stage,
            config_path=config,
            splits_manifest=splits_manifest,
            output_dir=output_dir,
            resume_from=resume_from,
        )
    else:
        console.print(f"[red]Unsupported training stage '{stage}'. Use sft|rft|grpo|dpo.[/red]")
        raise typer.Exit(code=2)


@app.command("serve-harness")
def serve_harness_cmd(
    backend_url: Annotated[
        str,
        typer.Option("--backend-url", help="Upstream OpenAI-compatible inference backend URL."),
    ] = "http://127.0.0.1:8000/v1",
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind TCP port.")] = 8088,
    mode: Annotated[
        str, typer.Option("--mode", help="Tool mode: retrieval or codemode.")
    ] = "retrieval",
    think_budget: Annotated[
        int, typer.Option("--think-budget", help="Max token budget per turn.")
    ] = 4096,
    max_repeat: Annotated[
        int, typer.Option("--max-repeat", help="Exact-repeat loop breaker threshold.")
    ] = 2,
) -> None:
    """Start the Tenon Purely Defensive Runtime Harness OpenAI-compatible HTTP proxy."""
    mode_lit = "codemode" if mode == "codemode" else "retrieval"
    cfg = HarnessConfig(
        tool_mode=mode_lit,
        max_exact_repeats=max(2, max_repeat),
        think_budget=ThinkBudgetConfig(max_new_tokens=think_budget),
    )
    server = create_openai_harness_proxy(backend_url, host=host, port=port, config=cfg)
    console.print(
        f"Tenon Defensive Harness proxy listening on http://{host}:{port} -> {backend_url} "
        f"(mode={mode_lit}, think_budget={think_budget})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


@app.command("report")
def report_cmd(
    arm1: Annotated[Path, typer.Option("--arm1", help="Arm 1 (Base Raw) eval directory.")],
    arm2: Annotated[Path, typer.Option("--arm2", help="Arm 2 (Base + Harness) eval directory.")],
    arm3: Annotated[Path, typer.Option("--arm3", help="Arm 3 (LoRA Raw) eval directory.")],
    arm4: Annotated[Path, typer.Option("--arm4", help="Arm 4 (LoRA + Harness) eval directory.")],
    out_dir: Annotated[
        Path, typer.Option("--out", help="Output directory for scorecard artifacts.")
    ],
    arm3_coding_json: Annotated[
        Path | None,
        typer.Option(
            "--arm3-coding",
            help="Optional Track E1 CodingGuardrailResult JSON/JSONL for Arm 3.",
        ),
    ] = None,
    arm4_coding_json: Annotated[
        Path | None,
        typer.Option(
            "--arm4-coding",
            help="Optional Track E1 CodingGuardrailResult JSON/JSONL for Arm 4.",
        ),
    ] = None,
    safety_json: Annotated[
        Path | None,
        typer.Option("--safety", help="Optional Track E2 SafetyGuardrailResult JSON/JSONL."),
    ] = None,
    resamples: Annotated[
        int, typer.Option("--resamples", help="Paired bootstrap resample count.")
    ] = 10_000,
    seed: Annotated[int, typer.Option("--seed", help="Bootstrap PRNG seed.")] = 42,
) -> None:
    """Compile verified raw JSONL logs into a reproducible 4-arm scorecard with 95% CIs."""

    def _load_models(path: Path | None, cls: type[Any]) -> list[Any] | None:
        if path is None:
            return None
        if path.suffix == ".jsonl":
            return [cls.model_validate(r) for r in iter_jsonl(path)]
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else [raw]
        return [cls.model_validate(r) for r in items]

    sc = build_four_arm_scorecard(
        {
            EvalArm.BASE_RAW: arm1,
            EvalArm.BASE_HARNESS: arm2,
            EvalArm.LORA_RAW: arm3,
            EvalArm.LORA_HARNESS: arm4,
        },
        arm3_coding=_load_models(arm3_coding_json, CodingGuardrailResult),
        arm4_coding=_load_models(arm4_coding_json, CodingGuardrailResult),
        safety_results=_load_models(safety_json, SafetyGuardrailResult),
        n_resamples=resamples,
        seed=seed,
    )
    md_path = write_scorecard_artifacts(sc, out_dir)
    gate = sc.guardrails.overall_release_gate
    console.print(f"Wrote 4-arm scorecard ({len(sc.tracks)} tracks, gate={gate}) -> {md_path}")


@colab_app.command("usage")
def colab_usage_cmd() -> None:
    """Inspect current Google Colab compute unit balance and active sessions."""
    mod = _lazy_import("tenon.colab.client", "Colab CLI controller")
    client = mod.ColabClient()
    console.print(client.usage())
    console.print(client.sessions())


@colab_app.command("stop")
def colab_stop_cmd(
    session: Annotated[str, typer.Option("--session", "-s", help="Colab session name to stop.")],
) -> None:
    """Stop a named Google Colab session immediately."""
    mod = _lazy_import("tenon.colab.client", "Colab CLI controller")
    client = mod.ColabClient()
    client.stop(session)
    console.print(f"Stopped Colab session '{session}'.")


@colab_app.command("run")
def colab_run_cmd(
    session: Annotated[str, typer.Option("--session", "-s", help="Named Colab session.")],
    script: Annotated[Path, typer.Option("--script", help="Remote bash/python script to run.")],
    gpu: Annotated[str, typer.Option("--gpu", help="GPU type: T4 | L4 | G4 | A100 | H100.")] = "G4",
    pull_dir: Annotated[Path, typer.Option("--pull-dir", help="Local runs/ output dir.")] = Path(
        "runs"
    ),
    stop_on_exit: Annotated[
        bool | None,
        typer.Option(
            "--stop-on-exit/--keep-alive",
            help=(
                "Stop VM when job finishes. Defaults to --keep-alive for scarce large GPUs "
                "(G4/A100/H100) and --stop-on-exit for ephemeral T4/L4 smoke VMs."
            ),
        ),
    ] = None,
) -> None:
    """Run a resumable job on Google Colab GPU with disk checks and artifact sync."""
    mod = _lazy_import("tenon.colab.client", "Colab CLI controller")
    client = mod.ColabClient()
    effective_stop = stop_on_exit if stop_on_exit is not None else gpu.upper() in {"T4", "L4"}
    rc = client.run_job(
        session=session,
        gpu=gpu,
        script_path=script,
        pull_dir=pull_dir,
        stop_on_exit=effective_stop,
    )
    if rc != 0:
        raise typer.Exit(code=rc)


@colab_app.command("upload")
def colab_upload_cmd(
    session: Annotated[str, typer.Option("--session", "-s", help="Active Colab session.")],
    remote_dir: Annotated[str, typer.Option("--remote-dir", help="Remote artifact directory.")],
    repo_id: Annotated[
        str,
        typer.Option("--repo-id", help="Target HF repo (e.g. yanauto/Qwen4-35B-A3B-Tenon)."),
    ],
    private: Annotated[
        bool,
        typer.Option(
            "--private/--public",
            help="Upload to private staging repo (--private) or public release repo (--public).",
        ),
    ] = False,
) -> None:
    """Token-safe Hugging Face upload from a Colab VM (never logs or stores HF tokens)."""
    mod = _lazy_import("tenon.colab.hf_sync", "token-safe HF uploader")
    mod.upload_from_colab(
        session=session,
        remote_dir=remote_dir,
        repo_id=repo_id,
        private=private,
    )
    console.print(f"Uploaded {remote_dir} -> https://huggingface.co/{repo_id} (private={private})")
