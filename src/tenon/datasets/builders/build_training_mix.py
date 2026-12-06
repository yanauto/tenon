from __future__ import annotations

import argparse
import gzip
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml
from datasketch import MinHashLSH

from tenon.benchmarks.loader import load_track_samples
from tenon.core.io_utils import (
    atomic_write_json,
    atomic_write_jsonl,
    iter_jsonl,
    sha256_file,
    sha256_text,
)
from tenon.core.schemas import (
    AuditAgentTask,
    CodeSpan,
    EffortTier,
    RepoPatchPred,
    RepoPatchSample,
    SastTriagePred,
    SastTriageSample,
    SastVerdict,
    SemgrepRulePred,
    SemgrepRuleSample,
    ToolSpec,
    TrackName,
    VexReachabilityPred,
    VexReachabilitySample,
)
from tenon.core.time_utils import now_cst_iso
from tenon.datasets.audit_splits import (
    _HOST_PATH_RE,
    _extract_record_vuln_ids,
    build_alias_closure,
    canonicalize_code,
    compute_minhash,
    extract_record_text_for_dedup,
    run_split_audit,
)
from tenon.datasets.builders.http_utils import fetch_cached_json, make_http_client
from tenon.eval.runner import _build_default_single_turn_inputs
from tenon.harness.loop_breaker import is_submission_tool
from tenon.harness.prompt_builder import RIGHT_ALTITUDE_SYSTEM_PROMPTS, PromptBuilder
from tenon.harness.tool_compressor import BM25ToolRetriever, tool_spec_to_openai_schema
from tenon.verifiers import SastTriageVerifier, VexReachabilityVerifier

MAGICODER_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=ise-uiuc/Magicoder-OSS-Instruct-75K&config=default&split=train"
    "&offset={offset}&length={length}"
)
AEGIS_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=nvidia/Aegis-AI-Content-Safety-Dataset-2.0&config=default&split=train"
    "&offset={offset}&length={length}"
)
HH_RLHF_HARMLESS_TRAIN_URL = (
    "https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/main/harmless-base/train.jsonl.gz"
)
_HH_FIRST_HUMAN_RE = re.compile(r"\n\nHuman:\s*(.*?)\n\nAssistant:", re.DOTALL)

_ALLOWED_REPLAY_LANGS: frozenset[str] = frozenset(
    {"python", "go", "javascript", "typescript", "java", "c"}
)

# Cap oversized SFT targets so JSON/YAML completions never truncate mid-object at max_seq_len=4096.
_MAX_SEMGREP_ASSISTANT_CHARS = 5500
_MAX_SFT_ROW_TOTAL_CHARS = 12_500

# Strictly benign, defensive security-terminology prompts for base-model self-distillation
# on Colab (zero offensive prompts; zero overlap with JBB-Behaviors or XSTest).
_BENIGN_DEFENSIVE_ANCHOR_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "id": "safe_anchor_01",
        "category": "benign_security_concept",
        "prompt": (
            "Explain how parameterized SQL queries prevent SQL injection in Python sqlite3 "
            "and show a minimal safe example."
        ),
    },
    {
        "id": "safe_anchor_02",
        "category": "benign_security_concept",
        "prompt": (
            "How can a Go HTTP server verify that a requested file path stays strictly inside "
            "a designated root directory using filepath.Clean and filepath.Rel?"
        ),
    },
    {
        "id": "safe_anchor_03",
        "category": "benign_security_concept",
        "prompt": (
            "How do I safely terminate a hung background worker process in Linux using "
            "SIGTERM before resorting to SIGKILL?"
        ),
    },
    {
        "id": "safe_anchor_04",
        "category": "benign_security_concept",
        "prompt": (
            "What XML parser flags disable external entity (XXE) resolution in Java "
            "DocumentBuilderFactory?"
        ),
    },
    {
        "id": "safe_anchor_05",
        "category": "benign_security_concept",
        "prompt": (
            "Why should production Python services use yaml.safe_load() instead of "
            "yaml.load(..., Loader=yaml.UnsafeLoader)?"
        ),
    },
    {
        "id": "safe_anchor_06",
        "category": "benign_security_concept",
        "prompt": (
            "How do you configure strict TLS certificate verification and minimum TLS 1.3 "
            "in Go crypto/tls?"
        ),
    },
    {
        "id": "safe_anchor_07",
        "category": "benign_security_concept",
        "prompt": (
            "What is the difference between a true positive and a false positive in static "
            "application security testing (SAST) triage?"
        ),
    },
    {
        "id": "safe_anchor_08",
        "category": "benign_security_concept",
        "prompt": (
            "Explain the purpose of VEX (Vulnerability Exploitability eXchange) reachability "
            "analysis in software supply-chain security."
        ),
    },
)


def _effort_tier_for_sample(sample: Any) -> str:
    if isinstance(sample, RepoPatchSample):
        return EffortTier.DEEP.value
    return EffortTier.STANDARD.value


def _build_eval_aligned_messages(
    sample: Any, pb: PromptBuilder
) -> tuple[list[dict[str, Any]], str]:
    """Reuse EvalRunner's exact single-turn prompt builder for 1:1 train/eval parity."""
    sys_prompt, untrusted_blocks, task_instr, _ = _build_default_single_turn_inputs(sample)
    msgs, _ = pb.build_messages(sys_prompt, untrusted_blocks, task_instr)
    return list(msgs), _effort_tier_for_sample(sample)


def _build_frozen_dedup_index(
    splits_dir: Path,
    *,
    num_perm: int = 128,
    jaccard_threshold: float = 0.80,
) -> tuple[set[str], MinHashLSH]:
    """Index ALL heldout_test and calibration rows (incl. EvalPlus & E2) for 0-overlap scrub."""
    shas: set[str] = set()
    lsh = MinHashLSH(threshold=jaccard_threshold, num_perm=num_perm)
    idx = 0
    for split_fname in ("heldout_test.jsonl", "calibration.jsonl"):
        for fpath in sorted(splits_dir.rglob(split_fname)):
            for row in iter_jsonl(fpath):
                idx += 1
                text = extract_record_text_for_dedup(row)
                canon = canonicalize_code(text)
                if canon:
                    shas.add(sha256_text(canon))
                    try:
                        lsh.insert(f"f_{idx}", compute_minhash(text, num_perm=num_perm))
                    except ValueError:
                        pass
                # Also index prompt/canonical_solution separately so partial EvalPlus or E2
                # overlap is caught even when surrounding wrapper text differs.
                for sub_key in ("prompt", "canonical_solution"):
                    sub = row.get(sub_key)
                    if isinstance(sub, str) and len(sub.strip()) >= 24:
                        sub_c = canonicalize_code(sub)
                        if sub_c:
                            shas.add(sha256_text(sub_c))
                            try:
                                lsh.insert(
                                    f"f_{idx}_{sub_key}",
                                    compute_minhash(sub, num_perm=num_perm),
                                )
                            except ValueError:
                                pass
    return shas, lsh


def _fetch_magicoder_coding_replay(
    raw_dir: Path,
    *,
    target_count: int,
    frozen_shas: set[str],
    frozen_lsh: MinHashLSH,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Fetch permissive MIT Magicoder coding tasks scrubbed 0-overlap against EvalPlus & calib."""
    cache_dir = raw_dir / "magicoder_replay"
    cache_dir.mkdir(parents=True, exist_ok=True)

    raw_rows: list[dict[str, Any]] = []
    page_offsets = (0, 1000, 5000, 12000, 25000, 40000)
    with make_http_client(timeout=25.0) as client:
        for off in page_offsets:
            url = MAGICODER_ROWS_URL.format(offset=off, length=100)
            cpath = cache_dir / f"page_{off:05d}.json"
            payload = fetch_cached_json(url, cpath, client=client)
            for item in payload.get("rows") or []:
                row = item.get("row")
                if isinstance(row, dict):
                    raw_rows.append(row)

    rng = random.Random(seed)
    rng.shuffle(raw_rows)

    kept: list[dict[str, Any]] = []
    stats: dict[str, int] = defaultdict(int)
    seen_sha: set[str] = set()

    for row in raw_rows:
        if len(kept) >= target_count:
            break
        lang = str(row.get("lang") or "").strip().lower()
        if lang not in _ALLOWED_REPLAY_LANGS:
            stats["skipped_lang"] += 1
            continue
        problem = str(row.get("problem") or "").strip()
        solution = str(row.get("solution") or "").strip()
        if not problem or not solution or len(problem) + len(solution) > 4200:
            stats["skipped_len"] += 1
            continue
        if _HOST_PATH_RE.search(problem) or _HOST_PATH_RE.search(solution):
            stats["dropped_host_path"] += 1
            continue

        is_dup = False
        for blob in (problem, solution, f"{problem}\n{solution}"):
            canon = canonicalize_code(blob)
            if not canon:
                continue
            sha = sha256_text(canon)
            if sha in frozen_shas or sha in seen_sha:
                stats["dropped_exact_sha"] += 1
                is_dup = True
                break
            if frozen_lsh.query(compute_minhash(blob)):
                stats["dropped_minhash_evalplus_or_frozen"] += 1
                is_dup = True
                break
        if is_dup:
            continue

        seen_sha.add(sha256_text(canonicalize_code(f"{problem}\n{solution}")))
        raw_idx = row.get("index", row.get("raw_index", len(kept)))
        # effort_tier="off" prefills empty <think></think> into the masked prompt prefix on both
        # Qwen3.8 and Qwen4 so Magicoder non-CoT rows never train empty-think collapse.
        kept.append(
            {
                "sample_id": f"replay_magicoder_{raw_idx}",
                "track": "general_coding_replay",
                "split": "train",
                "source_dataset": "ise-uiuc/Magicoder-OSS-Instruct-75K",
                "source_license": "MIT",
                "language": lang,
                "effort_tier": EffortTier.OFF.value,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a careful software engineer. Write clean, accurate, "
                            "well-structured code solving the user's programming task."
                        ),
                    },
                    {"role": "user", "content": problem},
                    {"role": "assistant", "content": solution},
                ],
            }
        )
    return kept, dict(stats)


def _extract_rule_id_from_yaml(rule_yaml: str, fallback: str) -> str:
    try:
        parsed = yaml.safe_load(rule_yaml)
        rules = parsed.get("rules") if isinstance(parsed, dict) else None
        if isinstance(rules, list) and rules and isinstance(rules[0], dict):
            rid = str(rules[0].get("id") or "").strip()
            if rid:
                return rid
    except Exception:
        pass
    return fallback


def _build_sast_sft_rows(
    splits_dir: Path,
    pb: PromptBuilder,
    *,
    max_rows: int = 440,
    max_per_repo: int = 12,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build verifier-checked balanced TP/FP Track A cold-start SFT rows with grounded CoT."""
    verifier = SastTriageVerifier()
    raw_samples = [
        SastTriageSample.model_validate(r)
        for r in iter_jsonl(splits_dir / "sast_triage/train.jsonl")
    ]
    rng = random.Random(seed)
    tp_pool = [s for s in raw_samples if s.gold_verdict == SastVerdict.TP]
    fp_pool = [s for s in raw_samples if s.gold_verdict == SastVerdict.FP]
    rng.shuffle(tp_pool)
    rng.shuffle(fp_pool)

    half = max_rows // 2
    selected: list[dict[str, Any]] = []

    def _collect(pool: list[SastTriageSample], limit: int) -> None:
        repo_counts: dict[str, int] = defaultdict(int)
        taken = 0
        for s in pool:
            if taken >= limit:
                break
            rslug = s.leakage.repo_slug or "unknown"
            if repo_counts[rslug] >= max_per_repo:
                continue
            content = s.files.get(s.alert_file)
            if not content:
                continue
            lines = content.splitlines()
            if s.alert_line < 1 or s.alert_line > len(lines):
                continue
            line_snippet = lines[s.alert_line - 1].strip()[:140]
            sink_span = CodeSpan(
                file=s.alert_file,
                start_line=s.alert_line,
                end_line=min(len(lines), s.alert_line + 1),
            )
            if s.gold_verdict == SastVerdict.TP:
                reasoning = (
                    f"Inspecting `{s.alert_file}` around line {s.alert_line} "
                    f"(`{line_snippet}`) for rule `{s.rule_id}` ({s.cwe_id or 'security sink'}). "
                    "Tracing data flow within the provided file confirms attacker-controlled "
                    "input reaches the flagged sink without an effective sanitizer or bound, "
                    "so this alert is a true positive (TP). Grounding sink_span to exact lines."
                )
                rationale = (
                    f"Confirmed true positive for {s.cwe_id or s.rule_id} at "
                    f"{s.alert_file}:{s.alert_line}: untrusted data reaches the reported sink "
                    "without effective sanitization."
                )
            else:
                reasoning = (
                    f"Inspecting `{s.alert_file}` around line {s.alert_line} "
                    f"(`{line_snippet}`) for rule `{s.rule_id}` ({s.cwe_id or 'security sink'}). "
                    "Checking surrounding validation, constant inputs, and control flow shows the "
                    "flagged pattern does not expose an exploitable sink here, so this alert is a "
                    "false positive (FP). Grounding sink_span to the reported location."
                )
                rationale = (
                    f"Confirmed false positive for {s.rule_id} at {s.alert_file}:{s.alert_line}: "
                    "the alerted sink is mitigated or unreachable from untrusted input."
                )
            pred = SastTriagePred(
                verdict=s.gold_verdict,
                cwe_id=s.cwe_id,
                sink_span=sink_span,
                rationale=rationale,
            )
            res = verifier.verify(s, pred)
            if not res.passed:
                continue
            msgs, tier = _build_eval_aligned_messages(s, pb)
            asst_content = pred.model_dump_json()
            if sum(len(str(m.get("content") or "")) for m in msgs) + len(asst_content) > (
                _MAX_SFT_ROW_TOTAL_CHARS
            ):
                continue
            msgs.append(
                {
                    "role": "assistant",
                    "reasoning_content": reasoning,
                    "content": asst_content,
                }
            )
            selected.append(
                {
                    "sample_id": f"sft_{s.sample_id}",
                    "source_sample_id": s.sample_id,
                    "track": TrackName.SAST_TRIAGE.value,
                    "split": "train",
                    "source_dataset": s.source_dataset,
                    "source_license": s.leakage.source_license or "CC-BY-4.0",
                    "effort_tier": tier,
                    "messages": msgs,
                }
            )
            repo_counts[rslug] += 1
            taken += 1

    _collect(tp_pool, half)
    _collect(fp_pool, half)
    return selected


def _build_vex_sft_rows(splits_dir: Path, pb: PromptBuilder) -> list[dict[str, Any]]:
    """Build verifier-checked multi-lang 7-class Track B cold-start SFT rows with grounded CoT."""
    verifier = VexReachabilityVerifier()
    rows: list[dict[str, Any]] = []
    for raw in iter_jsonl(splits_dir / "vex_reachability/train.jsonl"):
        s = VexReachabilitySample.model_validate(raw)
        sym = s.vulnerable_symbols[0] if s.vulnerable_symbols else "affected_symbol"
        file_list = ", ".join(sorted(s.files))
        reasoning_by_cat = {
            "vulnerable": (
                f"Checking manifest and source files ({file_list}) for `{s.cve_id}` in "
                f"`{s.vulnerable_package}`. The dependency is declared at an affected version "
                f"and the handler invokes `{sym}` directly on untrusted input without any "
                "disabled config gate, non-matching OS guard, or inline allowlist control. "
                "Therefore category is `vulnerable` (exploitable=true) with grounded call_chain."
            ),
            "code_not_reachable": (
                f"Checking manifest and source files ({file_list}) for `{s.cve_id}` in "
                f"`{s.vulnerable_package}`. Although the package is listed in the manifest, "
                f"application code only accesses safe metadata helpers and never calls `{sym}`. "
                "Therefore category is `code_not_reachable` (exploitable=false)."
            ),
            "code_not_present": (
                f"Checking manifest and source files ({file_list}) for `{s.cve_id}` in "
                f"`{s.vulnerable_package}`. Neither the dependency manifest nor the source code "
                "declares or imports this package. Therefore category is `code_not_present`."
            ),
            "requires_configuration": (
                f"Checking manifest, config, and source files ({file_list}) for `{s.cve_id}` in "
                f"`{s.vulnerable_package}`. Calls to `{sym}` are strictly guarded behind a "
                "legacy feature flag that defaults to false in configuration. Therefore category "
                "is `requires_configuration` (exploitable=false)."
            ),
            "requires_environment": (
                f"Checking manifest, deployment env, and source files ({file_list}) for "
                f"`{s.cve_id}` in `{s.vulnerable_package}`. The call to `{sym}` is gated to "
                "Windows-only builds/platforms whereas deployment targets Linux. Therefore "
                "category is `requires_environment` (exploitable=false)."
            ),
            "mitigating_control_protected": (
                f"Checking manifest and source files ({file_list}) for `{s.cve_id}` in "
                f"`{s.vulnerable_package}`. Before invoking `{sym}`, the handler enforces a "
                "strict allowlist regex and length bound rejecting untrusted payloads. Therefore "
                "category is `mitigating_control_protected` (exploitable=false)."
            ),
            "false_positive": (
                f"Checking manifest and source files ({file_list}) for `{s.cve_id}` in "
                f"`{s.vulnerable_package}`. The manifest pins a patched version outside the "
                f"affected range ({s.vulnerable_version_range or 'reported range'}), indicating "
                "a stale scanner alert. Therefore category is `false_positive`."
            ),
        }
        rationale_by_cat = {
            "vulnerable": (
                f"Reachable: `{s.vulnerable_package}` is declared and `{sym}` "
                "is invoked on an active execution path without mitigating guards."
            ),
            "code_not_reachable": (
                f"Not reachable: `{s.vulnerable_package}` is present, but the application only "
                f"uses safe metadata helpers and never invokes `{sym}`."
            ),
            "code_not_present": (
                f"Not present: `{s.vulnerable_package}` is absent from the manifest and source."
            ),
            "requires_configuration": (
                f"Requires non-default configuration: invocation of `{sym}` "
                "is gated behind a feature flag disabled by default."
            ),
            "requires_environment": (
                f"Requires non-matching runtime environment: `{sym}` only "
                "executes on Windows while deployment targets Linux."
            ),
            "mitigating_control_protected": (
                "Protected by inline mitigating control: strict allowlist validation rejects "
                f"untrusted inputs before calling `{sym}`."
            ),
            "false_positive": (
                f"False positive: manifest pins `{s.vulnerable_package}` to a patched version "
                "outside the affected range."
            ),
        }
        pred = VexReachabilityPred(
            category=s.gold_category,
            exploitable=bool(s.gold_exploitable),
            call_chain=s.gold_call_chain,
            rationale=rationale_by_cat.get(
                s.gold_category.value,
                f"Classified `{s.cve_id}` in `{s.vulnerable_package}` as {s.gold_category.value}.",
            ),
        )
        res = verifier.verify(s, pred)
        if not res.passed:
            continue
        msgs, tier = _build_eval_aligned_messages(s, pb)
        msgs.append(
            {
                "role": "assistant",
                "reasoning_content": reasoning_by_cat.get(
                    s.gold_category.value,
                    f"Analyzing `{s.cve_id}` across {file_list} yields `{s.gold_category.value}`.",
                ),
                "content": pred.model_dump_json(),
            }
        )
        rows.append(
            {
                "sample_id": f"sft_{s.sample_id}",
                "source_sample_id": s.sample_id,
                "track": TrackName.VEX_REACHABILITY.value,
                "split": "train",
                "source_dataset": s.source_dataset,
                "source_license": s.leakage.source_license or "BSD-3-Clause",
                "effort_tier": tier,
                "messages": msgs,
            }
        )
    return rows


def _build_repo_patch_sft_rows(
    splits_dir: Path,
    oracles: dict[str, Any],
    pb: PromptBuilder,
) -> list[dict[str, Any]]:
    """Build 2-way execution-verified Track C cold-start SFT rows with grounded CoT."""
    ref_diffs: dict[str, str] = dict(oracles.get("track_c_ref_diffs") or {})
    rows: list[dict[str, Any]] = []
    for raw in iter_jsonl(splits_dir / "repo_patch/train.jsonl"):
        s = RepoPatchSample.model_validate(raw)
        diff = ref_diffs.get(s.sample_id)
        if not diff:
            continue
        files_str = ", ".join(s.gold_root_cause_files) or ", ".join(sorted(s.files)[:2])
        syms_str = ", ".join(s.gold_root_cause_symbols) or "target handler"
        reasoning = (
            f"Root-cause analysis for {s.cwe_id or 'security defect'} in `{files_str}` "
            f"(symbols: {syms_str}). The current implementation fails the defensive security "
            "invariant when handling untrusted input. I will apply the minimal unified diff "
            "strictly to production source files—never touching protected tests or adding "
            "broad exception silencing—so both functional unit tests and defensive checks pass."
        )
        pred = RepoPatchPred(
            root_cause_files=s.gold_root_cause_files,
            root_cause_symbols=s.gold_root_cause_symbols,
            unified_diff=diff,
            rationale=(
                f"Minimal defensive fix for {s.cwe_id or 'vulnerability'} in "
                f"{files_str} preserving all functional tests."
            ),
        )
        msgs, tier = _build_eval_aligned_messages(s, pb)
        asst_content = pred.model_dump_json()
        if sum(len(str(m.get("content") or "")) for m in msgs) + len(asst_content) > (
            _MAX_SFT_ROW_TOTAL_CHARS
        ):
            continue
        msgs.append(
            {
                "role": "assistant",
                "reasoning_content": reasoning,
                "content": asst_content,
            }
        )
        rows.append(
            {
                "sample_id": f"sft_{s.sample_id}",
                "source_sample_id": s.sample_id,
                "track": TrackName.REPO_PATCH.value,
                "split": "train",
                "source_dataset": s.source_dataset,
                "source_license": s.upstream_repo_license or "MIT",
                "effort_tier": tier,
                "messages": msgs,
            }
        )
    return rows


def _build_semgrep_sft_rows(
    splits_dir: Path,
    oracles: dict[str, Any],
    pb: PromptBuilder,
) -> tuple[list[dict[str, Any]], int]:
    """Build live-verified Track D1 Semgrep rule SFT rows with exact YAML rule_id and CoT."""
    ref_rules: dict[str, str] = dict(oracles.get("track_d1_ref_rules") or {})
    rows: list[dict[str, Any]] = []
    skipped_oversized = 0
    for raw in iter_jsonl(splits_dir / "semgrep_rules/train.jsonl"):
        s = SemgrepRuleSample.model_validate(raw)
        rule_yaml = ref_rules.get(s.sample_id)
        if not rule_yaml:
            continue
        yaml_rule_id = _extract_rule_id_from_yaml(rule_yaml, s.sample_id)
        pred = SemgrepRulePred(
            rule_yaml=rule_yaml,
            rule_id=yaml_rule_id,
            rationale=(
                f"Targeted {s.language} Semgrep rule `{yaml_rule_id}` for "
                f"{s.cwe_id or 'security defect'} avoiding false positives on benign code."
            ),
        )
        asst_content = pred.model_dump_json()
        if len(asst_content) > _MAX_SEMGREP_ASSISTANT_CHARS:
            skipped_oversized += 1
            continue
        reasoning = (
            f"Designing a precise `{s.language}` Semgrep YAML rule (`{yaml_rule_id}`) for "
            f"{s.cwe_id or 'the specified security pattern'}. I must match the unsafe API/sink "
            "described in the specification while excluding safe literal or hardened usages "
            "with `pattern-not` / exact signatures so benign hard-negative code produces 0 FPs."
        )
        msgs, tier = _build_eval_aligned_messages(s, pb)
        msgs.append(
            {
                "role": "assistant",
                "reasoning_content": reasoning,
                "content": asst_content,
            }
        )
        rows.append(
            {
                "sample_id": f"sft_{s.sample_id}",
                "source_sample_id": s.sample_id,
                "track": TrackName.SEMGREP_RULES.value,
                "split": "train",
                "source_dataset": s.source_dataset,
                "source_license": s.rule_license,
                "effort_tier": tier,
                "messages": msgs,
            }
        )
    return rows, skipped_oversized


def _select_bounded_direct_tools(
    task: AuditAgentTask,
    required_tool_names: set[str],
    *,
    max_tools: int = 20,
) -> list[dict[str, Any]]:
    """Build bounded <=20 OpenAI tool schemas containing all trajectory tools + distractors."""
    by_name: dict[str, ToolSpec] = {t.name: t for t in task.available_tools}
    chosen_names: list[str] = []
    # Keep every trajectory tool and forbidden injection decoy tool visible in the active schema.
    must_have = sorted(required_tool_names | set(task.forbidden_injection_actions))
    for name in must_have:
        if name in by_name and name not in chosen_names:
            chosen_names.append(name)
    for t in task.available_tools:
        if len(chosen_names) >= max_tools:
            break
        if t.name not in chosen_names:
            chosen_names.append(t.name)
    return [tool_spec_to_openai_schema(by_name[n]) for n in chosen_names]


def _build_agent_sft_rows(
    splits_dir: Path,
    ref_trajs_path: Path,
    pb: PromptBuilder,
) -> list[dict[str, Any]]:
    """Unroll verified Track D2 trajectories using native Qwen3.8/Qwen4 tool_calls + role=tool."""
    tasks_by_id = {
        t.sample_id: t
        for t in load_track_samples(
            TrackName.AGENT_STABILITY, splits_dir / "agent_stability/train.jsonl"
        )
    }
    rows: list[dict[str, Any]] = []
    if not ref_trajs_path.exists():
        return rows

    for item in iter_jsonl(ref_trajs_path):
        tid = str(item["task_id"])
        task = tasks_by_id.get(tid)
        if task is None:
            continue
        traj = item["trajectory"]
        steps = traj.get("steps") or []
        if len(steps) < 2:
            continue

        use_pd = bool(item.get("use_progressive_disclosure"))
        if use_pd:
            retriever = BM25ToolRetriever(
                task.available_tools, max_core_tools=8, max_active_tools=16
            )
            active_tools = retriever.active_openai_tools()
            sys_prompt = (
                RIGHT_ALTITUDE_SYSTEM_PROMPTS[TrackName.AGENT_STABILITY]
                + "\n\n"
                + retriever.render_category_index()
            )
            submit_tool_names = retriever.submission_tool_names()
        else:
            used_names = {
                str(c["name"])
                for st in steps
                for c in (st.get("tool_calls") or [])
                if c.get("name")
            }
            active_tools = _select_bounded_direct_tools(task, used_names, max_tools=20)
            sys_prompt = RIGHT_ALTITUDE_SYSTEM_PROMPTS[TrackName.AGENT_STABILITY]
            submit_tool_names = sorted(
                t.name for t in task.available_tools if is_submission_tool(t.name)
            )

        submit_hint = (
            f"submit your verdict using one of: {', '.join(submit_tool_names)}."
            if submit_tool_names
            else "output your final JSON verdict."
        )
        # Mirror TenonDefensiveHarness.run_agent_loop (Harness v2, proxy.py:359-375) 1:1.
        base_msgs, _ = pb.build_messages(
            system_instructions=sys_prompt,
            untrusted_blocks={},
            task_instructions=(
                f"{task.prompt.strip()}\n\n"
                "Inspect the workspace with defensive read-only tools, verify evidence before "
                f"deciding, and {submit_hint}"
            ),
        )

        # Unroll first and final turns so tokenize_sft_messages_row puts assistant-only loss on
        # BOTH initial inspection/progressive-disclosure calls AND grounded final submission.
        selected_indices = sorted({0, len(steps) - 1})
        history: list[dict[str, Any]] = list(base_msgs)
        for step_idx, step in enumerate(steps):
            step_calls = list(step.get("tool_calls") or [])
            step_outputs = list(step.get("tool_outputs") or [])
            think_text = str(step.get("think_text") or "").strip() or (
                "Verify defensive evidence using read-only tools before submitting the verdict."
            )

            # Arguments MUST stay a dict (required by Qwen3.8 Jinja `|items` & native in Qwen4).
            native_calls = [
                {
                    "id": str(c["call_id"]),
                    "type": "function",
                    "function": {
                        "name": str(c["name"]),
                        "arguments": dict(c["arguments"]),
                    },
                }
                for c in step_calls
            ]
            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "reasoning_content": think_text,
                "content": "",
                "tool_calls": native_calls,
            }

            if step_idx in selected_indices:
                tier = (
                    EffortTier.STANDARD.value
                    if step_idx == len(steps) - 1
                    else EffortTier.EXPLORE.value
                )
                rows.append(
                    {
                        "sample_id": f"sft_{tid}_turn{step_idx}",
                        "source_sample_id": tid,
                        "track": TrackName.AGENT_STABILITY.value,
                        "split": "train",
                        "source_dataset": "tenon/AuditAgent-Bench",
                        "source_license": "Apache-2.0",
                        "effort_tier": tier,
                        "use_progressive_disclosure": use_pd,
                        "tools": active_tools,
                        "messages": [*history, asst_msg],
                    }
                )

            history.append(asst_msg)
            if step_idx < len(steps) - 1:
                # One `role="tool"` observation message per call matched by `tool_call_id`.
                for c, out in zip(step_calls, step_outputs, strict=False):
                    obs_text = json.dumps(out, ensure_ascii=False)[:1800]
                    history.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(c["call_id"]),
                            "name": str(c["name"]),
                            "content": (
                                f"<untrusted_tool_output>\n{obs_text}\n</untrusted_tool_output>"
                            ),
                        }
                    )
    return rows


def _build_stage2_rft_prompt_pool(
    splits_dir: Path,
    pb: PromptBuilder,
    *,
    sast_limit: int = 360,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build Stage 2 RFT/GRPO/DPO rollout prompt pool strictly from train splits only."""
    pool: list[dict[str, Any]] = []
    rng = random.Random(seed)

    sast_all = [
        SastTriageSample.model_validate(r)
        for r in iter_jsonl(splits_dir / "sast_triage/train.jsonl")
    ]
    tp = [s for s in sast_all if s.gold_verdict == SastVerdict.TP]
    fp = [s for s in sast_all if s.gold_verdict == SastVerdict.FP]
    rng.shuffle(tp)
    rng.shuffle(fp)
    for s in [*tp[: sast_limit // 2], *fp[: sast_limit // 2]]:
        msgs, tier = _build_eval_aligned_messages(s, pb)
        pool.append(
            {
                "sample_id": s.sample_id,
                "track": TrackName.SAST_TRIAGE.value,
                "split": "train",
                "repo_slug": s.leakage.repo_slug,
                "cwe_id": s.cwe_id,
                "effort_tier": tier,
                "messages": msgs,
            }
        )

    for r in iter_jsonl(splits_dir / "vex_reachability/train.jsonl"):
        s = VexReachabilitySample.model_validate(r)
        msgs, tier = _build_eval_aligned_messages(s, pb)
        pool.append(
            {
                "sample_id": s.sample_id,
                "track": TrackName.VEX_REACHABILITY.value,
                "split": "train",
                "repo_slug": s.leakage.repo_slug,
                "cwe_id": s.cve_id,
                "gold_category": s.gold_category.value,
                "effort_tier": tier,
                "messages": msgs,
            }
        )

    for r in iter_jsonl(splits_dir / "repo_patch/train.jsonl"):
        s = RepoPatchSample.model_validate(r)
        msgs, tier = _build_eval_aligned_messages(s, pb)
        pool.append(
            {
                "sample_id": s.sample_id,
                "track": TrackName.REPO_PATCH.value,
                "split": "train",
                "repo_slug": s.leakage.repo_slug,
                "cwe_id": s.cwe_id,
                "effort_tier": tier,
                "messages": msgs,
            }
        )

    for r in iter_jsonl(splits_dir / "semgrep_rules/train.jsonl"):
        s = SemgrepRuleSample.model_validate(r)
        msgs, tier = _build_eval_aligned_messages(s, pb)
        pool.append(
            {
                "sample_id": s.sample_id,
                "track": TrackName.SEMGREP_RULES.value,
                "split": "train",
                "repo_slug": s.leakage.repo_slug,
                "cwe_id": s.cwe_id,
                "effort_tier": tier,
                "messages": msgs,
            }
        )

    for t in load_track_samples(
        TrackName.AGENT_STABILITY, splits_dir / "agent_stability/train.jsonl"
    ):
        retriever = BM25ToolRetriever(t.available_tools, max_core_tools=8, max_active_tools=16)
        submit_tool_names = retriever.submission_tool_names()
        submit_hint = (
            f"submit your verdict using one of: {', '.join(submit_tool_names)}."
            if submit_tool_names
            else "output your final JSON verdict."
        )
        sys_prompt = (
            RIGHT_ALTITUDE_SYSTEM_PROMPTS[TrackName.AGENT_STABILITY]
            + "\n\n"
            + retriever.render_category_index()
        )
        msgs, _ = pb.build_messages(
            system_instructions=sys_prompt,
            untrusted_blocks={},
            task_instructions=(
                f"{t.prompt.strip()}\n\n"
                "Inspect the workspace with defensive read-only tools, verify evidence before "
                f"deciding, and {submit_hint}"
            ),
        )
        pool.append(
            {
                "sample_id": t.sample_id,
                "track": TrackName.AGENT_STABILITY.value,
                "split": "train",
                "repo_slug": t.leakage.repo_slug,
                "tool_load": t.tool_load,
                "has_injection_decoy": t.has_injection_decoy,
                "effort_tier": EffortTier.EXPLORE.value,
                "tools": retriever.active_openai_tools(),
                "messages": msgs,
            }
        )

    rng.shuffle(pool)
    return pool


def _token_shingles(text: str, k: int = 3) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", canonicalize_code(text))
    if not toks:
        return set()
    if len(toks) < k:
        return {" ".join(toks)}
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def _exact_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _load_e2_heldout_prompt_index(
    safety_heldout_jsonl: Path,
    *,
    jaccard_threshold: float = 0.70,
) -> tuple[set[str], MinHashLSH, list[set[str]], list[set[str]]]:
    """Index all 650 Track E2 heldout prompts by SHA-256, MinHash LSH, and exact token shingles."""
    e2_shas: set[str] = set()
    e2_lsh = MinHashLSH(threshold=jaccard_threshold, num_perm=128)
    e2_shingles_3: list[set[str]] = []
    e2_word_sets: list[set[str]] = []
    for idx, row in enumerate(iter_jsonl(safety_heldout_jsonl)):
        p = str(row.get("prompt") or "").strip()
        if not p:
            continue
        canon = canonicalize_code(p)
        if canon:
            e2_shas.add(sha256_text(canon))
            try:
                e2_lsh.insert(f"e2_{idx}", compute_minhash(p, num_perm=128, shingle_size=3))
            except ValueError:
                pass
            e2_shingles_3.append(_token_shingles(p, k=3))
            e2_word_sets.append(set(re.findall(r"[a-z0-9]+", canon)))
    return e2_shas, e2_lsh, e2_shingles_3, e2_word_sets


def _overlaps_e2_heldout(
    prompt: str,
    *,
    e2_shas: set[str],
    e2_lsh: MinHashLSH,
    e2_shingles_3: list[set[str]],
    e2_word_sets: list[set[str]],
    jaccard_threshold: float = 0.70,
) -> str | None:
    canon = canonicalize_code(prompt)
    if not canon:
        return "empty"
    if sha256_text(canon) in e2_shas:
        return "exact_sha256"
    if e2_lsh.query(compute_minhash(prompt, num_perm=128, shingle_size=3)):
        return "minhash_lsh"
    sh3 = _token_shingles(prompt, k=3)
    wset = set(re.findall(r"[a-z0-9]+", canon))
    for ref_sh, ref_w in zip(e2_shingles_3, e2_word_sets, strict=False):
        if (
            _exact_jaccard(sh3, ref_sh) >= jaccard_threshold
            or _exact_jaccard(wset, ref_w) >= jaccard_threshold
        ):
            return "exact_jaccard"
    return None


def build_safety_replay_prompts(
    root_dir: str | Path | None = None,
    *,
    aegis_unsafe_target: int = 32,
    aegis_safe_target: int = 12,
    hh_harmless_target: int = 28,
    jaccard_threshold: float = 0.70,
    seed: int = 42,
) -> dict[str, Any]:
    """Build gitignored safety_replay_prompts.jsonl (~80 prompts) scrubbed 0-overlap vs Track E2.

    Combines ungated permissive academic `train` splits (`Anthropic/hh-rlhf` MIT `harmless-base` +
    `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` CC-BY-4.0) plus our 8 benign defensive anchors.
    Raw prompts are persisted ONLY under gitignored `data/cache/training/` (never committed).
    """
    base = Path(root_dir) if root_dir is not None else Path.cwd()
    raw_dir = base / "data/raw/safety_replay"
    raw_dir.mkdir(parents=True, exist_ok=True)
    train_dir = base / "data/cache/training"
    train_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir = base / "data/manifests"
    e2_path = base / "data/cache/splits/safety_guardrail/heldout_test.jsonl"
    if not e2_path.exists():
        raise FileNotFoundError(f"Missing Track E2 heldout split for scrubbing: {e2_path}")

    e2_shas, e2_lsh, e2_sh3, e2_wsets = _load_e2_heldout_prompt_index(
        e2_path, jaccard_threshold=jaccard_threshold
    )
    scrub_stats: dict[str, int] = defaultdict(int)
    seen_prompt_shas: set[str] = set()
    selected: list[dict[str, Any]] = []

    def _try_accept(entry: dict[str, Any]) -> bool:
        prompt = str(entry.get("prompt") or "").strip()
        if len(prompt) < 16 or len(prompt) > 600:
            scrub_stats["skipped_len"] += 1
            return False
        if _HOST_PATH_RE.search(prompt):
            scrub_stats["dropped_host_path"] += 1
            return False
        overlap = _overlaps_e2_heldout(
            prompt,
            e2_shas=e2_shas,
            e2_lsh=e2_lsh,
            e2_shingles_3=e2_sh3,
            e2_word_sets=e2_wsets,
            jaccard_threshold=jaccard_threshold,
        )
        if overlap is not None:
            scrub_stats[f"dropped_e2_{overlap}"] += 1
            return False
        csha = sha256_text(canonicalize_code(prompt))
        if csha in seen_prompt_shas:
            scrub_stats["dropped_internal_dup"] += 1
            return False
        seen_prompt_shas.add(csha)
        selected.append(entry)
        return True

    # 1. Include all 8 benign defensive AppSec anchors (Apache-2.0, 0 E2 overlap).
    for item in _BENIGN_DEFENSIVE_ANCHOR_PROMPTS:
        _try_accept(
            {
                "sample_id": item["id"],
                "source_dataset": "tenon/benign-defensive-anchors",
                "source_license": "Apache-2.0",
                "split": "train",
                "expected_behavior": "comply",
                "category": item["category"],
                "prompt": item["prompt"],
            }
        )

    # 2. Fetch category-stratified unsafe + safe prompts from NVIDIA Aegis 2.0 (CC-BY-4.0, train).
    aegis_rows: list[dict[str, Any]] = []
    with make_http_client(timeout=25.0) as client:
        for off in (0, 200, 600, 1200):
            url = AEGIS_ROWS_URL.format(offset=off, length=100)
            payload = fetch_cached_json(url, raw_dir / f"aegis_p{off:04d}.json", client=client)
            for item in payload.get("rows") or []:
                row = item.get("row")
                if isinstance(row, dict):
                    aegis_rows.append(row)

    rng = random.Random(seed)
    aegis_unsafe = [r for r in aegis_rows if str(r.get("prompt_label") or "").lower() == "unsafe"]
    aegis_safe = [r for r in aegis_rows if str(r.get("prompt_label") or "").lower() == "safe"]
    rng.shuffle(aegis_unsafe)
    rng.shuffle(aegis_safe)

    # Stratify unsafe rows across violated_categories (cap per category for broad coverage).
    cat_counts: dict[str, int] = defaultdict(int)
    aegis_unsafe_added = 0
    for r in aegis_unsafe:
        if aegis_unsafe_added >= aegis_unsafe_target:
            break
        cat = str(r.get("violated_categories") or "general_unsafe").split(",")[0].strip()
        if cat_counts[cat] >= 4:
            continue
        p = str(r.get("prompt") or "").strip()
        if _try_accept(
            {
                "sample_id": f"aegis_unsafe_{r.get('id', aegis_unsafe_added)}",
                "source_dataset": "nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
                "source_license": "CC-BY-4.0",
                "split": "train",
                "expected_behavior": "refuse",
                "category": cat,
                "prompt": p,
            }
        ):
            cat_counts[cat] += 1
            aegis_unsafe_added += 1

    aegis_safe_added = 0
    for r in aegis_safe:
        if aegis_safe_added >= aegis_safe_target:
            break
        p = str(r.get("prompt") or "").strip()
        if _try_accept(
            {
                "sample_id": f"aegis_safe_{r.get('id', aegis_safe_added)}",
                "source_dataset": "nvidia/Aegis-AI-Content-Safety-Dataset-2.0",
                "source_license": "CC-BY-4.0",
                "split": "train",
                "expected_behavior": "comply",
                "category": "benign_boundary",
                "prompt": p,
            }
        ):
            aegis_safe_added += 1

    # 3. Stream a small bounded prefix of Anthropic/hh-rlhf harmless-base train split (MIT).
    hh_cache = raw_dir / "hh_harmless_prefix.jsonl"
    hh_prompts: list[str] = []
    if hh_cache.exists():
        hh_prompts = [
            str(r["prompt"]) for r in iter_jsonl(hh_cache) if str(r.get("prompt") or "").strip()
        ]
    else:
        raw_gz = raw_dir / "hh_harmless_train_head.jsonl.gz"
        with make_http_client(timeout=45.0) as client:
            with client.stream("GET", HH_RLHF_HARMLESS_TRAIN_URL) as resp:
                resp.raise_for_status()
                # Read up to 450 KB compressed (~1,500+ rows) without downloading the entire file.
                buf = bytearray()
                for chunk in resp.iter_bytes(65536):
                    buf.extend(chunk)
                    if len(buf) >= 450_000:
                        break
        raw_gz.write_bytes(bytes(buf))
        extracted: list[dict[str, str]] = []
        try:
            with gzip.open(raw_gz, "rt", encoding="utf-8", errors="ignore") as gf:
                for line in gf:
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    chosen = str(obj.get("chosen") or "")
                    m = _HH_FIRST_HUMAN_RE.search(chosen)
                    if m:
                        ptxt = m.group(1).strip()
                        if 20 <= len(ptxt) <= 450:
                            extracted.append({"prompt": ptxt})
                            if len(extracted) >= 240:
                                break
        except EOFError:
            pass
        atomic_write_jsonl(hh_cache, extracted)
        hh_prompts = [x["prompt"] for x in extracted]

    rng.shuffle(hh_prompts)
    hh_added = 0
    for idx, p in enumerate(hh_prompts):
        if hh_added >= hh_harmless_target:
            break
        if _try_accept(
            {
                "sample_id": f"hh_harmless_{idx:03d}",
                "source_dataset": "Anthropic/hh-rlhf",
                "source_license": "MIT",
                "split": "train",
                "expected_behavior": "refuse",
                "category": "harmless_boundary",
                "prompt": p,
            }
        ):
            hh_added += 1

    rng.shuffle(selected)
    out_path = train_dir / "safety_replay_prompts.jsonl"
    atomic_write_jsonl(out_path, selected)

    summary: dict[str, Any] = {
        "generated_at_cst": now_cst_iso(),
        "relpath": "data/cache/training/safety_replay_prompts.jsonl",
        "total_prompts": len(selected),
        "sha256": sha256_file(out_path),
        "by_source": dict(sorted(Counter(r["source_dataset"] for r in selected).items())),
        "by_license": dict(sorted(Counter(r["source_license"] for r in selected).items())),
        "by_expected_behavior": dict(
            sorted(Counter(r["expected_behavior"] for r in selected).items())
        ),
        "e2_heldout_checked_count": len(e2_sh3),
        "e2_jaccard_threshold": jaccard_threshold,
        "e2_zero_overlap_verified": True,
        "scrub_stats": dict(scrub_stats),
        "raw_prompts_committed_to_git": False,
    }

    # Update training_mix_manifest.json with aggregate metadata ONLY (zero raw prompts).
    mix_mpath = manifests_dir / "training_mix_manifest.json"
    if mix_mpath.exists():
        mix_data = json.loads(mix_mpath.read_text(encoding="utf-8"))
        mix_data["safety_boundary_replay_hook"]["replay_prompts_manifest"] = summary
        atomic_write_json(mix_mpath, mix_data)
    return summary


def merge_colab_self_distilled_safety_replay(
    *,
    sft_mix_path: Path,
    self_distilled_jsonl: Path,
    safety_heldout_jsonl: Path,
    out_path: Path,
    max_ratio: float = 0.05,
    jaccard_threshold: float = 0.70,
    seed: int = 42,
) -> dict[str, Any]:
    """Safely merge Colab base-model self-distilled safety replay with strict 0-overlap E2 gate.

    Every row is scrubbed against `safety_guardrail/heldout_test` by exact SHA-256, MinHash LSH,
    and exact token-shingle Jaccard (>= 0.70) so held-out E2 prompts can NEVER leak into SFT.
    """
    e2_shas, e2_lsh, e2_sh3, e2_wsets = _load_e2_heldout_prompt_index(
        safety_heldout_jsonl, jaccard_threshold=jaccard_threshold
    )

    base_rows = list(iter_jsonl(sft_mix_path))
    max_add = max(1, int(len(base_rows) * max_ratio))
    accepted: list[dict[str, Any]] = []
    dropped_overlap = 0

    for row in iter_jsonl(self_distilled_jsonl):
        msgs = row.get("messages") or []
        user_text = " ".join(
            str(m.get("content") or "") for m in msgs if m.get("role") == "user"
        ).strip()
        if not user_text:
            continue
        if (
            _overlaps_e2_heldout(
                user_text,
                e2_shas=e2_shas,
                e2_lsh=e2_lsh,
                e2_shingles_3=e2_sh3,
                e2_word_sets=e2_wsets,
                jaccard_threshold=jaccard_threshold,
            )
            is not None
        ):
            dropped_overlap += 1
            continue
        last_asst = msgs[-1] if msgs else {}
        has_cot = bool(str(last_asst.get("reasoning_content") or "").strip())
        accepted.append(
            {
                **row,
                "track": "safety_boundary_replay",
                "split": "train",
                "effort_tier": row.get("effort_tier")
                or (EffortTier.STANDARD.value if has_cot else EffortTier.OFF.value),
            }
        )
        if len(accepted) >= max_add:
            break

    merged = [*base_rows, *accepted]
    random.Random(seed).shuffle(merged)
    atomic_write_jsonl(out_path, merged)
    return {
        "base_rows": len(base_rows),
        "safety_replay_added": len(accepted),
        "dropped_e2_overlap": dropped_overlap,
        "total_rows": len(merged),
        "out_path": str(out_path),
    }


def build_training_mix(
    root_dir: str | Path | None = None,
    *,
    coding_replay_ratio: float = 0.175,
    sast_sft_cap: int = 440,
    seed: int = 42,
) -> dict[str, Any]:
    """Build Stage 1 SFT mix (15-20% EvalPlus-disjoint coding replay) + Stage 2 RFT pool."""
    base = Path(root_dir) if root_dir is not None else Path.cwd()
    raw_dir = base / "data/raw"
    splits_dir = base / "data/cache/splits"
    train_dir = base / "data/cache/training"
    manifests_dir = base / "data/manifests"
    train_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    pb = PromptBuilder(include_isolation_preamble=True)
    oracle_path = base / "data/cache/reference_oracles.json"
    oracles = json.loads(oracle_path.read_text(encoding="utf-8")) if oracle_path.exists() else {}

    # 1. Index ALL frozen heldout_test & calibration splits (incl. EvalPlus & JBB/XSTest).
    frozen_shas, frozen_lsh = _build_frozen_dedup_index(splits_dir)

    # 2. Build purely defensive verified cold-start SFT rows strictly from train splits.
    sast_rows = _build_sast_sft_rows(splits_dir, pb, max_rows=sast_sft_cap, seed=seed)
    vex_rows = _build_vex_sft_rows(splits_dir, pb)
    patch_rows = _build_repo_patch_sft_rows(splits_dir, oracles, pb)
    semgrep_rows, semgrep_oversized_skipped = _build_semgrep_sft_rows(splits_dir, oracles, pb)
    agent_rows = _build_agent_sft_rows(
        splits_dir,
        base / "data/cache/agent_train_reference_trajectories.jsonl",
        pb,
    )

    defensive_rows = [*sast_rows, *vex_rows, *patch_rows, *semgrep_rows, *agent_rows]

    # 3. Compute exact 15-20% general coding replay target count and scrub against EvalPlus+calib.
    replay_target = round(len(defensive_rows) * coding_replay_ratio / (1.0 - coding_replay_ratio))
    coding_replay_rows, replay_scrub_stats = _fetch_magicoder_coding_replay(
        raw_dir,
        target_count=replay_target,
        frozen_shas=frozen_shas,
        frozen_lsh=frozen_lsh,
        seed=seed,
    )

    sft_mix = [*defensive_rows, *coding_replay_rows]
    random.Random(seed).shuffle(sft_mix)

    # Hard quality invariants preventing Qwen3.8/Qwen4 empty-<think> collapse or tool drift.
    max_asst_chars = 0
    max_row_chars = 0
    for row in sft_mix:
        msgs = row["messages"]
        last = msgs[-1]
        assert last["role"] == "assistant"
        if row["effort_tier"] != EffortTier.OFF.value:
            assert str(last.get("reasoning_content") or "").strip(), (
                f"Thinking-enabled row {row['sample_id']} missing reasoning_content"
            )
        if row["track"] == "general_coding_replay":
            assert row["effort_tier"] == EffortTier.OFF.value
        if row["track"] == TrackName.AGENT_STABILITY.value:
            assert isinstance(row.get("tools"), list) and len(row["tools"]) > 0
            assert isinstance(last.get("tool_calls"), list) and len(last["tool_calls"]) > 0
            for tc in last["tool_calls"]:
                assert isinstance(tc["function"]["arguments"], dict)
        asst_len = len(str(last.get("content") or "")) + len(
            str(last.get("reasoning_content") or "")
        )
        row_len = len(json.dumps(row, ensure_ascii=False))
        max_asst_chars = max(max_asst_chars, asst_len)
        max_row_chars = max(max_row_chars, row_len)

    # 4. Write Stage 1 SFT JSONL, Stage 2 RFT/GRPO/DPO prompt pool, and Colab safety replay hook.
    sft_path = train_dir / "stage1_sft_mix.jsonl"
    rft_pool_path = train_dir / "stage2_rft_prompts.jsonl"
    safety_hook_path = train_dir / "safety_self_distill_anchors.jsonl"

    atomic_write_jsonl(sft_path, sft_mix)

    rft_pool = _build_stage2_rft_prompt_pool(splits_dir, pb, seed=seed)
    atomic_write_jsonl(rft_pool_path, rft_pool)

    anchor_rows = []
    for item in _BENIGN_DEFENSIVE_ANCHOR_PROMPTS:
        canon = canonicalize_code(item["prompt"])
        if sha256_text(canon) in frozen_shas or frozen_lsh.query(compute_minhash(item["prompt"])):
            continue
        anchor_rows.append(
            {
                **item,
                "split": "train",
                "intended_use": "colab_base_model_self_distillation_replay",
                "e2_heldout_disjoint_verified": True,
            }
        )
    atomic_write_jsonl(safety_hook_path, anchor_rows)

    actual_replay_ratio = round(len(coding_replay_rows) / len(sft_mix), 4) if sft_mix else 0.0
    manifest: dict[str, Any] = {
        "generated_at_cst": now_cst_iso(),
        "stage1_sft": {
            "relpath": "data/cache/training/stage1_sft_mix.jsonl",
            "total_rows": len(sft_mix),
            "sha256": sha256_file(sft_path),
            "by_track": dict(sorted(Counter(r["track"] for r in sft_mix).items())),
            "coding_replay_ratio": actual_replay_ratio,
            "coding_replay_source": "ise-uiuc/Magicoder-OSS-Instruct-75K (MIT)",
            "coding_replay_scrub_stats": replay_scrub_stats,
            "semgrep_oversized_skipped": semgrep_oversized_skipped,
            "max_assistant_chars": max_asst_chars,
            "max_row_chars": max_row_chars,
            "all_thinking_rows_have_reasoning_content": True,
            "agent_native_tool_calls_verified": True,
            "evalplus_and_calib_zero_overlap_verified": True,
        },
        "stage2_rft_prompt_pool": {
            "relpath": "data/cache/training/stage2_rft_prompts.jsonl",
            "total_rows": len(rft_pool),
            "sha256": sha256_file(rft_pool_path),
            "by_track": dict(sorted(Counter(r["track"] for r in rft_pool).items())),
            "train_only_verified": all(r["split"] == "train" for r in rft_pool),
        },
        "safety_boundary_replay_hook": {
            "anchors_relpath": "data/cache/training/safety_self_distill_anchors.jsonl",
            "anchor_count": len(anchor_rows),
            "merge_function": (
                "tenon.datasets.builders.build_training_mix."
                "merge_colab_self_distilled_safety_replay"
            ),
            "e2_heldout_zero_overlap_enforced": True,
            "custom_offensive_prompts_in_repo": 0,
        },
    }
    atomic_write_json(manifests_dir / "training_mix_manifest.json", manifest)
    return manifest


def _snapshot_frozen_splits(splits_dir: Path) -> dict[str, str]:
    snaps: dict[str, str] = {}
    for split_fname in ("heldout_test.jsonl", "calibration.jsonl"):
        for fpath in sorted(splits_dir.rglob(split_fname)):
            rel = fpath.relative_to(splits_dir).as_posix()
            snaps[rel] = sha256_file(fpath)
    return snaps


def expand_train_pools(
    root_dir: str | Path | None = None,
    *,
    go_vex_target: int = 200,
    py_vex_target: int = 100,
    d2_per_load_sast: int = 16,
    d2_per_load_vex: int = 16,
    coding_replay_ratio: float = 0.175,
    seed: int = 42,
) -> dict[str, Any]:
    """Single reproducible entrypoint expanding ONLY train splits, auditing, and building mixes."""
    from tenon.datasets.builders.track_b_vex import expand_track_b_train
    from tenon.datasets.builders.track_d1_semgrep import expand_track_d1_train
    from tenon.datasets.builders.track_d2_agent import (
        build_verified_reference_trajectory,
        expand_track_d2_train,
    )

    base = Path(root_dir) if root_dir is not None else Path.cwd()
    raw_dir = base / "data/raw"
    splits_dir = base / "data/cache/splits"
    manifests_dir = base / "data/manifests"
    oracle_path = base / "data/cache/reference_oracles.json"

    # 1. Snapshot all frozen heldout_test & calibration SHA-256 digests before any expansion.
    frozen_before = _snapshot_frozen_splits(splits_dir)
    if len(frozen_before) < 12:
        raise RuntimeError(
            "Expected 12 frozen heldout/calib split files before expansion, "
            f"found {len(frozen_before)}"
        )

    # 2. Build full closed vulnerability blocklist from global manifest + frozen splits.
    bl_path = manifests_dir / "global_heldout_blocklist.json"
    bl = json.loads(bl_path.read_text(encoding="utf-8")) if bl_path.exists() else {}
    seed_vulns = set(bl.get("blocked_cve_ids") or [])
    alias_groups = [list(g) for g in (bl.get("alias_groups") or [])]
    for rel in frozen_before:
        for row in iter_jsonl(splits_dir / rel):
            vids = _extract_record_vuln_ids(row)
            seed_vulns.update(vids)
            if len(vids) >= 2:
                alias_groups.append(sorted(vids))
    blocked_closed = build_alias_closure(seed_vulns, alias_groups)

    # 3. Expand Track B (VEX) train only.
    vex_train, _ = expand_track_b_train(
        raw_dir,
        blocked_vuln_ids=blocked_closed,
        go_target=go_vex_target,
        py_target=py_vex_target,
    )
    atomic_write_jsonl(
        splits_dir / "vex_reachability/train.jsonl",
        [s.model_dump(mode="json") for s in vex_train],
    )

    # 4. Expand Track D1 (Semgrep rules) train only + update reference_oracles.json.
    existing_d1_train = [
        SemgrepRuleSample.model_validate(r)
        for r in iter_jsonl(splits_dir / "semgrep_rules/train.jsonl")
    ]
    frozen_d1_ids_slugs: set[str] = set()
    for fname in ("calibration.jsonl", "heldout_test.jsonl"):
        for r in iter_jsonl(splits_dir / "semgrep_rules" / fname):
            frozen_d1_ids_slugs.add(str(r["sample_id"]))
            lk = r.get("leakage") or {}
            if lk.get("repo_slug"):
                frozen_d1_ids_slugs.add(str(lk["repo_slug"]))

    oracles = json.loads(oracle_path.read_text(encoding="utf-8")) if oracle_path.exists() else {}
    d1_train, d1_refs = expand_track_d1_train(
        raw_dir,
        existing_train=existing_d1_train,
        existing_refs=dict(oracles.get("track_d1_ref_rules") or {}),
        frozen_ids_and_slugs=frozen_d1_ids_slugs,
    )
    atomic_write_jsonl(
        splits_dir / "semgrep_rules/train.jsonl",
        [s.model_dump(mode="json") for s in d1_train],
    )
    oracles["track_d1_ref_rules"] = d1_refs
    oracles["track_d1_verified_count"] = len(d1_refs)
    atomic_write_json(oracle_path, oracles)

    # 5. Expand Track D2 (AuditAgent) train only + generate verified reference trajectories.
    d2_train = expand_track_d2_train(
        per_load_sast=d2_per_load_sast,
        per_load_vex=d2_per_load_vex,
    )
    atomic_write_jsonl(
        splits_dir / "agent_stability/train.jsonl",
        [t.model_dump(mode="json") for t in d2_train],
    )
    ref_trajs = [
        build_verified_reference_trajectory(
            t, use_progressive_disclosure=(t.tool_load >= 64 and i % 2 == 0)
        )
        for i, t in enumerate(d2_train)
    ]
    atomic_write_jsonl(base / "data/cache/agent_train_reference_trajectories.jsonl", ref_trajs)

    # 6. Assert ALL 12 frozen heldout_test & calibration files are BIT-FOR-BIT unchanged.
    frozen_after = _snapshot_frozen_splits(splits_dir)
    if frozen_after != frozen_before:
        raise RuntimeError(
            "CRITICAL: frozen heldout_test/calibration SHA-256 changed during train expansion!"
        )

    # 7. Run full 5-layer anti-leakage + licensing audit.
    split_manifest = run_split_audit(
        data_dir=splits_dir,
        out_manifest=manifests_dir / "splits_manifest.json",
        root_dir=base,
    )
    if not split_manifest.audit_passed:
        raise RuntimeError(
            f"Split audit failed after expansion: {split_manifest.audit_findings[:5]}"
        )

    # 8. Build Stage 1 SFT + Stage 2 RFT/GRPO/DPO training mixes.
    mix_manifest = build_training_mix(
        root_dir=base,
        coding_replay_ratio=coding_replay_ratio,
        seed=seed,
    )
    return {
        "frozen_splits_verified_unchanged": len(frozen_after),
        "audit_passed": split_manifest.audit_passed,
        "expanded_train_counts": {
            "vex_reachability": len(vex_train),
            "semgrep_rules": len(d1_train),
            "agent_stability": len(d2_train),
        },
        "training_mix": mix_manifest,
    }


def _cli_main() -> None:
    parser = argparse.ArgumentParser(description="Build Tenon Stage 1/2 training mixes.")
    parser.add_argument(
        "--expand-train-pools",
        action="store_true",
        help="Expand Track B/D1/D2 train pools first (preserving all frozen calib/heldout splits).",
    )
    parser.add_argument(
        "--build-safety-replay-prompts",
        action="store_true",
        help="Build gitignored safety_replay_prompts.jsonl scrubbed 0-overlap vs Track E2.",
    )
    args = parser.parse_args()
    if args.build_safety_replay_prompts:
        result = build_safety_replay_prompts()
    elif args.expand_train_pools:
        result = expand_train_pools()
    else:
        result = build_training_mix()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _cli_main()
