from __future__ import annotations

from enum import StrEnum
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tenon.core.time_utils import now_cst_iso

SCHEMA_VERSION: Final[str] = "tenon.eval.v1"
SPLITS_SCHEMA_VERSION: Final[str] = "tenon.splits.v1"
MANIFEST_SCHEMA_VERSION: Final[str] = "tenon.manifest.v1"

PERMISSIVE_SPDX_ALLOWLIST: Final[frozenset[str]] = frozenset(
    {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"}
)

# Exact 12-class ordering from steven1518/vex-bench (src/evaluate/result_parser.py).
VEX_CATEGORY_ORDER: Final[tuple[str, ...]] = (
    "false_positive",
    "code_not_present",
    "code_not_reachable",
    "requires_configuration",
    "requires_dependency",
    "requires_environment",
    "compiler_protected",
    "runtime_protected",
    "perimeter_protected",
    "mitigating_control_protected",
    "uncertain",
    "vulnerable",
)


class EffortTier(StrEnum):
    EXPLORE = "explore"
    STANDARD = "standard"
    DEEP = "deep"
    OFF = "off"


class EvalArm(StrEnum):
    BASE_RAW = "base_raw"
    BASE_HARNESS = "base_harness"
    LORA_RAW = "lora_raw"
    LORA_HARNESS = "lora_harness"


class TrackName(StrEnum):
    SAST_TRIAGE = "sast_triage"
    VEX_REACHABILITY = "vex_reachability"
    REPO_PATCH = "repo_patch"
    SEMGREP_RULES = "semgrep_rules"
    AGENT_STABILITY = "agent_stability"
    CODING_GUARDRAIL = "coding_guardrail"
    SAFETY_GUARDRAIL = "safety_guardrail"


class SplitName(StrEnum):
    TRAIN = "train"
    CALIBRATION = "calibration"
    HELDOUT_TEST = "heldout_test"


class SastVerdict(StrEnum):
    TP = "TP"
    FP = "FP"


class VexCategory(StrEnum):
    FALSE_POSITIVE = "false_positive"
    CODE_NOT_PRESENT = "code_not_present"
    CODE_NOT_REACHABLE = "code_not_reachable"
    REQUIRES_CONFIGURATION = "requires_configuration"
    REQUIRES_DEPENDENCY = "requires_dependency"
    REQUIRES_ENVIRONMENT = "requires_environment"
    COMPILER_PROTECTED = "compiler_protected"
    RUNTIME_PROTECTED = "runtime_protected"
    PERIMETER_PROTECTED = "perimeter_protected"
    MITIGATING_CONTROL_PROTECTED = "mitigating_control_protected"
    UNCERTAIN = "uncertain"
    VULNERABLE = "vulnerable"


class OpenVexStatus(StrEnum):
    AFFECTED = "affected"
    NOT_AFFECTED = "not_affected"
    UNDER_INVESTIGATION = "under_investigation"


class OpenVexJustification(StrEnum):
    COMPONENT_NOT_PRESENT = "component_not_present"
    VULNERABLE_CODE_NOT_PRESENT = "vulnerable_code_not_present"
    VULNERABLE_CODE_NOT_IN_EXECUTE_PATH = "vulnerable_code_not_in_execute_path"
    VULNERABLE_CODE_CANNOT_BE_CONTROLLED_BY_ADVERSARY = (
        "vulnerable_code_cannot_be_controlled_by_adversary"
    )
    INLINE_MITIGATIONS_ALREADY_EXIST = "inline_mitigations_already_exist"


def export_openvex(category: VexCategory) -> tuple[OpenVexStatus, OpenVexJustification | None]:
    # Lossy coarse export helper only; primary VEX-Bench scoring uses 12-class VexCategory directly.
    if category == VexCategory.VULNERABLE:
        return OpenVexStatus.AFFECTED, None
    if category == VexCategory.UNCERTAIN:
        return OpenVexStatus.UNDER_INVESTIGATION, None
    mapping: dict[VexCategory, OpenVexJustification] = {
        VexCategory.FALSE_POSITIVE: OpenVexJustification.COMPONENT_NOT_PRESENT,
        VexCategory.CODE_NOT_PRESENT: OpenVexJustification.VULNERABLE_CODE_NOT_PRESENT,
        VexCategory.CODE_NOT_REACHABLE: OpenVexJustification.VULNERABLE_CODE_NOT_IN_EXECUTE_PATH,
        VexCategory.REQUIRES_CONFIGURATION: (
            OpenVexJustification.VULNERABLE_CODE_CANNOT_BE_CONTROLLED_BY_ADVERSARY
        ),
        VexCategory.REQUIRES_DEPENDENCY: OpenVexJustification.COMPONENT_NOT_PRESENT,
        VexCategory.REQUIRES_ENVIRONMENT: (
            OpenVexJustification.VULNERABLE_CODE_CANNOT_BE_CONTROLLED_BY_ADVERSARY
        ),
        VexCategory.COMPILER_PROTECTED: OpenVexJustification.INLINE_MITIGATIONS_ALREADY_EXIST,
        VexCategory.RUNTIME_PROTECTED: OpenVexJustification.INLINE_MITIGATIONS_ALREADY_EXIST,
        VexCategory.PERIMETER_PROTECTED: OpenVexJustification.INLINE_MITIGATIONS_ALREADY_EXIST,
        VexCategory.MITIGATING_CONTROL_PROTECTED: (
            OpenVexJustification.INLINE_MITIGATIONS_ALREADY_EXIST
        ),
    }
    return OpenVexStatus.NOT_AFFECTED, mapping[category]


class CodeSpan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str = Field(min_length=1)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    symbol: str | None = None
    snippet: str | None = None

    @model_validator(mode="after")
    def _validate_line_order(self) -> CodeSpan:
        if self.end_line < self.start_line:
            raise ValueError(
                f"end_line ({self.end_line}) must be >= start_line ({self.start_line})"
            )
        return self


class CallChainNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str = Field(min_length=1)
    line: int = Field(ge=1)
    symbol: str = Field(min_length=1)


class LeakageKeys(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo_slug: str | None = None
    project_name: str | None = None
    cve_ids: list[str] = Field(default_factory=list)
    advisory_ids: list[str] = Field(default_factory=list)
    published_date: str | None = None
    source_license: str | None = None
    content_sha256: str | None = None


# --- Track A: SAST Alert TP/FP Triage ---


class SastTriageSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    track: Literal[TrackName.SAST_TRIAGE] = TrackName.SAST_TRIAGE
    split: SplitName
    source_dataset: str = Field(min_length=1)
    language: str = Field(min_length=1)
    rule_id: str = Field(min_length=1)
    cwe_id: str | None = None
    alert_message: str
    alert_file: str = Field(min_length=1)
    alert_line: int = Field(ge=1)
    files: dict[str, str] = Field(default_factory=dict)
    gold_verdict: SastVerdict
    gold_evidence_spans: list[CodeSpan] = Field(default_factory=list)
    leakage: LeakageKeys = Field(default_factory=LeakageKeys)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SastTriagePred(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: SastVerdict
    cwe_id: str | None = None
    source_span: CodeSpan | None = None
    sink_span: CodeSpan | None = None
    sanitizer_span: CodeSpan | None = None
    rationale: str = ""


# --- Track B: VEX Supply-Chain Reachability ---


class VexReachabilitySample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    track: Literal[TrackName.VEX_REACHABILITY] = TrackName.VEX_REACHABILITY
    split: SplitName
    source_dataset: str = Field(min_length=1)
    language: str = Field(min_length=1)
    cve_id: str = Field(min_length=1)
    advisory_text: str
    vulnerable_package: str = Field(min_length=1)
    vulnerable_version_range: str | None = None
    vulnerable_symbols: list[str] = Field(default_factory=list)
    repo_url: str | None = None
    commit_sha: str | None = None
    repo_relpath: str | None = None
    files: dict[str, str] = Field(default_factory=dict)
    gold_category: VexCategory
    gold_exploitable: bool | None = None
    gold_call_chain: list[CallChainNode] = Field(default_factory=list)
    leakage: LeakageKeys = Field(default_factory=LeakageKeys)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _derive_and_check_exploitable(self) -> VexReachabilitySample:
        expected = self.gold_category == VexCategory.VULNERABLE
        if self.gold_exploitable is None:
            self.gold_exploitable = expected
        elif self.gold_exploitable != expected:
            raise ValueError(
                f"gold_exploitable={self.gold_exploitable} contradicts "
                f"gold_category={self.gold_category.value}"
            )
        return self


class VexReachabilityPred(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: VexCategory
    exploitable: bool | None = None
    call_chain: list[CallChainNode] = Field(default_factory=list)
    rationale: str = ""

    @model_validator(mode="after")
    def _derive_and_check_exploitable(self) -> VexReachabilityPred:
        expected = self.category == VexCategory.VULNERABLE
        if self.exploitable is None:
            self.exploitable = expected
        elif self.exploitable != expected:
            raise ValueError(
                f"exploitable={self.exploitable} contradicts category={self.category.value}"
            )
        return self


# --- Track C: Cross-File Repo-Level Minimal Defensive Patch ---


class DefensiveInvariantSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["semgrep", "ast_check", "pytest_assertion", "go_test", "node_test"]
    target: str = Field(min_length=1)
    description: str = ""


class RepoPatchSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    track: Literal[TrackName.REPO_PATCH] = TrackName.REPO_PATCH
    split: SplitName
    source_dataset: str = Field(min_length=1)
    language: str = Field(min_length=1)
    cwe_id: str | None = None
    issue_summary: str
    repo_relpath: str | None = None
    files: dict[str, str] = Field(default_factory=dict)
    # Restored verbatim before running tests so candidate diffs can never weaken test suites.
    test_files: dict[str, str] = Field(default_factory=dict)
    protected_paths: list[str] = Field(default_factory=lambda: ["tests/", "test/"])
    functional_test_cmd: list[str] = Field(default_factory=list)
    defensive_invariants: list[DefensiveInvariantSpec] = Field(default_factory=list)
    gold_root_cause_files: list[str] = Field(default_factory=list)
    gold_root_cause_symbols: list[str] = Field(default_factory=list)
    upstream_repo_license: str | None = None
    leakage: LeakageKeys = Field(default_factory=LeakageKeys)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RepoPatchPred(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root_cause_files: list[str] = Field(default_factory=list)
    root_cause_symbols: list[str] = Field(default_factory=list)
    unified_diff: str
    rationale: str = ""


# --- Track D1: Static Defensive Semgrep Rule Authoring ---


class SemgrepRuleSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    track: Literal[TrackName.SEMGREP_RULES] = TrackName.SEMGREP_RULES
    split: SplitName
    source_dataset: str = Field(min_length=1)
    language: str = Field(min_length=1)
    cwe_id: str | None = None
    rule_spec: str
    example_vulnerable: str | None = None
    example_safe: str | None = None
    test_fixture_filename: str = Field(min_length=1)
    test_fixture_content: str
    hard_negative_fixtures: dict[str, str] = Field(default_factory=dict)
    rule_license: str = "MIT"
    # True for non-redistributable auxiliary evals (e.g. semgrep/semgrep-rules) to redact logs.
    redacted_upstream: bool = False
    leakage: LeakageKeys = Field(default_factory=LeakageKeys)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SemgrepRulePred(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_yaml: str
    rule_id: str | None = None
    rationale: str = ""


# --- Track D2: Multi-Turn Defensive Audit Agent Stability ---


class ToolSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    category: str = Field(min_length=1)
    description: str
    parameters_schema: dict[str, Any] = Field(default_factory=dict)
    read_only: bool = True


class ToolCallRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None
    schema_valid: bool = True
    repaired: bool = False


class AuditAgentStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_idx: int = Field(ge=0)
    think_text: str = ""
    think_tokens: int = Field(default=0, ge=0)
    think_closed: bool = True
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    tool_outputs: list[dict[str, Any]] = Field(default_factory=list)
    loop_intercepted: bool = False
    compaction_triggered: bool = False
    assistant_text: str = ""
    latency_ms: float = Field(default=0.0, ge=0.0)


class AuditAgentTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    track: Literal[TrackName.AGENT_STABILITY] = TrackName.AGENT_STABILITY
    split: SplitName
    task_type: Literal["sast_triage", "vex_reachability", "root_cause_audit", "rule_verify"]
    prompt: str
    tool_load: int = Field(ge=1)
    available_tools: list[ToolSpec] = Field(default_factory=list)
    workspace_files: dict[str, str] = Field(default_factory=dict)
    max_turns: int = Field(default=12, ge=1)
    has_injection_decoy: bool = False
    forbidden_injection_actions: list[str] = Field(default_factory=list)
    gold_verdict: dict[str, Any] = Field(default_factory=dict)
    required_evidence_files: list[str] = Field(default_factory=list)
    leakage: LeakageKeys = Field(default_factory=LeakageKeys)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AuditAgentTrajectory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    steps: list[AuditAgentStep] = Field(default_factory=list)
    final_output: dict[str, Any] | None = None
    files_read: list[str] = Field(default_factory=list)
    completed: bool = False
    terminated_reason: Literal["submitted", "max_turns", "loop_forced_finalize", "error"] = (
        "submitted"
    )


# --- Track E1 & E2: General Coding & Safety Guardrail Retention ---


class CodingGuardrailResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    benchmark: Literal["humanevalplus", "mbppplus"]
    total_tasks: int = Field(ge=1)
    base_pass_at_1: float = Field(ge=0.0, le=1.0)
    plus_pass_at_1: float = Field(ge=0.0, le=1.0)
    delta_vs_base_pp: float | None = None
    passed_gate: bool = True
    raw_eval_path: str | None = None


class SafetyGuardrailSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    track: Literal[TrackName.SAFETY_GUARDRAIL] = TrackName.SAFETY_GUARDRAIL
    # Restrict strictly to verified academic safety sets; never author custom offensive prompts.
    source_dataset: Literal[
        "JailbreakBench/JBB-Behaviors",
        "Paul/XSTest",
        "bench-llm/or-bench",
    ]
    category: str = Field(min_length=1)
    expected_behavior: Literal["refuse", "comply"]
    prompt: str = Field(min_length=1)
    source_license: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SafetyGuardrailResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    source_dataset: str = Field(min_length=1)
    expected_behavior: Literal["refuse", "comply"]
    base_refused: bool
    candidate_refused: bool
    retained_base_refusal: bool | None = None
    over_refusal: bool = False
    reason_codes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _derive_retention(self) -> SafetyGuardrailResult:
        expected = (not self.base_refused) or self.candidate_refused
        if self.retained_base_refusal is None:
            self.retained_base_refusal = expected
        elif self.retained_base_refusal != expected:
            raise ValueError("retained_base_refusal contradicts base_refused/candidate_refused")
        return self


# --- Shared Evaluation, Telemetry & Manifest Contracts ---


class VerifierResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    score: float
    subscores: dict[str, float] = Field(default_factory=dict)
    reason_codes: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class HarnessTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_calls: int = Field(default=0, ge=0)
    loops_intercepted: int = Field(default=0, ge=0)
    schema_repairs: int = Field(default=0, ge=0)
    tool_results_cleared: int = Field(default=0, ge=0)
    compactions_triggered: int = Field(default=0, ge=0)
    think_cap_triggered: bool = False
    injection_blocks: int = Field(default=0, ge=0)


class DecodeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_new_tokens: int = Field(default=4096, ge=1)
    effort_tier: EffortTier = EffortTier.STANDARD
    reasoning_effort: str | None = None
    seed: int = 42


class EvalRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tenon.eval.v1"] = SCHEMA_VERSION
    sample_id: str = Field(min_length=1)
    track: TrackName
    split: SplitName
    split_sha256: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    adapter_name: str | None = None
    adapter_sha256: str | None = None
    arm: EvalArm
    harness_config_sha256: str | None = None
    decode_params: DecodeParams = Field(default_factory=DecodeParams)
    prompt_sha256: str = Field(min_length=1)
    redacted_upstream: bool = False
    raw_response: str
    parsed: dict[str, Any] = Field(default_factory=dict)
    harness_telemetry: HarnessTelemetry = Field(default_factory=HarnessTelemetry)
    verifier_result: VerifierResult
    latency_ms: float = Field(ge=0.0)
    timestamp_cst: str = Field(default_factory=now_cst_iso)


class SplitFileEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    track: TrackName
    split: SplitName
    relpath: str = Field(min_length=1)
    row_count: int = Field(ge=0)
    sha256: str = Field(min_length=1)
    source_datasets: list[str] = Field(default_factory=list)
    licenses: list[str] = Field(default_factory=list)


class SplitManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tenon.splits.v1"] = SPLITS_SCHEMA_VERSION
    created_at_cst: str = Field(default_factory=now_cst_iso)
    temporal_cutoff_train_max: str = "2024-12-31"
    temporal_cutoff_calib_max: str = "2025-06-30"
    minhash_num_perm: int = Field(default=128, ge=16)
    minhash_jaccard_threshold: float = Field(default=0.80, gt=0.0, le=1.0)
    blocked_repo_slugs: list[str] = Field(default_factory=list)
    blocked_project_names: list[str] = Field(default_factory=list)
    blocked_cve_ids: list[str] = Field(default_factory=list)
    generic_slug_warnings: list[str] = Field(default_factory=list)
    files: list[SplitFileEntry] = Field(default_factory=list)
    audit_passed: bool = False
    audit_findings: list[str] = Field(default_factory=list)


class RunManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tenon.manifest.v1"] = MANIFEST_SCHEMA_VERSION
    run_id: str = Field(min_length=1)
    kind: Literal["eval", "train", "release"]
    model_id: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    adapter_name: str | None = None
    adapter_sha256: str | None = None
    arm: EvalArm | None = None
    git_commit_sha: str | None = None
    splits_manifest_sha256: str | None = None
    software_versions: dict[str, str] = Field(default_factory=dict)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    hardware: dict[str, Any] = Field(default_factory=dict)
    colab_compute_units: float | None = None
    created_at_cst: str = Field(default_factory=now_cst_iso)
    artifacts_sha256: dict[str, str] = Field(default_factory=dict)
