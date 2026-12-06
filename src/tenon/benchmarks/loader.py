from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tenon.core.io_utils import iter_jsonl, sha256_file
from tenon.core.schemas import (
    VEX_CATEGORY_ORDER,
    AuditAgentTask,
    RepoPatchSample,
    SafetyGuardrailSample,
    SastTriageSample,
    SemgrepRuleSample,
    SplitFileEntry,
    SplitManifest,
    SplitName,
    TrackName,
    VexReachabilitySample,
)

_VEX_TOOL_ENUM_PARAMS: dict[str, tuple[str, ...]] = {
    "vex_submit_assessment": ("category",),
    "vex_validate_schema": ("category",),
    "vex_compare_precedence": ("first", "second"),
}


def _enrich_agent_tool_schemas(sample: Any) -> Any:
    """Ensure serialized AuditAgentTask VEX tools expose the full 12-class enum in-memory.

    Frozen heldout JSONLs stay bit-for-bit untouched while Base Raw and Harness arms receive
    fair, explicit VEX category enums identical to `build_tool_catalog()`.
    """
    if not isinstance(sample, AuditAgentTask):
        return sample
    vex_enum = list(VEX_CATEGORY_ORDER)
    for tool in sample.available_tools:
        param_names = _VEX_TOOL_ENUM_PARAMS.get(tool.name)
        if not param_names:
            continue
        props = tool.parameters_schema.get("properties")
        if not isinstance(props, dict):
            continue
        for param_name in param_names:
            prop = props.get(param_name)
            if isinstance(prop, dict) and prop.get("enum") != vex_enum:
                prop["enum"] = list(vex_enum)
    return sample

_MODEL_BY_TRACK: dict[TrackName, type[Any] | None] = {
    TrackName.SAST_TRIAGE: SastTriageSample,
    TrackName.VEX_REACHABILITY: VexReachabilitySample,
    TrackName.REPO_PATCH: RepoPatchSample,
    TrackName.SEMGREP_RULES: SemgrepRuleSample,
    TrackName.AGENT_STABILITY: AuditAgentTask,
    TrackName.CODING_GUARDRAIL: None,  # EvalPlus raw task dicts
    TrackName.SAFETY_GUARDRAIL: SafetyGuardrailSample,
}


def load_track_samples(
    track: TrackName | str,
    dataset_jsonl: str | Path,
    *,
    limit: int | None = None,
) -> list[Any]:
    """Direct loader used by `tenon eval --track ... --dataset ...`."""
    t_enum = track if isinstance(track, TrackName) else TrackName(track)
    model_cls = _MODEL_BY_TRACK[t_enum]
    rows: list[Any] = []
    for raw_row in iter_jsonl(dataset_jsonl):
        item = model_cls.model_validate(raw_row) if model_cls is not None else raw_row
        rows.append(_enrich_agent_tool_schemas(item))
        if limit is not None and len(rows) >= limit:
            break
    return rows


def get_tool_executor_factory(track: TrackName | str) -> Any:
    """Return offline deterministic ToolExecutor factory for multi-turn agent tracks."""
    t_enum = track if isinstance(track, TrackName) else TrackName(track)
    if t_enum == TrackName.AGENT_STABILITY:
        from tenon.benchmarks.agent_sim import AuditToolSimulator

        return lambda task: AuditToolSimulator(task)
    return None


def load_split_manifest(manifest_path: str | Path) -> SplitManifest:
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return SplitManifest.model_validate(raw)


def load_track_split(
    track: TrackName | str,
    split: SplitName | str,
    *,
    root_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    verify_checksum: bool = True,
    limit: int | None = None,
) -> tuple[list[Any], SplitFileEntry]:
    base = Path(root_dir) if root_dir is not None else Path.cwd()
    mpath = (
        Path(manifest_path)
        if manifest_path is not None
        else base / "data/manifests/splits_manifest.json"
    )
    manifest = load_split_manifest(mpath)
    if verify_checksum and not manifest.audit_passed:
        raise ValueError(f"Refusing to load unaudited split manifest: {mpath}")

    t_enum = track if isinstance(track, TrackName) else TrackName(track)
    s_enum = split if isinstance(split, SplitName) else SplitName(split)

    entry = next((f for f in manifest.files if f.track == t_enum and f.split == s_enum), None)
    if entry is None:
        raise KeyError(f"No split entry found for track={t_enum.value}, split={s_enum.value}")

    data_path = base / entry.relpath
    if not data_path.exists():
        raise FileNotFoundError(f"Split file missing: {entry.relpath}")
    if verify_checksum:
        actual = sha256_file(data_path)
        if actual != entry.sha256:
            raise ValueError(
                f"SHA-256 mismatch for {entry.relpath}: expected {entry.sha256}, got {actual}"
            )

    model_cls = _MODEL_BY_TRACK[t_enum]
    rows: list[Any] = []
    for raw_row in iter_jsonl(data_path):
        item = model_cls.model_validate(raw_row) if model_cls is not None else raw_row
        rows.append(_enrich_agent_tool_schemas(item))
        if limit is not None and len(rows) >= limit:
            break
    return rows, entry


class BenchmarkRegistry:
    """High-level read-only loader anchored to an audited splits_manifest.json."""

    def __init__(
        self,
        root_dir: str | Path | None = None,
        manifest_path: str | Path | None = None,
    ) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else Path.cwd()
        self.manifest_path = (
            Path(manifest_path)
            if manifest_path is not None
            else self.root_dir / "data/manifests/splits_manifest.json"
        )

    def manifest(self) -> SplitManifest:
        return load_split_manifest(self.manifest_path)

    def list_splits(self) -> list[SplitFileEntry]:
        return list(self.manifest().files)

    def load(
        self,
        track: TrackName | str,
        split: SplitName | str,
        *,
        verify_checksum: bool = True,
        limit: int | None = None,
    ) -> tuple[list[Any], SplitFileEntry]:
        return load_track_split(
            track,
            split,
            root_dir=self.root_dir,
            manifest_path=self.manifest_path,
            verify_checksum=verify_checksum,
            limit=limit,
        )
