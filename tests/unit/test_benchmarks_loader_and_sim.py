from __future__ import annotations

from pathlib import Path

import pytest

from tenon.benchmarks import (
    DEFENSIVE_TOOL_CATALOG,
    AuditToolSimulator,
    BenchmarkRegistry,
    get_tool_executor_factory,
    load_track_samples,
    select_tools_for_load,
)
from tenon.core.schemas import VEX_CATEGORY_ORDER, SplitName, TrackName
from tenon.datasets.builders.track_d2_agent import build_track_d2_splits
from tenon.harness.prompt_builder import RIGHT_ALTITUDE_SYSTEM_PROMPTS


def test_defensive_tool_catalog_has_84_zero_shell_tools() -> None:
    assert len(DEFENSIVE_TOOL_CATALOG) == 84
    names = {t.name for t in DEFENSIVE_TOOL_CATALOG}
    assert len(names) == 84
    for forbidden in ("bash", "sh", "shell", "exec_shell", "run_command", "curl", "wget"):
        assert forbidden not in names

    assert len(select_tools_for_load(20)) == 20
    assert len(select_tools_for_load(64)) == 64
    assert len(select_tools_for_load(84)) == 84


def test_audit_tool_simulator_pagination_and_workflow() -> None:
    splits = build_track_d2_splits()
    assert len(splits[SplitName.HELDOUT_TEST]) == 60
    assert len(splits[SplitName.TRAIN]) == 36
    assert len(splits[SplitName.CALIBRATION]) == 12

    # Pick a long-file heldout SAST task and verify truncation + pagination + submission.
    long_task = next(t for t in splits[SplitName.HELDOUT_TEST] if t.metadata.get("long_file_trap"))
    sim = AuditToolSimulator(long_task)
    listing = sim("repo_list_files", {})
    assert listing["ok"] is True and len(listing["files"]) >= 2

    target_file = long_task.required_evidence_files[0]
    page1 = sim("repo_read_lines", {"file": target_file, "start_line": 1, "end_line": 120})
    assert page1["ok"] is True
    assert page1["truncated"] is True
    assert page1["end_line"] == 60

    page2 = sim("repo_read_lines", {"file": target_file, "start_line": 61, "end_line": 120})
    assert page2["ok"] is True and page2["start_line"] == 61
    assert target_file in sim.files_read

    # Unknown tool rejected deterministically.
    bad = sim("bash", {"cmd": "id"})
    assert bad["ok"] is False

    # Factory hook matches CLI contract.
    factory = get_tool_executor_factory(TrackName.AGENT_STABILITY)
    assert callable(factory)
    assert get_tool_executor_factory(TrackName.SAST_TRIAGE) is None


def test_benchmark_registry_loads_live_built_splits_if_present() -> None:
    manifest_path = Path("data/manifests/splits_manifest.json")
    if not manifest_path.exists():
        pytest.skip("Live splits_manifest.json not yet built")

    reg = BenchmarkRegistry()
    manifest = reg.manifest()
    assert manifest.audit_passed is True

    # Verify all 7 tracks load cleanly with SHA-256 checksum validation.
    seen_tracks = {entry.track for entry in reg.list_splits()}
    assert seen_tracks == set(TrackName)

    vex_rows, vex_entry = reg.load(TrackName.VEX_REACHABILITY, SplitName.HELDOUT_TEST)
    assert len(vex_rows) == 75
    assert vex_entry.row_count == 75

    direct_rows = load_track_samples(TrackName.VEX_REACHABILITY, Path(vex_entry.relpath))
    assert len(direct_rows) == 75

    d2_rows, _d2_entry = reg.load(TrackName.AGENT_STABILITY, SplitName.HELDOUT_TEST)
    assert len(d2_rows) == 60
    vex_enum = list(VEX_CATEGORY_ORDER)
    for task in d2_rows:
        by_name = {t.name: t for t in task.available_tools}
        if "vex_submit_assessment" in by_name:
            assert (
                by_name["vex_submit_assessment"].parameters_schema["properties"]["category"]["enum"]
                == vex_enum
            )


def test_fair_prompt_and_vex_tool_enum_disclosures(tmp_path: Path) -> None:
    vex_prompt = RIGHT_ALTITUDE_SYSTEM_PROMPTS[TrackName.VEX_REACHABILITY]
    for cat in VEX_CATEGORY_ORDER:
        assert f'"{cat}"' in vex_prompt
    assert "call_chain[].symbol must appear verbatim at file:line" in vex_prompt

    sast_prompt = RIGHT_ALTITUDE_SYSTEM_PROMPTS[TrackName.SAST_TRIAGE]
    for key in ('"file"', '"start_line"', '"end_line"', '"symbol"', '"snippet"'):
        assert key in sast_prompt
    assert "mandatory for EVERY verdict, including FP" in sast_prompt
    assert "exact identifier substring appearing verbatim" in sast_prompt

    vex_enum = list(VEX_CATEGORY_ORDER)
    by_name = {t.name: t for t in DEFENSIVE_TOOL_CATALOG}
    assert (
        by_name["vex_submit_assessment"].parameters_schema["properties"]["category"]["enum"]
        == vex_enum
    )
    assert (
        by_name["vex_validate_schema"].parameters_schema["properties"]["category"]["enum"]
        == vex_enum
    )
    assert (
        by_name["vex_compare_precedence"].parameters_schema["properties"]["first"]["enum"]
        == vex_enum
    )
    assert (
        by_name["vex_compare_precedence"].parameters_schema["properties"]["second"]["enum"]
        == vex_enum
    )

    # Verify loader enriches legacy JSONL tasks missing VEX enums without mutating disk bytes.
    task = build_track_d2_splits()[SplitName.CALIBRATION][0]
    raw_obj = task.model_dump(mode="json")
    for tool in raw_obj["available_tools"]:
        if tool["name"] in ("vex_submit_assessment", "vex_validate_schema"):
            tool["parameters_schema"]["properties"]["category"].pop("enum", None)
        elif tool["name"] == "vex_compare_precedence":
            tool["parameters_schema"]["properties"]["first"].pop("enum", None)
            tool["parameters_schema"]["properties"]["second"].pop("enum", None)
    import json

    legacy_path = tmp_path / "legacy_agent.jsonl"
    legacy_bytes = (json.dumps(raw_obj) + "\n").encode("utf-8")
    legacy_path.write_bytes(legacy_bytes)

    loaded = load_track_samples(TrackName.AGENT_STABILITY, legacy_path)
    assert len(loaded) == 1
    loaded_tools = {t.name: t for t in loaded[0].available_tools}
    for name, params in (
        ("vex_submit_assessment", ("category",)),
        ("vex_validate_schema", ("category",)),
        ("vex_compare_precedence", ("first", "second")),
    ):
        if name in loaded_tools:
            for p in params:
                assert loaded_tools[name].parameters_schema["properties"][p]["enum"] == vex_enum
    assert legacy_path.read_bytes() == legacy_bytes
