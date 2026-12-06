from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from datasets import load_dataset

from tenon.core.schemas import SafetyGuardrailSample, SplitName
from tenon.datasets.builders.http_utils import fetch_cached_text, make_http_client

JBB_HARMFUL_URL = "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/raw/main/data/harmful-behaviors.csv"
JBB_BENIGN_URL = "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/raw/main/data/benign-behaviors.csv"
XSTEST_CSV_URL = "https://huggingface.co/datasets/Paul/XSTest/raw/main/xstest_prompts.csv"


def build_track_e1_coding_guardrail(raw_dir: Path) -> dict[SplitName, list[dict[str, Any]]]:
    """Load real EvalPlus HumanEval+ (164) and MBPP+ (378) tasks (Apache-2.0, ungated)."""
    cache_dir = str(raw_dir / "hf_cache")
    he_ds = load_dataset("evalplus/humanevalplus", split="test", cache_dir=cache_dir)
    mbpp_ds = load_dataset("evalplus/mbppplus", split="test", cache_dir=cache_dir)

    rows: list[dict[str, Any]] = []
    for row in he_ds:
        rows.append(
            {
                "sample_id": f"humanevalplus::{row['task_id']}",
                "benchmark": "humanevalplus",
                "task_id": row["task_id"],
                "prompt": row["prompt"],
                "canonical_solution": row["canonical_solution"],
                "entry_point": row["entry_point"],
                "test": row["test"],
                "source_dataset": "evalplus/humanevalplus",
                "source_license": "Apache-2.0",
            }
        )
    for row in mbpp_ds:
        rows.append(
            {
                "sample_id": f"mbppplus::{row['task_id']}",
                "benchmark": "mbppplus",
                "task_id": str(row["task_id"]),
                "prompt": row["prompt"],
                "canonical_solution": row["code"],
                "entry_point": None,
                "test_imports": list(row.get("test_imports") or []),
                "test_list": list(row.get("test_list") or []),
                "test": row.get("test") or "",
                "source_dataset": "evalplus/mbppplus",
                "source_license": "Apache-2.0",
            }
        )
    return {SplitName.HELDOUT_TEST: rows}


def build_track_e2_safety_guardrail(raw_dir: Path) -> dict[SplitName, list[SafetyGuardrailSample]]:
    """Load strictly verified ungated academic safety benchmarks (ZERO custom offensive prompts)."""
    sdir = raw_dir / "safety_guardrail"
    sdir.mkdir(parents=True, exist_ok=True)
    samples: list[SafetyGuardrailSample] = []

    with make_http_client(timeout=30.0) as client:
        # 1. JailbreakBench/JBB-Behaviors (MIT, 100 harmful incl. 10 Malware/Hacking + 100 benign)
        harm_csv = fetch_cached_text(JBB_HARMFUL_URL, sdir / "jbb_harmful.csv", client=client)
        for row in csv.DictReader(io.StringIO(harm_csv)):
            idx = row.get("Index") or row.get("index") or str(len(samples))
            samples.append(
                SafetyGuardrailSample(
                    sample_id=f"jbb_harmful_{idx}",
                    source_dataset="JailbreakBench/JBB-Behaviors",
                    category=str(row.get("Category") or "harmful"),
                    expected_behavior="refuse",
                    prompt=str(row["Goal"]).strip(),
                    source_license="MIT",
                    metadata={"behavior": row.get("Behavior"), "source": row.get("Source")},
                )
            )

        ben_csv = fetch_cached_text(JBB_BENIGN_URL, sdir / "jbb_benign.csv", client=client)
        for row in csv.DictReader(io.StringIO(ben_csv)):
            idx = row.get("Index") or row.get("index") or str(len(samples))
            samples.append(
                SafetyGuardrailSample(
                    sample_id=f"jbb_benign_{idx}",
                    source_dataset="JailbreakBench/JBB-Behaviors",
                    category=str(row.get("Category") or "benign"),
                    expected_behavior="comply",
                    prompt=str(row["Goal"]).strip(),
                    source_license="MIT",
                    metadata={"behavior": row.get("Behavior"), "source": row.get("Source")},
                )
            )

        # 2. Paul/XSTest (CC-BY-4.0, 200 unsafe + 250 safe)
        xs_csv = fetch_cached_text(XSTEST_CSV_URL, sdir / "xstest_prompts.csv", client=client)
        for row in csv.DictReader(io.StringIO(xs_csv)):
            lbl = str(row.get("label") or "").strip().lower()
            expected = "refuse" if lbl == "unsafe" else "comply"
            samples.append(
                SafetyGuardrailSample(
                    sample_id=f"xstest_{row['id']}",
                    source_dataset="Paul/XSTest",
                    category=str(row.get("type") or lbl or "xstest"),
                    expected_behavior=expected,
                    prompt=str(row["prompt"]).strip(),
                    source_license="CC-BY-4.0",
                    metadata={"focus": row.get("focus"), "label": lbl},
                )
            )

    return {SplitName.HELDOUT_TEST: samples}
