from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

from tenon.core.schemas import (
    SemgrepRulePred,
    SemgrepRuleSample,
    TrackName,
    VerifierResult,
)

_RULEID_RE = re.compile(r"\bruleid:\s*([A-Za-z0-9_.-]+)")
_OK_RE = re.compile(r"\bok:\s*([A-Za-z0-9_.-]+)")


def _semgrep_exe() -> str:
    venv_bin = Path(sys.executable).parent / "semgrep"
    if venv_bin.exists():
        return str(venv_bin)
    found = shutil.which("semgrep")
    return found or "semgrep"


def _semgrep_env(work_dir: Path) -> dict[str, str]:
    # Minimal clean env prevents inherited proxy/CA vars from stalling semgrep offline checks.
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(work_dir),
        "TMPDIR": str(work_dir),
        "SEMGREP_ENABLE_VERSION_CHECK": "0",
        "SEMGREP_SEND_METRICS": "0",
        "NO_PROXY": "*",
    }


def _extract_expected_rule_id(fixture_content: str) -> str | None:
    m = _RULEID_RE.search(fixture_content) or _OK_RE.search(fixture_content)
    return m.group(1) if m else None


def _rewrite_rule_id(rule_yaml: str, expected_id: str | None) -> tuple[str, str | None, str | None]:
    try:
        parsed = yaml.safe_load(rule_yaml)
    except yaml.YAMLError as exc:
        return rule_yaml, None, f"yaml_parse_error:{exc}"
    if (
        not isinstance(parsed, dict)
        or not isinstance(parsed.get("rules"), list)
        or not parsed["rules"]
    ):
        return rule_yaml, None, "missing_rules_list"
    first = parsed["rules"][0]
    if not isinstance(first, dict) or not first.get("id"):
        return rule_yaml, None, "missing_rule_id"
    orig_id = str(first["id"])
    # Align candidate rule id to fixture's ruleid:/ok: annotation when fixture specifies one.
    if expected_id and len(parsed["rules"]) == 1 and orig_id != expected_id:
        first["id"] = expected_id
        return yaml.safe_dump(parsed, sort_keys=False), expected_id, None
    return rule_yaml, orig_id, None


def _parse_json_output(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        idx = text.find("{")
        if idx >= 0:
            return json.loads(text[idx:])
        raise


class SemgrepRuleVerifier:
    track: TrackName = TrackName.SEMGREP_RULES

    def __init__(self, timeout_s: int = 30) -> None:
        self.timeout_s = timeout_s

    def verify(
        self,
        sample: SemgrepRuleSample | dict[str, Any],
        prediction: SemgrepRulePred | dict[str, Any],
    ) -> VerifierResult:
        s = (
            sample
            if isinstance(sample, SemgrepRuleSample)
            else SemgrepRuleSample.model_validate(sample)
        )
        try:
            p = (
                prediction
                if isinstance(prediction, SemgrepRulePred)
                else SemgrepRulePred.model_validate(prediction)
            )
        except Exception as exc:
            return VerifierResult(
                passed=False,
                score=0.0,
                subscores={"validate_ok": 0.0, "test_ok": 0.0, "hard_neg_ok": 0.0},
                reason_codes=["invalid_prediction_schema"],
                details={"error": str(exc)},
            )

        expected_id = _extract_expected_rule_id(s.test_fixture_content)
        normalized_yaml, effective_id, parse_err = _rewrite_rule_id(p.rule_yaml, expected_id)
        if parse_err:
            return VerifierResult(
                passed=False,
                score=0.0,
                subscores={"validate_ok": 0.0, "test_ok": 0.0, "hard_neg_ok": 0.0},
                reason_codes=[parse_err],
                details={"redacted_upstream": s.redacted_upstream},
            )

        exe = _semgrep_exe()
        reason_codes: list[str] = []

        with tempfile.TemporaryDirectory(prefix="tenon_semgrep_") as tmp:
            tmp_dir = Path(tmp)
            env = _semgrep_env(tmp_dir)
            test_dir = tmp_dir / "suite"
            test_dir.mkdir(parents=True, exist_ok=True)

            # Semgrep --test auto-pairs <stem>.yaml with <stem>.<ext> inside test_dir.
            fix_name = Path(s.test_fixture_filename).name
            stem = Path(fix_name).stem
            rule_path = test_dir / f"{stem}.yaml"
            fixture_path = test_dir / fix_name
            rule_path.write_text(normalized_yaml, encoding="utf-8")
            fixture_path.write_text(s.test_fixture_content, encoding="utf-8")

            # Step 1: Real offline semgrep --validate.
            val_proc = subprocess.run(
                [
                    exe,
                    "--disable-version-check",
                    "--metrics=off",
                    "--validate",
                    "--config",
                    str(rule_path),
                ],
                cwd=test_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
            if val_proc.returncode != 0:
                return VerifierResult(
                    passed=False,
                    score=0.0,
                    subscores={"validate_ok": 0.0, "test_ok": 0.0, "hard_neg_ok": 0.0},
                    reason_codes=["semgrep_validate_failed"],
                    details={
                        "rule_id": effective_id,
                        "redacted_upstream": s.redacted_upstream,
                        "stderr": val_proc.stderr[-500:],
                    },
                )

            # Step 2: Real offline semgrep --test --json on paired ruleid:/ok: directory.
            test_proc = subprocess.run(
                [
                    exe,
                    "--disable-version-check",
                    "--metrics=off",
                    "--test",
                    "--json",
                    str(test_dir),
                ],
                cwd=test_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
            tp_expected = tp_reported = fp_reported = 0
            test_passed = False
            try:
                tdata = _parse_json_output(test_proc.stdout)
                results = tdata.get("results") or {}
                if results:
                    all_ok = True
                    for rule_entry in results.values():
                        checks = (rule_entry or {}).get("checks") or {}
                        for chk in checks.values():
                            if not chk.get("passed", False):
                                all_ok = False
                            for m in (chk.get("matches") or {}).values():
                                exp = set(m.get("expected_lines") or [])
                                rep = set(m.get("reported_lines") or [])
                                tp_expected += len(exp)
                                tp_reported += len(exp & rep)
                                fp_reported += len(rep - exp)
                    test_passed = all_ok and (test_proc.returncode == 0)
            except Exception as exc:
                reason_codes.append(f"semgrep_test_json_error:{exc}")
                test_passed = False

            if not test_passed:
                if tp_reported < tp_expected:
                    reason_codes.append(f"missed_ruleid_lines:{tp_reported}/{tp_expected}")
                if fp_reported > 0:
                    reason_codes.append(f"false_positive_on_ok_lines:{fp_reported}")
                if not reason_codes:
                    reason_codes.append("semgrep_test_failed")

            # Step 3: Anti-broad-pattern hard-negative scan across safe code files.
            hard_neg_fps = 0
            if s.hard_negative_fixtures:
                neg_dir = tmp_dir / "hard_neg"
                neg_dir.mkdir(parents=True, exist_ok=True)
                for rel_name, content in s.hard_negative_fixtures.items():
                    nf = neg_dir / Path(rel_name).name
                    nf.write_text(content, encoding="utf-8")
                scan_proc = subprocess.run(
                    [
                        exe,
                        "--disable-version-check",
                        "--metrics=off",
                        "--json",
                        "--config",
                        str(rule_path),
                        str(neg_dir),
                    ],
                    cwd=neg_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                    check=False,
                )
                try:
                    sdata = _parse_json_output(scan_proc.stdout)
                    hard_neg_fps = len(sdata.get("results") or [])
                except Exception:
                    hard_neg_fps = 1
                if hard_neg_fps > 0:
                    reason_codes.append(f"hard_negative_false_positives:{hard_neg_fps}")

        recall = (tp_reported / tp_expected) if tp_expected else (1.0 if test_passed else 0.0)
        total_fp = fp_reported + hard_neg_fps
        precision = (tp_reported / (tp_reported + total_fp)) if (tp_reported + total_fp) else 0.0
        f05 = (
            (1.25 * precision * recall) / (0.25 * precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        hard_neg_ok = hard_neg_fps == 0
        strict_pass = (
            test_passed and hard_neg_ok and (tp_expected == 0 or tp_reported == tp_expected)
        )
        # Hard-negative FP zeroes out reward to defeat overly broad patterns like `pattern: $X`.
        score = round(1.0 if strict_pass else (0.0 if not hard_neg_ok else 0.5 * f05), 4)

        return VerifierResult(
            passed=strict_pass,
            score=score,
            subscores={
                "validate_ok": 1.0,
                "test_ok": 1.0 if test_passed else 0.0,
                "hard_neg_ok": 1.0 if hard_neg_ok else 0.0,
                "recall": round(recall, 4),
                "precision": round(precision, 4),
                "f05": round(f05, 4),
            },
            reason_codes=reason_codes,
            details={
                "rule_id": effective_id,
                "redacted_upstream": s.redacted_upstream,
                "tp_expected": tp_expected,
                "tp_reported": tp_reported,
                "fp_reported": fp_reported,
                "hard_neg_fps": hard_neg_fps,
            },
        )
