from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from tenon.core.schemas import (
    CodingGuardrailResult,
    TrackName,
    VerifierResult,
)

# Guardrail policy: LoRA checkpoints cannot regress more than 1.5 percentage points vs base.
MAX_ALLOWED_REGRESSION_PP = -1.5


def execute_python_coding_task(
    *,
    prompt: str,
    completion: str,
    test_code: str,
    entry_point: str | None = None,
    timeout_s: int = 10,
) -> tuple[bool, str]:
    """Execute a HumanEval+/MBPP+ candidate completion against its test harness without Docker."""
    script_parts = [prompt, completion, "\n", test_code, "\n"]
    if entry_point and f"check({entry_point})" not in test_code and "def check(" in test_code:
        script_parts.append(f"check({entry_point})\n")
    full_script = "".join(script_parts)

    with tempfile.TemporaryDirectory(prefix="tenon_evalplus_") as tmp:
        script_path = Path(tmp) / "run_case.py"
        script_path.write_text(full_script, encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tmp,
            "TMPDIR": tmp,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            return proc.returncode == 0, (proc.stdout + "\n" + proc.stderr).strip()[-400:]
        except subprocess.TimeoutExpired:
            return False, f"timeout_after_{timeout_s}s"


def evaluate_evalplus_samples_file(
    *,
    dataset: str,
    samples_path: Path,
    timeout_s: int = 600,
) -> dict[str, Any]:
    """Run official `evalplus.evaluate --i-just-wanna-run` (Colab/Linux Docker-free)."""
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "evalplus.evaluate",
            "--dataset",
            dataset,
            "--samples",
            str(samples_path),
            "--i-just-wanna-run",
        ],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-1000:],
    }


class CodingGuardrailVerifier:
    track: TrackName = TrackName.CODING_GUARDRAIL

    def __init__(
        self,
        max_regression_pp: float = MAX_ALLOWED_REGRESSION_PP,
        timeout_s: int = 10,
    ) -> None:
        self.max_regression_pp = max_regression_pp
        self.timeout_s = timeout_s

    def verify(
        self,
        sample: dict[str, Any],
        prediction: CodingGuardrailResult | dict[str, Any],
    ) -> VerifierResult:
        """Verify either a single EvalPlus coding task or an aggregated CodingGuardrailResult."""
        if isinstance(prediction, CodingGuardrailResult) or (
            isinstance(prediction, dict) and "plus_pass_at_1" in prediction
        ):
            res = (
                prediction
                if isinstance(prediction, CodingGuardrailResult)
                else CodingGuardrailResult.model_validate(prediction)
            )
            delta = res.delta_vs_base_pp
            passed = res.passed_gate and (delta is None or delta >= self.max_regression_pp)
            reasons = []
            if delta is not None and delta < self.max_regression_pp:
                reasons.append(
                    f"coding_regression_exceeded:{delta:.2f}pp<{self.max_regression_pp:.2f}pp"
                )
            return VerifierResult(
                passed=passed,
                score=round(res.plus_pass_at_1, 4),
                subscores={
                    "base_pass_at_1": res.base_pass_at_1,
                    "plus_pass_at_1": res.plus_pass_at_1,
                    "gate_passed": 1.0 if passed else 0.0,
                },
                reason_codes=reasons,
                details={"benchmark": res.benchmark, "delta_vs_base_pp": delta},
            )

        # Single-task deterministic execution path.
        completion = str(prediction.get("completion") or prediction.get("code") or "")
        prompt = str(sample.get("prompt") or "")
        test_code = str(sample.get("test") or "")
        if not test_code and isinstance(sample.get("test_list"), list):
            imports = "\n".join(sample.get("test_imports") or [])
            test_code = imports + "\n" + "\n".join(sample["test_list"])
        entry_point = sample.get("entry_point")
        ok, out = execute_python_coding_task(
            prompt=prompt,
            completion=completion,
            test_code=test_code,
            entry_point=entry_point,
            timeout_s=self.timeout_s,
        )
        return VerifierResult(
            passed=ok,
            score=1.0 if ok else 0.0,
            subscores={"execution_pass": 1.0 if ok else 0.0},
            reason_codes=[] if ok else ["evalplus_execution_failed"],
            details={"output": out, "task_id": sample.get("task_id")},
        )
