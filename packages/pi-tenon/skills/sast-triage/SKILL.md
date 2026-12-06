---
name: sast-triage
description: Perform evidence-grounded true-positive versus false-positive triage of static analysis (SAST/SARIF) alerts by tracing untrusted sources, sanitizers, and security sinks in source code. Use when triaging Semgrep, CodeQL, Bandit, or SARIF security alerts.
license: Apache-2.0
compatibility: Works with Pi, Claude Code, Codex, and any Agent Skills-compatible coding agent in a white-box repository.
metadata:
  project: tenon
  category: defensive-appsec
---

# SAST Alert Triage (Purely Defensive)

Classify static analysis findings as `true_positive`, `false_positive`, or `needs_review` using direct source-code evidence only. Never guess from alert text alone and never generate offensive payloads.

## Workflow

1. **Read the exact flagged location first**:
   - Inspect the flagged file around the reported line range (`±40` lines).
   - Identify the **sink** (e.g., SQL execution, subprocess invocation, template rendering, file path open, deserialization, SSRF HTTP client).
2. **Trace the data flow backward to its source**:
   - Follow variable assignments, helper functions, and route handlers backward to determine whether the value originates from untrusted external input (HTTP params, headers, cookies, uploaded files, CLI/env from untrusted callers) or a hardcoded/trusted constant.
   - Check every caller along the path; do not stop at a local wrapper without verifying its inputs.
3. **Check for effective sanitizers, validators, and safe APIs**:
   - Verify whether parameterization, strict allowlists, path canonicalization + root prefix checks, safe parsers (`yaml.safe_load`, `defusedxml`), or framework auto-escaping genuinely neutralize the specific CWE at the sink.
   - Reject weak defenses (e.g., partial blocklists, client-side validation, or encoding for the wrong output context) as insufficient.
4. **Apply conservative uncertainty rules**:
   - Classify as `false_positive` ONLY when the code proves the sink is unreachable from untrusted input or properly neutralized.
   - Classify as `needs_review` when required inter-procedural context, deployment configuration, or external middleware is absent from the repository.
5. **Report structured, grounded evidence**:
   - Cite exact `file:line` references for source, intermediate transforms/sanitizers, and sink.
   - State the applicable CWE and a concise, idiomatic defensive remediation when the verdict is `true_positive`.

## Output Contract

```json
{
  "verdict": "true_positive | false_positive | needs_review",
  "cwe": "CWE-XXX",
  "confidence": "high | medium | low",
  "source": "path/to/file.py:12 (description)",
  "sanitizer": "none | path/to/file.py:25 (description)",
  "sink": "path/to/file.py:41 (description)",
  "rationale": "Concise technical justification grounded in inspected lines.",
  "recommended_fix": "Minimal defensive remediation or null for false_positive."
}
```
