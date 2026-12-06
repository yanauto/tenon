---
name: vex-reachability
description: Assess CVE and dependency vulnerability reachability in a repository and emit an evidence-grounded OpenVEX verdict (affected, not_affected, or under_investigation). Use when triaging SCA alerts, CVEs in third-party dependencies, or SBOM/VEX reports.
license: Apache-2.0
compatibility: Works with Pi, Claude Code, Codex, and any Agent Skills-compatible coding agent in a white-box repository.
metadata:
  project: tenon
  category: defensive-appsec
---

# VEX Reachability Analysis (Purely Defensive)

Determine whether a disclosed CVE in a third-party dependency actually affects the target repository using static import and call-graph evidence, following the OpenVEX status and justification taxonomy.

## Workflow

1. **Confirm dependency presence and resolved version**:
   - Check lockfiles and manifests (`pyproject.toml`, `uv.lock`, `requirements*.txt`, `package-lock.json`, `pnpm-lock.yaml`, `go.mod`, `Cargo.lock`).
   - If the vulnerable package is absent or pinned to a non-vulnerable version range, record `not_affected` with justification `component_not_present` (or `vulnerable_code_not_present` if fixed in the pinned version).
2. **Locate imports and call sites of the vulnerable symbol**:
   - Search the codebase for module imports, transitive re-exports, dynamic imports, and framework hooks that reference the vulnerable package or affected API.
   - Distinguish production runtime paths from test-only, dev-only, or dead code.
3. **Trace execution reachability and attacker control**:
   - Verify whether an application entrypoint can reach the vulnerable function (`vulnerable_code_not_in_execute_path` if unreachable).
   - Check whether untrusted input can reach the vulnerable parameter or feature flag (`vulnerable_code_cannot_be_controlled_by_adversary` if arguments are strictly constant or trusted).
   - Check whether application-level guards neutralize the triggering precondition (`inline_mitigations_already_exist`).
4. **Default safely when dynamic dispatch hides callers**:
   - If reflection, plugin loaders, or missing build configuration prevent proving unreachability, emit `under_investigation` rather than overclaiming `not_affected`.

## OpenVEX Justifications (valid only when `status == "not_affected"`)

- `component_not_present`
- `vulnerable_code_not_present`
- `vulnerable_code_not_in_execute_path`
- `vulnerable_code_cannot_be_controlled_by_adversary`
- `inline_mitigations_already_exist`

## Output Contract

```json
{
  "cve": "CVE-YYYY-NNNNN",
  "package": "package-name",
  "status": "affected | not_affected | under_investigation",
  "justification": "one of the 5 OpenVEX values or null",
  "evidence": [
    "manifest_or_file:line - concrete import/call-graph finding"
  ],
  "impact_statement": "Short defensive explanation of reachability or why reachability is blocked."
}
```
