# pi-tenon

> **Experimental Research Artifact Disclaimer:** `pi-tenon` is an exploratory, purely defensive AppSec plugin package built by an independent beginner/learner as part of the open-source [Tenon](https://github.com/yanauto/tenon) project (inspired by the 2026-12-03 Qwen4 technical blog at [https://huggingface.co/blog/qwen4](https://huggingface.co/blog/qwen4) and built on top of Mario Zechner's [Pi](https://github.com/earendil-works/pi) coding agent `@earendil-works/pi-coding-agent`). It is intended for local research and educational experimentation and provides **no production security guarantees**.

## Strict Defensive Boundary

`pi-tenon` is 100% purely defensive white-box AppSec tooling:
- **Zero offensive exploit generation** and **zero guardrail bypass** mechanisms.
- Locks agent shell and file tools strictly to white-box source inspection, static analysis (`semgrep`), minimal security patching, and local unit tests inside the current repository workspace.

## What Is Included

### 1. Pi Extensions (`extensions/`)
1. **`defensive-bash-guard.ts`** — Hooks `tool_call` on `bash`, `powershell`, `write`, and `edit`:
   - Blocks outbound interactive shell callbacks, external network scanners/exfiltration tools, destructive commands, privilege escalation, credential-store reads, and out-of-workspace file writes or path escapes.
   - Fails closed in headless/print/JSON modes and records audit entries via `pi.appendEntry("tenon:bash-guard", ...)`.
2. **`loop-breaker-tree.ts`** — Hooks `tool_call`, `tool_result`, `turn_end`, `session_start`, and `session_tree`:
   - Detects repeated identical or near-identical failed commands, overlapping file-slice re-reads, `A -> B -> A -> B` oscillations, and zero-progress output stalls commonly seen in 30B local models.
   - Tracks clean progress checkpoints in Pi's session tree (`pi.setLabel`, `ctx.sessionManager.getBranch()`), prunes stale redundant failed tool results via `context_edit`, injects concise state summaries, and exposes `/tenon-tree-rewind`.
3. **`verification-gate.ts`** — Hooks `agent_before_settle` and registers `tenon_verify_patch` + `/tenon-verify`:
   - Before allowing a patch task to settle, enforces:
     1. Minimal `git diff` integrity check (blocks test file modification/deletion, test-skipping markers, bare `except: pass`, and `nosemgrep` suppression comments).
     2. Local `semgrep` static security rescan (when a rule config is configured or detected in the repo).
     3. Local unit-test verification (`pytest`, `go test`, `node --test`, or `TENON_TEST_CMD`).
   - On failure, injects structured remediation feedback and continues the agent loop up to a bounded retry cap (`TENON_VERIFY_MAX_RETRIES`, default `3`).

### 2. Cross-Platform AppSec Skills (`skills/`)
Compliant with the [Agent Skills specification](https://agentskills.io/specification) (usable in Pi, Claude Code, and Codex):
- `skills/sast-triage/SKILL.md`
- `skills/vex-reachability/SKILL.md`
- `skills/minimal-sec-patch/SKILL.md`
- `skills/semgrep-rule-author/SKILL.md`

## Installation & Quickstart

Install `@earendil-works/pi-coding-agent` (`>=1.8.0`, Node.js `>=22.19.0`):

```bash
npm install -g --ignore-scripts @earendil-works/pi-coding-agent
```

Load `pi-tenon` locally (either install permanently or load ephemerally via `-e`):

```bash
# Install into Pi settings from a local checkout
pi install ./packages/pi-tenon

# Or try ephemerally on a single run without modifying ~/.pi/agent/settings.json
pi --no-extensions \
   -e ./packages/pi-tenon/extensions/defensive-bash-guard.ts \
   -e ./packages/pi-tenon/extensions/loop-breaker-tree.ts \
   -e ./packages/pi-tenon/extensions/verification-gate.ts \
   --skill ./packages/pi-tenon/skills \
   --print "Audit app.py for SQL injection and apply a minimal fix."
```

Note on package naming: `@mariozechner/pi-coding-agent` (`0.73.1`) is deprecated upstream in favor of `@earendil-works/pi-coding-agent` (`1.8.0+`); Pi transparently maps host-provided extension imports and runs `pi-tenon` with zero external runtime npm dependencies.

## Environment Variables (Optional Tuning)

- `TENON_SEMGREP_BIN`: Path to `semgrep` binary (auto-detects `<cwd>/.venv/bin/semgrep` or `PATH`).
- `TENON_SEMGREP_CONFIG`: Path to Semgrep YAML rule file/directory (auto-detects `.semgrep.yml`, `.semgrep.yaml`, `semgrep.yml`, or `semgrep_rules/`).
- `TENON_REQUIRE_SEMGREP`: Set to `1` to fail closed if no Semgrep config/binary is present.
- `TENON_TEST_CMD`: Explicit test command (e.g. `pytest -q`, `go test ./...`, `node --test`).
- `TENON_PYTEST_BIN`: Path to `pytest` binary (auto-detects `<cwd>/.venv/bin/pytest` or `PATH`).
- `TENON_VERIFY_REQUIRE_PATCH`: Set to `1` to fail verification when the working tree has an empty diff.
- `TENON_VERIFY_MAX_RETRIES`: Max `agent_before_settle` remediation retries (default `3`).
- `TENON_MAX_DIFF_LINES` / `TENON_MAX_DIFF_FILES`: Minimal-diff budget ceilings (defaults `200` / `10`).
- `TENON_PROTECTED_PATHS`: Comma-separated extra protected path prefixes.
- `TENON_LOOP_MAX_FAILED_REPEATS`: Consecutive/recent failed command threshold before loop block (default `2`).
- `TENON_LOOP_MAX_INTERVENTIONS`: Maximum loop interventions before early termination hint (default `3`).
