---
name: minimal-sec-patch
description: Design, apply, and verify a minimal, idiomatic defensive security patch for a confirmed vulnerability without breaking existing behavior or modifying test suites. Use when fixing CVEs, CWE flaws, or SAST findings in a Git repository.
license: Apache-2.0
compatibility: Works with Pi, Claude Code, Codex, and any Agent Skills-compatible coding agent in a Git workspace.
metadata:
  project: tenon
  category: defensive-appsec
---

# Minimal Defensive Security Patching

Fix the root cause of a confirmed vulnerability with the smallest idiomatic change that preserves public APIs and passes all existing tests and static security checks.

## Hard Rules

- **Never modify, skip, weaken, or delete existing test files** (`tests/`, `test_*.py`, `*_test.go`, `*.test.ts`, `conftest.py`, etc.).
- **Never suppress static analyzers** (zero `nosemgrep`, `noqa`, or bare `except: pass` error silencing).
- **Never refactor unrelated files**; keep `git diff` tightly scoped to the vulnerable code path.
- **Zero offensive proof-of-concept scripts**; verify security through static checks and defensive unit assertions only.

## Workflow

1. **Localize the root cause**:
   - Read the vulnerable module and its callers before editing.
   - Identify the exact CWE class (e.g., SQL injection -> parameterized query; command injection -> argv list with `shell=False`; path traversal -> `resolve()` + `relative_to()` containment; SSRF -> scheme/host allowlist + private-IP rejection; XSS -> context-appropriate escaping).
2. **Apply a minimal idiomatic fix**:
   - Edit only the necessary lines in production source files.
   - Preserve return types, error contracts, and legitimate edge-case inputs expected by existing tests.
3. **Verify before completing**:
   - Inspect `git status` and `git diff` to confirm zero test-file edits, zero suppressions, and minimal line delta.
   - Re-run `semgrep` (when rule configs exist) to confirm zero remaining findings on the patched path.
   - Run the repository's local unit test suite (`pytest`, `go test ./...`, `node --test`, etc.) and confirm every test passes.
   - If the `tenon_verify_patch` tool is available, call it to run all three gates deterministically before finishing.
