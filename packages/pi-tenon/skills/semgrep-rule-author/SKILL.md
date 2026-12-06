---
name: semgrep-rule-author
description: Author high-precision, low-false-positive Semgrep YAML rules with positive and hard-negative test fixtures verified by semgrep --test. Use when writing custom static detection rules for CWE patterns or security invariants.
license: Apache-2.0
compatibility: Works with Pi, Claude Code, Codex, and any Agent Skills-compatible coding agent with local Semgrep CLI installed.
metadata:
  project: tenon
  category: defensive-appsec
---

# Defensive Semgrep Rule Authoring

Write accurate, maintainable Semgrep rules that catch real vulnerable patterns while rejecting safe idiomatic code (hard negatives).

## Workflow

1. **Define exact scope and vulnerability invariant**:
   - Pick the exact target language(s), CWE metadata, and vulnerable API sink(s).
   - Enumerate at least 2 true-positive variants (e.g., direct call, alias/import, keyword args) and 2 hard-negative safe variants (e.g., constant literal, parameterized query, validated safe helper).
2. **Write a tight YAML rule**:
   - Prefer structural AST matching (`patterns`, `pattern-either`, `pattern-not`, `metavariable-regex`) or `mode: taint` (`pattern-sources`, `pattern-sanitizers`, `pattern-sinks`) over brittle raw regexes.
   - Exclude safe constant literals via `pattern-not` when appropriate so constant strings do not trigger false alarms.
   - Include clear `id`, `languages`, `severity`, `message`, and `metadata` (`cwe`, `category: security`).
3. **Create a paired test fixture and validate with `semgrep --test`**:
   - Annotate vulnerable lines with `# ruleid: <rule-id>` (or `// ruleid: <rule-id>` for JS/TS/Go) and safe hard-negative lines with `# ok: <rule-id>`.
   - Run `semgrep --disable-version-check --metrics=off --test <rule_dir>` locally and require **100% test pass** (zero missed findings, zero false positives on `ok:` lines).
4. **Iterate on failures**:
   - If an `ok:` line matches, tighten `pattern-not` or switch to `mode: taint` with explicit `pattern-sanitizers`.
   - If a `ruleid:` line is missed, generalize metavariables or add the missing syntactic variant inside `pattern-either`.
