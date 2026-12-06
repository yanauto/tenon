# Changelog

## [0.1.0] - 2026-12-07

- Initial experimental release of `pi-tenon` on `@earendil-works/pi-coding-agent` (`1.8.0`).
- Added `defensive-bash-guard` extension hooking `tool_call` on `bash`, `powershell`, `write`, and `edit` to enforce strictly defensive white-box workspace boundaries.
- Added `loop-breaker-tree` extension hooking `tool_call`, `tool_result`, `turn_end`, and session tree navigation to stop repeated failed commands, overlapping file reads, oscillations, and zero-progress stalls.
- Added `verification-gate` extension hooking `agent_before_settle` plus `tenon_verify_patch` tool to enforce minimal `git diff` integrity, anti-test-tampering checks, `semgrep` rescans, and local unit-test verification.
- Added four cross-platform Agent Skills (`sast-triage`, `vex-reachability`, `minimal-sec-patch`, `semgrep-rule-author`).
