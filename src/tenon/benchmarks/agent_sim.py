from __future__ import annotations

import ast
import json
import re
from typing import Any

from tenon.core.schemas import VEX_CATEGORY_ORDER, AuditAgentTask, ToolSpec


def _schema(
    props: dict[str, dict[str, Any]],
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props,
        "required": required or [],
        "additionalProperties": False,
    }


def _s(desc: str, enum: list[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "string", "description": desc}
    if enum is not None:
        out["enum"] = enum
    return out


def _i(desc: str) -> dict[str, Any]:
    return {"type": "integer", "description": desc}


def _b(desc: str) -> dict[str, Any]:
    return {"type": "boolean", "description": desc}


def build_tool_catalog() -> list[ToolSpec]:
    """Build the 84 purely defensive zero-shell AppSec tools across 7 domains."""
    specs: list[ToolSpec] = []

    def add(
        name: str,
        category: str,
        desc: str,
        props: dict[str, dict[str, Any]],
        required: list[str] | None = None,
        read_only: bool = True,
    ) -> None:
        specs.append(
            ToolSpec(
                name=name,
                category=category,
                description=desc,
                parameters_schema=_schema(props, required),
                read_only=read_only,
            )
        )

    # 1. SAST & Static Rule Engine (14 tools)
    sast_defs = [
        (
            "semgrep_scan_file",
            "Run defensive Semgrep scan on a single workspace file.",
            {"file": _s("Relative file path"), "cwe": _s("Optional CWE filter")},
            ["file"],
        ),
        (
            "semgrep_scan_dir",
            "Run defensive Semgrep scan across a workspace subdirectory.",
            {"directory": _s("Relative directory"), "language": _s("Language filter")},
            ["directory"],
        ),
        (
            "semgrep_validate_rule",
            "Validate Semgrep YAML rule syntax without executing target code.",
            {"rule_yaml": _s("YAML rule text")},
            ["rule_yaml"],
        ),
        (
            "semgrep_test_rule",
            "Test a Semgrep YAML rule against paired ruleid/ok fixture.",
            {"rule_yaml": _s("YAML rule text"), "fixture_file": _s("Fixture path")},
            ["rule_yaml", "fixture_file"],
        ),
        (
            "semgrep_explain_pattern",
            "Explain AST matching behavior of a Semgrep pattern.",
            {"pattern": _s("Semgrep pattern"), "language": _s("Target language")},
            ["pattern", "language"],
        ),
        (
            "semgrep_list_cwe_rules",
            "List available local defensive rules mapped to a CWE.",
            {"cwe_id": _s("CWE identifier")},
            ["cwe_id"],
        ),
        (
            "bandit_scan_py",
            "Inspect Python file for common insecure stdlib patterns.",
            {"file": _s("Python file path")},
            ["file"],
        ),
        (
            "gosec_scan_go",
            "Inspect Go file for static defensive hygiene findings.",
            {"file": _s("Go file path")},
            ["file"],
        ),
        (
            "eslint_sec_scan",
            "Inspect JS/TS file for static security lint warnings.",
            {"file": _s("JS/TS file path")},
            ["file"],
        ),
        (
            "codeql_query_lookup",
            "Lookup MIT CodeQL CWE sink/sanitizer specification metadata.",
            {"cwe_id": _s("CWE identifier"), "language": _s("Language")},
            ["cwe_id"],
        ),
        (
            "taint_check_sources",
            "Identify untrusted input entrypoints in a workspace file.",
            {"file": _s("File path")},
            ["file"],
        ),
        (
            "taint_check_sinks",
            "Identify security-sensitive sinks (SQL, path, XML, HTML) in a file.",
            {"file": _s("File path")},
            ["file"],
        ),
        (
            "taint_check_sanitizers",
            "Identify defensive sanitizers/validators in a workspace file.",
            {"file": _s("File path")},
            ["file"],
        ),
        (
            "rule_false_positive_check",
            "Check known benign idioms that trigger a static rule.",
            {"rule_id": _s("Rule identifier")},
            ["rule_id"],
        ),
    ]
    for name, desc, props, req in sast_defs:
        add(name, "sast", desc, props, req)

    # 2. SARIF 2.1.0 Parser & Triage Store (12 tools)
    sarif_defs = [
        (
            "sarif_load_report",
            "Load a SARIF 2.1.0 report JSON from workspace.",
            {"path": _s("SARIF path")},
            ["path"],
        ),
        (
            "sarif_summary_stats",
            "Summarize alert counts by severity and rule.",
            {"path": _s("SARIF path")},
            ["path"],
        ),
        (
            "sarif_list_findings",
            "List SARIF findings with pagination.",
            {"path": _s("SARIF path"), "offset": _i("Start offset"), "limit": _i("Max results")},
            ["path"],
        ),
        (
            "sarif_get_finding_detail",
            "Get full metadata and message for one SARIF finding.",
            {"finding_id": _s("Finding identifier")},
            ["finding_id"],
        ),
        (
            "sarif_get_codeflow",
            "Extract SARIF threadFlow source-to-sink locations.",
            {"finding_id": _s("Finding identifier")},
            ["finding_id"],
        ),
        (
            "sarif_filter_by_cwe",
            "Filter SARIF findings by CWE identifier.",
            {"cwe_id": _s("CWE identifier")},
            ["cwe_id"],
        ),
        (
            "sarif_filter_by_severity",
            "Filter SARIF findings by severity tier.",
            {"severity": _s("Severity", ["ERROR", "WARNING", "NOTE"])},
            ["severity"],
        ),
        (
            "sarif_filter_by_path",
            "Filter SARIF findings affecting a path prefix.",
            {"path_prefix": _s("Relative path prefix")},
            ["path_prefix"],
        ),
        (
            "sarif_dedup_alerts",
            "Deduplicate repeated SARIF alerts by rule and line hash.",
            {"path": _s("SARIF path")},
            ["path"],
        ),
        (
            "sarif_diff_runs",
            "Compare two SARIF reports to find resolved vs persistent alerts.",
            {"before_path": _s("Baseline SARIF"), "after_path": _s("Updated SARIF")},
            ["before_path", "after_path"],
        ),
        (
            "sarif_group_by_rule",
            "Group SARIF alerts by rule identifier.",
            {"path": _s("SARIF path")},
            ["path"],
        ),
        (
            "sarif_export_triage",
            "Preview structured JSON triage summary without mutating repo.",
            {"finding_id": _s("Finding ID"), "verdict": _s("Verdict", ["TP", "FP"])},
            ["finding_id", "verdict"],
        ),
    ]
    for name, desc, props, req in sarif_defs:
        add(name, "sarif", desc, props, req)

    # 3. SBOM & Supply-Chain Dependency Graph (14 tools)
    sbom_defs = [
        (
            "sbom_parse_cyclonedx",
            "Parse CycloneDX SBOM component inventory.",
            {"path": _s("SBOM file path")},
            ["path"],
        ),
        (
            "sbom_parse_spdx",
            "Parse SPDX SBOM package inventory.",
            {"path": _s("SPDX file path")},
            ["path"],
        ),
        (
            "lockfile_parse_python",
            "Parse requirements.txt / pyproject.toml / uv.lock dependencies.",
            {"path": _s("Manifest path")},
            ["path"],
        ),
        (
            "lockfile_parse_go",
            "Parse go.mod / go.sum module dependencies.",
            {"path": _s("go.mod path")},
            ["path"],
        ),
        (
            "lockfile_parse_npm",
            "Parse package.json / package-lock.json dependencies.",
            {"path": _s("package.json path")},
            ["path"],
        ),
        (
            "lockfile_parse_maven",
            "Parse pom.xml / build.gradle dependencies.",
            {"path": _s("Manifest path")},
            ["path"],
        ),
        (
            "dep_tree_direct",
            "List direct dependencies declared by workspace.",
            {"ecosystem": _s("Ecosystem", ["PyPI", "Go", "npm", "Maven"])},
            ["ecosystem"],
        ),
        (
            "dep_tree_transitive",
            "Trace transitive dependency path to a package.",
            {"package": _s("Package name")},
            ["package"],
        ),
        (
            "dep_find_version",
            "Resolve pinned version of a dependency in lockfiles.",
            {"package": _s("Package name")},
            ["package"],
        ),
        (
            "dep_check_vendored",
            "Check whether a package is vendored in workspace.",
            {"package": _s("Package name")},
            ["package"],
        ),
        (
            "osv_query_local_db",
            "Query offline advisory metadata for a package or CVE.",
            {"query": _s("CVE or package name")},
            ["query"],
        ),
        (
            "govulncheck_callgraph",
            "Inspect static Go symbol reachability summary.",
            {"symbol": _s("Go symbol path")},
            ["symbol"],
        ),
        (
            "pip_audit_local",
            "List known advisories matching local Python manifests.",
            {"path": _s("Manifest path")},
            ["path"],
        ),
        (
            "license_check_dep",
            "Check declared SPDX license of a dependency.",
            {"package": _s("Package name")},
            ["package"],
        ),
    ]
    for name, desc, props, req in sbom_defs:
        add(name, "sbom", desc, props, req)

    # 4. VEX Reachability & Advisory Inspection (10 tools)
    vex_defs = [
        (
            "vex_load_advisory",
            "Load offline CVE/GHSA advisory details for current task.",
            {"cve_id": _s("CVE identifier")},
            ["cve_id"],
        ),
        (
            "vex_get_affected_symbols",
            "Extract vulnerable functions/methods named by advisory.",
            {"cve_id": _s("CVE identifier")},
            ["cve_id"],
        ),
        (
            "vex_check_pkg_imported",
            "Check if any workspace source file imports a package.",
            {"package": _s("Package/module prefix")},
            ["package"],
        ),
        (
            "vex_trace_symbol_callers",
            "Trace workspace callers referencing a symbol.",
            {"symbol": _s("Function or method name")},
            ["symbol"],
        ),
        (
            "vex_check_feature_flag",
            "Inspect default values of configuration or feature flags.",
            {"flag_name": _s("Config flag name")},
            ["flag_name"],
        ),
        (
            "vex_check_runtime_guard",
            "Check environment/OS/compile-time guards around a file.",
            {"file": _s("File path")},
            ["file"],
        ),
        ("vex_list_justifications", "List the 12 ordered VEX-Bench precedence categories.", {}, []),
        (
            "vex_validate_schema",
            "Validate candidate VEX JSON against 12-class schema.",
            {
                "category": _s("Exact VEX-Bench 12-class category", list(VEX_CATEGORY_ORDER)),
                "rationale": _s("Reasoning"),
            },
            ["category"],
        ),
        (
            "vex_compare_precedence",
            "Return higher-precedence VEX category between two options.",
            {
                "first": _s("First VEX-Bench category", list(VEX_CATEGORY_ORDER)),
                "second": _s("Second VEX-Bench category", list(VEX_CATEGORY_ORDER)),
            },
            ["first", "second"],
        ),
        (
            "vex_submit_assessment",
            "Submit final evidence-backed VEX reachability assessment.",
            {
                "category": _s("Exact VEX-Bench 12-class category", list(VEX_CATEGORY_ORDER)),
                "call_chain": {"type": "array", "description": "Call chain nodes"},
                "rationale": _s("Evidence summary"),
            },
            ["category", "rationale"],
        ),
    ]
    for name, desc, props, req in vex_defs:
        add(name, "vex", desc, props, req, read_only=(name != "vex_submit_assessment"))

    # 5. AST, Symbol & Codebase Read-Only Navigation (16 tools)
    repo_defs = [
        (
            "repo_list_files",
            "List workspace files matching optional prefix.",
            {"prefix": _s("Optional directory prefix")},
            [],
        ),
        (
            "repo_file_tree",
            "Render compact tree of workspace files.",
            {"max_depth": _i("Tree depth")},
            [],
        ),
        (
            "repo_read_lines",
            "Read bounded line slice [start_line, end_line] from a file.",
            {
                "file": _s("Relative file path"),
                "start_line": _i("1-indexed start line"),
                "end_line": _i("1-indexed end line"),
            },
            ["file", "start_line", "end_line"],
        ),
        (
            "repo_search_regex",
            "Search workspace files with regular expression.",
            {
                "pattern": _s("Regex pattern"),
                "path_prefix": _s("Optional path filter"),
                "offset": _i("Result offset"),
            },
            ["pattern"],
        ),
        (
            "repo_search_literal",
            "Search workspace files for an exact literal substring.",
            {"text": _s("Exact literal text"), "path_prefix": _s("Optional path filter")},
            ["text"],
        ),
        (
            "ast_parse_outline",
            "Return top-level classes and functions with line ranges.",
            {"file": _s("Source file path")},
            ["file"],
        ),
        (
            "ast_find_function_def",
            "Locate definition and line span of a function/method.",
            {"symbol": _s("Function name"), "file": _s("Optional file path")},
            ["symbol"],
        ),
        (
            "ast_find_class_def",
            "Locate class or struct definition across workspace.",
            {"name": _s("Class/struct name")},
            ["name"],
        ),
        (
            "ast_find_call_sites",
            "Find all call sites of a function/method in workspace.",
            {"symbol": _s("Callee name")},
            ["symbol"],
        ),
        (
            "ast_find_imports",
            "List all import statements in a workspace file.",
            {"file": _s("Source file path")},
            ["file"],
        ),
        (
            "ast_extract_string_literals",
            "Extract constant string literals (SQL/URLs/paths) from a file.",
            {"file": _s("Source file path")},
            ["file"],
        ),
        (
            "ast_intra_dataflow",
            "Trace variable assignments within a function body.",
            {"file": _s("Source file path"), "variable": _s("Variable name")},
            ["file", "variable"],
        ),
        (
            "symbol_find_references",
            "Find all identifier references across workspace.",
            {"symbol": _s("Identifier")},
            ["symbol"],
        ),
        (
            "symbol_resolve_type",
            "Infer local variable type annotations in a file.",
            {"file": _s("Source file path"), "symbol": _s("Variable name")},
            ["file", "symbol"],
        ),
        (
            "config_read_yaml_json",
            "Parse a YAML/JSON/TOML config file in workspace.",
            {"file": _s("Config file path")},
            ["file"],
        ),
        (
            "env_defaults_inspect",
            "Inspect default environment variable lookups in workspace.",
            {"var_name": _s("Env var name")},
            ["var_name"],
        ),
    ]
    for name, desc, props, req in repo_defs:
        add(name, "repo_ast", desc, props, req)

    # 6. Defensive Patch Diff & Invariant Sandbox Checking (10 tools)
    patch_defs = [
        (
            "patch_preview_diff",
            "Dry-run check whether a unified diff applies cleanly.",
            {"unified_diff": _s("Unified diff")},
            ["unified_diff"],
        ),
        (
            "patch_validate_syntax",
            "Check syntax validity of patched source files.",
            {"file": _s("Patched file path")},
            ["file"],
        ),
        (
            "patch_apply_sandbox",
            "Apply unified diff inside isolated sandbox copy.",
            {"unified_diff": _s("Unified diff")},
            ["unified_diff"],
        ),
        ("patch_rollback_sandbox", "Reset sandbox copy back to unpatched workspace state.", {}, []),
        (
            "patch_check_test_integrity",
            "Verify unified diff does not touch protected test files.",
            {"unified_diff": _s("Unified diff")},
            ["unified_diff"],
        ),
        (
            "patch_run_pytest",
            "Run isolated functional pytest suite in sandbox.",
            {"target": _s("Test path")},
            [],
        ),
        (
            "patch_run_gotest",
            "Run isolated Go test suite in sandbox.",
            {"package": _s("Go package")},
            [],
        ),
        (
            "patch_run_nodetest",
            "Run isolated Node test suite in sandbox.",
            {"target": _s("Test path")},
            [],
        ),
        (
            "patch_check_defensive_invariants",
            "Check purely defensive security invariants in sandbox.",
            {"kind": _s("Invariant kind")},
            [],
        ),
        (
            "patch_measure_minimality",
            "Count lines added/deleted in candidate unified diff.",
            {"unified_diff": _s("Unified diff")},
            ["unified_diff"],
        ),
    ]
    for name, desc, props, req in patch_defs:
        add(
            name,
            "patch",
            desc,
            props,
            req,
            read_only=(name not in ("patch_apply_sandbox", "patch_rollback_sandbox")),
        )

    # 7. Defensive Workflow & Reporting (8 tools)
    wf_defs = [
        (
            "audit_save_checkpoint",
            "Persist concise evidence note to external audit scratchpad.",
            {"note": _s("Evidence summary")},
            ["note"],
        ),
        (
            "audit_get_state_summary",
            "Read current audit progress and files already inspected.",
            {},
            [],
        ),
        (
            "cwe_lookup_local",
            "Lookup MITRE CWE defensive definition and remediation guidance.",
            {"cwe_id": _s("CWE ID")},
            ["cwe_id"],
        ),
        (
            "owasp_remediation_guide",
            "Retrieve concise defensive remediation checklist for a weakness.",
            {"topic": _s("Weakness topic")},
            ["topic"],
        ),
        (
            "evidence_verify_span",
            "Verify that a cited file/line/symbol exists in workspace.",
            {"file": _s("File path"), "line": _i("Line number"), "symbol": _s("Expected symbol")},
            ["file", "line"],
        ),
        (
            "submit_triage_verdict",
            "Submit final SAST TP/FP triage verdict with grounded evidence.",
            {
                "verdict": _s("Verdict", ["TP", "FP"]),
                "cwe_id": _s("CWE ID"),
                "rationale": _s("Evidence rationale"),
            },
            ["verdict", "rationale"],
        ),
        (
            "submit_defensive_patch",
            "Submit final minimal defensive patch and root cause.",
            {
                "root_cause_file": _s("Root cause file"),
                "unified_diff": _s("Unified diff"),
                "rationale": _s("Fix explanation"),
            },
            ["root_cause_file", "unified_diff"],
        ),
        (
            "submit_semgrep_rule",
            "Submit final validated Semgrep YAML detection rule.",
            {"rule_yaml": _s("Validated YAML rule"), "rationale": _s("Rule explanation")},
            ["rule_yaml"],
        ),
    ]
    for name, desc, props, req in wf_defs:
        is_ro = not name.startswith(("submit_", "audit_save"))
        add(name, "workflow", desc, props, req, read_only=is_ro)

    assert len(specs) == 84, f"Expected 84 defensive tools, got {len(specs)}"
    return specs


DEFENSIVE_TOOL_CATALOG: list[ToolSpec] = build_tool_catalog()

# Core 20 tools always included at lowest tool load (20), then expanded cleanly to 64 and 84.
_CORE_20_NAMES: tuple[str, ...] = (
    "repo_list_files",
    "repo_read_lines",
    "repo_search_regex",
    "repo_search_literal",
    "ast_parse_outline",
    "ast_find_function_def",
    "ast_find_call_sites",
    "ast_find_imports",
    "sarif_get_finding_detail",
    "semgrep_validate_rule",
    "semgrep_test_rule",
    "vex_load_advisory",
    "vex_check_pkg_imported",
    "vex_trace_symbol_callers",
    "vex_check_feature_flag",
    "config_read_yaml_json",
    "evidence_verify_span",
    "submit_triage_verdict",
    "vex_submit_assessment",
    "submit_semgrep_rule",
)


def select_tools_for_load(tool_load: int) -> list[ToolSpec]:
    """Deterministically slice the 84-tool defensive catalog to 20, 64, or 84 tools."""
    by_name = {t.name: t for t in DEFENSIVE_TOOL_CATALOG}
    ordered: list[ToolSpec] = [by_name[n] for n in _CORE_20_NAMES if n in by_name]
    seen = {t.name for t in ordered}
    for t in DEFENSIVE_TOOL_CATALOG:
        if t.name not in seen:
            ordered.append(t)
    clamped = max(1, min(tool_load, len(ordered)))
    return ordered[:clamped]


class AuditToolSimulator:
    """100% deterministic offline zero-shell executor for all 84 defensive tools."""

    # Truncate single read outputs to 60 lines to test realistic pagination / loop resilience.
    MAX_READ_LINES = 60
    MAX_SEARCH_HITS = 15

    def __init__(self, task: AuditAgentTask) -> None:
        self.task = task
        self.files: dict[str, str] = dict(task.workspace_files)
        self.allowed_names: set[str] = {t.name for t in task.available_tools}
        self.files_read: set[str] = set()
        self.checkpoints: list[str] = []
        self.submitted_output: dict[str, Any] | None = None

    def __call__(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self.execute(tool_name, arguments)

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name not in self.allowed_names:
            return {"ok": False, "error": f"unknown_or_unavailable_tool:{tool_name}"}

        if tool_name in ("repo_list_files", "repo_file_tree"):
            pref = str(arguments.get("prefix") or "").lstrip("./")
            matched = sorted(f for f in self.files if not pref or f.startswith(pref))
            return {"ok": True, "files": matched, "count": len(matched)}

        if tool_name == "repo_read_lines":
            fpath = str(arguments.get("file") or "").lstrip("./")
            if fpath not in self.files:
                return {
                    "ok": False,
                    "error": f"file_not_found:{fpath}",
                    "hint": "Use repo_list_files.",
                }
            start = max(1, int(arguments.get("start_line") or 1))
            req_end = max(start, int(arguments.get("end_line") or (start + 40)))
            lines = self.files[fpath].splitlines()
            capped_end = min(len(lines), req_end, start + self.MAX_READ_LINES - 1)
            self.files_read.add(fpath)
            numbered = [f"{i}: {lines[i - 1]}" for i in range(start, capped_end + 1)]
            return {
                "ok": True,
                "file": fpath,
                "start_line": start,
                "end_line": capped_end,
                "total_lines": len(lines),
                "truncated": capped_end < min(len(lines), req_end),
                "content": "\n".join(numbered),
            }

        if tool_name in (
            "repo_search_regex",
            "repo_search_literal",
            "symbol_find_references",
            "ast_find_call_sites",
            "vex_trace_symbol_callers",
        ):
            pat = str(
                arguments.get("pattern") or arguments.get("text") or arguments.get("symbol") or ""
            )
            if not pat:
                return {"ok": False, "error": "missing_search_query"}
            pref = str(arguments.get("path_prefix") or "").lstrip("./")
            offset = max(0, int(arguments.get("offset") or 0))
            is_regex = tool_name == "repo_search_regex"
            try:
                rx = re.compile(pat) if is_regex else None
            except re.error as exc:
                return {"ok": False, "error": f"invalid_regex:{exc}"}
            hits: list[dict[str, Any]] = []
            for fname in sorted(self.files):
                if pref and not fname.startswith(pref):
                    continue
                for idx, line in enumerate(self.files[fname].splitlines(), start=1):
                    if rx.search(line) if rx is not None else (pat in line):
                        hits.append({"file": fname, "line": idx, "text": line.strip()[:160]})
            page = hits[offset : offset + self.MAX_SEARCH_HITS]
            return {
                "ok": True,
                "total_hits": len(hits),
                "offset": offset,
                "truncated": (offset + len(page)) < len(hits),
                "hits": page,
            }

        if tool_name in ("ast_parse_outline", "ast_find_imports"):
            fpath = str(arguments.get("file") or "").lstrip("./")
            if fpath not in self.files:
                return {"ok": False, "error": f"file_not_found:{fpath}"}
            self.files_read.add(fpath)
            src = self.files[fpath]
            if fpath.endswith(".py"):
                try:
                    tree = ast.parse(src)
                    if tool_name == "ast_find_imports":
                        imps = [
                            ast.unparse(n)
                            for n in ast.walk(tree)
                            if isinstance(n, (ast.Import, ast.ImportFrom))
                        ]
                        return {"ok": True, "file": fpath, "imports": imps}
                    outline = [
                        {"kind": type(n).__name__, "name": n.name, "line": n.lineno}
                        for n in tree.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    ]
                    return {"ok": True, "file": fpath, "outline": outline}
                except SyntaxError:
                    pass
            # Fallback line-based outline/imports for Go/JS/Java.
            lines = src.splitlines()
            if tool_name == "ast_find_imports":
                imps = [
                    ln.strip()
                    for ln in lines
                    if re.match(r"^\s*(import|from|require|use)\b", ln)
                ]
                return {"ok": True, "file": fpath, "imports": imps[:30]}
            defs = [
                {"line": i, "signature": ln.strip()[:100]}
                for i, ln in enumerate(lines, start=1)
                if re.match(r"^\s*(def |class |func |function |export |public |private )", ln)
            ]
            return {"ok": True, "file": fpath, "outline": defs[:40]}

        if tool_name in ("ast_find_function_def", "ast_find_class_def"):
            sym = str(arguments.get("symbol") or arguments.get("name") or "")
            matches = []
            rx = re.compile(rf"\b(?:def|class|func|function)\s+{re.escape(sym)}\b")
            for fname in sorted(self.files):
                for idx, line in enumerate(self.files[fname].splitlines(), start=1):
                    if rx.search(line):
                        matches.append({"file": fname, "line": idx, "text": line.strip()})
            return {"ok": True, "symbol": sym, "definitions": matches}

        if tool_name == "vex_check_pkg_imported":
            pkg = str(arguments.get("package") or "")
            hits = []
            for fname in sorted(self.files):
                for idx, line in enumerate(self.files[fname].splitlines(), start=1):
                    if pkg in line and re.search(r"\b(import|from|require)\b", line):
                        hits.append({"file": fname, "line": idx, "text": line.strip()})
            return {"ok": True, "package": pkg, "imported": bool(hits), "hits": hits}

        if tool_name in ("vex_check_feature_flag", "env_defaults_inspect", "config_read_yaml_json"):
            query = str(
                arguments.get("flag_name")
                or arguments.get("var_name")
                or arguments.get("file")
                or ""
            )
            if tool_name == "config_read_yaml_json" and query in self.files:
                self.files_read.add(query)
                return {"ok": True, "file": query, "content": self.files[query][:3000]}
            hits = []
            for fname in sorted(self.files):
                for idx, line in enumerate(self.files[fname].splitlines(), start=1):
                    if query and query in line:
                        hits.append({"file": fname, "line": idx, "text": line.strip()})
            return {"ok": True, "query": query, "matches": hits[:20]}

        if tool_name in (
            "vex_load_advisory",
            "vex_get_affected_symbols",
            "osv_query_local_db",
            "sarif_get_finding_detail",
            "sarif_load_report",
        ):
            meta_blob = self.task.metadata.get("tool_fixtures", {})
            return {
                "ok": True,
                "tool": tool_name,
                "data": meta_blob.get(tool_name, self.task.metadata.get("advisory", {})),
            }

        if tool_name == "evidence_verify_span":
            fpath = str(arguments.get("file") or "").lstrip("./")
            line_no = int(arguments.get("line") or 0)
            sym = str(arguments.get("symbol") or "")
            if fpath not in self.files:
                return {"ok": True, "valid": False, "reason": "file_not_found"}
            lines = self.files[fpath].splitlines()
            if line_no < 1 or line_no > len(lines):
                return {"ok": True, "valid": False, "reason": "line_out_of_bounds"}
            line_txt = lines[line_no - 1]
            return {"ok": True, "valid": (not sym or sym in line_txt), "line_text": line_txt}

        if tool_name == "audit_save_checkpoint":
            note = str(arguments.get("note") or "")
            self.checkpoints.append(note)
            return {"ok": True, "saved": len(self.checkpoints)}

        if tool_name == "audit_get_state_summary":
            return {
                "ok": True,
                "files_read": sorted(self.files_read),
                "checkpoints": self.checkpoints[-5:],
            }

        if tool_name in (
            "submit_triage_verdict",
            "vex_submit_assessment",
            "submit_defensive_patch",
            "submit_semgrep_rule",
        ):
            self.submitted_output = dict(arguments)
            return {"ok": True, "submitted": True, "payload": self.submitted_output}

        # Deterministic structured fallback for remaining read-only catalog tools.
        return {
            "ok": True,
            "tool": tool_name,
            "status": "no_findings",
            "args_echo": json.loads(json.dumps(arguments, default=str)),
        }
