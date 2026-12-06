from __future__ import annotations

import ast
import copy
import json
import re
import sys
from collections import defaultdict
from types import FrameType
from typing import Any, Final

from rank_bm25 import BM25Okapi

from tenon.core.interfaces import ToolExecutor
from tenon.core.schemas import ToolSpec

DEFAULT_CORE_TOOL_NAMES: Final[tuple[str, ...]] = (
    # Real 84-tool defensive catalog core inspection & submission primitives.
    "repo_list_files",
    "repo_read_lines",
    "repo_search_literal",
    "repo_search_regex",
    "submit_triage_verdict",
    "vex_submit_assessment",
    "submit_defensive_patch",
    "submit_semgrep_rule",
    # Core read-only domain inspection entrypoints (included when max_core_tools >= 12).
    "sarif_get_finding_detail",
    "vex_load_advisory",
    "vex_check_pkg_imported",
    "vex_trace_symbol_callers",
    # Generic / legacy aliases for custom catalogs.
    "read_file_lines",
    "search_symbol",
    "list_files",
    "run_semgrep_scan",
    "submit_verdict",
)

META_TOOL_NAMES: Final[frozenset[str]] = frozenset(
    {"search_defensive_tools", "describe_tool", "invoke_tool"}
)

CODEMODE_TOOL_NAMES: Final[frozenset[str]] = frozenset({"run_audit_script", "search_api"})

_MAX_RANGE_STEPS: Final[int] = 1000
_MAX_INT_LITERAL: Final[int] = 10**9
_MAX_CONTAINER_LEN: Final[int] = 50_000
_MAX_EXEC_STEPS: Final[int] = 1000

# Strict AST node allowlist: excludes FunctionDef, Lambda, Yield, GeneratorExp, Try, With,
# Raise, ClassDef, Import, While, Async*, Global, Nonlocal, Delete, Match, Pow, LShift, MatMult.
_ALLOWED_AST_NODES: Final[tuple[type[ast.AST], ...]] = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.AugAssign,
    ast.Pass,
    ast.Break,
    ast.Continue,
    ast.If,
    ast.For,
    ast.IfExp,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.comprehension,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.Subscript,
    ast.Slice,
    ast.Attribute,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.UnaryOp,
    ast.Not,
    ast.UAdd,
    ast.USub,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
    ast.Call,
    ast.keyword,
)

# Block runtime attribute-traversal sinks (notably str.format/format_map) and frame introspection.
_FORBIDDEN_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "format",
        "format_map",
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "ag_code",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "f_code",
        "tb_frame",
        "tb_next",
        "mro",
        "subclasses",
        "globals",
        "locals",
        "builtins",
        "closure",
        "func_globals",
    }
)

_FORBIDDEN_NAMES: Final[frozenset[str]] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "memoryview",
        "bytearray",
        "bytes",
        "format",
        "os",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "shutil",
        "pathlib",
        "sys",
    }
)


class CodeModeSecurityError(ValueError):
    """Raised when candidate Code-Mode Python violates the zero-shell AST allowlist."""


def _safe_range(*args: int) -> range:
    r = range(*args)
    if len(r) > _MAX_RANGE_STEPS:
        raise CodeModeSecurityError(
            f"range length ({len(r)}) exceeds Code-Mode limit ({_MAX_RANGE_STEPS})."
        )
    return r


def _safe_mod(left: Any, right: Any) -> Any:
    if isinstance(left, (str, bytes)) or isinstance(right, (str, bytes)):
        raise CodeModeSecurityError("String/bytes `%` formatting is forbidden in Code-Mode.")
    return left % right


class _SafeModRewriter(ast.NodeTransformer):
    # Rewrites `%` after validation so numeric modulo works while string `%` padding is blocked.
    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Mod):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="_tenon_safe_mod", ctx=ast.Load()),
                    args=[node.left, node.right],
                    keywords=[],
                ),
                node,
            )
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Mod):
            load_target = copy.deepcopy(node.target)
            if hasattr(load_target, "ctx"):
                load_target.ctx = ast.Load()
            return ast.copy_location(
                ast.Assign(
                    targets=[node.target],
                    value=ast.Call(
                        func=ast.Name(id="_tenon_safe_mod", ctx=ast.Load()),
                        args=[load_target, node.value],
                        keywords=[],
                    ),
                ),
                node,
            )
        return node


_SAFE_BUILTINS: Final[dict[str, Any]] = {
    "len": len,
    "min": min,
    "max": max,
    "sum": sum,
    "sorted": sorted,
    "enumerate": enumerate,
    "zip": zip,
    "range": _safe_range,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "any": any,
    "all": all,
    "abs": abs,
    "round": round,
    "isinstance": isinstance,
    "True": True,
    "False": False,
    "None": None,
}


def _tokenize_identifier(text: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [tok for tok in re.split(r"[^a-zA-Z0-9]+", spaced.lower()) if tok]


def tool_spec_to_openai_schema(tool: ToolSpec) -> dict[str, Any]:
    params = tool.parameters_schema or {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": f"[{tool.category}] {tool.description}",
            "parameters": params,
        },
    }


class BM25ToolRetriever:
    """Progressive-disclosure compressor: 3 meta-tools + core tools + dynamic schema promotion."""

    def __init__(
        self,
        tools: list[ToolSpec],
        *,
        core_tool_names: tuple[str, ...] = DEFAULT_CORE_TOOL_NAMES,
        max_core_tools: int = 8,
        max_active_tools: int = 16,
    ) -> None:
        self._tools_by_name: dict[str, ToolSpec] = {t.name: t for t in tools}
        self._tool_list: list[ToolSpec] = list(self._tools_by_name.values())
        self._core_names: list[str] = [
            name for name in core_tool_names if name in self._tools_by_name
        ][:max_core_tools]
        self._max_active_tools = max(len(META_TOOL_NAMES) + len(self._core_names), max_active_tools)
        self._promoted_names: list[str] = []

        corpus: list[list[str]] = []
        for tool in self._tool_list:
            param_keys = " ".join((tool.parameters_schema or {}).get("properties", {}).keys())
            doc = f"{tool.name} {tool.category} {tool.description} {param_keys}"
            tokens = _tokenize_identifier(doc) or [tool.name.lower()]
            corpus.append(tokens)
        self._bm25 = BM25Okapi(corpus) if corpus else None

    @property
    def total_tool_count(self) -> int:
        return len(self._tool_list)

    @property
    def promoted_tool_names(self) -> tuple[str, ...]:
        return tuple(self._promoted_names)

    def promote_tool(self, tool_name: str) -> bool:
        """Promote a cataloged tool's schema into active_openai_tools (capped at max_active)."""
        if tool_name not in self._tools_by_name:
            return False
        if tool_name in self._core_names or tool_name in self._promoted_names:
            return True
        promo_capacity = self._max_active_tools - len(META_TOOL_NAMES) - len(self._core_names)
        if promo_capacity <= 0:
            return False
        while len(self._promoted_names) >= promo_capacity:
            self._promoted_names.pop(0)
        self._promoted_names.append(tool_name)
        return True

    def submission_tool_names(self) -> list[str]:
        return sorted(
            name
            for name in self._tools_by_name
            if name.startswith("submit_") or name == "vex_submit_assessment"
        )

    def submission_openai_tools(self) -> list[dict[str, Any]]:
        return [
            tool_spec_to_openai_schema(self._tools_by_name[name])
            for name in self.submission_tool_names()
        ]

    def render_category_index(self) -> str:
        by_cat: dict[str, list[str]] = defaultdict(list)
        for tool in self._tool_list:
            by_cat[tool.category].append(tool.name)
        lines = [
            f"Progressive Tool Catalog ({self.total_tool_count} defensive read-only tools; "
            "use search_defensive_tools / describe_tool / invoke_tool for non-core tools):"
        ]
        for cat in sorted(by_cat):
            names = sorted(by_cat[cat])
            preview = ", ".join(names[:4])
            more = f" (+{len(names) - 4} more)" if len(names) > 4 else ""
            lines.append(f"- {cat} ({len(names)}): {preview}{more}")
        return "\n".join(lines)

    def active_openai_tools(self) -> list[dict[str, Any]]:
        meta_specs = [
            ToolSpec(
                name="search_defensive_tools",
                category="meta",
                description=(
                    "Search the full catalog of defensive AppSec tools by keyword and optional "
                    "category, returning top matching tool names and one-line summaries."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "category": {"type": "string"},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 12},
                    },
                    "required": ["query"],
                },
            ),
            ToolSpec(
                name="describe_tool",
                category="meta",
                description="Fetch the exact JSON parameter schema for a named defensive tool.",
                parameters_schema={
                    "type": "object",
                    "properties": {"tool_name": {"type": "string"}},
                    "required": ["tool_name"],
                },
            ),
            ToolSpec(
                name="invoke_tool",
                category="meta",
                description="Invoke any cataloged defensive tool by exact name and argument dict.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "tool_name": {"type": "string"},
                        "arguments": {"type": "object"},
                    },
                    "required": ["tool_name", "arguments"],
                },
            ),
        ]
        core_specs = [self._tools_by_name[name] for name in self._core_names]
        promoted_specs = [self._tools_by_name[name] for name in self._promoted_names]
        return [tool_spec_to_openai_schema(t) for t in (*meta_specs, *core_specs, *promoted_specs)]

    def search(
        self,
        query: str,
        *,
        category: str | None = None,
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        if not self._tool_list or self._bm25 is None:
            return []
        q_tokens = _tokenize_identifier(query)
        scores = self._bm25.get_scores(q_tokens) if q_tokens else [0.0] * len(self._tool_list)
        ranked = sorted(
            range(len(self._tool_list)),
            key=lambda idx: (scores[idx], -idx),
            reverse=True,
        )
        cat_filter = category.strip().lower() if category else None
        results: list[dict[str, Any]] = []
        for idx in ranked:
            tool = self._tool_list[idx]
            if cat_filter and tool.category.lower() != cat_filter:
                continue
            schema = tool.parameters_schema or {}
            props = schema.get("properties") or {}
            compact_params: dict[str, Any] = {}
            for pname, pspec in props.items():
                if isinstance(pspec, dict) and pspec.get("enum") is not None:
                    compact_params[pname] = {
                        "type": pspec.get("type", "string"),
                        "enum": pspec["enum"],
                    }
                elif isinstance(pspec, dict):
                    compact_params[pname] = pspec.get("type", "string")
                else:
                    compact_params[pname] = "string"
            results.append(
                {
                    "name": tool.name,
                    "category": tool.category,
                    "description": tool.description,
                    "required_params": list(schema.get("required") or []),
                    "parameters": compact_params,
                }
            )
            if len(results) >= max(1, min(top_k, 12)):
                break
        return results

    def describe(self, tool_name: str) -> dict[str, Any]:
        tool = self._tools_by_name.get(tool_name)
        if tool is None:
            return {"error": f"Unknown tool '{tool_name}'. Call search_defensive_tools first."}
        promoted = self.promote_tool(tool_name)
        return {
            "name": tool.name,
            "category": tool.category,
            "description": tool.description,
            "read_only": tool.read_only,
            "parameters": tool.parameters_schema,
            "promoted_to_active_tools": promoted,
        }

    def _validate_target_args(
        self,
        tool: ToolSpec,
        arguments: dict[str, Any],
    ) -> dict[str, Any] | None:
        schema = tool.parameters_schema or {}
        required = schema.get("required") or []
        props = schema.get("properties") or {}
        missing_req = [k for k in required if k not in arguments or arguments[k] is None]
        invalid_enums: dict[str, list[Any]] = {}
        for k, val in arguments.items():
            prop = props.get(k)
            if isinstance(prop, dict) and prop.get("enum") is not None:
                if val not in prop["enum"]:
                    invalid_enums[k] = list(prop["enum"])
        if missing_req or invalid_enums:
            self.promote_tool(tool.name)
            return {
                "ok": False,
                "error": "invalid_arguments",
                "tool_name": tool.name,
                "missing_required": missing_req,
                "invalid_enum_fields": invalid_enums,
                "expected_parameters": schema,
            }
        return None

    def execute(
        self,
        call_name: str,
        arguments: dict[str, Any],
        executor: ToolExecutor,
    ) -> dict[str, Any]:
        if call_name == "search_defensive_tools":
            query = str(arguments.get("query", ""))
            category = arguments.get("category")
            top_k = int(arguments.get("top_k", 6))
            matches = self.search(query, category=category, top_k=top_k)
            # Auto-promote top non-core matches so the next turn exposes typed native schemas
            # instead of forcing blind invoke_tool parameter guesses.
            promoted: list[str] = []
            for hit in matches:
                tname = str(hit["name"])
                if tname not in self._core_names and self.promote_tool(tname):
                    promoted.append(tname)
                    if len(promoted) >= 2:
                        break
            return {"matches": matches, "promoted_tools": promoted}
        if call_name == "describe_tool":
            return self.describe(str(arguments.get("tool_name", "")))
        if call_name == "invoke_tool":
            target = str(arguments.get("tool_name", ""))
            target_args = arguments.get("arguments")
            if target not in self._tools_by_name:
                return {"error": f"Unknown tool '{target}'. Call search_defensive_tools first."}
            if not isinstance(target_args, dict):
                return {"error": "invoke_tool requires 'arguments' to be a JSON object."}
            validation_err = self._validate_target_args(self._tools_by_name[target], target_args)
            if validation_err is not None:
                return validation_err
            return executor(target, target_args)
        if call_name not in self._tools_by_name:
            return {
                "error": (
                    f"Tool '{call_name}' is not in the defensive catalog. "
                    "Use search_defensive_tools to locate valid tools."
                )
            }
        return executor(call_name, arguments)


def validate_codemode_ast(code: str, *, max_ast_nodes: int = 300) -> ast.Module:
    """Enforce a strict AST allowlist blocking imports, closures, format sinks, and DoS ops."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise CodeModeSecurityError(f"Syntax error in audit script: {exc}") from exc

    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > max_ast_nodes:
            raise CodeModeSecurityError(
                f"Audit script exceeds maximum allowed AST complexity ({max_ast_nodes} nodes)."
            )
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise CodeModeSecurityError(
                f"AST construct '{type(node).__name__}' is not permitted in defensive Code-Mode."
            )
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRS:
                raise CodeModeSecurityError(
                    f"Attribute '{node.attr}' is forbidden in defensive Code-Mode."
                )
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id in _FORBIDDEN_NAMES:
                raise CodeModeSecurityError(
                    f"Identifier '{node.id}' is forbidden in defensive Code-Mode."
                )
        if isinstance(node, ast.Constant):
            if isinstance(node.value, int) and not isinstance(node.value, bool):
                if abs(node.value) > _MAX_INT_LITERAL:
                    raise CodeModeSecurityError(
                        f"Integer literal exceeds safe bound ({_MAX_INT_LITERAL})."
                    )
            if isinstance(node.value, (str, bytes)) and len(node.value) > _MAX_CONTAINER_LEN:
                raise CodeModeSecurityError("String/bytes literal exceeds safe size limit.")
        if isinstance(node, ast.FormattedValue) and node.format_spec is not None:
            raise CodeModeSecurityError("Custom f-string format_spec is forbidden in Code-Mode.")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            # Reject obvious sequence-multiplication RAM bombs statically before exec.
            for side in (node.left, node.right):
                if isinstance(side, ast.Constant) and isinstance(side.value, int):
                    if abs(side.value) > _MAX_RANGE_STEPS:
                        raise CodeModeSecurityError(
                            f"Multiplication factor exceeds safe limit ({_MAX_RANGE_STEPS})."
                        )
    return tree


class _CategorySDKProxy:
    __slots__ = ("_allowed", "_executor", "_call_budget")

    def __init__(
        self,
        allowed_tools: dict[str, ToolSpec],
        executor: ToolExecutor,
        call_budget: list[int],
    ) -> None:
        self._allowed = allowed_tools
        self._executor = executor
        self._call_budget = call_budget

    def call(self, tool_name: str, **kwargs: Any) -> dict[str, Any]:
        if tool_name not in self._allowed:
            raise CodeModeSecurityError(f"Tool '{tool_name}' is not available in this namespace.")
        if self._call_budget[0] <= 0:
            raise CodeModeSecurityError("Code-Mode per-script tool call budget exhausted.")
        self._call_budget[0] -= 1
        return self._executor(tool_name, kwargs)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name in _FORBIDDEN_ATTRS:
            raise CodeModeSecurityError(f"Attribute '{name}' is forbidden.")
        if name not in self._allowed:
            raise CodeModeSecurityError(
                f"Tool '{name}' is not permitted in the read-only defensive Code-Mode sandbox."
            )

        def _invoke(**kwargs: Any) -> dict[str, Any]:
            return self.call(name, **kwargs)

        return _invoke


class DefensiveCodeModeSandbox:
    """Zero-shell, strict AST-allowlisted Python sandbox over read-only defensive AppSec tools."""

    def __init__(
        self,
        tools: list[ToolSpec],
        *,
        max_calls_per_script: int = 12,
        max_output_chars: int = 8000,
        max_exec_steps: int = _MAX_EXEC_STEPS,
    ) -> None:
        self._read_only_tools = {t.name: t for t in tools if t.read_only}
        self._retriever = BM25ToolRetriever(list(self._read_only_tools.values()))
        self._max_calls_per_script = max_calls_per_script
        self._max_output_chars = max_output_chars
        self._max_exec_steps = max_exec_steps

    def active_openai_tools(self) -> list[dict[str, Any]]:
        specs = [
            ToolSpec(
                name="search_api",
                category="codemode",
                description="Search available read-only defensive SDK functions by keyword.",
                parameters_schema={
                    "type": "object",
                    "properties": {"keyword": {"type": "string"}, "top_k": {"type": "integer"}},
                    "required": ["keyword"],
                },
            ),
            ToolSpec(
                name="run_audit_script",
                category="codemode",
                description=(
                    "Execute a short restricted Python snippet against the read-only `sdk` "
                    "namespace (no imports, no shell, no file writes). Call `emit(value)` or "
                    "assign `result = ...` to return structured findings."
                ),
                parameters_schema={
                    "type": "object",
                    "properties": {"python_code": {"type": "string"}},
                    "required": ["python_code"],
                },
            ),
        ]
        return [tool_spec_to_openai_schema(s) for s in specs]

    def execute(
        self,
        call_name: str,
        arguments: dict[str, Any],
        executor: ToolExecutor,
    ) -> dict[str, Any]:
        if call_name == "search_api":
            keyword = str(arguments.get("keyword", ""))
            top_k = int(arguments.get("top_k", 8))
            return {"api_matches": self._retriever.search(keyword, top_k=top_k)}
        if call_name != "run_audit_script":
            return {"error": f"Unknown Code-Mode tool '{call_name}'."}

        code = str(arguments.get("python_code", ""))
        try:
            tree = validate_codemode_ast(code)
        except CodeModeSecurityError as exc:
            return {"error": str(exc), "blocked_by_sandbox": True}

        emitted: list[Any] = []
        budget = [self._max_calls_per_script]
        sdk_all = _CategorySDKProxy(self._read_only_tools, executor, budget)

        by_category: dict[str, dict[str, ToolSpec]] = defaultdict(dict)
        for name, spec in self._read_only_tools.items():
            by_category[spec.category.lower()][name] = spec

        def _emit(value: Any) -> None:
            emitted.append(value)

        env: dict[str, Any] = {
            "__builtins__": dict(_SAFE_BUILTINS),
            "_tenon_safe_mod": _safe_mod,
            "sdk": sdk_all,
            "emit": _emit,
            "result": None,
        }
        for cat, cat_tools in by_category.items():
            if cat.isidentifier() and cat not in env:
                env[cat] = _CategorySDKProxy(cat_tools, executor, budget)

        # Runtime trace guard bounds both step count and container/string growth bombs inside exec.
        steps = [0]
        max_steps = self._max_exec_steps

        def _trace_guard(frame: FrameType, event: str, arg: Any) -> Any:
            if frame.f_code.co_filename != "<tenon_codemode>":
                return None
            if event == "line":
                steps[0] += 1
                if steps[0] > max_steps:
                    raise CodeModeSecurityError(
                        f"Audit script exceeded execution step limit ({max_steps})."
                    )
                for val in frame.f_locals.values():
                    if isinstance(val, (str, bytes, list, dict, set, tuple)):
                        if len(val) > _MAX_CONTAINER_LEN:
                            raise CodeModeSecurityError(
                                f"Container/string length exceeded limit ({_MAX_CONTAINER_LEN})."
                            )
            return _trace_guard

        prev_trace = sys.gettrace()
        try:
            rewritten = ast.fix_missing_locations(_SafeModRewriter().visit(tree))
            compiled = compile(rewritten, "<tenon_codemode>", "exec")
            sys.settrace(_trace_guard)
            exec(compiled, env, env)  # noqa: S102 — strict AST allowlist + runtime step/size guard
        except CodeModeSecurityError as exc:
            return {"error": str(exc), "blocked_by_sandbox": True}
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            sys.settrace(prev_trace)

        payload = {"result": env.get("result"), "emitted": emitted}
        serialized = json.dumps(payload, default=str, ensure_ascii=False)
        if len(serialized) > self._max_output_chars:
            return {
                "truncated": True,
                "preview": serialized[: self._max_output_chars],
                "original_chars": len(serialized),
            }
        return json.loads(serialized)
