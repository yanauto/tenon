from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```(?:json|JSON)?\s*\n(.*?)```", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


@dataclass
class JsonRepairResult:
    data: Any | None
    repaired: bool
    error: str | None = None
    applied_fixes: list[str] = field(default_factory=list)


def _strip_think_prefix(raw_text: str) -> str:
    stripped = _THINK_BLOCK_RE.sub("", raw_text).strip()
    if stripped:
        return stripped
    # If </think> was missing, search whatever text exists after <think> rather than failing early.
    if "</think>" in raw_text:
        return raw_text.rsplit("</think>", 1)[-1].strip()
    return raw_text.strip()


def _extract_last_balanced_span(text: str) -> str | None:
    spans: list[str] = []
    stack: list[str] = []
    start_idx: int | None = None
    in_str = False
    escaped = False

    for idx, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch in "{[":
            if not stack:
                start_idx = idx
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            if ch == stack[-1]:
                stack.pop()
                if not stack and start_idx is not None:
                    spans.append(text[start_idx : idx + 1])
                    start_idx = None
            else:
                stack.clear()
                start_idx = None

    if spans:
        return spans[-1]
    # Also surface an unclosed outermost object/array so truncated-brace repair can inspect it.
    if start_idx is not None:
        return text[start_idx:]
    return None


def _escape_control_chars_in_strings(text: str) -> tuple[str, bool]:
    out: list[str] = []
    in_str = False
    escaped = False
    changed = False

    for ch in text:
        if in_str:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
                changed = True
            elif ch == "\r":
                out.append("\\r")
                changed = True
            elif ch == "\t":
                out.append("\\t")
                changed = True
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    return "".join(out), changed


def _close_truncated_delimiters(text: str) -> tuple[str, bool]:
    stack: list[str] = []
    in_str = False
    escaped = False
    for ch in text:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in "}]" and stack and ch == stack[-1]:
            stack.pop()

    # Never fabricate missing content inside a half-emitted string literal.
    if in_str or not stack:
        return text, False
    cleaned = _TRAILING_COMMA_RE.sub(r"\1", text.rstrip().rstrip(","))
    return cleaned + "".join(reversed(stack)), True


def _try_parse_json(candidate: str) -> tuple[Any | None, str | None]:
    try:
        return json.loads(candidate), None
    except json.JSONDecodeError as exc:
        return None, str(exc)


def extract_and_repair_json(raw_text: str) -> JsonRepairResult:
    """Syntax-only JSON extractor & repairer. Never fabricates semantic fields."""
    text = _strip_think_prefix(raw_text)
    if not text:
        return JsonRepairResult(data=None, repaired=False, error="Empty response text.")

    parsed, err = _try_parse_json(text)
    if err is None:
        return JsonRepairResult(data=parsed, repaired=False)

    fixes: list[str] = []
    candidate = text

    fenced = _FENCED_BLOCK_RE.findall(text)
    if fenced:
        candidate = fenced[-1].strip()
        fixes.append("strip_markdown_fence")
        parsed, err = _try_parse_json(candidate)
        if err is None:
            return JsonRepairResult(data=parsed, repaired=True, applied_fixes=fixes)

    extracted = _extract_last_balanced_span(candidate)
    if extracted and extracted != candidate:
        candidate = extracted
        fixes.append("extract_json_span")
        parsed, err = _try_parse_json(candidate)
        if err is None:
            return JsonRepairResult(data=parsed, repaired=True, applied_fixes=fixes)

    escaped_str, did_escape = _escape_control_chars_in_strings(candidate)
    if did_escape:
        candidate = escaped_str
        fixes.append("escape_unescaped_string_newlines")
        parsed, err = _try_parse_json(candidate)
        if err is None:
            return JsonRepairResult(data=parsed, repaired=True, applied_fixes=fixes)

    no_trailing = _TRAILING_COMMA_RE.sub(r"\1", candidate)
    if no_trailing != candidate:
        candidate = no_trailing
        fixes.append("remove_trailing_commas")
        parsed, err = _try_parse_json(candidate)
        if err is None:
            return JsonRepairResult(data=parsed, repaired=True, applied_fixes=fixes)

    closed, did_close = _close_truncated_delimiters(candidate)
    if did_close:
        fixes.append("close_truncated_delimiters")
        parsed, err = _try_parse_json(closed)
        if err is None:
            return JsonRepairResult(data=parsed, repaired=True, applied_fixes=fixes)

    # Last syntax-only fallback: single-quoted Python literal dicts/lists without executing code.
    try:
        literal = ast.literal_eval(candidate)
    except (SyntaxError, ValueError):
        literal = None
    if isinstance(literal, (dict, list)):
        fixes.append("python_literal_quotes")
        return JsonRepairResult(data=literal, repaired=True, applied_fixes=fixes)

    return JsonRepairResult(data=None, repaired=False, error=err, applied_fixes=fixes)


def validate_json_model[T: BaseModel](
    raw_text: str, model_cls: type[T]
) -> tuple[T | None, bool, str | None]:
    res = extract_and_repair_json(raw_text)
    if res.data is None:
        return None, False, f"JSON syntax error: {res.error}"
    try:
        return model_cls.model_validate(res.data), res.repaired, None
    except ValidationError as exc:
        return None, res.repaired, f"Schema validation error: {exc}"
