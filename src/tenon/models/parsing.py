from __future__ import annotations

import json
import re
from typing import Any

from tenon.core.interfaces import ParsedTurn
from tenon.core.schemas import ToolCallRecord

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNCTION_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def _approx_token_count(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    # Roughly 4 chars/token heuristic when exact token_ids are unavailable.
    return max(1, (len(stripped) + 3) // 4)


_INT_RE = re.compile(r"-?(?:0|[1-9]\d*)")


def _coerce_param_value(raw: str) -> Any:
    trimmed = raw.strip()
    if not trimmed:
        return ""
    if _INT_RE.fullmatch(trimmed):
        return int(trimmed)
    if trimmed[0] in '{["' or trimmed in {"true", "false", "null"}:
        try:
            return json.loads(trimmed)
        except json.JSONDecodeError:
            return raw
    return raw


def extract_xml_tool_calls(text: str) -> tuple[str, list[ToolCallRecord]]:
    """Extract Qwen XML <tool_call><function=...><parameter=...> blocks."""
    records: list[ToolCallRecord] = []
    idx = 0

    def _collect(match: re.Match[str]) -> str:
        nonlocal idx
        inner = match.group(1).strip()
        fn_match = _FUNCTION_RE.search(inner)
        if fn_match:
            fn_name = fn_match.group(1).strip()
            body = fn_match.group(2)
            args: dict[str, Any] = {}
            for p_match in _PARAM_RE.finditer(body):
                p_name = p_match.group(1).strip()
                p_val = p_match.group(2)
                args[p_name] = _coerce_param_value(p_val)
            idx += 1
            records.append(
                ToolCallRecord(
                    call_id=f"call_{idx}",
                    name=fn_name,
                    arguments=args,
                    raw_arguments=body.strip(),
                    schema_valid=True,
                )
            )
            return ""
        # Fallback for OpenAI-style JSON inside <tool_call>{...}</tool_call>.
        try:
            payload = json.loads(inner)
            if isinstance(payload, dict) and isinstance(payload.get("name"), str):
                raw_args = payload.get("arguments", {})
                args_dict = raw_args if isinstance(raw_args, dict) else {}
                idx += 1
                records.append(
                    ToolCallRecord(
                        call_id=str(payload.get("id") or f"call_{idx}"),
                        name=payload["name"],
                        arguments=args_dict,
                        raw_arguments=inner,
                        schema_valid=isinstance(raw_args, dict),
                    )
                )
                return ""
        except json.JSONDecodeError:
            pass
        return match.group(0)

    cleaned = _TOOL_CALL_RE.sub(_collect, text).strip()
    return cleaned, records


def parse_qwen_output(
    raw_text: str,
    raw_token_ids: list[int] | None = None,
    *,
    think_token_id: int | None = None,
    think_end_token_id: int | None = None,
    implicit_open_think: bool = False,
) -> ParsedTurn:
    """Parse native Qwen <think>...</think> reasoning and XML tool calls."""
    text = raw_text or ""
    think_text = ""
    think_closed = True
    remainder = text

    if _THINK_OPEN in text:
        _, after_open = text.split(_THINK_OPEN, 1)
        if _THINK_CLOSE in after_open:
            think_text, remainder = after_open.split(_THINK_CLOSE, 1)
            think_closed = True
        else:
            think_text = after_open
            remainder = ""
            think_closed = False
    elif _THINK_CLOSE in text:
        # Prompt prefilled <think> outside the completion (standard Qwen3.8/Qwen4 generation).
        think_text, remainder = text.split(_THINK_CLOSE, 1)
        think_closed = True
    elif implicit_open_think and text.strip():
        think_text = text
        remainder = ""
        think_closed = False

    think_text = think_text.strip()
    content, tool_calls = extract_xml_tool_calls(remainder.strip())

    think_tokens = _approx_token_count(think_text)
    if raw_token_ids is not None and think_end_token_id is not None:
        if think_end_token_id in raw_token_ids:
            end_pos = raw_token_ids.index(think_end_token_id)
            start_pos = 0
            if think_token_id is not None and think_token_id in raw_token_ids[:end_pos]:
                start_pos = raw_token_ids.index(think_token_id) + 1
            think_tokens = max(0, end_pos - start_pos)
        elif not think_closed:
            think_tokens = len(raw_token_ids)

    return ParsedTurn(
        think_text=think_text,
        think_tokens=think_tokens,
        think_closed=think_closed,
        content=content,
        tool_calls=tool_calls,
    )
