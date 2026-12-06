from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from tenon.core.io_utils import sha256_text


@dataclass
class WorkingStateBoard:
    """Externalized deterministic state surviving stale tool clearing and compaction."""

    files_covered: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    verified_symbols: set[str] = field(default_factory=set)
    findings_notes: list[str] = field(default_factory=list)
    failed_attempts: list[str] = field(default_factory=list)

    def record_file_read(self, path: str, start_line: int, end_line: int) -> None:
        ranges = self.files_covered.setdefault(path, [])
        ranges.append((max(1, start_line), max(start_line, end_line)))
        ranges.sort()
        merged: list[tuple[int, int]] = [ranges[0]]
        for s, e in ranges[1:]:
            ps, pe = merged[-1]
            if s <= pe + 1:
                merged[-1] = (ps, max(pe, e))
            else:
                merged.append((s, e))
        self.files_covered[path] = merged

    def record_tool_result(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        output: dict[str, Any],
    ) -> None:
        path = arguments.get("path") or arguments.get("file") or arguments.get("file_path")
        if isinstance(path, str) and path.strip():
            start = int(arguments.get("start_line") or arguments.get("offset") or 1)
            end = int(arguments.get("end_line") or (start + int(arguments.get("limit") or 100) - 1))
            self.record_file_read(path.strip(), start, end)

        if "error" in output:
            self.failed_attempts.append(f"{tool_name}: {str(output['error'])[:120]}")

        for key in ("symbol", "symbols", "matches"):
            val = output.get(key)
            if isinstance(val, str) and val.strip():
                self.verified_symbols.add(val.strip())
            elif isinstance(val, list):
                for item in val[:20]:
                    if isinstance(item, str) and item.strip():
                        self.verified_symbols.add(item.strip())
                    elif isinstance(item, dict):
                        sym = item.get("symbol") or item.get("name")
                        if isinstance(sym, str) and sym.strip():
                            self.verified_symbols.add(sym.strip())

    def render_compact(self) -> str:
        lines = ["<compacted_audit_state>"]
        if self.files_covered:
            lines.append("Files & line ranges already inspected:")
            for path, ranges in sorted(self.files_covered.items()):
                r_str = ", ".join(f"L{s}-L{e}" for s, e in ranges)
                lines.append(f"  - {path}: {r_str}")
        else:
            lines.append("Files inspected: (none)")

        if self.verified_symbols:
            lines.append("Verified symbols: " + ", ".join(sorted(self.verified_symbols)[:20]))
        if self.findings_notes:
            lines.append("Key evidence notes:")
            for note in self.findings_notes[-8:]:
                lines.append(f"  - {note}")
        if self.failed_attempts:
            lines.append("Previous errors/dead-ends:")
            for err in self.failed_attempts[-5:]:
                lines.append(f"  - {err}")
        lines.append("</compacted_audit_state>")
        return "\n".join(lines)


def _is_tool_output_message(msg: dict[str, Any]) -> bool:
    role = msg.get("role", "")
    content = str(msg.get("content", ""))
    return role == "tool" or "<tool_response>" in content or "<untrusted_tool_output>" in content


class ContextCompactor:
    """Anti-context-rot clearer & compactor per AGENTIC_PROMPTING_GUIDE.md."""

    def __init__(
        self,
        *,
        keep_recent_turns: int = 2,
        max_stale_tool_chars: int = 800,
        compaction_char_threshold: int = 24_000,
    ) -> None:
        self.keep_recent_turns = keep_recent_turns
        self.max_stale_tool_chars = max_stale_tool_chars
        self.compaction_char_threshold = compaction_char_threshold

    def clear_stale_tool_results(
        self,
        messages: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], int]:
        # Count assistant turns from the end so only recent turns keep verbatim verbose outputs.
        assistant_indices = [idx for idx, m in enumerate(messages) if m.get("role") == "assistant"]
        if len(assistant_indices) <= self.keep_recent_turns:
            return list(messages), 0

        cutoff_idx = assistant_indices[-self.keep_recent_turns]
        cleared = 0
        updated: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages):
            content = str(msg.get("content", ""))
            if (
                idx < cutoff_idx
                and _is_tool_output_message(msg)
                and len(content) > self.max_stale_tool_chars
                and not content.startswith("[cleared_tool_result")
            ):
                tool_name = msg.get("name", "tool")
                digest = sha256_text(content)[:12]
                placeholder = (
                    f"[cleared_tool_result tool={tool_name} sha256={digest} "
                    f"chars={len(content)}; summary retained in working state board]"
                )
                new_msg = dict(msg)
                new_msg["content"] = placeholder
                updated.append(new_msg)
                cleared += 1
            else:
                updated.append(msg)
        return updated, cleared

    def compact_if_needed(
        self,
        messages: list[dict[str, Any]],
        board: WorkingStateBoard,
    ) -> tuple[list[dict[str, Any]], bool]:
        total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
        if total_chars <= self.compaction_char_threshold:
            return list(messages), False

        assistant_indices = [idx for idx, m in enumerate(messages) if m.get("role") == "assistant"]
        if len(assistant_indices) <= self.keep_recent_turns:
            return list(messages), False

        # Preserve initial system + initial user task messages, plus the most recent turns.
        prefix_end = 2 if len(messages) >= 2 and messages[0].get("role") == "system" else 1
        tail_start = assistant_indices[-self.keep_recent_turns]
        if tail_start <= prefix_end:
            return list(messages), False

        compacted = [
            *messages[:prefix_end],
            {"role": "user", "content": board.render_compact()},
            *messages[tail_start:],
        ]
        return compacted, True
