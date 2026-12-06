from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Final

from tenon.core.io_utils import canonical_json, sha256_json

_FILE_READ_TOOL_HINTS: Final[tuple[str, ...]] = (
    "read_file",
    "read_lines",
    "view_file",
    "get_file",
    "sed",
    "cat_file",
    "slice_file",
)


def is_submission_tool(tool_name: str) -> bool:
    return tool_name.startswith("submit_") or tool_name == "vex_submit_assessment"


@dataclass(frozen=True)
class LoopDecision:
    blocked: bool
    reason: str | None = None
    intervention_message: str | None = None
    force_finalize: bool = False


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _overlap_ratio(new_range: tuple[int, int], existing: list[tuple[int, int]]) -> float:
    start, end = new_range
    span = max(1, end - start + 1)
    covered = 0
    for ex_start, ex_end in _merge_ranges(existing):
        lo = max(start, ex_start)
        hi = min(end, ex_end)
        if hi >= lo:
            covered += hi - lo + 1
    return covered / span


def _extract_file_read_range(
    tool_name: str, arguments: dict[str, Any]
) -> tuple[str, tuple[int, int]] | None:
    lower = tool_name.lower()
    if not any(hint in lower for hint in _FILE_READ_TOOL_HINTS):
        return None
    path = arguments.get("path") or arguments.get("file") or arguments.get("file_path")
    if not isinstance(path, str) or not path.strip():
        return None
    start = arguments.get("start_line") or arguments.get("offset") or 1
    end = arguments.get("end_line")
    if end is None and arguments.get("limit") is not None:
        try:
            end = int(start) + int(arguments["limit"]) - 1
        except (TypeError, ValueError):
            return None
    if end is None:
        end = int(start) + 200
    try:
        s_i, e_i = max(1, int(start)), max(1, int(end))
    except (TypeError, ValueError):
        return None
    if e_i < s_i:
        s_i, e_i = e_i, s_i
    return path.strip(), (s_i, e_i)


class LoopBreaker:
    """Deterministic anti-looping state machine (NIST arXiv:2611.36559)."""

    def __init__(
        self,
        *,
        window_size: int = 6,
        max_exact_repeats: int = 2,
        overlap_threshold: float = 0.80,
        stall_threshold: int = 3,
        max_interventions: int = 3,
    ) -> None:
        self.window_size = window_size
        self.max_exact_repeats = max_exact_repeats
        self.overlap_threshold = overlap_threshold
        self.stall_threshold = stall_threshold
        self.max_interventions = max_interventions

        self._recent_sigs: deque[str] = deque(maxlen=window_size)
        self._recent_obs_hashes: deque[str] = deque(maxlen=stall_threshold)
        self._file_coverage: dict[str, list[tuple[int, int]]] = {}
        self._verified_symbols: set[str] = set()
        self._interventions: int = 0

    @property
    def interventions(self) -> int:
        return self._interventions

    @property
    def files_covered(self) -> dict[str, list[tuple[int, int]]]:
        return {k: _merge_ranges(v) for k, v in self._file_coverage.items()}

    def _signature(self, tool_name: str, arguments: dict[str, Any]) -> str:
        return f"{tool_name}:{canonical_json(arguments)}"

    def _build_intervention(
        self,
        reason: str,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        remaining_turns: int,
        force_finalize: bool,
        state_summary: str | None = None,
    ) -> str:
        covered_lines = [
            f"  - {path}: " + ", ".join(f"L{s}-L{e}" for s, e in ranges)
            for path, ranges in sorted(self.files_covered.items())
        ]
        covered_block = "\n".join(covered_lines) if covered_lines else "  - (none yet)"
        symbols_block = ", ".join(sorted(self._verified_symbols)[:12]) or "(none recorded)"
        directive = (
            "MANDATORY: Maximum loop interventions reached. Do NOT call any more exploratory "
            "tools; submit your final structured verdict now based on collected evidence."
            if force_finalize
            else (
                "Switch strategy immediately: do NOT repeat this call. Either query a different "
                "file/callgraph symbol, use search_defensive_tools, or submit your final verdict."
            )
        )
        parts = [
            f"[HARNESS_LOOP_INTERVENTION reason={reason} remaining_turns={remaining_turns}]",
            f"Blocked redundant call: {tool_name}({canonical_json(arguments)})",
            f"Already inspected file ranges:\n{covered_block}",
            f"Verified symbols so far: {symbols_block}",
        ]
        if state_summary:
            parts.append(f"Working state summary:\n{state_summary}")
        parts.append(f"Action required: {directive}")
        return "\n".join(parts)

    def check_call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        remaining_turns: int = 1,
        state_summary: str | None = None,
    ) -> LoopDecision:
        sig = self._signature(tool_name, arguments)
        reason: str | None = None

        # 1. Exact repeat inside sliding window.
        exact_hits = sum(1 for item in self._recent_sigs if item == sig)
        if exact_hits >= self.max_exact_repeats - 1 and exact_hits >= 1:
            # Fires on the 2nd identical call when max_exact_repeats == 2.
            reason = "exact_repeat"

        # 2. Overlapping file-slice reread (targets NIST `sed -n` 133x reread failure mode).
        if reason is None:
            file_read = _extract_file_read_range(tool_name, arguments)
            if file_read is not None:
                path, line_range = file_read
                existing = self._file_coverage.get(path, [])
                if existing and _overlap_ratio(line_range, existing) >= self.overlap_threshold:
                    reason = "overlapping_file_read"

        # 3. Two-step oscillation A -> B -> A -> B.
        if reason is None and len(self._recent_sigs) >= 3:
            last3 = list(self._recent_sigs)[-3:]
            if last3[0] == last3[2] and last3[1] == sig and last3[0] != sig:
                reason = "oscillation"

        # 4. Zero-progress stall: consecutive identical observations.
        if (
            reason is None
            and len(self._recent_obs_hashes) == self.stall_threshold
            and len(set(self._recent_obs_hashes)) == 1
            and not is_submission_tool(tool_name)
        ):
            reason = "zero_progress_stall"

        if reason is None:
            return LoopDecision(blocked=False)

        self._interventions += 1
        force_finalize = self._interventions >= self.max_interventions
        msg = self._build_intervention(
            reason,
            tool_name,
            arguments,
            remaining_turns=remaining_turns,
            force_finalize=force_finalize,
            state_summary=state_summary,
        )
        return LoopDecision(
            blocked=True,
            reason=reason,
            intervention_message=msg,
            force_finalize=force_finalize,
        )

    def record_observation(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        output: dict[str, Any],
    ) -> None:
        self._recent_sigs.append(self._signature(tool_name, arguments))
        self._recent_obs_hashes.append(sha256_json(output))

        if output.get("ok", True):
            file_read = _extract_file_read_range(tool_name, arguments)
            if file_read is not None:
                path, line_range = file_read
                # Prefer actual returned line bounds (e.g. truncated repo_read_lines pages) so
                # legitimate next-page pagination is never misclassified as an overlapping reread.
                out_start = output.get("start_line")
                out_end = output.get("end_line")
                if isinstance(out_start, int) and isinstance(out_end, int) and out_end >= out_start:
                    line_range = (max(1, out_start), max(1, out_end))
                self._file_coverage.setdefault(path, []).append(line_range)

        for key in ("symbol", "symbols", "matches"):
            val = output.get(key)
            if isinstance(val, str) and val.strip():
                self._verified_symbols.add(val.strip())
            elif isinstance(val, list):
                for item in val[:20]:
                    if isinstance(item, str) and item.strip():
                        self._verified_symbols.add(item.strip())
                    elif isinstance(item, dict):
                        sym = item.get("symbol") or item.get("name")
                        if isinstance(sym, str) and sym.strip():
                            self._verified_symbols.add(sym.strip())
