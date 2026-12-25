"""Structured repair diagnostics and zero-overhead parser flag collector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Parser repair bitmask flags (single integer OR on IncrementalParser; zero heap allocation).
_RF_SKIPPED_PROSE = 1 << 0
_RF_STRIPPED_FENCE = 1 << 1
_RF_SKIPPED_THINK = 1 << 2
_RF_STRIPPED_COMMENT = 1 << 3
_RF_FIXED_SINGLE_QUOTES = 1 << 4
_RF_FIXED_UNQUOTED_KEY = 1 << 5
_RF_FIXED_TRAILING_COMMA = 1 << 6
_RF_FIXED_PYTHON_LITERAL = 1 << 7
_RF_FIXED_MISMATCHED_CLOSER = 1 << 8
_RF_TRUNCATED_EOF = 1 << 9
_RF_TRUNCATED_NUMBER = 1 << 10

_PARSER_FLAG_ORDER: tuple[tuple[int, str, str], ...] = (
    (_RF_SKIPPED_PROSE, "skipped_leading_prose", "Ignored text before JSON payload."),
    (_RF_STRIPPED_FENCE, "stripped_markdown_fence", "Extracted JSON from markdown code fence."),
    (_RF_SKIPPED_THINK, "skipped_think_block", "Skipped <think>/<thinking> reasoning block."),
    (_RF_STRIPPED_COMMENT, "stripped_comment", "Removed // or /* */ JSONC comment."),
    (_RF_FIXED_SINGLE_QUOTES, "fixed_single_quotes", "Parsed single-quoted string literal."),
    (_RF_FIXED_UNQUOTED_KEY, "fixed_unquoted_key", "Parsed unquoted object key."),
    (_RF_FIXED_TRAILING_COMMA, "fixed_trailing_comma", "Removed trailing or duplicate comma."),
    (
        _RF_FIXED_PYTHON_LITERAL,
        "fixed_python_literal",
        "Converted non-JSON literal (e.g. True/False/None/NaN).",
    ),
    (
        _RF_FIXED_MISMATCHED_CLOSER,
        "fixed_mismatched_closer",
        "Reconciled mismatched closing bracket/brace.",
    ),
    (_RF_TRUNCATED_EOF, "truncated_eof", "Auto-closed incomplete container or token at EOF."),
    (
        _RF_TRUNCATED_NUMBER,
        "truncated_number",
        "Numeric token ended directly at EOF and may be truncated (e.g. 60 -> 6).",
    ),
)

_RISKY_KINDS: frozenset[str] = frozenset({"filled_missing_required", "fallback_default"})


@dataclass(frozen=True, slots=True)
class RepairAction:
    """One recorded syntax or schema repair applied during healing."""

    kind: str
    path: str = "$"
    detail: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "path": self.path, "detail": self.detail}


@dataclass(frozen=True, slots=True)
class RepairReport:
    """Structured summary of repairs performed by repair_with_report / finalize_with_report."""

    actions: tuple[RepairAction, ...] = ()
    truncated: bool = False
    truncated_number: bool = False
    found_json: bool = True

    @property
    def repaired(self) -> bool:
        """True if any syntax/schema repair, truncation, or missing payload occurred."""
        return bool(self.actions) or self.truncated or not self.found_json

    @property
    def action_kinds(self) -> frozenset[str]:
        """Set of distinct action kind strings recorded in this report."""
        return frozenset(a.kind for a in self.actions)

    @property
    def has_risky_repairs(self) -> bool:
        """True when silent semantic loss is possible (truncation or synthesized defaults)."""
        if self.truncated or self.truncated_number or not self.found_json:
            return True
        return any(a.kind in _RISKY_KINDS for a in self.actions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repaired": self.repaired,
            "truncated": self.truncated,
            "truncated_number": self.truncated_number,
            "found_json": self.found_json,
            "has_risky_repairs": self.has_risky_repairs,
            "actions": [a.to_dict() for a in self.actions],
        }


@dataclass(frozen=True, slots=True)
class RepairResult:
    """Paired repaired Python value and structured RepairReport."""

    value: Any
    report: RepairReport


class _ReportCollector:
    """Bounded internal accumulator converted into an immutable RepairReport."""

    __slots__ = ("_actions", "_max_actions", "_seen", "found_json", "truncated", "truncated_number")

    def __init__(self, *, max_actions: int = 256) -> None:
        self._actions: list[RepairAction] = []
        self._seen: set[tuple[str, str, str]] = set()
        self._max_actions = max_actions
        self.truncated = False
        self.truncated_number = False
        self.found_json = True

    def record(self, kind: str, path: str = "$", detail: str = "") -> None:
        if len(self._actions) >= self._max_actions:
            return
        key = (kind, path, detail)
        if key in self._seen:
            return
        self._seen.add(key)
        self._actions.append(RepairAction(kind=kind, path=path, detail=detail))

    def add_parser_flags(self, flags: int, *, found_json: bool) -> None:
        self.found_json = found_json
        if not found_json:
            self.record("no_json_found", "$", "No recoverable JSON structure found in input.")
        if flags:
            for bit, kind, detail in _PARSER_FLAG_ORDER:
                if flags & bit:
                    self.record(kind, "$", detail)
            if flags & _RF_TRUNCATED_EOF:
                self.truncated = True
            if flags & _RF_TRUNCATED_NUMBER:
                self.truncated_number = True

    def build(self) -> RepairReport:
        return RepairReport(
            actions=tuple(self._actions),
            truncated=self.truncated,
            truncated_number=self.truncated_number,
            found_json=self.found_json,
        )
