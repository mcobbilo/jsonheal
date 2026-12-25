"""Tests for repair_with_report(), RepairReport diagnostics, and streaming parity."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

import pytest

from jsonheal import (
    RepairAction,
    RepairReport,
    RepairResult,
    StreamRepairer,
    repair,
    repair_with_report,
)


@dataclass
class _PriceLevel:
    label: str
    price: float
    hit: bool = False


@dataclass
class TradeAlert:
    ticker: str
    direction: Literal["long", "short", "neutral"]
    confidence: float
    quantity: int
    active: bool = True
    levels: list[_PriceLevel] = field(default_factory=list)
    notes: str = ""


def test_clean_valid_json_reports_no_repairs() -> None:
    raw = '{"a": 1, "b": "ok", "c": true, "d": null}'
    res = repair_with_report(raw)
    assert isinstance(res, RepairResult)
    assert isinstance(res.report, RepairReport)
    assert res.value == {"a": 1, "b": "ok", "c": True, "d": None}
    assert res.report.repaired is False
    assert res.report.truncated is False
    assert res.report.truncated_number is False
    assert res.report.found_json is True
    assert res.report.has_risky_repairs is False
    assert res.report.actions == ()

    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
        "required": ["a", "b"],
    }
    res_s = repair_with_report('{"a": 1, "b": "ok"}', schema=schema)
    assert res_s.report.repaired is False
    assert res_s.report.has_risky_repairs is False
    assert res_s.report.actions == ()


@pytest.mark.parametrize(
    ("raw", "expected_kind"),
    [
        ('Sure! Here it is: {"a": 1}', "skipped_leading_prose"),
        ('```json\n{"a": 1}\n```', "stripped_markdown_fence"),
        ('<think>{"draft": 0}</think>{"a": 1}', "skipped_think_block"),
        ('{ // comment\n"a": 1}', "stripped_comment"),
        ("{'a': 'b'}", "fixed_single_quotes"),
        ('{a: 1}', "fixed_unquoted_key"),
        ('{"a": 1,}', "fixed_trailing_comma"),
        ('{"a": True, "b": None}', "fixed_python_literal"),
        ('{"a": [1, 2}', "fixed_mismatched_closer"),
        ('{"a": "hello', "truncated_eof"),
        ("just prose with nothing recoverable", "no_json_found"),
    ],
)
def test_parser_repair_flags_reported_individually(raw: str, expected_kind: str) -> None:
    res = repair_with_report(raw)
    assert res.value == repair(raw)
    assert expected_kind in res.report.action_kinds
    assert res.report.repaired is True
    if expected_kind == "no_json_found":
        assert res.report.found_json is False
        assert res.report.has_risky_repairs is True
    if expected_kind == "truncated_eof":
        assert res.report.truncated is True
        assert res.report.has_risky_repairs is True


def test_truncated_number_precision_and_case20_replay() -> None:
    # Truncated object value number -> risky
    r_trunc = repair_with_report('{"quantity": 6')
    assert r_trunc.value == {"quantity": 6}
    assert r_trunc.report.truncated is True
    assert r_trunc.report.truncated_number is True
    assert r_trunc.report.has_risky_repairs is True
    assert "truncated_number" in r_trunc.report.action_kinds

    # Truncated array element number -> risky
    r_arr = repair_with_report("[1, 2")
    assert r_arr.value == [1, 2]
    assert r_arr.report.truncated is True
    assert r_arr.report.truncated_number is True
    assert r_arr.report.has_risky_repairs is True

    # Complete object number -> NOT truncated
    r_ok = repair_with_report('{"quantity": 60}')
    assert r_ok.value == {"quantity": 60}
    assert r_ok.report.truncated is False
    assert r_ok.report.truncated_number is False
    assert r_ok.report.repaired is False

    # Valid root number -> NOT truncated
    r_root = repair_with_report("42")
    assert r_root.value == 42
    assert r_root.report.truncated is False
    assert r_root.report.truncated_number is False
    assert r_root.report.repaired is False

    # Case 20 live Gemini replay
    raw_c20 = (
        "Here is the trade alert for Alphabet Inc.\n\n"
        "```json\n{\n"
        '  "TradeAlert": {\n'
        '    "ticker": "GOOGL",\n'
        '    "direction": "long",\n'
        '    "confidence": 0.82,\n'
        '    "quantity": 6'
    )
    res_c20 = repair_with_report(raw_c20, schema=TradeAlert, return_instance=True)
    assert isinstance(res_c20.value, TradeAlert)
    assert res_c20.value.ticker == "GOOGL"
    assert res_c20.value.quantity == 6
    kinds = res_c20.report.action_kinds
    assert res_c20.report.truncated is True
    assert res_c20.report.truncated_number is True
    assert res_c20.report.has_risky_repairs is True
    assert "skipped_leading_prose" in kinds
    assert "stripped_markdown_fence" in kinds
    assert "unwrapped_schema_key" in kinds


def test_schema_and_coercer_diagnostics_with_paths() -> None:
    schema = {
        "title": "Order",
        "type": "object",
        "properties": {
            "item_name": {"type": "string"},
            "price": {"type": "number"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "note": {"type": "string", "default": "none"},
            "qty": {"type": "integer"},
        },
        "required": ["item_name", "qty"],
    }
    raw = (
        '{"Order": {"itemName": "GPU", "price": "$1,250.50", '
        '"tags": "compute", "extra_col": 99}}'
    )
    res = repair_with_report(raw, schema=schema, strip_extra_fields=True)
    assert res.value == {
        "item_name": "GPU",
        "price": 1250.5,
        "tags": ["compute"],
        "note": "none",
        "qty": 0,
    }
    kinds = res.report.action_kinds
    assert "unwrapped_schema_key" in kinds
    assert "normalized_key" in kinds
    assert "coerced_type" in kinds
    assert "stripped_extra_field" in kinds
    assert "filled_default" in kinds
    assert "filled_missing_required" in kinds
    assert res.report.has_risky_repairs is True

    by_kind = {(a.kind, a.path): a for a in res.report.actions}
    assert ("unwrapped_schema_key", "$") in by_kind
    assert ("normalized_key", "$.item_name") in by_kind
    assert ("coerced_type", "$.price") in by_kind
    assert ("coerced_type", "$.tags") in by_kind
    assert ("stripped_extra_field", "$.extra_col") in by_kind
    assert ("filled_default", "$.note") in by_kind
    assert ("filled_missing_required", "$.qty") in by_kind

    # Double-encoded JSON object & fallback default
    raw_nested = '{"item_name": "Cable", "qty": "bad_int"}'
    r_nested = repair_with_report(raw_nested, schema=schema)
    assert r_nested.value["qty"] == 0
    assert "fallback_default" in r_nested.report.action_kinds
    assert r_nested.report.has_risky_repairs is True

    outer_schema = {"type": "object", "properties": {"payload": schema}, "required": ["payload"]}
    r_double = repair_with_report(
        '{"payload": "{\\"item_name\\": \\"Fan\\", \\"qty\\": 2}"}',
        schema=outer_schema,
    )
    assert r_double.value["payload"]["item_name"] == "Fan"
    assert ("unwrapped_json_string", "$.payload") in {
        (a.kind, a.path) for a in r_double.report.actions
    }


def test_report_to_dict_json_roundtrip() -> None:
    res = repair_with_report('Sure: {"qty": 6')
    payload = res.report.to_dict()
    encoded = json.dumps(payload)
    decoded: dict[str, Any] = json.loads(encoded)
    assert decoded["repaired"] is True
    assert decoded["truncated"] is True
    assert decoded["truncated_number"] is True
    assert decoded["has_risky_repairs"] is True
    assert decoded["found_json"] is True
    assert isinstance(decoded["actions"], list)
    assert all(isinstance(a, RepairAction) for a in res.report.actions)


def test_stream_finalize_with_report_parity_and_reset() -> None:
    raw = (
        '<think>{"draft": 1}</think>\n```json\n'
        '{"TradeAlert": {"ticker": "GOOGL", "direction": "LONG", '
        '"confidence": "0.82", "quantity": 6'
    )
    expected = repair_with_report(raw, schema=TradeAlert, return_instance=True)
    assert expected.value == repair(raw, schema=TradeAlert, return_instance=True)

    for step in (1, 5, len(raw)):
        sr = StreamRepairer(schema=TradeAlert, return_instance=True)
        for i in range(0, len(raw), step):
            sr.feed(raw[i : i + step])
        got = sr.finalize_with_report(fill_defaults=True)
        assert got.value == expected.value
        assert got.report == expected.report

    # reset() clears prior flags completely
    sr.reset()
    sr.feed('{"ticker": "SPY", "direction": "long", "confidence": 0.9, "quantity": 10}')
    clean = sr.finalize_with_report()
    assert clean.report.truncated is False
    assert clean.report.truncated_number is False
    assert "skipped_think_block" not in clean.report.action_kinds
    assert "stripped_markdown_fence" not in clean.report.action_kinds
    assert "unwrapped_schema_key" not in clean.report.action_kinds
