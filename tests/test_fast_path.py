"""Regression tests for the zero-dependency JSONDecoder fast-path in parser.py."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pytest

from jsonheal import RepairError, StreamRepairer, repair, repair_with_report
from jsonheal.cow import _SENTINEL
from jsonheal.parser import IncrementalParser, _try_fast_json_parse, parse_raw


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


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("{}", {}),
        ("[]", []),
        ('{"a": 1, "b": [true, false, null, 2.5]}', {"a": 1, "b": [True, False, None, 2.5]}),
        ('  \n\t {"msg": "café 🚀"} \r\n ', {"msg": "café 🚀"}),
        ('[1, {"nested": [2, 3]}]', [1, {"nested": [2, 3]}]),
    ],
)
def test_fast_path_hits_valid_objects_and_arrays(raw: str, expected: object) -> None:
    got = _try_fast_json_parse(raw)
    assert got is not _SENTINEL
    assert got == expected

    res = repair_with_report(raw)
    assert res.value == expected
    assert res.report.repaired is False
    assert res.report.truncated is False
    assert res.report.truncated_number is False
    assert res.report.found_json is True
    assert res.report.has_risky_repairs is False
    assert res.report.actions == ()


@pytest.mark.parametrize(
    ("raw", "root_hint"),
    [
        ("", None),
        ("   \n\t ", None),
        ('Sure! Here it is: {"a": 1}', None),
        ('{"a": 1} trailing', None),
        ('```json\n{"a": 1}\n```', None),
        ('{"a": 1', None),
        ("42", None),
        ("true", None),
        ('"hello"', None),
        ("null", None),
        ("[1, 2]", "object"),
        ('{"x": NaN}', None),
        ('{"x": Infinity}', None),
        ('{"x": -Infinity}', None),
        ('{"x": 1e400}', None),
        ('{"x": -1e400}', None),
        ('{"a": "\\uD800"}', None),
        ('{"a": "\\ud83d\\ude00"}', None),
        ('{"a": "\ud800"}', None),
        ('{"big": ' + ("9" * 5000) + "}", None),
    ],
)
def test_fast_path_bypasses_edge_cases(raw: str, root_hint: str | None) -> None:
    assert _try_fast_json_parse(raw, root_hint=root_hint) is _SENTINEL


def test_fast_path_deep_nesting_returns_sentinel_or_exact_tree() -> None:
    deep = "[" * 1500 + "]" * 1500
    fast = _try_fast_json_parse(deep)
    if fast is not _SENTINEL:
        cur = fast
        depth = 0
        while isinstance(cur, list) and cur:
            cur = cur[0]
            depth += 1
        assert depth == 1499
        assert cur == []


def _inc_parse(raw: str, *, root_hint: str | None = None) -> tuple[bool, object]:
    parser = IncrementalParser(root_hint=root_hint)
    parser.advance(raw, eof=True)
    return parser.result()


def test_fast_path_end_to_end_parity_with_incremental_parser() -> None:
    cases = [
        "{}",
        "[]",
        '{"a": 1, "b": "café 🚀", "c": -0.0, "d": -0, "e": 1e5}',
        '{"a": "\\b\\f\\n\\r\\t\\/\\\\\\""}',
        '{"a": 1, "a": 2}',
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
        '{"x": 1e400}',
        '{"x": -1e400}',
        '{"a": "\\uD800"}',
        '{"a": "\ud800"}',
        '{"a": "\\uD83D\\uDE00"}',
        '{"a": 1',
        "42",
        "true",
    ]
    for raw in cases:
        found_inc, val_inc = _inc_parse(raw)
        found_fast, val_fast = parse_raw(raw)
        assert found_fast == found_inc, raw
        assert val_fast == val_inc, raw
        assert repair(raw) == val_inc, raw

        sr = StreamRepairer()
        sr.feed(raw)
        assert sr.finalize() == val_inc, raw

    # Explicit semantic checks on bypassed edge cases
    r_nan = repair_with_report('{"x": NaN}')
    assert r_nan.value == {"x": None}
    assert "fixed_python_literal" in r_nan.report.action_kinds

    assert repair('{"x": 1e400}') == {"x": None}
    assert repair('{"x": -1e400}') == {"x": None}
    assert repair('{"a": "\\uD800"}') == {"a": "\ufffd"}
    assert repair('{"a": "\ud800"}') == _inc_parse('{"a": "\ud800"}')[1]
    assert repair('{"a": "\\uD83D\\uDE00"}') == {"a": "😀"}

    big_digits = "9" * 5000
    big_val = repair('{"big": ' + big_digits + "}")
    assert big_val["big"] == (10**5000) - 1

    deep = "[" * 1500 + "]" * 1500
    deep_val = repair(deep)
    cur = deep_val
    depth = 0
    while isinstance(cur, list) and cur:
        cur = cur[0]
        depth += 1
    assert depth == 1499
    assert cur == []

    assert parse_raw("[1, 2, 3]", root_hint="object") == (False, {})
    with pytest.raises(RepairError):
        parse_raw("[1, 2, 3]", root_hint="object", strict=True)


def test_fast_path_preserves_schema_coercion_and_wrapper_unwrap() -> None:
    raw = (
        '{"TradeAlert": {"ticker": "NVDA", "direction": "LONG", '
        '"confidence": "0.87", "quantity": "150", '
        '"levels": [{"label": "entry", "price": "138.5", "hit": "true"}]}}'
    )
    res = repair_with_report(raw, schema=TradeAlert, return_instance=True)
    assert isinstance(res.value, TradeAlert)
    assert res.value.ticker == "NVDA"
    assert res.value.direction == "long"
    assert res.value.confidence == 0.87
    assert res.value.quantity == 150
    assert res.value.levels == [_PriceLevel(label="entry", price=138.5, hit=True)]
    assert "unwrapped_schema_key" in res.report.action_kinds
    assert "coerced_type" in res.report.action_kinds
    assert res.report.repaired is True
