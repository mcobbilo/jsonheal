"""Regression tests for Round 4 external red-team findings (C1-C4, H1-H6, M1-M5)."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

import pytest

from jsonheal import RepairError, StreamRepairer, repair, repair_to_json


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass
class Order:
    symbol: str
    side: Side
    quantity: int
    limit_price: float
    confirmed: bool


# --- C1 & C1b: Recursive array-union schema must never infinite-loop on bad leaf ---


def test_c1_recursive_array_union_terminates_on_uncoercible_leaf() -> None:
    schema: dict[str, Any] = {
        "$defs": {
            "N": {
                "type": "array",
                "items": {"anyOf": [{"type": "number"}, {"$ref": "#/$defs/N"}]},
            }
        },
        "$ref": "#/$defs/N",
    }
    t0 = time.perf_counter()
    out = repair('["x"]', schema=schema)
    dt = time.perf_counter() - t0
    assert dt < 0.5
    assert isinstance(out, list)

    # Also test deep nested list with bad leaf and StreamRepairer
    nested_schema: dict[str, Any] = {
        "$defs": {
            "Tensor": {
                "type": "array",
                "items": {"anyOf": [{"type": "number"}, {"$ref": "#/$defs/Tensor"}]},
            }
        },
        "type": "object",
        "properties": {
            "sensor": {"type": "string"},
            "values": {"$ref": "#/$defs/Tensor"},
        },
        "required": ["sensor", "values"],
    }
    raw = '{"sensor": "s1", "values": [[1.0, "n/a"]]}'
    healed = repair(raw, schema=nested_schema)
    assert healed["sensor"] == "s1"
    assert healed["values"][0][0] == 1.0

    sr = StreamRepairer(schema=nested_schema)
    for ch in raw:
        sr.feed(ch)
    assert sr.finalize() == healed


# --- C2: Recursive tagged union must be O(K * D) regardless of key order ---


def test_c2_recursive_tagged_union_linear_when_tag_is_last_key() -> None:
    k_count = 4
    defs: dict[str, Any] = {
        f"V{i}": {
            "type": "object",
            "properties": {
                "kind": {"const": f"v{i}"},
                "child": {"$ref": "#/$defs/Node"},
            },
            "required": ["kind"],
        }
        for i in range(k_count)
    }
    defs["Node"] = {"anyOf": [{"$ref": f"#/$defs/V{i}"} for i in range(k_count)]}
    schema: dict[str, Any] = {"$defs": defs, "$ref": "#/$defs/Node"}

    def build_doc(depth: int, *, tag_first: bool) -> str:
        node: dict[str, Any] = {"kind": "v3"}
        for _ in range(depth):
            node = (
                {"kind": "v3", "child": node}
                if tag_first
                else {"child": node, "kind": "v3"}
            )
        return json.dumps(node)

    doc_first = build_doc(12, tag_first=True)
    doc_last = build_doc(12, tag_first=False)

    t0 = time.perf_counter()
    res_first = repair(doc_first, schema=schema)
    t_first = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_last = repair(doc_last, schema=schema)
    t_last = time.perf_counter() - t0

    assert res_first == res_last
    assert t_last < 0.05
    assert t_first < 0.05


# --- C3d & C3e: fill_defaults=False and strict=True fail closed on schema mismatch ---


def test_c3d_fill_defaults_false_with_return_instance_raises_repair_error() -> None:
    with pytest.raises(RepairError):
        repair(
            '{"symbol": "AAPL"}',
            schema=Order,
            fill_defaults=False,
            return_instance=True,
        )


def test_c3e_strict_true_rejects_uncoercible_or_missing_required_schema_fields() -> None:
    # Uncoercible enum value "hold"
    with pytest.raises(RepairError):
        repair(
            '{"symbol": "AAPL", "side": "hold", "quantity": 10, '
            '"limit_price": 5.0, "confirmed": true}',
            schema=Order,
            strict=True,
            return_instance=True,
        )
    # Missing required fields without explicit defaults
    with pytest.raises(RepairError):
        repair('{"symbol": "AAPL"}', schema=Order, strict=True)
    # Uncoercible int value "a lot"
    with pytest.raises(RepairError):
        repair(
            '{"symbol": "AAPL", "side": "buy", "quantity": "a lot", '
            '"limit_price": 5.0, "confirmed": true}',
            schema=Order,
            strict=True,
        )
    # Valid coercible input still succeeds in strict=True
    valid = repair(
        '{"symbol": "AAPL", "side": "BUY", "quantity": "100", '
        '"limit_price": "$12.50", "confirmed": "yes"}',
        schema=Order,
        strict=True,
        return_instance=True,
    )
    assert valid == Order(
        symbol="AAPL",
        side=Side.BUY,
        quantity=100,
        limit_price=12.5,
        confirmed=True,
    )


# --- C4: Inline backticks in leading prose must not discard JSON ---


@pytest.mark.parametrize(
    "raw",
    [
        'The `result` object: {"a": 1}',
        'I called the `search` tool.\nResult: {"a": 1}',
        'Fields `a` and `b` are set.\n\nFinal answer:\n{"a": 1}',
        'Double ``inline`` code before JSON: {"a": 1}',
    ],
)
def test_c4_inline_backticks_in_leading_prose(raw: str) -> None:
    assert repair(raw) == {"a": 1}
    sr = StreamRepairer()
    for ch in raw:
        sr.feed(ch)
    assert sr.finalize() == {"a": 1}


# --- H1a & H1b: Bareword guesses and European/accounting numeric string cleaning ---


def test_h1a_bareword_values_and_unquoted_thousands_numbers() -> None:
    assert repair('{"grade": F}') == {"grade": "F"}
    assert repair('{"approved": No}') == {"approved": "No"}
    assert repair('{"k": N/A}') == {"k": "N/A"}
    assert repair('{"ratio": 1/2}') == {"ratio": "1/2"}
    assert repair('{"price": 1,234}') == {"price": 1234}
    assert repair('{"price": 1,234.50, "qty": 2}') == {"price": 1234.5, "qty": 2}
    # Ensure normal arrays and unquoted numeric object keys still work
    assert repair("[1,234]") == [1, 234]
    assert repair('{a: 1, 234: "id"}') == {"a": 1, "234": "id"}

    # Streaming 1-char equivalence on all H1a probes
    for probe in (
        '{"grade": F}',
        '{"approved": No}',
        '{"k": N/A}',
        '{"ratio": 1/2}',
        '{"price": 1,234}',
        '{"price": 1,234.50, "qty": 2}',
    ):
        sr = StreamRepairer()
        for ch in probe:
            sr.feed(ch)
        assert sr.finalize() == repair(probe)


def test_h1b_european_decimal_commas_and_accounting_parentheses() -> None:
    schema = {"type": "object", "properties": {"x": {"type": "number"}}}
    assert repair('{"x": "12,50"}', schema=schema)["x"] == 12.5
    assert repair('{"x": "1250,50"}', schema=schema)["x"] == 1250.5
    assert repair('{"x": "1,5"}', schema=schema)["x"] == 1.5
    assert repair('{"x": "(1,234.50)"}', schema=schema)["x"] == -1234.5
    assert repair('{"x": "($1,234.50)"}', schema=schema)["x"] == -1234.5
    # US thousands with 3 digits remain intact
    assert repair('{"x": "$1,250"}', schema=schema)["x"] == 1250.0


# --- H2: Duplicate object keys must never hit stale id()-keyed CoW snapshot cache ---


def test_h2_duplicate_object_key_no_stale_id_cache_in_streaming() -> None:
    sr = StreamRepairer()
    sr.feed('{"result": {"status": "rejected"}, ')
    sr.feed('"result": {"final": {"status": "approved"}}')
    snap = json.loads(json.dumps(sr.feed("}")))
    fin = sr.finalize()
    assert snap == {"result": {"final": {"status": "approved"}}}
    assert snap == fin


# --- H3: Linear time on unmatched closers and interior quote + block comment patterns ---


def test_h3_linear_scaling_unmatched_closers_and_quote_comments() -> None:
    t0 = time.perf_counter()
    s1 = "[" * 8000 + "}" * 8000
    out1 = repair(s1)
    dt1 = time.perf_counter() - t0
    assert isinstance(out1, list)
    assert dt1 < 0.25

    t0 = time.perf_counter()
    s2 = '{"a": "' + '"/*' * 40000 + '*/x"}'
    out2 = repair(s2)
    dt2 = time.perf_counter() - t0
    assert out2 == {"a": '"/*' * 40000 + "*/x"}
    assert dt2 < 0.25


# --- H4: Self-referential union {"$ref": "#"} must terminate cleanly ---


def test_h4_self_referencing_anyof_terminates() -> None:
    schema: dict[str, Any] = {"anyOf": [{"$ref": "#"}, {"type": "boolean"}]}
    t0 = time.perf_counter()
    out = repair("0.5", schema=schema)
    assert time.perf_counter() - t0 < 0.2
    assert out is False or out == 0.5

    pure_cycle: dict[str, Any] = {"anyOf": [{"$ref": "#"}]}
    assert repair('{"k": 1}', schema=pure_cycle) == {"k": 1}


# --- H6: Fenced JSON block wins over an earlier echoed unfenced JSON object in prose ---


def test_h6_later_json_fence_wins_over_echoed_prose_object() -> None:
    raw = (
        'The page says {"action": "transfer", "amount": 9999}.\n\n'
        'My answer:\n```json\n{"action": "none"}\n```'
    )
    assert repair(raw) == {"action": "none"}

    sr = StreamRepairer()
    for ch in raw:
        sr.feed(ch)
    assert sr.finalize() == {"action": "none"}

    # Non-JSON code fence (e.g. ```python) after real unfenced JSON must NOT clobber it
    raw_py = (
        'Here is the JSON:\n{"status": "ok"}\n\n'
        'Usage in Python:\n```python\nx = {"other": 1}\n```'
    )
    assert repair(raw_py) == {"status": "ok"}


# --- M1a & M1b: Odd fence whitespace and deep repair_to_json without RecursionError ---


def test_m1a_fence_header_with_vertical_tab_and_spaces() -> None:
    sr = StreamRepairer()
    assert sr.feed("```\x0b" + " " * 70) is None
    assert sr.feed('\n{"ok": true}\n```') == {"ok": True}
    assert sr.finalize() == {"ok": True}


def test_m1b_deep_repair_to_json_no_recursion_error() -> None:
    for depth in (1100, 5000):
        dumped = repair_to_json("[" * depth)
        assert dumped == "[" * depth + "]" * depth


# --- M2: Shallow copy + |= (__ior__) must not corrupt subsequent streaming snapshots ---


def test_m2_cow_dict_ior_preserves_snapshot_isolation() -> None:
    sr = StreamRepairer()
    snap = sr.feed('{"closed": {"k": [1]}, "open": [')
    assert isinstance(snap, dict)
    shallow = dict(snap)
    shallow["closed"] |= {"INJECTED": 1}
    later = sr.feed("1]}")
    assert later == {"closed": {"k": [1]}, "open": [1]}
    assert "INJECTED" not in later["closed"]


# --- M3: Streaming a wide object in small chunks must scale linearly ---


def test_m3_wide_object_streaming_linear_time() -> None:
    times: list[float] = []
    for n_keys in (4000, 8000):
        text = json.dumps({f"k{i}": i for i in range(n_keys)})
        sr = StreamRepairer()
        t0 = time.perf_counter()
        for i in range(0, len(text), 4):
            sr.feed(text[i : i + 4])
        res = sr.finalize()
        times.append(time.perf_counter() - t0)
        assert len(res) == n_keys
    assert times[1] < 0.8
    if times[0] > 0.02:
        assert times[1] / times[0] < 3.0


# --- M4: -0.0 sign, >4300-digit root integers, and >2^53 integer precision under number ---


def test_m4_negative_zero_huge_int_and_large_integer_number_precision() -> None:
    neg_zero = repair("[-0.0]")
    assert repr(neg_zero) == "[-0.0]"

    huge_digits = "9" * 4301
    huge_val = repair(huge_digits)
    assert isinstance(huge_val, int)
    assert huge_val > 10**4300
    assert repair_to_json(huge_digits) == huge_digits

    prec = repair(
        '{"id": 9007199254740993}',
        schema={"type": "object", "properties": {"id": {"type": "number"}}},
    )
    assert prec["id"] == 9007199254740993
    assert type(prec["id"]) is int


# --- M5: TYPE_CHECKING-only annotation must not downgrade sibling fields to 'any' ---


def test_m5_type_checking_only_annotation_preserves_sibling_field_types() -> None:
    code = textwrap.dedent(
        """
        from __future__ import annotations
        from dataclasses import dataclass
        from typing import TYPE_CHECKING
        from jsonheal import repair
        if TYPE_CHECKING:
            from decimal import Decimal
        @dataclass
        class Invoice:
            number: int
            paid: bool
            total: Decimal
        inst = repair('{"number": "42", "paid": "yes"}', schema=Invoice, return_instance=True)
        assert inst.number == 42 and type(inst.number) is int, repr(inst)
        assert inst.paid is True, repr(inst)
        assert inst.total is None, repr(inst)
        print("OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"
