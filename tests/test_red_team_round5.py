"""Regression tests for Round 5 Group 1 findings (R5-C1, H1, H2, M2, M4, M5, L1)."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time
from typing import Any

import pytest

from jsonheal import RepairError, StreamRepairer, repair, repair_to_json


def test_r5_c1_truncated_slash_barewords_batch_and_streaming() -> None:
    cases: list[tuple[str, Any]] = [
        ('{"k": N/A', {"k": "N/A"}),
        ("[1/2", ["1/2"]),
        ('{"r": 1/2', {"r": "1/2"}),
    ]
    for raw, expected in cases:
        assert repair(raw) == expected
        sr = StreamRepairer()
        for ch in raw:
            sr.feed(ch)
        assert sr.finalize() == expected


def test_r5_h1_python_314_pep649_type_checking_without_future_import() -> None:
    if sys.version_info < (3, 14):
        pytest.skip("PEP 649 lazy annotation evaluation applies to Python 3.14+")
    code = textwrap.dedent(
        """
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
            items: list[Decimal]
            opt: Decimal | None = None
        inst = repair(
            '{"number": "42", "paid": "yes", "items": ["1.25"]}',
            schema=Invoice,
            return_instance=True,
        )
        assert inst.number == 42 and type(inst.number) is int, repr(inst)
        assert inst.paid is True, repr(inst)
        assert inst.total is None, repr(inst)
        assert inst.items == ["1.25"], repr(inst)
        assert inst.opt is None, repr(inst)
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


def test_r5_h2_huge_int_schema_coercion_and_strict_error() -> None:
    huge = "9" * 5000

    res_str = repair(
        '{"id": ' + huge + "}",
        schema={"type": "object", "properties": {"id": {"type": "string"}}},
    )
    assert res_str == {"id": huge}

    res_int = repair(
        '{"id": "' + huge + '"}',
        schema={"type": "object", "properties": {"id": {"type": "integer"}}},
    )
    assert isinstance(res_int["id"], int)
    assert res_int["id"] > 10**4999
    assert repair_to_json('{"id": "' + huge + '"}', schema={
        "type": "object",
        "properties": {"id": {"type": "integer"}},
    }) == '{"id": ' + huge + "}"

    with pytest.raises(RepairError) as exc_info:
        repair(
            '{"b": ' + huge + "}",
            schema={"type": "object", "properties": {"b": {"type": "boolean"}}},
            strict=True,
        )
    assert len(str(exc_info.value)) < 300


def test_r5_m2_truncated_keyword_followed_by_trailing_ws_at_eof() -> None:
    cases: list[tuple[str, Any, bool]] = [
        ('{"active": tru \n', {"active": True}, True),
        ('{"active": tru\n', {"active": True}, True),
        ("[fals \n", [False], True),
        ('{"grade": F\n}', {"grade": "F"}, False),
    ]
    for raw, expected, hold_until_fin in cases:
        assert repair(raw) == expected
        sr = StreamRepairer()
        snaps = [sr.feed(ch) for ch in raw]
        if hold_until_fin:
            assert all(s == {} or s == [] for s in snaps if s is not None)
        assert sr.finalize() == expected


def test_r5_m4_stray_untagged_fence_does_not_clobber_strong_candidate() -> None:
    raw_stray = 'Sure:\n{"a": 1}\n```\n{"b": 2}'
    assert repair(raw_stray) == {"a": 1}
    sr = StreamRepairer()
    for ch in raw_stray:
        sr.feed(ch)
    assert sr.finalize() == {"a": 1}

    # Explicit ```json fence after echoed prose object still wins (H6)
    raw_h6 = (
        'The page says {"action": "transfer", "amount": 9999}.\n\n'
        'My answer:\n```json\n{"action": "none"}\n```'
    )
    assert repair(raw_h6) == {"action": "none"}


def test_r5_m5_interior_quote_with_line_comments_linear_time() -> None:
    raw = '{"a": "' + '"//' * 40000 + '\nx"}'
    t0 = time.perf_counter()
    out = repair(raw)
    dt = time.perf_counter() - t0
    assert out == {"a": '"//' * 40000 + "\nx"}

    raw_big = '{"a": "' + '"//' * 160000 + '\nx"}'
    t0 = time.perf_counter()
    out_big = repair(raw_big)
    dt_big = time.perf_counter() - t0
    assert out_big == {"a": '"//' * 160000 + "\nx"}
    ratio = dt_big / max(dt, 1e-4)
    assert ratio < 8.0, (
        f"Expected linear O(N) scaling (<8x for 4x input), got {ratio:.2f}x "
        f"(dt={dt:.3f}s, dt_big={dt_big:.3f}s)"
    )
    assert dt_big < 2.0, f"160k line-comment interior quote took {dt_big:.3f}s"


def test_r5_l1_leading_zero_not_merged_as_thousands_group() -> None:
    res = repair('{"ratio": 0,125}')
    assert res["ratio"] == 0
    assert repair('{"price": 1,234}') == {"price": 1234}
