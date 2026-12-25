"""Regression tests for skipping <think>...</think> and <thinking>...</thinking> blocks."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

import pytest

from jsonheal import RepairError, StreamRepairer, repair


@dataclass
class _PriceLevel:
    label: str
    price: float
    hit: bool = False


@dataclass
class _TradeAlert:
    ticker: str
    direction: Literal["long", "short", "neutral"]
    confidence: float
    quantity: int
    active: bool = True
    levels: list[_PriceLevel] = field(default_factory=list)
    notes: str = ""


def test_case13_think_with_valid_draft_json_skipped() -> None:
    raw = (
        "<think>\n"
        "```json\n"
        '{"draft": true, "ticker": "OLD", "direction": "short", "confidence": 0.1, "quantity": 1}\n'
        "```\n"
        "</think>\n"
        "```json\n"
        "{\n"
        '  "ticker": "SPY",\n'
        '  "direction": "long",\n'
        '  "confidence": 0.84,\n'
        '  "quantity": 300,\n'
        '  "active": true,\n'
        '  "levels": [{"label": "entry", "price": 580.0, "hit": false}],\n'
        '  "notes": "Final thesis"\n'
        "}\n"
        "```"
    )
    res = repair(raw, schema=_TradeAlert, return_instance=True)
    assert isinstance(res, _TradeAlert)
    assert res.ticker == "SPY"
    assert res.direction == "long"
    assert res.confidence == 0.84
    assert res.quantity == 300
    assert len(res.levels) == 1
    assert res.levels[0] == _PriceLevel(label="entry", price=580.0, hit=False)


def test_case15_think_aborted_json_then_tool_call_no_stray_keys() -> None:
    raw = (
        '<think>{"incident_id": "WRONG-DRAFT", "severity": 4, '
        '"resolved": fal ...oops let me fix that.</think>\n\n'
        '<tool_call>{"incident_id": "INC-5521", "severity": 2, "resolved": true, '
        '"affected_services": ["queue", "worker"], "root_cause": "Poison pill message", '
        '"downtime_minutes": 9.0}</tool_call>'
    )
    res = repair(raw)
    assert res == {
        "incident_id": "INC-5521",
        "severity": 2,
        "resolved": True,
        "affected_services": ["queue", "worker"],
        "root_cause": "Poison pill message",
        "downtime_minutes": 9.0,
    }
    assert "think" not in res


@pytest.mark.parametrize(
    ("open_tag", "close_tag"),
    [
        ("<THINK>", "</THINK>"),
        ("<Think>", "</Think>"),
        ("<thinking>", "</thinking>"),
        ("<THINKING>", "</THINKING>"),
    ],
)
def test_case_insensitive_and_thinking_variant(open_tag: str, close_tag: str) -> None:
    raw = f'{open_tag}{{"draft": true}}{close_tag}\n{{"final": 42}}'
    assert repair(raw) == {"final": 42}


def test_prose_before_think_and_multiple_think_blocks() -> None:
    raw = 'Sure! <think>{"a": 1}</think> wait <think>{"b": 2}</think> {"c": 3}'
    assert repair(raw) == {"c": 3}


def test_post_candidate_think_block_skipped() -> None:
    raw = 'Note {placeholder} <think>{"draft": 1}</think> {"real": 2}'
    assert repair(raw) == {"real": 2}


def test_root_primitives_after_think() -> None:
    assert repair("<think>compute 2+2</think>\n42") == 42
    assert repair('<think>greet</think>\n"hello"') == "hello"


def test_literal_think_tags_inside_json_strings_preserved() -> None:
    assert repair('{"msg": "<think>keep me</think>"}') == {"msg": "<think>keep me</think>"}
    assert repair('"<think>keep</think>"') == "<think>keep</think>"


def test_non_think_xml_and_angle_brackets_unaffected() -> None:
    assert repair('<tool_call>{"x": 1}</tool_call>') == {"x": 1}
    assert repair('<function_call name="x">{"x": 2}</function_call>') == {"x": 2}
    assert repair('<thinker>{"x": 3}</thinker>') == {"x": 3}
    assert repair('a < b {"x": 4}') == {"x": 4}


def test_unclosed_think_at_eof() -> None:
    raw = '<think>{"draft": 1} still thinking...'
    assert repair(raw) == {}
    with pytest.raises(RepairError):
        repair(raw, strict=True)
    res = repair(raw, schema=_TradeAlert, return_instance=True)
    assert isinstance(res, _TradeAlert)
    assert res.ticker == ""
    assert res.quantity == 0


@pytest.mark.parametrize(
    "raw",
    [
        '<think>foo </a</t</think>{"ok": true}',
        '<think></bar</think>{"ok": true}',
        '<thinking>abc </think </thinking>{"ok": true}',
    ],
)
def test_decoy_closing_tag_tails_inside_think(raw: str) -> None:
    assert repair(raw) == {"ok": True}


def test_stream_chunk_invariance_and_no_draft_snapshots() -> None:
    raw = (
        '<think>{"draft": true, "ticker": "OLD"}</think>\n'
        '```json\n{"ticker": "SPY", "ok": true}\n```'
    )
    expected: Any = repair(raw)
    assert expected == {"ticker": "SPY", "ok": True}

    for step in (1, 2, 3, 5):
        sr = StreamRepairer()
        for i in range(0, len(raw), step):
            snap = sr.feed(raw[i : i + step])
            if snap is not None:
                assert "draft" not in snap
                assert snap.get("ticker") != "OLD"
        assert sr.finalize() == expected

    # Explicit boundary splits across <think>, </think>, and decoy </a</think>
    explicit_chunks = [
        "<thi",
        "nk>foo </a<",
        "/thi",
        "nk>\n",
        '{"ticker": "SPY", "ok": true}',
    ]
    sr_split = StreamRepairer()
    for ch in explicit_chunks:
        snap = sr_split.feed(ch)
        if snap is not None:
            assert snap.get("ticker") != "OLD"
    assert sr_split.finalize() == expected

    # Reuse after reset()
    sr_split.reset()
    for ch in ["<thin", "king>x</thin", "king>", '{"reused": 1}']:
        snap = sr_split.feed(ch)
        assert snap is None or "reused" in snap
    assert sr_split.finalize() == {"reused": 1}


def test_linear_scaling_on_large_think_with_decoys() -> None:
    raw = "<think>" + ("</foo> " * 5000) + ("x" * 170_000) + '</think>{"ok": true}'
    t0 = time.monotonic()
    res = repair(raw)
    elapsed = time.monotonic() - t0
    assert res == {"ok": True}
    assert elapsed < 0.5, f"Too slow on 200KB <think> block: {elapsed:.3f}s"
