"""Regression tests for conservative single-key schema-name wrapper unwrapping."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, TypedDict

import pytest

from jsonheal import StreamRepairer, repair, repair_to_json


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


class IncidentReport(TypedDict):
    incident_id: str
    severity: int
    resolved: bool


@dataclass
class RecursiveNode:
    val: int = 0
    node: RecursiveNode | None = None


@dataclass
class BuyOrder:
    action: Literal["buy"]
    ticker: str
    qty: int


@dataclass
class SellOrder:
    action: Literal["sell"]
    ticker: str
    qty: int


class _DuckTradeAlert:
    ticker: str
    confidence: float
    model_fields: ClassVar[dict[str, Any]] = {}

    def __init__(self, *, ticker: str = "", confidence: float = 0.0) -> None:
        self.ticker = ticker
        self.confidence = confidence

    @classmethod
    def model_json_schema(cls) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "confidence": {"type": "number"},
            },
            "required": ["ticker", "confidence"],
        }

    @classmethod
    def model_validate(cls, data: dict[str, Any]) -> _DuckTradeAlert:
        return cls(ticker=str(data["ticker"]), confidence=float(data["confidence"]))


def test_case20_truncated_wrapper_unwrap_and_streaming() -> None:
    raw = (
        "Here is the current trade alert for Alphabet Inc. based on recent technical momentum "
        "and support levels.\n\n"
        "```json\n"
        "{\n"
        '  "TradeAlert": {\n'
        '    "ticker": "GOOGL",\n'
        '    "direction": "long",\n'
        '    "confidence": 0.82,\n'
        '    "quantity": '
    )
    expected = TradeAlert(
        ticker="GOOGL",
        direction="long",
        confidence=0.82,
        quantity=0,
        active=True,
        levels=[],
        notes="",
    )
    assert repair(raw, schema=TradeAlert, return_instance=True) == expected
    json_out = json.loads(repair_to_json(raw, schema=TradeAlert))
    assert json_out["ticker"] == "GOOGL"
    assert "TradeAlert" not in json_out

    for step in (1, 5):
        sr = StreamRepairer(schema=TradeAlert, return_instance=True)
        for i in range(0, len(raw), step):
            snap = sr.feed(raw[i : i + step])
            if isinstance(snap, dict):
                assert "TradeAlert" not in snap
        assert sr.finalize(fill_defaults=True) == expected


def test_typed_dict_wrapper_unwrap() -> None:
    raw = '{"IncidentReport": {"incident_id": "INC-101", "severity": 2, "resolved": true}}'
    assert repair(raw, schema=IncidentReport) == {
        "incident_id": "INC-101",
        "severity": 2,
        "resolved": True,
    }


@pytest.mark.parametrize("title", ["TradeAlert", "Trade Alert"])
def test_json_schema_title_wrapper_unwrap(title: str) -> None:
    schema = {
        "title": title,
        "type": "object",
        "properties": {
            "ticker": {"type": "string"},
            "quantity": {"type": "integer"},
        },
        "required": ["ticker", "quantity"],
    }
    raw = '{"TradeAlert": {"ticker": "NVDA", "quantity": "15"}}'
    assert repair(raw, schema=schema) == {"ticker": "NVDA", "quantity": 15}


def test_json_schema_defs_ref_wrapper_unwrap() -> None:
    schema = {
        "$ref": "#/$defs/TradeAlert",
        "$defs": {
            "TradeAlert": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "quantity": {"type": "integer"},
                },
                "required": ["ticker", "quantity"],
            }
        },
    }
    raw = '{"TradeAlert": {"ticker": "MSFT", "quantity": 40}}'
    assert repair(raw, schema=schema) == {"ticker": "MSFT", "quantity": 40}


def test_duck_pydantic_wrapper_unwrap() -> None:
    raw = '{"_DuckTradeAlert": {"ticker": "AAPL", "confidence": "0.9"}}'
    res = repair(raw, schema=_DuckTradeAlert, return_instance=True)
    assert isinstance(res, _DuckTradeAlert)
    assert res.ticker == "AAPL"
    assert res.confidence == 0.9


@pytest.mark.parametrize("wrapper_key", ["trade_alert", "trade-alert", "tradeAlert"])
def test_wrapper_key_normalization_variants(wrapper_key: str) -> None:
    raw = (
        f'{{"{wrapper_key}": {{"ticker": "SPY", "direction": "long", '
        '"confidence": 0.7, "quantity": 10}}'
    )
    res = repair(raw, schema=TradeAlert, return_instance=True)
    assert isinstance(res, TradeAlert)
    assert res.ticker == "SPY"
    assert res.quantity == 10

    # With normalize_keys=False, non-exact casing must NOT unwrap.
    res_no_norm = repair(raw, schema=TradeAlert, normalize_keys=False)
    assert wrapper_key in res_no_norm
    assert res_no_norm["ticker"] == ""


def test_wrapper_exact_match_when_normalize_keys_false() -> None:
    raw = '{"TradeAlert": {"ticker": "AMD", "direction": "long", "confidence": 0.8, "quantity": 5}}'
    res = repair(raw, schema=TradeAlert, normalize_keys=False, return_instance=True)
    assert isinstance(res, TradeAlert)
    assert res.ticker == "AMD"


def test_tagged_union_wrapper_unwrap() -> None:
    raw = '{"BuyOrder": {"action": "buy", "ticker": "AAPL", "qty": 10}}'
    res = repair(raw, schema=BuyOrder | SellOrder, return_instance=True)
    assert isinstance(res, BuyOrder)
    assert res == BuyOrder(action="buy", ticker="AAPL", qty=10)


def test_negative_recursive_node_field_not_unwrapped() -> None:
    raw = '{"node": {"val": 5}}'
    res = repair(raw, schema=RecursiveNode, return_instance=True)
    assert res == RecursiveNode(val=0, node=RecursiveNode(val=5, node=None))


def test_negative_multi_key_object_not_unwrapped() -> None:
    raw = '{"TradeAlert": {"ticker": "GOOGL"}, "meta": 1}'
    res = repair(raw, schema=TradeAlert)
    assert "TradeAlert" in res
    assert res["meta"] == 1
    assert res["ticker"] == ""


@pytest.mark.parametrize("raw", ['{"TradeAlert": "GOOGL"}', '{"TradeAlert": [1, 2]}'])
def test_negative_non_dict_inner_value_not_unwrapped(raw: str) -> None:
    res = repair(raw, schema=TradeAlert)
    assert "TradeAlert" in res
    assert res["ticker"] == ""


def test_negative_inner_dict_with_no_matching_keys_not_unwrapped() -> None:
    raw = '{"TradeAlert": {"unrelated": 123}}'
    res = repair(raw, schema=TradeAlert)
    assert res["TradeAlert"] == {"unrelated": 123}
    assert res["ticker"] == ""


def test_negative_freeform_dict_not_unwrapped() -> None:
    raw = '{"dict": {"a": 1}}'
    assert repair(raw, schema=dict[str, Any]) == {"dict": {"a": 1}}


def test_negative_non_matching_wrapper_key_not_unwrapped() -> None:
    raw = '{"OtherName": {"ticker": "GOOGL"}}'
    res = repair(raw, schema=TradeAlert)
    assert res["OtherName"] == {"ticker": "GOOGL"}
    assert res["ticker"] == ""
