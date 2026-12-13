"""Round-3 red-team regression suite for frame IDs, CoW copies, unions, and Draft-7 refs."""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, TypedDict

from jsonheal import StreamRepairer, repair, repair_to_json


class GroupRow(TypedDict):
    tags: list[int]


class GroupsPayload(TypedDict):
    groups: list[GroupRow]


class SimpleRow(TypedDict):
    x: int


@dataclass
class DogConfig:
    bark_volume: int = 5


@dataclass
class CatConfig:
    purr_freq: float = 25.0


@dataclass
class CatRequired:
    purr_freq: float


class OrderSide(enum.Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass
class EnumBuy:
    side: Literal[OrderSide.BUY]
    amount: float


@dataclass
class EnumSell:
    side: Literal[OrderSide.SELL]
    amount: float


# --- RT3-C1: Sibling open-array frame-ID reuse in StreamRepairer(schema=...) ---


def test_rt3_c1_sibling_open_array_frame_id_no_memo_contamination() -> None:
    sr = StreamRepairer(schema=GroupsPayload)
    sr.feed('{"groups": [{"tags": ["111", ')
    sr.feed('"222"')
    sr.feed("]}, ")
    snap = sr.feed('{"tags": ["999", ')
    assert snap == {"groups": [{"tags": [111, 222]}, {"tags": [999]}]}
    assert sr.finalize() == {"groups": [{"tags": [111, 222]}, {"tags": [999]}]}


# --- RT3-C2: All-optional union variants must not vacuously hijack Pass 1 ---


def test_rt3_c2_optional_union_variants_do_not_hijack_coerced_sibling() -> None:
    assert repair(
        '{"purr_freq": "30.5"}',
        schema=DogConfig | CatConfig,
        return_instance=True,
    ) == CatConfig(purr_freq=30.5)

    assert repair(
        '{"purr_freq": "30.5"}',
        schema=DogConfig | CatRequired,
        return_instance=True,
    ) == CatRequired(purr_freq=30.5)


# --- RT3-H1: CoW isolation under C-level {**snap} / list + [] and coerced prev_prefix items ---


def test_rt3_h1_cow_isolation_on_coerced_prev_prefix_and_c_shallow_copies() -> None:
    # Scalar-wrapped array elements in prev_prefix
    sr_wrap = StreamRepairer(schema=list[list[int]])
    w1 = sr_wrap.feed("[10, 2")
    w2 = sr_wrap.feed("0, 3")
    assert w1 is not None and w2 is not None
    w1[0].append(9999)
    assert w2[0] == [10]

    # Double-encoded object elements in prev_prefix
    sr_de = StreamRepairer(schema=list[SimpleRow])
    d1 = sr_de.feed('["{\\"x\\": \\"7\\"}", "{\\"x\\": \\"8')
    d2 = sr_de.feed('\\"}"')
    assert d1 is not None and d2 is not None
    d1[0]["x"] = -999
    assert d2[0]["x"] == 7

    # C-level dict unpacking {**snap}
    sr_unpack = StreamRepairer()
    u1 = sr_unpack.feed('{"arr": [1, 2], "x": "a')
    u2 = sr_unpack.feed("b")
    assert u1 is not None and u2 is not None
    unpacked = {**u1}
    unpacked["arr"].append(888)
    u3 = sr_unpack.feed("c")
    assert u2["arr"] == [1, 2]
    assert u3 is not None and u3["arr"] == [1, 2]

    # C-level list concatenation (snap['mat'] + [])
    sr_cat = StreamRepairer()
    c1 = sr_cat.feed('{"mat": [[1, 2]], "x": "a')
    c2 = sr_cat.feed("b")
    assert c1 is not None and c2 is not None
    concat_copy = c1["mat"] + []
    concat_copy[0].append(555)
    c3 = sr_cat.feed("c")
    assert c2["mat"] == [[1, 2]]
    assert c3 is not None and c3["mat"] == [[1, 2]]


# --- RT3-H2: Literal[PlainEnum.MEMBER] union discrimination & hydration ---


def test_rt3_h2_literal_plain_enum_union_discrimination_and_hydration() -> None:
    raw = '{"side": "sell", "amount": "$19.50"}'
    assert repair(raw, schema=EnumBuy | EnumSell) == {"side": "sell", "amount": 19.5}
    assert '"side": "sell"' in repair_to_json(raw, schema=EnumBuy | EnumSell)
    inst = repair(raw, schema=EnumBuy | EnumSell, return_instance=True)
    assert inst == EnumSell(side=OrderSide.SELL, amount=19.5)
    assert inst.side is OrderSide.SELL


# --- RT3-H3: Nested duck-typed Pydantic v2 models inside $defs preserve Field(alias=...) ---


def test_rt3_h3_nested_pydantic_defs_preserve_field_aliases() -> None:
    class _FakeField:
        def __init__(self, annotation: Any, alias: str | None = None) -> None:
            self.annotation = annotation
            self.alias = alias

    class _ChildAliased:
        model_fields: ClassVar[dict[str, _FakeField]] = {
            "internal_id": _FakeField(int, alias="id"),
        }

    class _ParentModel:
        model_fields: ClassVar[dict[str, _FakeField]] = {
            "child": _FakeField(_ChildAliased),
        }

        @classmethod
        def model_json_schema(cls) -> dict[str, Any]:
            return {
                "$defs": {
                    "_ChildAliased": {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}},
                        "required": ["id"],
                        "additionalProperties": False,
                    }
                },
                "type": "object",
                "properties": {"child": {"$ref": "#/$defs/_ChildAliased"}},
                "required": ["child"],
            }

        @classmethod
        def model_validate(cls, data: Any) -> dict[str, Any]:
            return data

    healed = repair('{"child": {"internal_id": "42"}}', schema=_ParentModel, return_instance=True)
    assert healed == {"child": {"id": 42}}


# --- RT3-H4: Draft-7 recursive allOf: [{"$ref": "#/$defs/Node"}] ---


def test_rt3_h4_draft7_recursive_allof_ref_heals_all_depths() -> None:
    draft7_schema = {
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "val": {"type": "integer"},
                    "next": {
                        "allOf": [{"$ref": "#/$defs/Node"}],
                        "default": None,
                    },
                },
                "required": ["val"],
            }
        },
        "$ref": "#/$defs/Node",
    }
    assert repair('{"val": "1", "next": {"val": "2"}}', schema=draft7_schema) == {
        "val": 1,
        "next": {"val": 2, "next": None},
    }


# --- RT3-M1, RT3-M2, RT3-M3: '--' bareword scaling, '/*/*/' split, depth-145 array union ---


def test_rt3_m1_hyphen_and_digit_prefixed_long_barewords_scale_linearly() -> None:
    for prefix in ("--", "1"):
        p_small = '{"flag": ' + prefix + ("a" * 2000)
        p_large = '{"flag": ' + prefix + ("a" * 12000)  # 6x

        sr1 = StreamRepairer()
        t0 = time.perf_counter()
        for ch in p_small:
            sr1.feed(ch)
        assert sr1.finalize() == {"flag": prefix + ("a" * 2000)}
        dt_small = max(time.perf_counter() - t0, 1e-6)

        sr2 = StreamRepairer()
        t1 = time.perf_counter()
        for ch in p_large:
            sr2.feed(ch)
        assert sr2.finalize() == {"flag": prefix + ("a" * 12000)}
        dt_large = time.perf_counter() - t1

        assert dt_large < 0.08
        assert (dt_large / dt_small) < 14.0


def test_rt3_m2_post_quote_nested_slash_star_split_closes_immediately() -> None:
    sr = StreamRepairer()
    sr.feed('{"a": "val" /*/*')
    sr.feed("/")
    snap = sr.feed(', "b": 1}')
    assert snap == {"a": "val", "b": 1}
    assert sr.finalize() == {"a": "val", "b": 1}


def test_rt3_m3_iterative_deep_double_encoded_typed_array_union() -> None:
    deep_arr_union: dict[str, Any] = {
        "$defs": {
            "W": {
                "type": "object",
                "properties": {
                    "next": {"$ref": "#/$defs/W"},
                    "arr": {
                        "anyOf": [
                            {"type": "array", "items": {"type": "integer"}},
                            {"type": "array", "items": {"type": "string"}},
                        ]
                    },
                },
            }
        },
        "$ref": "#/$defs/W",
    }
    deep_raw = '{"next": ' * 145 + '{"arr": "[\\"hello\\", \\"world\\"]"}' + "}" * 145
    res = repair(deep_raw, schema=deep_arr_union)
    cur: Any = res
    for _ in range(145):
        cur = cur["next"]
    assert cur["arr"] == ["hello", "world"]
