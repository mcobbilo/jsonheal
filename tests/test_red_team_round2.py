"""Round-2 red-team regression suite for unions, recursive schemas, CoW, and O(N) streaming."""

from __future__ import annotations

import copy
import enum
import json
import pickle
import random
import time
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

from jsonheal import StreamRepairer, repair, repair_to_json

# --- Helpers & Fixtures ---


@dataclass
class RecNode:
    val: int
    user_name: str = "anon"
    next: RecNode | None = None


@dataclass
class BuyOrder:
    action: Literal["buy"]
    limit_price: float


@dataclass
class SellOrder:
    action: Literal["sell"]
    stop_price: float


class OkResp(TypedDict):
    status: Literal["ok"]
    code: int


class ErrResp(TypedDict):
    status: Literal["error"]
    code: int


class MemberRole(enum.Enum):
    ADMIN = "admin"
    USER = "user"


@dataclass
class TeamMember:
    id: int
    role: MemberRole


class TeamPayload(TypedDict):
    lead: TeamMember


@dataclass
class NestedBox:
    children: list[NestedBox] = field(default_factory=list)


@dataclass
class NanDefaultMetric:
    score: float = float("nan")
    limit: float = float("inf")


class TableRow(TypedDict):
    item_id: int
    user_name: str
    active: bool


class TableDoc(TypedDict):
    rows: list[TableRow]


# --- RT2-C1: Tagged / Discriminated Unions, Typed Array Unions & Scalar Priority ---


def test_rt2_c1_tagged_union_camelcase_and_hydration() -> None:
    raw_camel = '{"action": "sell", "stopPrice": "$125.50"}'
    assert repair(raw_camel, schema=BuyOrder | SellOrder) == {
        "action": "sell",
        "stop_price": 125.5,
    }
    inst = repair(raw_camel, schema=BuyOrder | SellOrder, return_instance=True)
    assert inst == SellOrder(action="sell", stop_price=125.5)


def test_rt2_c1_tagged_union_identical_keys_literal_discriminator() -> None:
    assert repair('{"status": "error", "code": "500"}', schema=OkResp | ErrResp) == {
        "status": "error",
        "code": 500,
    }
    assert repair('{"status": "ok", "code": "200"}', schema=OkResp | ErrResp) == {
        "status": "ok",
        "code": 200,
    }


def test_rt2_c1_typed_array_union_and_scalar_vs_array_priority() -> None:
    assert repair('["hello", "world"]', schema=list[int] | list[str]) == ["hello", "world"]
    assert repair("[1, 2]", schema=list[int] | list[str]) == [1, 2]
    assert repair('"42"', schema=list[int] | int) == 42
    assert repair('"yes"', schema=list[int] | bool) is True
    assert repair('"[10, 20]"', schema=list[int] | int) == [10, 20]


# --- RT2-C2: Multi-Snapshot CoW Isolation, Duplicate-Key Spine Mirror & Pickle ---


def test_rt2_c2_cross_snapshot_mutation_isolation() -> None:
    # A1: Mutating snap1 after snap2 is already returned must not corrupt snap2
    sr = StreamRepairer()
    snap1 = sr.feed('{"arr": [1, 2], "x": "a')
    snap2 = sr.feed("b")
    assert snap1 is not None and snap2 is not None
    snap1["arr"].append(999)
    assert snap2["arr"] == [1, 2]

    # A2: Post-DONE consecutive snapshots must not alias
    sr_done = StreamRepairer()
    done1 = sr_done.feed('{"arr": [1, 2]}')
    done2 = sr_done.feed("")
    assert done1 is not None and done2 is not None
    done1["arr"].append(777)
    assert done2["arr"] == [1, 2]

    # A3: Sibling subtree isolation after partial detach
    sr_sib = StreamRepairer()
    s1 = sr_sib.feed('{"u": {"a": [1], "b": [2]}, "tail": "x')
    assert s1 is not None
    s1["u"]["a"].append(11)
    s2 = sr_sib.feed("y")
    assert s2 is not None
    s1["u"]["b"].append(22)
    assert s2["u"]["b"] == [2]


def test_rt2_c2_duplicate_key_overwrite_in_streaming_snapshot() -> None:
    sr = StreamRepairer()
    sr.feed('{"a": {"x": 1}, "b": "')
    snap_mid = sr.feed('ok", "a": {"x": 2}, "d": 3, "c": "hi')
    assert snap_mid == {"a": {"x": 2}, "b": "ok", "d": 3, "c": "hi"}
    assert sr.finalize() == {"a": {"x": 2}, "b": "ok", "d": 3, "c": "hi"}

    # Duplicate key overwritten by an open child container preserves dict key order
    sr2 = StreamRepairer()
    sr2.feed('{"a": 1, "b": 2, ')
    snap_open = sr2.feed('"a": {"nested": "v')
    fin_open = sr2.finalize()
    assert snap_open == fin_open == {"a": {"nested": "v"}, "b": 2}
    assert list(snap_open.keys()) == list(fin_open.keys()) == ["a", "b"]


def test_rt2_c2_snapshot_pickle_and_deepcopy_safe() -> None:
    sr = StreamRepairer()
    snap = sr.feed('{"closed": {"k": [1, 2]}, "open": "v')
    assert snap is not None
    cloned = copy.deepcopy(snap)
    unpickled = pickle.loads(pickle.dumps(snap))
    assert cloned == snap
    assert unpickled == snap
    unpickled["closed"]["k"].append(3)
    assert snap["closed"]["k"] == [1, 2]


# --- RT2-C3: Recursive Optional[Self] Dataclasses & Pydantic-v2 $ref Schemas ---


def test_rt2_c3_recursive_optional_dataclass_heals_and_hydrates_all_depths() -> None:
    raw = (
        '{"val": "1", "userName": "alice", "extra": 9, '
        '"next": {"val": "2", "userName": "bob", "extra": 8, "next": {"val": "3"}}}'
    )
    healed = repair(raw, schema=RecNode, strip_extra_fields=True)
    assert healed == {
        "val": 1,
        "user_name": "alice",
        "next": {
            "val": 2,
            "user_name": "bob",
            "next": {"val": 3, "user_name": "anon", "next": None},
        },
    }

    inst = repair(raw, schema=RecNode, return_instance=True)
    assert inst == RecNode(
        val=1,
        user_name="alice",
        next=RecNode(
            val=2,
            user_name="bob",
            next=RecNode(val=3, user_name="anon", next=None),
        ),
    )


def test_rt2_c3_pydantic_v2_recursive_ref_anyof_default_schema() -> None:
    pydantic_schema = {
        "$defs": {
            "Tree": {
                "type": "object",
                "properties": {
                    "count": {"type": "integer"},
                    "item_name": {"type": "string", "default": "leaf"},
                    "child": {
                        "anyOf": [{"$ref": "#/$defs/Tree"}, {"type": "null"}],
                        "default": None,
                    },
                },
                "required": ["count"],
            }
        },
        "$ref": "#/$defs/Tree",
    }
    raw = (
        '{"count": "10", "itemName": "root", '
        '"child": {"count": "20", "itemName": "branch", "child": {"count": "30"}}}'
    )
    assert repair(raw, schema=pydantic_schema) == {
        "count": 10,
        "item_name": "root",
        "child": {
            "count": 20,
            "item_name": "branch",
            "child": {"count": 30, "item_name": "leaf", "child": None},
        },
    }


# --- RT2-C4: >32-Char Markdown Fence Headers & CommonMark Info Strings ---


def test_rt2_c4_long_markdown_fence_header_streaming_parity() -> None:
    for raw, expected in [
        ("```json" + (" " * 40) + '\n"hello"\n```', "hello"),
        ('```json title="response_payload_v1.json"\n42\n```', 42),
        ("```" + (" " * 40) + 'json\ntrue\n```', True),
    ]:
        assert repair(raw) == expected
        sr = StreamRepairer()
        for ch in raw:
            sr.feed(ch)
        assert sr.finalize() == expected


# --- RT2-H1 & RT2-H2: Linear O(N) Schema Streaming, Long Barewords & Post-Quote Comments ---


def test_rt2_h1_schema_streaming_is_linear_and_memoizes_default_factory() -> None:
    def make_payload(rows: int) -> str:
        body = ", ".join(
            f'{{"itemId": "{i}", "userName": "u_{i}", "active": "yes"}}' for i in range(rows)
        )
        return f'{{"rows": [{body}]}}'

    p_small = make_payload(50)
    p_large = make_payload(200)  # 4x input

    sr1 = StreamRepairer(schema=TableDoc)
    t0 = time.perf_counter()
    for i in range(0, len(p_small), 4):
        sr1.feed(p_small[i : i + 4])
    fin1 = sr1.finalize()
    dt_small = max(time.perf_counter() - t0, 1e-6)
    assert len(fin1["rows"]) == 50 and fin1["rows"][0]["item_id"] == 0

    sr2 = StreamRepairer(schema=TableDoc)
    t1 = time.perf_counter()
    for i in range(0, len(p_large), 4):
        sr2.feed(p_large[i : i + 4])
    fin2 = sr2.finalize()
    dt_large = time.perf_counter() - t1
    assert fin2 == repair(p_large, schema=TableDoc)
    assert dt_large < 0.35
    assert (dt_large / dt_small) < 8.5

    calls = 0

    def factory() -> list[str]:
        nonlocal calls
        calls += 1
        return []

    @dataclass
    class DocWithFactory:
        text: str
        tags: list[str] = field(default_factory=factory)

    sr_f = StreamRepairer(schema=DocWithFactory, fill_defaults=True)
    for ch in '{"text": "' + ("x" * 100) + '"}':
        sr_f.feed(ch)
    sr_f.finalize()
    assert calls <= 2


def test_rt2_h2_long_bareword_and_post_quote_comment_streaming_linear() -> None:
    for builder, expected_fn in [
        (lambda n: '{"k": ' + ("a" * n), lambda n: {"k": "a" * n}),
        (lambda n: '{"a": "val" /* ' + ("c" * n), lambda _n: {"a": "val"}),
    ]:
        p4 = builder(3000)
        p12 = builder(12000)  # 4x

        sr1 = StreamRepairer()
        t0 = time.perf_counter()
        for ch in p4:
            sr1.feed(ch)
        assert sr1.finalize() == expected_fn(3000)
        dt4 = max(time.perf_counter() - t0, 1e-6)

        sr2 = StreamRepairer()
        t1 = time.perf_counter()
        for ch in p12:
            sr2.feed(ch)
        assert sr2.finalize() == expected_fn(12000)
        dt12 = time.perf_counter() - t1

        assert dt12 < 0.25
        assert (dt12 / dt4) < 8.5


# --- RT2-H3 & RT2-H4: Tuple ')' vs JSON '[' Arrays, Dotted Multi-Word Values & Quoted Keys ---


def test_rt2_h3_parentheses_inside_json_arrays_do_not_close_array() -> None:
    assert repair('["see ("quote") here", "second"]') == ['see ("quote") here', "second"]
    assert repair("[{'msg': 'see ('quote') here'}, {'msg': 'second'}]") == [
        {"msg": "see ('quote') here"},
        {"msg": "second"},
    ]
    assert repair('[{"msg": "note (see "appendix"), thanks"}, {"msg": "second"}]') == [
        {"msg": 'note (see "appendix"), thanks'},
        {"msg": "second"},
    ]
    # Real Python tuples still repair properly
    assert repair('{"coords": (10, 20), "nested": [(1, "a"), (2, "b")]}') == {
        "coords": [10, 20],
        "nested": [[1, "a"], [2, "b"]],
    }


def test_rt2_h4_multiword_unquoted_dotted_values_and_hyphenated_quoted_keys() -> None:
    raw1 = "{note: version 1.2.3, status: ok}"
    raw2 = "{price_note: approx $12.50 USD, ok: true}"
    raw3 = '{"The "100" - "200" range": "ok"}'

    assert repair(raw1) == {"note": "version 1.2.3", "status": "ok"}
    assert repair(raw2) == {"price_note": "approx $12.50 USD", "ok": True}
    assert repair(raw3) == {'The "100" - "200" range': "ok"}

    for raw in (raw1, raw2, raw3):
        sr = StreamRepairer()
        for ch in raw:
            sr.feed(ch)
        assert sr.finalize() == repair(raw)


# --- RT2-H5: Monotonic Non-None Streaming & No False Root Primitive Flicker ---


def test_rt2_h5_preamble_does_not_flicker_root_primitive_or_regress_to_none() -> None:
    raw = 'True enough, here is the payload: {"ok": 1}'
    sr = StreamRepairer()
    snaps: list[Any] = []
    saw_val = False
    for ch in raw:
        s = sr.feed(ch)
        if s is not None:
            saw_val = True
            snaps.append(s)
        else:
            assert not saw_val, "feed() regressed from non-None back to None!"
    assert all(isinstance(x, dict) for x in snaps)
    assert sr.finalize() == {"ok": 1}

    # Candidate followed by skipped non-JSON fence must also never regress to None
    raw_fence = 'See [1] first:\n```python\nx = 1\n```\n{"real": 2}'
    sr2 = StreamRepairer()
    saw_val2 = False
    for ch in raw_fence:
        s2 = sr2.feed(ch)
        if s2 is not None:
            saw_val2 = True
        else:
            assert not saw_val2, "feed() regressed to None during skipped fence!"
    assert sr2.finalize() == {"real": 2}


# --- RT2-M1, RT2-M2, RT2-M3: NaN Schema Defaults, Composite/Deep Hydration, Surrogate Tails ---


def test_rt2_m1_nan_and_inf_schema_defaults_serialize_to_valid_json() -> None:
    dumped = repair_to_json("{}", schema=NanDefaultMetric)
    assert json.loads(dumped) == {"score": None, "limit": None}


def test_rt2_m2_composite_typeddict_hydration_and_deep_150_level_hydration() -> None:
    inst = repair(
        '{"lead": {"id": "7", "role": "ADMIN"}}',
        schema=TeamPayload,
        return_instance=True,
    )
    assert inst == {"lead": TeamMember(id=7, role=MemberRole.ADMIN)}

    deep_raw = '{"children": [' * 150 + "]}" * 150
    box = repair(deep_raw, schema=NestedBox, return_instance=True)
    cur: Any = box
    levels = 0
    while isinstance(cur, NestedBox) and cur.children:
        levels += 1
        cur = cur.children[0]
    # 150 nested NestedBox instances connected by 149 parent->child edges
    assert levels == 149
    assert isinstance(cur, NestedBox)


def test_rt2_m3_truncated_high_surrogate_escape_consistency() -> None:
    # Unclosed mid-escape high surrogates at EOF consistently drop incomplete escape tail
    assert repair('{"a": "abc\\ud83d') == {"a": "abc"}
    assert repair('{"a": "abc\\ud83d\\') == {"a": "abc"}
    assert repair('{"a": "abc\\ud83d\\u12') == {"a": "abc"}
    # Closed lone high surrogate is replaced with U+FFFD
    assert repair('{"a": "abc\\ud83d"}') == {"a": "abc\ufffd"}


def test_rt2_expanded_grammar_fuzz_500_cases() -> None:
    tokens = [
        "{", "}", "[", "]", "(", ")", ":", ",", " ", "\n",
        '"a"', "'a'", "key_1", '"see ("x")"', "version 1.2",
        "true", "None", "42", ".5", "// c\n", "/* b */",
        "```json" + " " * 36 + "\n", "\n```", "Per [1] ", "True ",
        "\\ud83d\\ude00", "\\ud83d", "\\",
    ]
    rng = random.Random(202602)
    for i in range(500):
        raw = "".join(rng.choice(tokens) for _ in range(rng.randint(1, 18)))
        batch = repair(raw)
        sr = StreamRepairer()
        saw_non_none = False
        for ch in raw if i < 200 else [raw[j : j + 3] for j in range(0, len(raw), 3)]:
            snap = sr.feed(ch)
            if snap is not None:
                saw_non_none = True
            else:
                assert not saw_non_none, f"Regressed to None on {raw!r}"
        assert sr.finalize() == batch
