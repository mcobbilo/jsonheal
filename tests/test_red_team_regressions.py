"""Regression tests for red-team findings (streaming parity, determinism, safety, O(N) scaling)."""

from __future__ import annotations

import enum
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import pytest

from jsonheal import RepairError, StreamRepairer, repair, repair_to_json


class PlainColor(enum.Enum):
    RED = 1
    BLUE = 2


@dataclass
class WidgetWithEnumDefault:
    name: str
    color: PlainColor = PlainColor.RED


@dataclass
class WidgetWithSetFactory:
    tags: set[str] = field(default_factory=set)


@dataclass
class RequiredPair:
    a: int
    b: str


# --- C1: Streaming vs batch parity on preambles starting with numbers, keywords, or quotes ---


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('1. Here is the result: {"a": 1}', {"a": 1}),
        ('2 items found: [{"id": 1}, {"id": 2}]', [{"id": 1}, {"id": 2}]),
        ('3 results:\n```json\n{"ok": true}\n```', {"ok": True}),
        ('true story! here: {"a": 1}', {"a": 1}),
        ('null hypothesis rejected. {"p": 0.01}', {"p": 0.01}),
        ('None of the above apply, so: {"verdict": "skip"}', {"verdict": "skip"}),
        ('"Sure!" Here you go: {"a": 1}', {"a": 1}),
        ('Format is {key: value}. Output: {"a": 1}', {"a": 1}),
    ],
)
def test_c1_preamble_batch_and_1char_streaming_equivalence(raw: str, expected: Any) -> None:
    assert repair(raw) == expected
    sr = StreamRepairer()
    for ch in raw:
        sr.feed(ch)
    assert sr.finalize() == expected


# --- C2: Quote-lookahead chunking invariance & adversarial mutation streaming fuzz ---


def test_c2_quote_lookahead_newline_chunk_invariance() -> None:
    raw = '{"a": "x" "9// c\n :"b": ., "c": 1_0}'
    batch = repair(raw)
    for sizes in ([1], [2, 5, 6], [3, 1, 4]):
        sr = StreamRepairer()
        idx = 0
        step_idx = 0
        while idx < len(raw):
            step = sizes[step_idx % len(sizes)]
            sr.feed(raw[idx : idx + step])
            idx += step
            step_idx += 1
        assert sr.finalize() == batch


def test_c2_mutation_fuzz_streaming_equals_batch_1000_cases() -> None:
    rng = random.Random(1337)
    alpha = [
        *'{}[]:,"\'\\/*` \n\tabtrufalsnNoneTF0123456789.-+eE_$u',
        "true",
        "null",
        "None",
        "```json\n",
        "```",
        "//",
        "/*",
        "*/",
        '"k":',
        "\\u00",
        "\\ud83d",
    ]
    seeds = [
        '{"a": [1, 2, {"b": "c"}], "d": true}',
        'Sure [1]:\n```json\n{"q": "He said "hi" now", "n": 3}\n```',
        "{'x': 'don't', y: None, z: [1 2 3]}",
        '["a"\n"b"\n"say "x" ok"\n]',
        '{"a": "x" // c\n "b": .5, "c": 1_0}',
    ]

    for t in range(1000):
        if t % 2:
            raw = "".join(rng.choice(alpha) for _ in range(rng.randint(1, 35)))
        else:
            chars = list(rng.choice(seeds))
            for _ in range(rng.randint(1, 5)):
                pos = rng.randint(0, len(chars))
                if rng.random() < 0.4 and chars:
                    del chars[min(pos, len(chars) - 1)]
                else:
                    chars.insert(pos, rng.choice(alpha))
            raw = "".join(chars)

        sizes = [1] if t % 3 == 0 else [rng.randint(1, 6) for _ in range(6)]
        batch = repair(raw)
        sr = StreamRepairer()
        i = k = 0
        while i < len(raw):
            s = sizes[k % len(sizes)]
            sr.feed(raw[i : i + s])
            i += s
            k += 1
        assert sr.finalize() == batch, f"Divergence on {raw!r} with sizes={sizes}"


# --- C3(b): Linear-time streaming on paused quote + long whitespace / comments ---


def test_c3_paused_quote_long_whitespace_is_linear() -> None:
    raw_4k = '{"a": "x"' + (" " * 4000) + "}"
    raw_16k = '{"a": "x"' + (" " * 16000) + "}"

    sr1 = StreamRepairer()
    t0 = time.perf_counter()
    for ch in raw_4k:
        sr1.feed(ch)
    assert sr1.finalize() == {"a": "x"}
    dt_4k = max(time.perf_counter() - t0, 1e-6)

    sr2 = StreamRepairer()
    t1 = time.perf_counter()
    for ch in raw_16k:
        sr2.feed(ch)
    assert sr2.finalize() == {"a": "x"}
    dt_16k = time.perf_counter() - t1

    # 4x input size must stay well below quadratic 16x (and complete quickly)
    assert dt_16k < 0.25
    assert (dt_16k / dt_4k) < 8.0


def test_c3_long_unclosed_block_comment_streaming_is_fast() -> None:
    raw = '{"a": 1 /* ' + ("c" * 12000)
    sr = StreamRepairer()
    t0 = time.perf_counter()
    for ch in raw:
        sr.feed(ch)
    assert sr.finalize() == {"a": 1}
    assert (time.perf_counter() - t0) < 0.25


# --- H1: Cross-process PYTHONHASHSEED determinism ---


def test_h1_cross_process_hashseed_determinism() -> None:
    snippet = (
        "from jsonheal import repair_to_json\n"
        "keys = ['alpha', 'bravo', 'charlie', 'delta', 'echo', 'foxtrot']\n"
        "schema = {'type': 'object', 'properties': {k: {'type': 'string'} for k in keys}, "
        "'required': keys}\n"
        "print(repair_to_json('{\"zulu\": 1}', schema=schema))\n"
    )
    outputs: set[str] = set()
    for seed in ("1", "2", "3", "4"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        proc = subprocess.run(
            [sys.executable, "-c", snippet],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        outputs.add(proc.stdout.strip())
    assert len(outputs) == 1


# --- H2: Crash safety, deep recursive schema, Enum/set defaults, lone surrogates, type guard ---


def test_h2_deep_recursive_ref_schema_no_recursion_error() -> None:
    rec_schema = {
        "$defs": {"N": {"type": "object", "properties": {"c": {"$ref": "#/$defs/N"}}}},
        "$ref": "#/$defs/N",
    }
    depth = 1500
    raw = '{"c":' * depth + "{}"
    out = repair(raw, schema=rec_schema)
    assert isinstance(out, dict)
    cur = out
    for _ in range(depth):
        cur = cur["c"]
    assert cur == {}


def test_h2_dataclass_return_instance_with_fill_defaults_false() -> None:
    with pytest.raises(RepairError):
        repair("{}", schema=RequiredPair, fill_defaults=False, return_instance=True)
    assert repair("{}", schema=RequiredPair, fill_defaults=True, return_instance=True) == (
        RequiredPair(a=0, b="")
    )


def test_h2_plain_enum_dataclass_default_serializable() -> None:
    as_dict = repair('{"name": "w"}', schema=WidgetWithEnumDefault)
    assert as_dict == {"name": "w", "color": 1}
    dumped = repair_to_json('{"name": "w"}', schema=WidgetWithEnumDefault)
    assert json.loads(dumped) == {"name": "w", "color": 1}
    inst = repair('{"name": "w"}', schema=WidgetWithEnumDefault, return_instance=True)
    assert inst == WidgetWithEnumDefault(name="w", color=PlainColor.RED)


def test_h2_set_default_factory_serializable_and_hydratable() -> None:
    as_dict = repair("{}", schema=WidgetWithSetFactory)
    assert as_dict == {"tags": []}
    dumped = repair_to_json("{}", schema=WidgetWithSetFactory)
    assert json.loads(dumped) == {"tags": []}
    inst = repair('{"tags": ["a", "b"]}', schema=WidgetWithSetFactory, return_instance=True)
    assert isinstance(inst, WidgetWithSetFactory)
    assert inst.tags == {"a", "b"}


def test_h2_lone_low_surrogate_replaced_and_utf8_encodable() -> None:
    out = repair(r'{"s": "\udc00x"}')
    assert out == {"s": "\ufffdx"}
    encoded = repair_to_json(r'{"s": "\udc00"}').encode("utf-8")
    assert json.loads(encoded.decode("utf-8")) == {"s": "\ufffd"}
    # Raw Python lone surrogate inside input str must also serialize to valid UTF-8
    encoded_raw = repair_to_json('{"s": "\ud800"}').encode("utf-8")
    assert json.loads(encoded_raw.decode("utf-8")) == {"s": "\ufffd"}


def test_h2_non_str_inputs_raise_type_error() -> None:
    with pytest.raises(TypeError):
        repair(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        repair(b'{"a": 1}')  # type: ignore[arg-type]
    sr = StreamRepairer()
    with pytest.raises(TypeError):
        sr.feed(None)  # type: ignore[arg-type]


# --- M1: Multi-word barewords, unquoted URLs, Python tuples, EU decimals ---


def test_m1_multiword_unquoted_value_and_missing_comma_disambiguation() -> None:
    assert repair("{color: dark red, size: 2}") == {"color": "dark red", "size": 2}
    assert repair("{a: foo b: bar}") == {"a": "foo", "b": "bar"}
    sr = StreamRepairer()
    for ch in "{color: dark red, size: 2}":
        sr.feed(ch)
    assert sr.finalize() == {"color": "dark red", "size": 2}


def test_m1_unquoted_url_value() -> None:
    raw = "{u: https://x.com/a/b?q=1, ok: true}"
    assert repair(raw) == {"u": "https://x.com/a/b?q=1", "ok": True}
    sr = StreamRepairer()
    for ch in raw:
        sr.feed(ch)
    assert sr.finalize() == {"u": "https://x.com/a/b?q=1", "ok": True}


def test_m1_python_tuple_in_value_position() -> None:
    assert repair("{'a': (1, 2), 'b': [(3, 4)]}") == {"a": [1, 2], "b": [[3, 4]]}
    # Parentheses in leading prose must NOT be mistaken for a root tuple
    assert repair('Sure (see note): {"a": 1}') == {"a": 1}


def test_m1_unambiguous_european_decimal_coercion() -> None:
    assert repair('"1.234,56"', schema=float) == 1234.56
    assert repair('"€1.234,56"', schema=float) == 1234.56
    assert repair('"$1,234.56"', schema=float) == 1234.56


def test_c3_closed_grandchild_cow_mutation_isolation() -> None:
    sr = StreamRepairer()
    snap1 = sr.feed('{"users": [{"profile": {"age": 30, "tags": ["a"]}}, {"profile": {"age": 4')
    assert isinstance(snap1, dict)
    # Mutate deeply nested already-closed grandchild containers
    snap1["users"][0]["profile"]["age"] = -999
    snap1["users"][0]["profile"]["tags"].append("corrupted")
    snap2 = sr.feed("0}}]}")
    assert snap2 == {
        "users": [
            {"profile": {"age": 30, "tags": ["a"]}},
            {"profile": {"age": 40}},
        ]
    }
    assert sr.finalize() == snap2


def test_c3_nested_objects_1char_streaming_is_linear() -> None:
    raw_4k = "[" + ('{"id": 1, "v": "abc"},' * (4000 // 22)) + "]"
    raw_16k = "[" + ('{"id": 1, "v": "abc"},' * (16000 // 22)) + "]"

    sr1 = StreamRepairer()
    t0 = time.perf_counter()
    for ch in raw_4k:
        sr1.feed(ch)
    sr1.finalize()
    dt_4k = max(time.perf_counter() - t0, 1e-6)

    sr2 = StreamRepairer()
    t1 = time.perf_counter()
    for ch in raw_16k:
        sr2.feed(ch)
    sr2.finalize()
    dt_16k = time.perf_counter() - t1

    # 4x size must scale linearly (~4x), nowhere near quadratic (16x, >1s)
    assert dt_16k < 0.25
    assert (dt_16k / dt_4k) < 8.0


