"""Tests for incremental StreamRepairer consistency, chunk splits, and snapshot isolation."""

from __future__ import annotations

import json
import random

import pytest

from jsonheal import RepairError, StreamRepairer, repair


def _stream_by_chunks(
    raw: str,
    chunk_size: int | list[int],
    **kwargs: object,
) -> tuple[list[object], object, StreamRepairer]:
    sr = StreamRepairer(**kwargs)  # type: ignore[arg-type]
    snapshots: list[object] = []
    idx = 0
    step = 0
    while idx < len(raw):
        size = chunk_size if isinstance(chunk_size, int) else chunk_size[step % len(chunk_size)]
        chunk = raw[idx : idx + size]
        idx += size
        step += 1
        snap = sr.feed(chunk)
        snapshots.append(snap)
        if snap is not None:
            json.dumps(snap, allow_nan=False)
    final = sr.finalize()
    return snapshots, final, sr


def test_one_char_streaming_nested_payload() -> None:
    raw = (
        'Sure! Per rule [1], here is the data:\n```json\n'
        '{"user": {"name": "Ada", "tags": ["ai", "dev"]}, '
        '"quote": "She said "ship it" now", "active": True, // comment\n'
        '"score": 9.5,}\n```'
    )
    _, final, sr = _stream_by_chunks(raw, 1)
    assert sr.buffer == raw
    assert final == repair(raw)


def test_random_chunk_streaming_equivalence() -> None:
    rng = random.Random(123)
    raw = (
        '{"items": [{"id": 1, "msg": "hello\\nworld 😀"}, '
        '{"id": 2 "msg": "say "hi" ok"}], "meta": None, "ok": true'
    )
    sizes = [rng.randint(1, 7) for _ in range(50)]
    _, final, _ = _stream_by_chunks(raw, sizes)
    assert final == repair(raw)


def test_split_escape_sequences_across_chunks() -> None:
    sr = StreamRepairer()
    assert sr.feed('{"s": "') == {"s": ""}
    assert sr.feed("\\") == {"s": ""}
    assert sr.feed("n") == {"s": "\n"}
    assert sr.feed("\\u") == {"s": "\n"}
    assert sr.feed("00") == {"s": "\n"}
    assert sr.feed("41") == {"s": "\nA"}
    # Split surrogate pair: \ud83d\ude00 -> 😀
    assert sr.feed("\\ud83d") == {"s": "\nA"}
    assert sr.feed("\\u") == {"s": "\nA"}
    assert sr.feed("de00") == {"s": "\nA😀"}
    assert sr.feed('"}') == {"s": "\nA😀"}
    assert sr.finalize() == {"s": "\nA😀"}


def test_split_incomplete_escape_at_finalize() -> None:
    sr = StreamRepairer()
    assert sr.feed('{"s": "abc\\u00') == {"s": "abc"}
    assert sr.finalize() == {"s": "abc"}


def test_split_surrogate_incomplete_at_finalize() -> None:
    sr = StreamRepairer()
    assert sr.feed('{"s": "abc\\ud83d\\ude') == {"s": "abc"}
    assert sr.finalize() == {"s": "abc"}


def test_split_comments_and_fences() -> None:
    chunks = [
        "``", "`", "js", "on\n", "{", "/", "/", " hi\n",
        '"a"', ":", "1", "/", "*", "x", "*", "/", "}",
    ]
    sr = StreamRepairer()
    for ch in chunks:
        sr.feed(ch)
    assert sr.finalize() == {"a": 1}


def test_zero_phantom_keys_during_feed() -> None:
    sr = StreamRepairer()
    assert sr.feed('{"status": "ok", "next_k') == {"status": "ok"}
    assert sr.feed('ey"') == {"status": "ok"}
    assert sr.feed(": ") == {"status": "ok"}
    assert sr.feed('"val') == {"status": "ok", "next_key": "val"}
    assert sr.finalize() == {"status": "ok", "next_key": "val"}


def test_in_flight_string_streams_progressively() -> None:
    sr = StreamRepairer()
    assert sr.feed('{"reply": "H') == {"reply": "H"}
    assert sr.feed("el") == {"reply": "Hel"}
    assert sr.feed("lo") == {"reply": "Hello"}
    assert sr.finalize() == {"reply": "Hello"}


def test_in_flight_empty_string_in_array() -> None:
    sr = StreamRepairer()
    assert sr.feed('{"items": ["first", "') == {"items": ["first", ""]}
    assert sr.feed('sec') == {"items": ["first", "sec"]}
    assert sr.finalize() == {"items": ["first", "sec"]}


def test_partial_keyword_holds_no_flicker() -> None:
    sr = StreamRepairer()
    assert sr.feed('{"active": ') == {}
    assert sr.feed("t") == {}
    assert sr.feed("r") == {}
    assert sr.feed("u") == {}
    assert sr.feed("e") == {"active": True}
    assert sr.finalize() == {"active": True}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"active": tru', {"active": True}),
        ('{"active": fals', {"active": False}),
        ('{"x": nul', {"x": None}),
        ('{"x": Non', {"x": None}),
    ],
)
def test_truncated_keywords_hold_during_feed_and_resolve_on_finalize(
    raw: str, expected: dict[str, object]
) -> None:
    sr = StreamRepairer()
    for ch in raw:
        snap = sr.feed(ch)
        assert snap == {}
    assert sr.finalize() == expected


def test_unquoted_bareword_resolves_after_delimiter_and_eof() -> None:
    sr = StreamRepairer()
    assert sr.feed("{color: red") == {}
    assert sr.feed("}") == {"color": "red"}
    assert sr.finalize() == {"color": "red"}


def test_snapshot_isolation_caller_mutation_safe() -> None:
    sr = StreamRepairer()
    snap1 = sr.feed('{"arr": [1, 2], "nested": {"x": 10')
    assert isinstance(snap1, dict)
    snap1["arr"].append(999)
    snap1["nested"]["x"] = -1
    snap1["injected"] = True

    snap2 = sr.feed(', "y": 20}}')
    assert snap2 == {"arr": [1, 2], "nested": {"x": 10, "y": 20}}
    assert sr.finalize() == {"arr": [1, 2], "nested": {"x": 10, "y": 20}}


def test_reset_and_reuse() -> None:
    sr = StreamRepairer()
    sr.feed('{"a": 1}')
    assert sr.finalize() == {"a": 1}

    sr.reset()
    assert sr.buffer == ""
    assert sr.feed("leading prose ") is None
    assert sr.feed("[10, 20]") == [10, 20]
    assert sr.finalize() == [10, 20]


def test_streaming_with_schema_fill_defaults_deferred_to_finalize() -> None:
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "count": {"type": "integer", "default": 5},
        },
        "required": ["name", "count"],
    }
    sr = StreamRepairer(schema=schema)
    snap = sr.feed('{"name": "Ada"')
    assert snap == {"name": "Ada"}  # fill_defaults=False during feed()
    assert sr.finalize() == {"name": "Ada", "count": 5}


def test_streaming_with_schema_fill_defaults_true_in_init() -> None:
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "count": {"type": "integer", "default": 5},
        },
        "required": ["name", "count"],
    }
    sr = StreamRepairer(schema=schema, fill_defaults=True)
    snap = sr.feed('{"name": "Ada"')
    assert snap == {"name": "Ada", "count": 5}
    assert sr.finalize(fill_defaults=False) == {"name": "Ada"}


def test_streaming_strict_raises_on_unrecoverable() -> None:
    sr = StreamRepairer(strict=True)
    assert sr.feed("Hello, no json here") is None
    with pytest.raises(RepairError):
        sr.finalize()


def test_streaming_prose_bracket_trap_recovery() -> None:
    raw = 'Per rule [1], output:\n```json\n{"action": "sell"}\n```'
    _, final, _ = _stream_by_chunks(raw, 1)
    assert final == {"action": "sell"}


def test_streaming_unescaped_quote_boundary_1char() -> None:
    raw = '{"summary": "He said "hi" today", "rating": 5}'
    _, final, _ = _stream_by_chunks(raw, 1)
    assert final == {"summary": 'He said "hi" today', "rating": 5}


def test_streaming_number_dot_e_boundaries() -> None:
    sr = StreamRepairer()
    assert sr.feed('{"n": 42') == {"n": 42}
    assert sr.feed(".") == {"n": 42.0}
    assert sr.feed("5}") == {"n": 42.5}
    assert sr.finalize() == {"n": 42.5}


def test_streaming_empty_feed_chunks() -> None:
    sr = StreamRepairer()
    assert sr.feed("") is None
    assert sr.feed('{"a": 1') == {"a": 1}
    assert sr.feed("") == {"a": 1}
    assert sr.finalize() == {"a": 1}


def test_streaming_50_random_chunk_splits() -> None:
    raw = "{'users': [{'name': 'A', 'score': '10'}, {'name': 'B', 'tags': ['x', 'y']}]}"
    rng = random.Random(99)
    for _ in range(10):
        sizes = [rng.randint(1, 5) for _ in range(40)]
        _, final, _ = _stream_by_chunks(raw, sizes)
        assert final == repair(raw)


def test_finalize_isolation_mutation_safe() -> None:
    sr = StreamRepairer()
    sr.feed('{"items": [1, 2]}')
    out1 = sr.finalize()
    assert isinstance(out1, dict)
    out1["items"].append(999)
    out2 = sr.finalize()
    assert out2 == {"items": [1, 2]}


def test_cow_list_retained_snapshots_isolated() -> None:
    sr = StreamRepairer()
    retained: list[dict[str, object]] = []
    expected_prefixes: list[list[dict[str, int]]] = []

    snap = sr.feed('{"items": [{"id": 0')
    assert isinstance(snap, dict)
    retained.append(snap)
    expected_prefixes.append([{"id": 0}])

    for i in range(1, 5):
        snap = sr.feed(f'}} , {{"id": {i}')
        assert isinstance(snap, dict)
        retained.append(snap)
        expected_prefixes.append([{"id": j} for j in range(i + 1)])

    # Mutate both outer open array and inner element on earlier snapshots
    retained[1]["items"].append({"id": 999})  # type: ignore[attr-defined]
    retained[2]["items"][0]["id"] = -1  # type: ignore[index]

    assert retained[0] == {"items": [{"id": 0}]}
    assert retained[3] == {"items": expected_prefixes[3]}
    assert retained[4] == {"items": expected_prefixes[4]}

    final = sr.finalize()
    assert final == {"items": [{"id": j} for j in range(5)]}


@pytest.mark.parametrize(
    "mutator",
    [
        lambda arr: arr.append(99),
        lambda arr: arr.__setitem__(0, 99),
        lambda arr: arr.pop(),
        lambda arr: arr.clear(),
        lambda arr: arr.extend([7, 8]),
        lambda arr: arr.reverse(),
        lambda arr: arr.sort(reverse=True),
        lambda arr: arr.__iadd__([10]),
    ],
)
def test_cow_list_mutations_do_not_corrupt_subsequent_snapshots(mutator: object) -> None:
    sr = StreamRepairer()
    snap1 = sr.feed('{"nums": [1, 3, 2')
    assert isinstance(snap1, dict)
    mutator(snap1["nums"])  # type: ignore[operator]

    snap2 = sr.feed(", 4")
    assert snap2 == {"nums": [1, 3, 2, 4]}
    assert sr.finalize() == {"nums": [1, 3, 2, 4]}


def test_cow_list_discarded_snapshot_wide_array_parity() -> None:
    items = [{"id": i, "label": f"item_{i}"} for i in range(100)]
    raw = json.dumps({"items": items})
    sr = StreamRepairer()
    for i in range(0, len(raw), 4):
        sr.feed(raw[i : i + 4])
    assert sr.finalize() == repair(raw)


@pytest.mark.parametrize("bad_value", [-1, True, False, "2"])
def test_emit_every_validation_errors(bad_value: object) -> None:
    with pytest.raises(ValueError, match="emit_every"):
        StreamRepairer(emit_every=bad_value)  # type: ignore[arg-type]


def test_emit_every_zero_and_on_demand_snapshot() -> None:
    from jsonheal import repair_with_report

    schema = {
        "type": "object",
        "properties": {
            "user": {"type": "string"},
            "items": {"type": "array", "items": {"type": "integer"}},
            "ok": {"type": "boolean"},
        },
        "required": ["user", "items", "ok"],
    }
    raw = (
        'Sure! Here you go:\n```json\n'
        '{"user": "Ada", "items": [1, 2, 3], "ok": true}\n```'
    )
    sr = StreamRepairer(emit_every=0)
    for i in range(0, len(raw), 3):
        assert sr.feed(raw[i : i + 3]) is None

    pulled = sr.snapshot()
    assert pulled == {"user": "Ada", "items": [1, 2, 3], "ok": True}
    assert isinstance(pulled, dict)
    pulled["items"].append(999)
    assert sr.snapshot() == {"user": "Ada", "items": [1, 2, 3], "ok": True}
    assert sr.finalize() == repair(raw)
    assert sr.finalize_with_report().report == repair_with_report(raw).report

    sr_s = StreamRepairer(schema=schema, emit_every=0)
    for i in range(0, len(raw), 4):
        assert sr_s.feed(raw[i : i + 4]) is None
    assert sr_s.snapshot() == {"user": "Ada", "items": [1, 2, 3], "ok": True}
    assert sr_s.finalize() == repair(raw, schema=schema)
    assert sr_s.finalize_with_report().report == repair_with_report(raw, schema=schema).report


def test_emit_every_coalescing_cadence_and_parity() -> None:
    from jsonheal import repair_with_report

    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "nums": {"type": "array", "items": {"type": "integer"}},
            "flag": {"type": "boolean"},
        },
    }
    raw = '<think>{"draft": 0}</think>{"name": "Grace Hopper", "nums": [10, 20, 30], "flag": true}'
    chunks = [raw[i : i + 2] for i in range(0, len(raw), 2)]

    for use_schema in (None, schema):
        base = StreamRepairer(schema=use_schema, emit_every=1)
        throttled = StreamRepairer(schema=use_schema, emit_every=4)
        first_idx: int | None = None
        emitted_offsets: list[int] = []

        for idx, ch in enumerate(chunks):
            snap_base = base.feed(ch)
            snap_throt = throttled.feed(ch)
            if first_idx is None:
                if snap_base is not None:
                    first_idx = idx
                    assert snap_throt == snap_base
                    emitted_offsets.append(idx)
                else:
                    assert snap_throt is None
            else:
                since = idx - first_idx
                if since % 4 == 0:
                    assert snap_throt == snap_base
                    emitted_offsets.append(idx)
                else:
                    assert snap_throt is None
                    # Empty chunk while throttled must not advance counter or emit
                    assert throttled.feed("") is None

        assert first_idx is not None
        assert len(emitted_offsets) >= 3
        assert throttled.finalize() == repair(raw, schema=use_schema)
        assert throttled.finalize_with_report().report == repair_with_report(
            raw, schema=use_schema
        ).report


def test_emit_every_reset_preserves_setting_and_clears_counter() -> None:
    sr = StreamRepairer(emit_every=4)
    assert sr.feed('{"a": ') == {}
    assert sr.feed("1") is None
    assert sr.feed(",") is None

    sr.reset()
    # Immediately emits again once new JSON begins, then throttles for 3 non-empty chunks
    assert sr.feed("prose ") is None
    assert sr.feed('{"b": ') == {}
    assert sr.feed("2") is None
    assert sr.feed(" ") is None
    assert sr.feed(" ") is None
    assert sr.feed("}") == {"b": 2}
    assert sr.finalize() == {"b": 2}

