"""Deterministic seeded property and fuzz tests for jsonheal."""

from __future__ import annotations

import json
import random

from jsonheal import StreamRepairer, repair, repair_to_json

SAMPLE_DOCS = [
    (
        'Sure! Per [1], here is the payload:\n```json\n'
        '{"users": [{"id": 1, "name": "Ada", "bio": "Said "hello" world", "tags": ["a", "b"]}, '
        '{"id": 2, "name": "Grace", "active": True, "note": None}], '
        '"meta": {"count": 2, "ratio": 0.5}}\n```'
    ),
    (
        "{'items': [{'k': 'don\\'t stop', 'nums': [1, 2, 3.5, -4]}, "
        "{'k': 'emoji 😀 \\u0041', 'flag': false}], 'empty': null}"
    ),
    (
        '[{"a": [1, 2, {"b": "x\\ny"}], "c": 1_000}, '
        '{"a": [], "c": .25, "d": True}, // comment\n'
        '{"e": /* block */ "end"}]'
    ),
]


def test_prefix_truncation_all_indices_valid_and_deterministic() -> None:
    for doc in SAMPLE_DOCS:
        for i in range(len(doc) + 1):
            prefix = doc[:i]
            first = repair(prefix)
            second = repair(prefix)
            assert first == second
            dumped = repair_to_json(prefix)
            assert json.loads(dumped) == first


def test_random_character_deletions_never_raise() -> None:
    rng = random.Random(42)
    for doc in SAMPLE_DOCS:
        for _ in range(40):
            chars = list(doc)
            # Delete 1..8 random positions
            for _ in range(rng.randint(1, 8)):
                if chars:
                    del chars[rng.randrange(len(chars))]
            corrupted = "".join(chars)
            res = repair(corrupted)
            dumped = repair_to_json(corrupted)
            assert json.loads(dumped) == res


def test_random_syntax_corruptions_comma_quote_bracket_deletions() -> None:
    rng = random.Random(42)
    base = json.dumps(
        {
            "records": [
                {"id": i, "title": f'Item "{i}"', "values": [i, i * 1.5, i % 2 == 0]}
                for i in range(12)
            ],
            "summary": {"total": 12, "ok": True},
        }
    )
    targets = [idx for idx, ch in enumerate(base) if ch in ',:"{}[]']
    for _ in range(60):
        drop = set(rng.sample(targets, k=min(10, len(targets))))
        mutated = "".join(ch for idx, ch in enumerate(base) if idx not in drop)
        res = repair(mutated)
        assert json.loads(repair_to_json(mutated)) == res


def test_random_noise_insertions_never_raise() -> None:
    rng = random.Random(42)
    noise_tokens = ['"', "'", ",", ":", "{", "}", "[", "]", " // c\n", " /*x*/ ", "\\"]
    base = '{"a": [1, {"b": "hello world", "c": true}], "d": null}'
    for _ in range(50):
        mutated = base
        for _ in range(rng.randint(1, 5)):
            pos = rng.randint(0, len(mutated))
            tok = rng.choice(noise_tokens)
            mutated = mutated[:pos] + tok + mutated[pos:]
        res = repair(mutated)
        assert json.loads(repair_to_json(mutated)) == res


def test_streaming_equivalence_across_random_schedules() -> None:
    rng = random.Random(42)
    for doc in SAMPLE_DOCS:
        for schedule in ("1char", "2char", "random"):
            sr = StreamRepairer()
            idx = 0
            while idx < len(doc):
                if schedule == "1char":
                    step = 1
                elif schedule == "2char":
                    step = 2
                else:
                    step = rng.randint(1, 9)
                snap = sr.feed(doc[idx : idx + step])
                idx += step
                if snap is not None:
                    json.dumps(snap, allow_nan=False)
            assert sr.finalize() == repair(doc)


def test_streaming_equivalence_on_truncated_prefixes() -> None:
    rng = random.Random(42)
    doc = SAMPLE_DOCS[0]
    for cut in rng.sample(range(1, len(doc) + 1), k=25):
        prefix = doc[:cut]
        sr = StreamRepairer()
        for ch in prefix:
            snap = sr.feed(ch)
            if snap is not None:
                json.dumps(snap, allow_nan=False)
        assert sr.finalize() == repair(prefix)


def test_deeply_nested_truncated_fuzz() -> None:
    rng = random.Random(42)
    raw = ""
    for i in range(150):
        raw += f'{{"k{i}": ['
    for cut in rng.sample(range(1, len(raw)), k=15):
        prefix = raw[:cut]
        out = repair(prefix)
        assert json.loads(repair_to_json(prefix)) == out


def test_mixed_control_chars_and_unicode_fuzz() -> None:
    rng = random.Random(42)
    alphabet = [
        '"', "'", "\\", "n", "u", "0", "4", "1", " ", "{", "}", "[", "]", ":", ",", "\n", "\t"
    ]
    for _ in range(40):
        raw = '{"x": "' + "".join(rng.choice(alphabet) for _ in range(40))
        res = repair(raw)
        assert json.loads(repair_to_json(raw)) == res


def test_schema_fuzz_with_corrupted_json() -> None:
    rng = random.Random(42)
    schema = {
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "ok": {"type": "boolean"},
        },
        "required": ["id", "tags", "ok"],
    }
    doc = '{"id": "42", "tags": "alpha", "ok": "yes", "extra": [1, 2, 3]}'
    for _ in range(30):
        cut = rng.randint(0, len(doc))
        healed = repair(doc[:cut], schema=schema)
        assert isinstance(healed, dict)
        assert set(schema["required"]).issubset(healed.keys())
        assert json.loads(repair_to_json(doc[:cut], schema=schema)) == healed


def test_adversarial_quotes_fuzz() -> None:
    rng = random.Random(42)
    words = ["hello", "world", '"quoted"', "test", "foo", "bar"]
    for _ in range(30):
        text = " ".join(rng.choice(words) for _ in range(8))
        raw = f'{{"msg": "{text}", "n": 1}}'
        res = repair(raw)
        assert json.loads(repair_to_json(raw)) == res
