"""Tests for prose stripping, markdown fences, prose bracket traps, and quotes."""

from __future__ import annotations

from jsonheal import repair


def test_markdown_fences_variants() -> None:
    assert repair('```json\n{"a": 1}\n```') == {"a": 1}
    assert repair('```JSON\n{"a": 1}\n```') == {"a": 1}
    assert repair('```\n{"a": 1}\n```') == {"a": 1}
    assert repair('```json\n{"a": 1, "b": [2') == {"a": 1, "b": [2]}


def test_prose_preamble_and_postamble() -> None:
    raw = (
        "Certainly! Here is the structured JSON you requested:\n"
        '{"status": "ok", "count": 3}\n'
        "Let me know if you need anything else, e.g. {\"extra\": false}."
    )
    assert repair(raw) == {"status": "ok", "count": 3}


def test_multiple_fences_skips_non_json_code_fence() -> None:
    raw = (
        "First, an example snippet:\n"
        "```python\n"
        "x = [1, 2, 3]\n"
        "```\n"
        "Now the actual payload:\n"
        "```json\n"
        '{"result": "done"}\n'
        "```"
    )
    assert repair(raw) == {"result": "done"}


def test_prose_bracket_trap_with_fence() -> None:
    raw = 'Sure! Per rule [1], here is the payload:\n```json\n{"action": "buy"}\n```'
    assert repair(raw) == {"action": "buy"}


def test_prose_bracket_trap_without_fence_number_ref() -> None:
    raw = 'Per step [1], here is the JSON: {"a": 1}'
    assert repair(raw) == {"a": 1}


def test_prose_bracket_trap_placeholder_braces() -> None:
    raw = 'Use {placeholder} first, then output: {"status": "ok"}'
    assert repair(raw) == {"status": "ok"}


def test_real_root_array_with_prose_is_preserved() -> None:
    raw = "Here is your list: [1, 2, 3]. Hope that helps!"
    assert repair(raw) == [1, 2, 3]


def test_real_root_array_followed_by_footnote_bracket() -> None:
    raw = "Here is your list: [1, 2, 3]. See note [4]."
    assert repair(raw) == [1, 2, 3]


def test_numbered_list_prose_before_object() -> None:
    raw = '1. Here is the result: {"a": 1}'
    assert repair(raw) == {"a": 1}


def test_schema_object_root_hint_ignores_prose_brackets() -> None:
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
    }
    raw = '[1] See below for [2] details: {"a": 7}'
    assert repair(raw, schema=schema) == {"a": 7}


def test_single_quoted_keys_and_values() -> None:
    raw = "{'key': 'don\\'t worry', 'other': 'hello'}"
    assert repair(raw) == {"key": "don't worry", "other": "hello"}


def test_single_and_double_quotes_mixed_with_apostrophes() -> None:
    raw = """{'msg': "don't stop", 'alt': 'say "hi"'}"""
    assert repair(raw) == {"msg": "don't stop", "alt": 'say "hi"'}


def test_unescaped_apostrophe_inside_single_quotes() -> None:
    raw = "{'msg': 'don't stop', 'ok': True}"
    assert repair(raw) == {"msg": "don't stop", "ok": True}


def test_unescaped_interior_double_quotes_in_object_value() -> None:
    raw = '{"summary": "The CEO said "growth is strong" today", "rating": 5}'
    assert repair(raw) == {
        "summary": 'The CEO said "growth is strong" today',
        "rating": 5,
    }


def test_unescaped_interior_double_quotes_at_end_of_value() -> None:
    raw = '{"quote": "She said "ship it""}'
    assert repair(raw) == {"quote": 'She said "ship it"'}


def test_unescaped_interior_double_quotes_followed_by_next_field() -> None:
    raw = '{"quote": "She said "ship it" now", "ok": true}'
    assert repair(raw) == {"quote": 'She said "ship it" now', "ok": True}


def test_unescaped_interior_double_quotes_in_object_key() -> None:
    raw = '{"key "quoted" name": 1, "say "hi"": 2}'
    assert repair(raw) == {'key "quoted" name': 1, 'say "hi"': 2}


def test_unescaped_interior_double_quotes_in_array_items() -> None:
    raw = '["She said "hi" today", "say "x"", "ok"]'
    assert repair(raw) == ['She said "hi" today', 'say "x"', "ok"]


def test_unescaped_interior_quotes_with_newline_missing_comma() -> None:
    raw = '{\n  "a": "he said "yes" today"\n  "b": "done"\n}'
    assert repair(raw) == {"a": 'he said "yes" today', "b": "done"}


def test_unescaped_interior_quotes_in_array_multiline_missing_comma() -> None:
    raw = '[\n  "he said "yes" today"\n  "next"\n]'
    assert repair(raw) == ['he said "yes" today', "next"]


def test_unescaped_quotes_with_mismatched_bracket() -> None:
    raw = '{"items": ["a", "say "hi" ok"}}'
    assert repair(raw) == {"items": ["a", 'say "hi" ok']}


def test_string_containing_brackets_and_fences() -> None:
    raw = '{"md": "```json\\n{\\"x\\": 1}\\n```", "arr": "[1, 2]"}'
    assert repair(raw) == {"md": '```json\n{"x": 1}\n```', "arr": "[1, 2]"}


def test_object_key_with_colon_inside_quotes() -> None:
    raw = '{"time:stamp": "12:00", "a:b": 1}'
    assert repair(raw) == {"time:stamp": "12:00", "a:b": 1}


def test_trailing_comma_before_eof_with_prose_fence() -> None:
    raw = 'Here is output:\n```json\n{"items": ["a", "b",],\n```'
    assert repair(raw) == {"items": ["a", "b"]}


def test_root_string_primitive_inside_fence() -> None:
    raw = '```json\n"just a string"\n```'
    assert repair(raw) == "just a string"
