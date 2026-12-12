"""Tests for syntax repair: brackets, commas, colons, literals, numbers, comments, escapes."""

from __future__ import annotations

import json

import pytest

from jsonheal import RepairError, repair, repair_to_json


def test_unclosed_object_and_array() -> None:
    assert repair('{"a": [1, 2, {"b": 3') == {"a": [1, 2, {"b": 3}]}


def test_unclosed_deeply_nested_no_recursion_error() -> None:
    depth = 550
    raw = "[" * depth + "1"
    result = repair(raw)
    cur = result
    for _ in range(depth - 1):
        assert isinstance(cur, list) and len(cur) == 1
        cur = cur[0]
    assert cur == [1]


def test_mismatched_closing_brackets_ancestor_array_in_object() -> None:
    assert repair('{"items": [1, 2}}') == {"items": [1, 2]}


def test_mismatched_closing_brackets_single_closer() -> None:
    assert repair('{"items": [1, 2}') == {"items": [1, 2]}


def test_mismatched_closing_brackets_continue_outer_object() -> None:
    assert repair('{"a": [1, 2}, "b": 3}') == {"a": [1, 2], "b": 3}


def test_mismatched_closing_brackets_outer_array_inner_obj() -> None:
    assert repair('[{"a": 1, "b": [2, 3}]') == [{"a": 1, "b": [2, 3]}]


def test_mismatched_closing_brackets_obj_inside_array() -> None:
    assert repair('[{"a": 1]') == [{"a": 1}]


def test_mismatched_root_array_closed_with_brace() -> None:
    assert repair("[1, 2}") == [1, 2]


def test_mismatched_root_object_closed_with_bracket() -> None:
    assert repair('{"a": 1]') == {"a": 1}


def test_trailing_commas() -> None:
    assert repair('{"a": 1, "b": [1, 2, ], }') == {"a": 1, "b": [1, 2]}


def test_duplicate_and_leading_commas() -> None:
    assert repair("[ , 1, , 2, , ]") == [1, 2]
    assert repair('{"a": 1,, "b": 2,}') == {"a": 1, "b": 2}


def test_missing_commas_objects_and_arrays() -> None:
    assert repair('{"a": 1 "b": 2}') == {"a": 1, "b": 2}
    assert repair("[1 2 3]") == [1, 2, 3]
    assert repair('[{"a": 1} {"b": 2}]') == [{"a": 1}, {"b": 2}]


def test_missing_commas_across_newlines() -> None:
    raw = '{\n  "a": "x"\n  "b": "y"\n}'
    assert repair(raw) == {"a": "x", "b": "y"}
    assert repair('[\n  "a"\n  "b"\n]') == ["a", "b"]


def test_missing_colons() -> None:
    assert repair('{"a" 1, "b" "two", "c" {"x" 9}}') == {
        "a": 1,
        "b": "two",
        "c": {"x": 9},
    }


def test_unquoted_keys() -> None:
    raw = '{user_id: 101, $meta: true, 0: "first", user-name: "ada"}'
    assert repair(raw) == {
        "user_id": 101,
        "$meta": True,
        "0": "first",
        "user-name": "ada",
    }


def test_python_and_js_literals() -> None:
    raw = (
        "{a: True, b: False, c: None, d: undefined, "
        "e: NaN, f: Infinity, g: -Infinity, h: +Infinity}"
    )
    assert repair(raw) == {
        "a": True,
        "b": False,
        "c": None,
        "d": None,
        "e": None,
        "f": None,
        "g": None,
        "h": None,
    }


def test_overflow_float_normalized_to_none() -> None:
    result = repair('{"big": 1e500, "neg": -1e500}')
    assert result == {"big": None, "neg": None}
    assert json.loads(repair_to_json('{"big": 1e500}')) == {"big": None}


def test_number_edge_cases() -> None:
    raw = "{a: .5, b: -.5, c: +42, d: +3.14, e: 1_000_000, f: -0, g: 2.5e2}"
    assert repair(raw) == {
        "a": 0.5,
        "b": -0.5,
        "c": 42,
        "d": 3.14,
        "e": 1000000,
        "f": 0,
        "g": 250.0,
    }


def test_truncated_numbers_at_eof() -> None:
    assert repair('{"x": 42.') == {"x": 42.0}
    assert repair('{"x": 1e') == {"x": 1}
    assert repair('{"x": 1.5e-') == {"x": 1.5}
    assert repair('{"x": -') == {}


def test_comments_single_and_block() -> None:
    raw = """
    {
      // single line comment
      "url": "https://example.com/*path*", /* trailing block */
      /* multi
         line */
      "count": 3 // eof comment
    }
    """
    assert repair(raw) == {"url": "https://example.com/*path*", "count": 3}


def test_truncated_block_comment_at_eof() -> None:
    assert repair('{"a": 1 /* unclosed comment') == {"a": 1}


def test_raw_control_characters_inside_strings() -> None:
    raw = '{"text": "line1\nline2\r\n\tindented\x07bell"}'
    assert repair(raw) == {"text": "line1\nline2\r\n\tindented\x07bell"}


def test_unicode_escapes_and_surrogate_pairs() -> None:
    raw = r'{"letter": "\u0041", "emoji": "\ud83d\ude00", "slash": "\/", "tab": "\t"}'
    assert repair(raw) == {"letter": "A", "emoji": "😀", "slash": "/", "tab": "\t"}


def test_invalid_llm_backslashes() -> None:
    raw = r"""{"a": "don\'t", "b": "foo\_bar", "c": "a\ b"}"""
    assert repair(raw) == {"a": "don't", "b": "foo_bar", "c": "a\\ b"}


def test_truncated_escapes_at_eof() -> None:
    assert repair('{"s": "abc\\') == {"s": "abc"}
    assert repair('{"s": "abc\\u00') == {"s": "abc"}
    assert repair('{"s": "abc\\ud83d\\ude') == {"s": "abc"}


def test_top_level_primitives() -> None:
    assert repair('"hello"') == "hello"
    assert repair("42") == 42
    assert repair("true") is True
    assert repair("null") is None
    assert repair("tru") is True


def test_empty_and_unrecoverable_inputs() -> None:
    assert repair("") == {}
    assert repair("   \n\t  ") == {}
    assert repair("// only a comment\n/* block */") == {}
    assert repair("I cannot answer that request.") == {}

    for bad in ("", "   ", "// comment", "Sorry, no JSON here."):
        with pytest.raises(RepairError):
            repair(bad, strict=True)


def test_repair_to_json_formatting_and_rfc8259() -> None:
    raw = "{a: True, b: NaN, c: 'héllo 😀', d: [1, 2,]}"
    dumped = repair_to_json(raw, indent=2, ensure_ascii=True)
    assert '"b": null' in dumped
    assert "\\u" in dumped
    parsed = json.loads(dumped)
    assert parsed == {"a": True, "b": None, "c": "héllo 😀", "d": [1, 2]}


def test_unquoted_bareword_value_in_object() -> None:
    assert repair("{color: red, size: large}") == {"color": "red", "size": "large"}


def test_truncated_object_after_key_or_colon() -> None:
    assert repair('{"a": 1, "b"') == {"a": 1}
    assert repair('{"a": 1, "b": ') == {"a": 1}


def test_determinism_repeated_calls() -> None:
    raw = "{'a': [1, 2, True, None, \"hi \"there\"\",], // c\n"
    first = repair(raw)
    for _ in range(5):
        assert repair(raw) == first
