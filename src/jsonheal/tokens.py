"""Bareword, keyword, URL, multi-word, and huge-integer token parsing helpers."""

from __future__ import annotations

import math
import re
from typing import Any

from .cow import _SENTINEL
from .lexer import (
    BAREWORD_RE,
    MULTIWORD_WORD_RE,
    UNQUOTED_KEY_RE,
    URL_TAIL_RE,
    _skip_horiz_ws,
    _skip_ws_and_comments,
)

_EXACT_KEYWORDS: dict[str, Any] = {
    "true": True,
    "True": True,
    "false": False,
    "False": False,
    "null": None,
    "None": None,
    "undefined": None,
    "NaN": None,
    "nan": None,
    "Infinity": None,
    "-Infinity": None,
    "+Infinity": None,
    "inf": None,
    "-inf": None,
    "+inf": None,
}

# Unambiguous truncated keyword prefixes completed at EOF / truncation boundary.
_EOF_KEYWORD_PREFIXES: dict[str, Any] = {
    "t": True,
    "tr": True,
    "tru": True,
    "T": True,
    "Tr": True,
    "Tru": True,
    "f": False,
    "fa": False,
    "fal": False,
    "fals": False,
    "F": False,
    "Fa": False,
    "Fal": False,
    "Fals": False,
    "n": None,
    "nu": None,
    "nul": None,
    "N": None,
    "No": None,
    "Non": None,
}

_NUM_CHARS_RE = re.compile(r"[0-9eE.+\-_]+")
_MAX_BIGINT_DIGITS = 32_768


def _parse_huge_int(digits: str, *, neg: bool = False) -> int | str:
    """Parse 4301..32768-digit ints in base-10^1000 chunks; cap >32768 as str (CVE-2020-10735)."""
    if len(digits) > _MAX_BIGINT_DIGITS:
        return ("-" + digits) if neg else digits
    acc = 0
    n = len(digits)
    step = 1000
    for i in range(0, n, step):
        chunk = digits[i : i + step]
        acc = acc * (10 ** len(chunk)) + int(chunk)
    return -acc if neg else acc


def _format_huge_int(val: int) -> str:
    """Serialize >4300-digit ints in base-10^1000 chunks without mutating sys limits."""
    if val == 0:
        return "0"
    neg = val < 0
    n = -val if neg else val
    base = 10**1000
    parts: list[str] = []
    while n >= base:
        n, rem = divmod(n, base)
        parts.append(f"{rem:01000d}")
    parts.append(str(n))
    if neg:
        parts.append("-")
    parts.reverse()
    return "".join(parts)


def _is_short_int_head(buf: str, start: int, end: int) -> bool:
    """Return True if buf[start:end] is [+-]?[1-9]\\d{0,2} (thousands group head)."""
    i = start
    if i < end and buf[i] in ("+", "-"):
        i += 1
    dlen = end - i
    if not (1 <= dlen <= 3):
        return False
    seg = buf[i:end]
    return seg[0] != "0" and seg.isascii() and seg.isdigit()


def _is_eof_tail(buf: str, idx: int, eof: bool) -> bool:
    """Return True when eof=True and only whitespace/comments remain at buf[idx:]."""
    if not eof:
        return False
    if idx >= len(buf):
        return True
    after, _, _ = _skip_ws_and_comments(buf, idx, True)
    return after >= len(buf)


def _should_pause_eof_kw_prefix(buf: str, idx: int, eof: bool) -> bool:
    """Hold EOF-prefix keyword candidate during streaming while only ws/comments follow."""
    if eof:
        return False
    after, _, wait_r = _skip_ws_and_comments(buf, idx, False)
    return bool(wait_r) or after >= len(buf)


def _parse_number_token(tok: str) -> int | float | str | object:
    """Parse an LLM-formatted number token. Returns _SENTINEL if not a number."""
    if not tok:
        return _SENTINEL
    c0 = tok[0]
    if c0 not in "0123456789+-.":
        return _SENTINEL
    if "0" <= c0 <= "9" and tok.isascii() and tok.isdigit():
        if len(tok) > 4000:
            return _parse_huge_int(tok)
        return int(tok)

    s = tok.replace("_", "") if "_" in tok else tok
    if not s:
        return _SENTINEL

    sign = ""
    body = s
    if s[0] in ("+", "-"):
        sign = "-" if s[0] == "-" else ""
        body = s[1:]
        if not body:
            return _SENTINEL

    if body[0] == ".":
        body = "0" + body

    if not body[0].isdigit():
        return _SENTINEL

    e_pos = body.find("e")
    if e_pos == -1:
        e_pos = body.find("E")
    if e_pos != -1:
        exp_part = body[e_pos + 1 :]
        if not exp_part or exp_part in ("+", "-"):
            body = body[:e_pos]
            e_pos = -1

    is_float = "." in body or e_pos != -1
    normalized = sign + body

    try:
        if is_float:
            fval = float(normalized)
            if math.isnan(fval) or math.isinf(fval):
                return None
            return fval
        if len(body) > 4000 and body.isascii() and body.isdigit():
            return _parse_huge_int(body, neg=(sign == "-"))
        return int(normalized)
    except ValueError:
        return _SENTINEL


def _resolve_bareword(
    tok: str,
    *,
    emit_bareword: bool,
    at_true_eof: bool = False,
) -> tuple[Any, bool]:
    """Resolve a bareword token. Returns (value, is_typed_literal_or_number)."""
    if tok in _EXACT_KEYWORDS:
        return _EXACT_KEYWORDS[tok], True

    num = _parse_number_token(tok)
    if num is not _SENTINEL:
        return num, True

    if at_true_eof and tok in _EOF_KEYWORD_PREFIXES:
        return _EOF_KEYWORD_PREFIXES[tok], True

    if emit_bareword:
        if tok in ("-", "+", "."):
            return _SENTINEL, False
        return tok, False

    return _SENTINEL, False


def _resolve_root_bareword(tok: str, *, at_true_eof: bool) -> Any:
    """Resolve a root-level bareword; prose words return _SENTINEL."""
    if tok in _EXACT_KEYWORDS:
        return _EXACT_KEYWORDS[tok]
    num = _parse_number_token(tok)
    if num is not _SENTINEL:
        return num
    if at_true_eof and tok in _EOF_KEYWORD_PREFIXES:
        return _EOF_KEYWORD_PREFIXES[tok]
    return _SENTINEL


def _is_value_starter(buf: str, idx: int) -> bool:
    """Return True if buf[idx] can start a JSON value, tuple, or bareword."""
    ch = buf[idx]
    if ch in ('"', "'", "{", "[", "(", "-", "+", "."):
        return True
    return ch.isalnum() or ch in ("_", "$")


def _is_root_primitive_starter(buf: str, idx: int) -> bool:
    """Return True if buf[idx] can start a valid JSON primitive at root (not prose)."""
    ch = buf[idx]
    if ch in ('"', "'", "-", "+", ".") or ch.isdigit():
        return True
    return ch in ("t", "T", "f", "F", "n", "N", "u", "I")


def _scan_value_token(
    buf: str,
    pos: int,
    *,
    allow_multiword: bool,
    eof: bool,
) -> tuple[str | None, int, bool]:
    """Chunk-invariant scanner for numbers, keywords, unquoted URLs, and multi-word values.

    Returns (token_str, new_pos, pure_bareword_pause).
    """
    n = len(buf)
    m1 = BAREWORD_RE.match(buf, pos)
    if m1 is None:
        return "", pos, False

    end1 = m1.end()
    if end1 >= n:
        if not eof:
            return None, pos, True
        return buf[pos:end1], end1, False

    # Support slash-separated barewords (e.g. N/A, 1/2) without swallowing // or /* comments.
    while end1 < n and buf[end1] == "/":
        if end1 + 1 >= n:
            if not eof:
                return None, pos, False
            break
        nxt_slash = buf[end1 + 1]
        if nxt_slash in ("/", "*"):
            break
        m_seg = BAREWORD_RE.match(buf, end1 + 1)
        if m_seg is None:
            break
        if m_seg.end() >= n and not eof:
            return None, pos, False
        end1 = m_seg.end()

    if end1 >= n:
        return buf[pos:end1], end1, False

    # In object values, recover unquoted thousands-separated numbers (e.g. 1,234 or 1,234.50).
    if allow_multiword and end1 < n and buf[end1] == "," and _is_short_int_head(buf, pos, end1):
        if end1 + 1 >= n and not eof:
            return None, pos, False
        scan_p = end1
        groups = 0
        while scan_p < n and buf[scan_p] == ",":
            g_start = scan_p + 1
            g_end = g_start + 3
            if g_end > n:
                tail_digits = buf[g_start:n]
                if not eof and (
                    not tail_digits or (tail_digits.isascii() and tail_digits.isdigit())
                ):
                    return None, pos, False
                break
            seg3 = buf[g_start:g_end]
            if not (seg3.isascii() and seg3.isdigit()):
                break
            if g_end < n and buf[g_end].isdigit():
                groups = 0
                break
            if g_end == n and not eof:
                return None, pos, False
            groups += 1
            scan_p = g_end
        if groups > 0:
            if scan_p < n and buf[scan_p] == ".":
                m_frac = BAREWORD_RE.match(buf, scan_p)
                if m_frac is not None:
                    if m_frac.end() >= n and not eof:
                        return None, pos, False
                    scan_p = m_frac.end()
            after_n, _, wr_n = _skip_ws_and_comments(buf, scan_p, eof)
            if wr_n or (after_n >= n and not eof):
                return None, pos, False
            if after_n >= n or buf[after_n] != ":":
                return buf[pos:scan_p].replace(",", ""), scan_p, False

    # Check URI scheme continuation: e.g. https://example.com/a?x=1
    if buf[end1] == ":":
        rem_after_colon = n - (end1 + 1)
        if rem_after_colon == 0:
            if not eof:
                return None, pos, False
        elif rem_after_colon == 1:
            if buf[end1 + 1] == "/" and not eof:
                return None, pos, False
        elif buf[end1 + 1 : end1 + 3] == "//":
            m_url = URL_TAIL_RE.match(buf, end1 + 3)
            url_end = m_url.end() if m_url is not None else (end1 + 3)
            if url_end >= n and not eof:
                return None, pos, False
            return buf[pos:url_end], url_end, False

    if buf[end1] not in (" ", "\t"):
        return buf[pos:end1], end1, False

    w1 = buf[pos:end1]
    if not allow_multiword or (end1 - pos) >= 256:
        return w1, end1, False

    if w1 in _EXACT_KEYWORDS or _parse_number_token(w1) is not _SENTINEL:
        return w1, end1, False

    # Multi-word unquoted object value (e.g. {note: version 1.2.3, ok: true}) vs
    # missing-comma next key (e.g. {a: foo b: bar}).
    cur_end = end1
    while (cur_end - pos) < 256:
        ws_end = _skip_horiz_ws(buf, cur_end)
        if ws_end == cur_end:
            break
        if ws_end >= n:
            if not eof:
                return None, pos, False
            break
        if buf[ws_end] == "/":
            if ws_end + 1 >= n and not eof:
                return None, pos, False
            break

        mk = UNQUOTED_KEY_RE.match(buf, ws_end)
        if mk is not None:
            if mk.end() >= n and not eof:
                return None, pos, False
            after, _, wait_r = _skip_ws_and_comments(buf, mk.end(), eof)
            if wait_r:
                return None, pos, False
            if after >= n and not eof:
                return None, pos, False
            if after < n and buf[after] == ":":
                # Check embedded URI scheme like {msg: visit https://x.com, ok: true}
                if after == mk.end():
                    rem_c = n - (after + 1)
                    if rem_c == 0 and not eof:
                        return None, pos, False
                    if rem_c == 1 and buf[after + 1] == "/" and not eof:
                        return None, pos, False
                    if buf[after + 1 : after + 3] == "//":
                        m_u2 = URL_TAIL_RE.match(buf, after + 3)
                        u2_end = m_u2.end() if m_u2 is not None else (after + 3)
                        if u2_end >= n and not eof:
                            return None, pos, False
                        cur_end = u2_end
                        continue
                # mk is the next object key (missing comma) -> stop before ws_end
                break

        mw = MULTIWORD_WORD_RE.match(buf, ws_end)
        if mw is None:
            break
        if mw.end() >= n and not eof:
            return None, pos, False
        cur_end = mw.end()

    return buf[pos:cur_end], cur_end, False
