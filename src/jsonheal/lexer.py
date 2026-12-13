"""Resumable character-level lexer helpers and deterministic quote/comment lookahead."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Strictly non-backtracking, single-class C-accelerated span regexes.
WS_RE = re.compile(r"[ \t\r\n]+")
HORIZ_WS_RE = re.compile(r"[ \t]+")
DQUOTE_SPAN_RE = re.compile(r'[^"\\]+')
SQUOTE_SPAN_RE = re.compile(r"[^'\\]+")
UNQUOTED_KEY_RE = re.compile(r"[A-Za-z0-9_$\-]+")
BAREWORD_RE = re.compile(r"[A-Za-z0-9_$\-.+]+")
MULTIWORD_WORD_RE = re.compile(r"""[^\s,}\]):/"'`]+""")
URL_TAIL_RE = re.compile(r"[^\s,}\])]+")

_HEX_CHARS = frozenset("0123456789abcdefABCDEF")

_SIMPLE_ESCAPES: dict[str, str] = {
    '"': '"',
    "'": "'",
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "_": "_",
}

_ARRAY_KEYWORD_PREFIXES = ("true", "True", "false", "False", "null", "None")
_KEY_KW_DELIMS = (" ", "\t", "\r", "\n", ",", "}", "]", ")")
_ARR_KW_DELIMS = (" ", "\t", "\r", "\n", ",", "]", "}", ")", "/")

# Integer constants replace Enum lookups in the hot loop.
CTX_OBJECT_KEY = 0
CTX_OBJECT_VALUE = 1
CTX_ARRAY_ELEMENT = 2
CTX_ROOT_PRIMITIVE = 3

QUOTE_CLOSE = 0
QUOTE_INTERIOR = 1
QUOTE_NEED_MORE = 2
QUOTE_NEED_WS = 3
QUOTE_NEED_LINE_COMMENT = 4
QUOTE_NEED_BLOCK_COMMENT = 5
QUOTE_NEED_BLOCK_COMMENT_STAR = 6

SCAN_CLOSED = 0
SCAN_PAUSED = 1

WAIT_NONE = 0
WAIT_WS = 1
WAIT_LINE_COMMENT = 2
WAIT_BLOCK_COMMENT = 3
WAIT_BLOCK_COMMENT_STAR = 4

_SCAN_NEED_MORE = -1
_SCAN_TRUNCATED_EOF = -2
_SCAN_UNCLOSED_LINE = -3


@dataclass(slots=True)
class StringScannerState:
    """Mutable state for an in-flight string literal across chunks."""

    quote_char: str
    context: int
    parts: list[str] = field(default_factory=list)
    waiting_mode: int = 0
    pending_ws: list[str] = field(default_factory=list)
    pending_star: bool = False
    cached_comment_end: int = -1
    cached_comment_nl_pos: int = -1
    cached_line_nl: int = -1

    def current_text(self) -> str:
        """Return the decoded string accumulated so far."""
        if not self.parts:
            return ""
        if len(self.parts) == 1:
            return self.parts[0]
        joined = "".join(self.parts)
        self.parts = [joined]
        return joined


def _skip_horiz_ws(buf: str, idx: int) -> int:
    m = HORIZ_WS_RE.match(buf, idx)
    return m.end() if m is not None else idx


def _skip_ws_and_comments(
    buf: str,
    idx: int,
    eof: bool,
    state: StringScannerState | None = None,
) -> tuple[int, bool, int]:
    """Skip whitespace and comments.

    Returns (new_idx, saw_newline, wait_reason) where wait_reason is:
      0               : not waiting for more comment bytes
      WAIT_WS         : trailing single '/' at end of buffer (!eof)
      WAIT_LINE_COMMENT  : inside unclosed '//' comment (!eof)
      WAIT_BLOCK_COMMENT : inside unclosed '/*' comment (!eof)
    """
    n = len(buf)
    saw_nl = False
    while idx < n:
        m = WS_RE.match(buf, idx)
        if m is not None:
            end = m.end()
            if not saw_nl:
                span = buf[idx:end]
                if "\n" in span or "\r" in span:
                    saw_nl = True
            idx = end
            if idx >= n:
                break
        if buf[idx] == "/":
            if idx + 1 >= n:
                if not eof:
                    return idx, saw_nl, WAIT_WS
                break
            nxt_ch = buf[idx + 1]
            if nxt_ch == "/":
                search_from = idx + 2
                if state is not None:
                    cl = state.cached_line_nl
                    if cl == -2:
                        nl = -1
                    elif cl >= search_from:
                        nl = cl
                    else:
                        nl = buf.find("\n", search_from)
                        state.cached_line_nl = -2 if nl == -1 else nl
                else:
                    nl = buf.find("\n", search_from)
                if nl == -1:
                    if not eof:
                        return idx, saw_nl, WAIT_LINE_COMMENT
                    return n, saw_nl, WAIT_NONE
                saw_nl = True
                idx = nl + 1
                continue
            if nxt_ch == "*":
                search_from = idx + 2
                if state is not None:
                    ce = state.cached_comment_end
                    if ce == -2:
                        end_c = -1
                    elif ce >= search_from:
                        end_c = ce
                        if not saw_nl and state.cached_comment_nl_pos >= search_from:
                            saw_nl = True
                    else:
                        end_c = buf.find("*/", search_from)
                        if end_c == -1:
                            state.cached_comment_end = -2
                            state.cached_comment_nl_pos = -1
                        else:
                            state.cached_comment_end = end_c
                            nl1 = buf.rfind("\n", search_from, end_c)
                            nl2 = buf.rfind("\r", search_from, end_c)
                            last_nl = nl1 if nl1 > nl2 else nl2
                            state.cached_comment_nl_pos = last_nl
                            if not saw_nl and last_nl >= search_from:
                                saw_nl = True
                else:
                    end_c = buf.find("*/", search_from)
                    if end_c != -1 and not saw_nl and (
                        "\n" in buf[search_from:end_c] or "\r" in buf[search_from:end_c]
                    ):
                        saw_nl = True
                if end_c == -1:
                    if not eof:
                        has_star = n > search_from and buf[-1] == "*"
                        return idx, saw_nl, (
                            WAIT_BLOCK_COMMENT_STAR if has_star else WAIT_BLOCK_COMMENT
                        )
                    return n, saw_nl, WAIT_NONE
                idx = end_c + 2
                continue
        break
    return idx, saw_nl, WAIT_NONE


def _scan_simple_quoted_end(buf: str, start: int, quote: str, eof: bool) -> int:
    """Scan to closing quote on the same line within 256 chars."""
    n = len(buf)
    max_end = start + 256
    limit = n if n < max_end else max_end
    i = start + 1
    while i < limit:
        ch = buf[i]
        if ch == "\\":
            if i + 1 >= max_end:
                return _SCAN_UNCLOSED_LINE
            if i + 1 >= n:
                return _SCAN_TRUNCATED_EOF if eof else _SCAN_NEED_MORE
            i += 2
            continue
        if ch == quote:
            return i + 1
        if ch in ("\n", "\r"):
            return _SCAN_UNCLOSED_LINE
        i += 1
    if i >= max_end:
        return _SCAN_UNCLOSED_LINE
    return _SCAN_TRUNCATED_EOF if eof else _SCAN_NEED_MORE


def _starts_with_keyword_token(
    buf: str,
    idx: int,
    eof: bool,
    delimiters: tuple[str, ...],
) -> int:
    """Chunk-invariant, zero-copy keyword starter check."""
    n = len(buf)
    rem = n - idx
    for kw in _ARRAY_KEYWORD_PREFIXES:
        klen = len(kw)
        if rem >= klen:
            if buf.startswith(kw, idx):
                after = idx + klen
                if after >= n:
                    return QUOTE_CLOSE if eof else QUOTE_NEED_MORE
                if buf[after] in delimiters:
                    return QUOTE_CLOSE
        elif rem > 0 and kw.startswith(buf[idx:n]) and not eof:
            return QUOTE_NEED_MORE
    return QUOTE_INTERIOR


def _looks_like_next_object_key(
    buf: str,
    idx: int,
    eof: bool,
    *,
    saw_nl: bool,
) -> int:
    """Check if buf[idx:] begins a key followed by ':' (or newline-truncated EOF key)."""
    n = len(buf)
    if idx >= n:
        return QUOTE_CLOSE if eof else QUOTE_NEED_MORE
    ch = buf[idx]
    if ch in ('"', "'"):
        end_idx = _scan_simple_quoted_end(buf, idx, ch, eof)
        if end_idx == _SCAN_NEED_MORE:
            return QUOTE_NEED_MORE
        if end_idx == _SCAN_UNCLOSED_LINE:
            return QUOTE_INTERIOR
        if end_idx == _SCAN_TRUNCATED_EOF:
            return QUOTE_CLOSE if saw_nl else QUOTE_INTERIOR
        after, _, wait_reason = _skip_ws_and_comments(buf, end_idx, eof)
        if wait_reason:
            return (
                QUOTE_NEED_MORE + wait_reason
                if wait_reason >= WAIT_LINE_COMMENT
                else QUOTE_NEED_MORE
            )
        if after >= n:
            if not eof:
                return QUOTE_NEED_WS
            return QUOTE_CLOSE if saw_nl else QUOTE_INTERIOR
        return QUOTE_CLOSE if buf[after] == ":" else QUOTE_INTERIOR

    m = UNQUOTED_KEY_RE.match(buf, idx)
    if m is not None and m.end() - idx <= 128:
        if m.end() >= n and not eof:
            return QUOTE_NEED_MORE
        after, _, wait_reason = _skip_ws_and_comments(buf, m.end(), eof)
        if wait_reason:
            return (
                QUOTE_NEED_MORE + wait_reason
                if wait_reason >= WAIT_LINE_COMMENT
                else QUOTE_NEED_MORE
            )
        if after >= n:
            return QUOTE_NEED_WS if not eof else QUOTE_INTERIOR
        return QUOTE_CLOSE if buf[after] == ":" else QUOTE_INTERIOR

    return QUOTE_INTERIOR


def _looks_like_array_value_starter(buf: str, idx: int, eof: bool) -> int:
    """Check if buf[idx:] after a newline begins a new array item."""
    n = len(buf)
    if idx >= n:
        return QUOTE_CLOSE if eof else QUOTE_NEED_MORE
    ch = buf[idx]
    if ch in ('"', "'", "{", "[", "(", "-"):
        return QUOTE_CLOSE
    if ch.isdigit():
        return QUOTE_CLOSE
    if ch in ("+", "."):
        if idx + 1 >= n:
            return QUOTE_INTERIOR if eof else QUOTE_NEED_MORE
        if buf[idx + 1].isdigit():
            return QUOTE_CLOSE
        return QUOTE_INTERIOR
    return _starts_with_keyword_token(buf, idx, eof, _ARR_KW_DELIMS)


def check_closing_quote(
    buf: str,
    pos: int,
    quote_char: str,
    context: int,
    stack_has_obj: bool,
    stack_has_arr: bool,
    stack_has_tuple: bool,
    eof: bool,
    state: StringScannerState | None = None,
) -> int:
    """Determine whether an unescaped quote at buf[pos] closes the active string."""
    if quote_char == "'":
        return _check_closing_single_quote(
            buf, pos, context, stack_has_obj, stack_has_arr, stack_has_tuple, eof, state
        )

    if context == CTX_ROOT_PRIMITIVE:
        return QUOTE_CLOSE

    n = len(buf)
    if pos + 1 < n:
        c1 = buf[pos + 1]
        if (
            (context == CTX_OBJECT_KEY and c1 in (":", ",", "}"))
            or (context == CTX_OBJECT_VALUE and c1 in (",", "}"))
            or (
                context == CTX_ARRAY_ELEMENT
                and (c1 in (",", "]") or (stack_has_tuple and c1 == ")"))
            )
        ):
            return QUOTE_CLOSE

    nxt, saw_nl, wait_reason = _skip_ws_and_comments(buf, pos + 1, eof, state)
    if wait_reason:
        return (
            QUOTE_NEED_MORE + wait_reason
            if wait_reason >= WAIT_LINE_COMMENT
            else QUOTE_NEED_MORE
        )
    if nxt >= n:
        return QUOTE_CLOSE if eof else QUOTE_NEED_WS

    c = buf[nxt]

    if context == CTX_OBJECT_KEY:
        if c in (":", ",", "}"):
            return QUOTE_CLOSE
        had_ws = nxt > pos + 1
        if had_ws or c in ("{", "[", "("):
            if c in ("{", "[", "(") or c.isdigit():
                return QUOTE_CLOSE
            if c in ("-", "+"):
                if nxt + 1 >= n:
                    return QUOTE_INTERIOR if eof else QUOTE_NEED_MORE
                if buf[nxt + 1].isdigit() or buf[nxt + 1] == ".":
                    return QUOTE_CLOSE
                return QUOTE_INTERIOR
            if c in ('"', "'"):
                end_idx = _scan_simple_quoted_end(buf, nxt, c, eof)
                if end_idx == _SCAN_NEED_MORE:
                    return QUOTE_NEED_MORE
                if end_idx == _SCAN_TRUNCATED_EOF:
                    return QUOTE_CLOSE
                if end_idx >= 0:
                    after, _, wr2 = _skip_ws_and_comments(buf, end_idx, eof)
                    if wr2:
                        return (
                            QUOTE_NEED_MORE + wr2
                            if wr2 >= WAIT_LINE_COMMENT
                            else QUOTE_NEED_MORE
                        )
                    if after >= n:
                        return QUOTE_CLOSE if eof else QUOTE_NEED_WS
                    if buf[after] in (",", "}", "]"):
                        return QUOTE_CLOSE
                    return QUOTE_INTERIOR
            return _starts_with_keyword_token(buf, nxt, eof, _KEY_KW_DELIMS)
        return QUOTE_INTERIOR

    if context == CTX_OBJECT_VALUE:
        if c in (",", "}"):
            return QUOTE_CLOSE
        if c == "`":
            if buf.startswith("```", nxt):
                return QUOTE_CLOSE
            if n - nxt < 3 and "```".startswith(buf[nxt:n]) and not eof:
                return QUOTE_NEED_MORE
        if (c == "]" and stack_has_arr) or (c == ")" and stack_has_tuple):
            after, _, wr2 = _skip_ws_and_comments(buf, nxt + 1, eof)
            if wr2:
                return (
                    QUOTE_NEED_MORE + wr2
                    if wr2 >= WAIT_LINE_COMMENT
                    else QUOTE_NEED_MORE
                )
            if after >= n:
                return QUOTE_CLOSE if eof else QUOTE_NEED_WS
            ca = buf[after]
            if ca in (",", "}", "]", "`") or (stack_has_tuple and ca == ")"):
                return QUOTE_CLOSE
        if saw_nl or (nxt > pos + 1 and c in ('"', "'")):
            return _looks_like_next_object_key(buf, nxt, eof, saw_nl=saw_nl)
        return QUOTE_INTERIOR

    # CTX_ARRAY_ELEMENT
    if c in (",", "]") or (stack_has_tuple and c == ")"):
        return QUOTE_CLOSE
    if c == "`":
        if buf.startswith("```", nxt):
            return QUOTE_CLOSE
        if n - nxt < 3 and "```".startswith(buf[nxt:n]) and not eof:
            return QUOTE_NEED_MORE
    if c == "}" and stack_has_obj:
        after, _, wr2 = _skip_ws_and_comments(buf, nxt + 1, eof)
        if wr2:
            return (
                QUOTE_NEED_MORE + wr2
                if wr2 >= WAIT_LINE_COMMENT
                else QUOTE_NEED_MORE
            )
        if after >= n:
            return QUOTE_CLOSE if eof else QUOTE_NEED_WS
        ca = buf[after]
        if ca in (",", "}", "]", "`") or (stack_has_tuple and ca == ")"):
            return QUOTE_CLOSE
    if saw_nl:
        return _looks_like_array_value_starter(buf, nxt, eof)
    return QUOTE_INTERIOR


def _check_closing_single_quote(
    buf: str,
    pos: int,
    context: int,
    stack_has_obj: bool,
    stack_has_arr: bool,
    stack_has_tuple: bool,
    eof: bool,
    state: StringScannerState | None = None,
) -> int:
    """Handle single-quoted strings, avoiding false closes on apostrophes like don't."""
    n = len(buf)
    if pos + 1 >= n:
        return QUOTE_CLOSE if eof else QUOTE_NEED_MORE
    if buf[pos + 1].isalnum():
        return QUOTE_INTERIOR
    if context == CTX_ROOT_PRIMITIVE:
        return QUOTE_CLOSE

    nxt, saw_nl, wait_reason = _skip_ws_and_comments(buf, pos + 1, eof, state)
    if wait_reason:
        return (
            QUOTE_NEED_MORE + wait_reason
            if wait_reason >= WAIT_LINE_COMMENT
            else QUOTE_NEED_MORE
        )
    if nxt >= n:
        return QUOTE_CLOSE if eof else QUOTE_NEED_WS
    c = buf[nxt]
    if context == CTX_OBJECT_KEY:
        if c in (":", ",", "}"):
            return QUOTE_CLOSE
        return QUOTE_INTERIOR
    if context == CTX_OBJECT_VALUE:
        if c in (",", "}") or (c == "]" and stack_has_arr) or (c == ")" and stack_has_tuple):
            return QUOTE_CLOSE
        if c == "`":
            if buf.startswith("```", nxt):
                return QUOTE_CLOSE
            if n - nxt < 3 and "```".startswith(buf[nxt:n]) and not eof:
                return QUOTE_NEED_MORE
        if saw_nl:
            return _looks_like_next_object_key(buf, nxt, eof, saw_nl=saw_nl)
        return QUOTE_INTERIOR
    if context == CTX_ARRAY_ELEMENT:
        if (
            c in (",", "]")
            or (stack_has_tuple and c == ")")
            or (c == "}" and stack_has_obj)
        ):
            return QUOTE_CLOSE
        if c == "`":
            if buf.startswith("```", nxt):
                return QUOTE_CLOSE
            if n - nxt < 3 and "```".startswith(buf[nxt:n]) and not eof:
                return QUOTE_NEED_MORE
        if saw_nl:
            return _looks_like_array_value_starter(buf, nxt, eof)
        return QUOTE_INTERIOR
    return QUOTE_CLOSE


def scan_string_step(
    buf: str,
    pos: int,
    state: StringScannerState,
    *,
    stack_has_obj: bool,
    stack_has_arr: bool,
    stack_has_tuple: bool,
    eof: bool,
) -> tuple[int, int]:
    """Advance scanning a quoted string from buf[pos:]. Returns (status, new_pos)."""
    n = len(buf)
    quote = state.quote_char
    parts = state.parts
    ctx = state.context
    find = buf.find

    while pos < n:
        q_idx = find(quote, pos)
        bs_idx = find("\\", pos) if q_idx == -1 else find("\\", pos, q_idx)

        if bs_idx != -1:
            if bs_idx > pos:
                parts.append(buf[pos:bs_idx])
            pos = bs_idx
        elif q_idx != -1:
            if q_idx > pos:
                parts.append(buf[pos:q_idx])
            pos = q_idx
        else:
            parts.append(buf[pos:n])
            pos = n
            break

        ch = buf[pos]
        if ch == "\\":
            if pos + 1 >= n:
                if not eof:
                    return SCAN_PAUSED, pos
                pos = n
                break

            esc = buf[pos + 1]
            mapped = _SIMPLE_ESCAPES.get(esc)
            if mapped is not None:
                parts.append(mapped)
                pos += 2
                continue

            if esc == "u":
                if pos + 6 > n:
                    if not eof:
                        return SCAN_PAUSED, pos
                    pos = n
                    break
                hex4 = buf[pos + 2 : pos + 6]
                if (
                    hex4[0] in _HEX_CHARS
                    and hex4[1] in _HEX_CHARS
                    and hex4[2] in _HEX_CHARS
                    and hex4[3] in _HEX_CHARS
                ):
                    code = int(hex4, 16)
                    if 0xD800 <= code <= 0xDBFF:
                        if pos + 6 >= n:
                            if not eof:
                                return SCAN_PAUSED, pos
                            # Unclosed stream truncated mid-surrogate-pair escape -> drop tail
                            pos = n
                            break
                        if buf[pos + 6] == "\\":
                            if pos + 8 > n:
                                if not eof:
                                    return SCAN_PAUSED, pos
                                pos = n
                                break
                            if buf[pos + 7] == "u":
                                if pos + 12 > n:
                                    if not eof:
                                        return SCAN_PAUSED, pos
                                    pos = n
                                    break
                                low4 = buf[pos + 8 : pos + 12]
                                if (
                                    low4[0] in _HEX_CHARS
                                    and low4[1] in _HEX_CHARS
                                    and low4[2] in _HEX_CHARS
                                    and low4[3] in _HEX_CHARS
                                ):
                                    low = int(low4, 16)
                                    if 0xDC00 <= low <= 0xDFFF:
                                        cp = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                                        parts.append(chr(cp))
                                        pos += 12
                                        continue
                        parts.append("\ufffd")
                        pos += 6
                        continue
                    if 0xDC00 <= code <= 0xDFFF:
                        # Lone low surrogate -> Unicode replacement char (RFC 8259 UTF-8 safe)
                        parts.append("\ufffd")
                        pos += 6
                        continue
                    parts.append(chr(code))
                    pos += 6
                    continue
                parts.append("\\u")
                pos += 2
                continue

            parts.append("\\" + esc)
            pos += 2
            continue

        if ch == quote:
            state.waiting_mode = WAIT_NONE
            decision = check_closing_quote(
                buf,
                pos,
                quote,
                ctx,
                stack_has_obj,
                stack_has_arr,
                stack_has_tuple,
                eof,
                state,
            )
            if decision >= QUOTE_NEED_MORE:
                raw_wait = decision - QUOTE_NEED_MORE
                if raw_wait == WAIT_BLOCK_COMMENT_STAR:
                    state.waiting_mode = WAIT_BLOCK_COMMENT
                    state.pending_star = True
                else:
                    state.waiting_mode = raw_wait
                    state.pending_star = False
                return SCAN_PAUSED, pos
            if decision == QUOTE_INTERIOR:
                parts.append(quote)
                pos += 1
                continue
            return SCAN_CLOSED, pos + 1

        parts.append(ch)
        pos += 1

    if eof:
        return SCAN_CLOSED, pos
    return SCAN_PAUSED, pos
