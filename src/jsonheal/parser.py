"""Stack-based incremental JSON parser, syntax healer, and StreamRepairer."""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, SupportsIndex

from .errors import RepairError
from .lexer import (
    BAREWORD_RE,
    CTX_ARRAY_ELEMENT,
    CTX_OBJECT_KEY,
    CTX_OBJECT_VALUE,
    CTX_ROOT_PRIMITIVE,
    MULTIWORD_WORD_RE,
    SCAN_PAUSED,
    UNQUOTED_KEY_RE,
    URL_TAIL_RE,
    WAIT_BLOCK_COMMENT,
    WAIT_LINE_COMMENT,
    WAIT_NONE,
    WAIT_WS,
    WS_RE,
    StringScannerState,
    _skip_horiz_ws,
    _skip_ws_and_comments,
    scan_string_step,
)

_SENTINEL = object()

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

# Integer constants replace Enum classes for minimal overhead on Python 3.10-3.14.
_KIND_OBJECT = 0
_KIND_ARRAY = 1

_OBJ_EXPECT_KEY_OR_END = 0
_OBJ_EXPECT_COLON = 1
_OBJ_EXPECT_VALUE = 2
_OBJ_AFTER_VALUE = 3
_ARR_EXPECT_VALUE_OR_END = 4
_ARR_AFTER_VALUE = 5

_PHASE_PRE_ROOT = 0
_PHASE_SKIP_FENCE = 1
_PHASE_IN_JSON = 2
_PHASE_POST_PRIMITIVE_SCAN = 3
_PHASE_POST_CANDIDATE_SCAN = 4
_PHASE_SPECULATIVE_JSON = 5
_PHASE_DONE = 6
_PHASE_SKIP_THINK = 7

_COMMENT_NONE = 0
_COMMENT_LINE = 1
_COMMENT_BLOCK = 2

_NUM_CHARS_RE = re.compile(r"[0-9eE.+\-_]+")
_GETREFCOUNT = getattr(sys, "getrefcount", None)


def _unshare_child(val: Any) -> Any:
    t = type(val)
    if t is _CowDict:
        if val._shared:
            return _CowDict(val, src_id=val._src_id, shared=False)
        if val._backup is not None:
            return _CowDict(val._backup, src_id=val._src_id, shared=False)
    elif t is _CowList:
        if val._shared:
            return _CowList(val, src_id=val._src_id, shared=False)
        if val._backup is not None:
            return _CowList(val._backup, src_id=val._src_id, shared=False)
    return val


class _CowDict(dict[str, Any]):
    """Clone-on-Read copy-on-write dict for O(1) multi-snapshot isolation."""

    __slots__ = ("_backup", "_cache", "_mutated", "_shared", "_src_id")

    def __init__(
        self,
        data: Any = (),
        *,
        src_id: int = 0,
        shared: bool = False,
        cache: dict[int, Any] | None = None,
    ) -> None:
        super().__init__(data)
        self._src_id = src_id
        self._shared = shared
        self._cache = cache
        self._backup: dict[str, Any] | None = None
        self._mutated = False

    def _detach_shared(self) -> None:
        self._backup = dict(super().items())
        if self._cache is not None and self._src_id > 0:
            self._cache.pop(self._src_id, None)
            self._cache = None
        self._shared = False
        self._mutated = True

    def _unshare_all_children(self) -> None:
        for k, v in super().items():
            t = type(v)
            if t is _CowDict or t is _CowList:
                if v._shared:
                    self._mutated = True
                    super().__setitem__(k, t(v, src_id=v._src_id, shared=False))
                elif v._backup is not None:
                    self._mutated = True
                    super().__setitem__(k, t(v._backup, src_id=v._src_id, shared=False))

    def __getitem__(self, key: str) -> Any:
        val = super().__getitem__(key)
        t = type(val)
        if t is _CowDict or t is _CowList:
            if val._shared:
                val = t(val, src_id=val._src_id, shared=False)
                if not self._shared:
                    self._mutated = True
                    super().__setitem__(key, val)
            elif val._backup is not None:
                val = t(val._backup, src_id=val._src_id, shared=False)
                if not self._shared:
                    self._mutated = True
                    super().__setitem__(key, val)
        return val

    def __setitem__(self, key: str, value: Any) -> None:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().__setitem__(key, value)

    def __delitem__(self, key: str) -> None:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().__delitem__(key)

    def clear(self) -> None:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().clear()

    def update(self, *args: Any, **kwargs: Any) -> None:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().update(*args, **kwargs)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self:
            return self[key]
        return default

    def setdefault(self, key: str, default: Any = None) -> Any:
        if key in self:
            return self[key]
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().__setitem__(key, default)
        return default

    def pop(self, *args: Any) -> Any:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        return _unshare_child(super().pop(*args))

    def popitem(self) -> tuple[str, Any]:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        k, val = super().popitem()
        return k, _unshare_child(val)

    def __ior__(self, other: Any, /) -> _CowDict:  # type: ignore[misc, override]
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().__ior__(other)
        return self

    def __or__(self, other: dict[Any, Any], /) -> dict[Any, Any]:
        base: dict[Any, Any] = {k: _unshare_child(v) for k, v in super().items()}
        return base | other

    def __ror__(self, other: dict[Any, Any], /) -> dict[Any, Any]:
        rhs: dict[Any, Any] = {k: _unshare_child(v) for k, v in super().items()}
        return other | rhs

    def values(self) -> Any:
        self._unshare_all_children()
        return super().values()

    def items(self) -> Any:
        self._unshare_all_children()
        return super().items()

    def copy(self) -> _CowDict:
        return _CowDict(self, src_id=self._src_id, shared=False)

    def __deepcopy__(self, memo: Any) -> Any:
        return _clone_json(self)

    def __reduce__(self) -> tuple[Any, ...]:
        return (dict, (), None, None, iter(super().items()))


class _CowList(list[Any]):
    """Clone-on-Read copy-on-write list for O(1) multi-snapshot isolation."""

    __slots__ = ("_backup", "_cache", "_closed_len", "_shared", "_src_id")

    def __init__(
        self,
        data: Any = (),
        *,
        src_id: int = 0,
        shared: bool = False,
        closed_len: int = 0,
        cache: dict[int, Any] | None = None,
    ) -> None:
        super().__init__(list.__iter__(data) if type(data) is _CowList else data)
        self._src_id = src_id
        self._shared = shared
        self._closed_len = closed_len
        self._cache = cache
        self._backup: list[Any] | None = None

    def _detach_shared(self) -> None:
        self._backup = list(super().__iter__())
        if self._cache is not None and self._src_id > 0:
            self._cache.pop(self._src_id, None)
            self._cache = None
        self._shared = False

    def __getitem__(self, index: SupportsIndex | slice) -> Any:
        if isinstance(index, slice):
            return [_unshare_child(x) for x in super().__getitem__(index)]
        val = super().__getitem__(index)
        t = type(val)
        if t is _CowDict or t is _CowList:
            if val._shared:
                val = t(val, src_id=val._src_id, shared=False)
                if not self._shared:
                    super().__setitem__(index, val)
            elif val._backup is not None:
                val = t(val._backup, src_id=val._src_id, shared=False)
                if not self._shared:
                    super().__setitem__(index, val)
        return val

    def __setitem__(self, index: Any, value: Any) -> None:
        if self._shared:
            self._detach_shared()
        super().__setitem__(index, value)

    def __delitem__(self, index: Any) -> None:
        if self._shared:
            self._detach_shared()
        super().__delitem__(index)

    def append(self, value: Any) -> None:
        if self._shared:
            self._detach_shared()
        super().append(value)

    def extend(self, iterable: Any) -> None:
        if self._shared:
            self._detach_shared()
        super().extend(iterable)

    def insert(self, index: SupportsIndex, value: Any) -> None:
        if self._shared:
            self._detach_shared()
        super().insert(index, value)

    def remove(self, value: Any) -> None:
        if self._shared:
            self._detach_shared()
        super().remove(value)

    def clear(self) -> None:
        if self._shared:
            self._detach_shared()
        super().clear()

    def sort(self, *args: Any, **kwargs: Any) -> None:
        if self._shared:
            self._detach_shared()
        super().sort(*args, **kwargs)

    def reverse(self) -> None:
        if self._shared:
            self._detach_shared()
        super().reverse()

    def __iadd__(self, other: Iterable[Any]) -> _CowList:
        if self._shared:
            self._detach_shared()
        super().__iadd__(other)
        return self

    def __imul__(self, other: SupportsIndex) -> _CowList:
        if self._shared:
            self._detach_shared()
        super().__imul__(other)
        return self

    def __add__(self, other: list[Any]) -> list[Any]:
        return [_unshare_child(x) for x in super().__iter__()] + list(other)

    def __mul__(self, other: SupportsIndex) -> list[Any]:
        return [_unshare_child(x) for x in super().__iter__()] * int(other)

    def __rmul__(self, other: SupportsIndex) -> list[Any]:
        return [_unshare_child(x) for x in super().__iter__()] * int(other)

    def __iter__(self) -> Iterator[Any]:
        for i in range(len(self)):
            yield self[i]

    def pop(self, index: SupportsIndex = -1) -> Any:
        if self._shared:
            self._detach_shared()
        return _unshare_child(super().pop(index))

    def copy(self) -> _CowList:
        return _CowList(self, src_id=self._src_id, shared=False)

    def __deepcopy__(self, memo: Any) -> Any:
        return _clone_json(self)

    def __reduce__(self) -> tuple[Any, ...]:
        return (list, (), None, iter(super().__iter__()))


def _get_cow_snapshot(root: Any, cache: dict[int, Any]) -> Any:
    """Iteratively build or fetch cached shared _CowDict/_CowList for a closed subtree."""
    rt = type(root)
    if rt is not dict and rt is not list:
        return root
    rid = id(root)
    cached = cache.get(rid)
    if cached is not None:
        return cached

    post_stack: list[tuple[Any, bool]] = [(root, False)]
    while post_stack:
        cur, visited = post_stack.pop()
        cid = id(cur)
        if cid in cache:
            continue
        ct = type(cur)
        if not visited:
            post_stack.append((cur, True))
            if ct is dict:
                for v in cur.values():
                    if type(v) in (dict, list) and id(v) not in cache:
                        post_stack.append((v, False))
            else:
                for v in cur:
                    if type(v) in (dict, list) and id(v) not in cache:
                        post_stack.append((v, False))
        else:
            if ct is dict:
                d_copy = {
                    k: (cache[id(v)] if type(v) in (dict, list) else v)
                    for k, v in cur.items()
                }
                cache[cid] = _CowDict(d_copy, src_id=cid, shared=True, cache=cache)
            else:
                l_copy = [
                    (cache[id(v)] if type(v) in (dict, list) else v)
                    for v in cur
                ]
                cache[cid] = _CowList(l_copy, src_id=cid, shared=True, cache=cache)

    return cache[rid]


def _wrap_shared_healed(root: Any, src_id: int) -> Any:
    """Wrap a healed subtree in _CowDict/_CowList for StreamRepairer isolation."""
    if src_id == 0:
        if type(root) is dict:
            return _CowDict(root, shared=False)
        if type(root) is list:
            return _CowList(root, shared=False)
        return root
    rt = type(root)
    if (rt is _CowDict or rt is _CowList) and root._shared:
        return root
    if not isinstance(root, (dict, list)):
        return root

    local_map: dict[int, Any] = {}
    post_stack: list[tuple[Any, bool]] = [(root, False)]
    while post_stack:
        cur, visited = post_stack.pop()
        cid = id(cur)
        if cid in local_map:
            continue
        ct = type(cur)
        if (ct is _CowDict or ct is _CowList) and cur._shared:
            local_map[cid] = cur
            continue
        if not visited:
            post_stack.append((cur, True))
            if isinstance(cur, dict):
                for v in cur.values():
                    if isinstance(v, (dict, list)) and id(v) not in local_map:
                        post_stack.append((v, False))
            else:
                for v in cur:
                    if isinstance(v, (dict, list)) and id(v) not in local_map:
                        post_stack.append((v, False))
        else:
            tag_id = src_id if (src_id > 0 and cur is root) else 0
            if isinstance(cur, dict):
                d_copy = {
                    k: (local_map[id(v)] if isinstance(v, (dict, list)) else v)
                    for k, v in cur.items()
                }
                local_map[cid] = _CowDict(d_copy, src_id=tag_id, shared=True)
            else:
                l_copy = [
                    (local_map[id(v)] if isinstance(v, (dict, list)) else v)
                    for v in cur
                ]
                local_map[cid] = _CowList(l_copy, src_id=tag_id, shared=True)

    return local_map[id(root)]


@dataclass(slots=True)
class ContainerFrame:
    """Explicit stack frame avoiding Python call-stack recursion."""

    kind: int
    container: Any
    state: int
    frame_id: int = 0
    is_tuple: bool = False
    pending_key: str | None = None
    pending_key_quoted: bool = False
    attached_key: str | None = None
    snap_mirror: Any = None
    snap_synced: int = 0
    dirty_keys: list[str] | None = None
    snap_temp_keys: list[tuple[str, bool, Any]] | None = None


def _clone_json_iterative(root: Any) -> Any:
    """Iterative deep-cloner to plain dict/list for deeply nested structures (>= 180 levels)."""
    if isinstance(root, dict):
        out: Any = {}
        work: list[tuple[Any, Any]] = [(root, out)]
    elif isinstance(root, list):
        out = []
        work = [(root, out)]
    else:
        return root

    while work:
        src, dst = work.pop()
        if isinstance(src, dict):
            for k, v in src.items():
                if isinstance(v, dict):
                    child: Any = {}
                    dst[k] = child
                    work.append((v, child))
                elif isinstance(v, list):
                    child = []
                    dst[k] = child
                    work.append((v, child))
                else:
                    dst[k] = v
        else:
            for v in src:
                if isinstance(v, dict):
                    child = {}
                    dst.append(child)
                    work.append((v, child))
                elif isinstance(v, list):
                    child = []
                    dst.append(child)
                    work.append((v, child))
                else:
                    dst.append(v)
    return out


def _clone_json(val: Any, depth: int = 0) -> Any:
    """Fast structural copy converting dicts/lists (including CoW views) to plain dict/list."""
    if isinstance(val, dict):
        if depth >= 180:
            return _clone_json_iterative(val)
        nd = depth + 1
        return {
            k: (_clone_json(v, nd) if isinstance(v, (dict, list)) else v)
            for k, v in val.items()
        }
    if isinstance(val, list):
        if depth >= 180:
            return _clone_json_iterative(val)
        nd = depth + 1
        return [
            (_clone_json(x, nd) if isinstance(x, (dict, list)) else x)
            for x in val
        ]
    return val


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


class IncrementalParser:
    """Resumable, linear-time incremental JSON parser with smart root detection."""

    __slots__ = (
        "_active_string",
        "_arr_depth",
        "_buf",
        "_bw_num_ok",
        "_closed_snap_cache",
        "_comment_mode",
        "_in_fence",
        "_next_frame_id",
        "_obj_depth",
        "_parsing_root_primitive",
        "_pending_bw",
        "_pending_bw_len",
        "_phase",
        "_pos",
        "_retired_containers",
        "_root",
        "_root_epoch",
        "_root_hint",
        "_saved_candidate",
        "_saved_candidate_had_kv",
        "_saved_candidate_strong",
        "_saved_primitive",
        "_saw_kv_pair",
        "_saw_leading_prose",
        "_saw_strong_kv",
        "_stack",
        "_think_close_tag",
        "_think_return_phase",
        "_tuple_depth",
        "_waiting_bw",
    )

    def __init__(self, *, root_hint: str | None = None) -> None:
        self._root_hint = root_hint
        self._buf = ""
        self._pos = 0
        self._phase = _PHASE_PRE_ROOT
        self._comment_mode = _COMMENT_NONE
        self._think_close_tag = ""
        self._think_return_phase = _PHASE_PRE_ROOT

        # Root-detection bookkeeping
        self._saw_leading_prose = False
        self._in_fence = False
        self._saw_kv_pair = False
        self._saw_strong_kv = False
        self._saved_candidate: Any = _SENTINEL
        self._saved_candidate_had_kv = False
        self._saved_candidate_strong = False
        self._saved_primitive: Any = _SENTINEL

        # Active JSON state
        self._root: Any = _SENTINEL
        self._root_epoch = 0
        self._next_frame_id = 1
        self._stack: list[ContainerFrame] = []
        self._obj_depth = 0
        self._arr_depth = 0
        self._tuple_depth = 0
        self._active_string: StringScannerState | None = None
        self._parsing_root_primitive = False
        self._closed_snap_cache: dict[int, Any] = {}
        self._retired_containers: list[Any] = []
        self._waiting_bw = False
        self._bw_num_ok = False
        self._pending_bw: list[str] = []
        self._pending_bw_len = 0

    def reset(self) -> None:
        """Reset all parser state for reuse."""
        self._buf = ""
        self._pos = 0
        self._phase = _PHASE_PRE_ROOT
        self._comment_mode = _COMMENT_NONE
        self._think_close_tag = ""
        self._think_return_phase = _PHASE_PRE_ROOT
        self._saw_leading_prose = False
        self._in_fence = False
        self._saw_kv_pair = False
        self._saw_strong_kv = False
        self._saved_candidate = _SENTINEL
        self._saved_candidate_had_kv = False
        self._saved_candidate_strong = False
        self._saved_primitive = _SENTINEL
        self._root = _SENTINEL
        self._root_epoch = 0
        self._next_frame_id = 1
        self._stack.clear()
        self._obj_depth = 0
        self._arr_depth = 0
        self._tuple_depth = 0
        self._active_string = None
        self._parsing_root_primitive = False
        self._closed_snap_cache.clear()
        self._retired_containers.clear()
        self._waiting_bw = False
        self._bw_num_ok = False
        self._pending_bw.clear()
        self._pending_bw_len = 0

    def _compact_buffer(self) -> None:
        if self._pos > 0:
            self._buf = self._buf[self._pos :]
            self._pos = 0
            if self._active_string is not None:
                self._active_string.cached_comment_end = -1
                self._active_string.cached_comment_nl_pos = -1
                self._active_string.cached_line_nl = -1

    def _drain_comment(self, eof: bool) -> bool:
        """Drain active // or /* comment in O(|chunk|). Returns True when comment ends."""
        buf = self._buf
        n = len(buf)
        if self._comment_mode == _COMMENT_LINE:
            nl = buf.find("\n", self._pos)
            if nl == -1:
                self._pos = n
                if eof:
                    self._comment_mode = _COMMENT_NONE
                return False
            self._pos = nl + 1
            self._comment_mode = _COMMENT_NONE
            return True

        # _COMMENT_BLOCK
        end = buf.find("*/", self._pos)
        if end == -1:
            if not eof and self._pos < n and buf.endswith("*"):
                self._pos = n - 1
            else:
                self._pos = n
            if eof:
                self._comment_mode = _COMMENT_NONE
            return False
        self._pos = end + 2
        self._comment_mode = _COMMENT_NONE
        return True

    def advance(self, chunk: str, *, eof: bool) -> None:
        """Consume chunk incrementally; finalize tokens if eof=True."""
        if self._phase == _PHASE_DONE:
            return

        active_str = self._active_string
        if active_str is not None and active_str.waiting_mode != WAIT_NONE:
            wmode = active_str.waiting_mode
            if not eof and chunk:
                if wmode == WAIT_WS and WS_RE.fullmatch(chunk) is not None:
                    active_str.pending_ws.append(chunk)
                    return
                if wmode == WAIT_LINE_COMMENT and "\n" not in chunk:
                    active_str.pending_ws.append(chunk)
                    return
                if wmode == WAIT_BLOCK_COMMENT:
                    crosses = active_str.pending_star and chunk[0] == "/"
                    if not crosses and "*/" not in chunk:
                        active_str.pending_ws.append(chunk)
                        active_str.pending_star = chunk.endswith("*")
                        return
            if active_str.pending_ws:
                ws_tail = "".join(active_str.pending_ws)
                active_str.pending_ws.clear()
                active_str.waiting_mode = WAIT_NONE
                active_str.pending_star = False
                base = "" if self._pos >= len(self._buf) else self._buf[self._pos :]
                self._buf = base + ws_tail + chunk
                self._pos = 0
                active_str.cached_comment_end = -1
                active_str.cached_comment_nl_pos = -1
                active_str.cached_line_nl = -1
                chunk = ""
            else:
                active_str.waiting_mode = WAIT_NONE
                active_str.pending_star = False

        if self._waiting_bw:
            if not eof and chunk and BAREWORD_RE.fullmatch(chunk) is not None:
                if self._bw_num_ok and (
                    (len(self._buf) - self._pos) + self._pending_bw_len + len(chunk) > 64
                    or _NUM_CHARS_RE.fullmatch(chunk) is None
                ):
                    self._bw_num_ok = False
                self._pending_bw.append(chunk)
                self._pending_bw_len += len(chunk)
                return
            if self._pending_bw:
                bw_tail = "".join(self._pending_bw)
                self._pending_bw.clear()
                self._pending_bw_len = 0
                self._waiting_bw = False
                self._bw_num_ok = False
                base = "" if self._pos >= len(self._buf) else self._buf[self._pos :]
                self._buf = base + bw_tail + chunk
                self._pos = 0
                chunk = ""
            else:
                self._waiting_bw = False
                self._bw_num_ok = False

        if chunk:
            if self._pos >= len(self._buf):
                self._buf = chunk
                self._pos = 0
            else:
                self._buf = self._buf[self._pos :] + chunk
                self._pos = 0
            if self._active_string is not None:
                self._active_string.cached_comment_end = -1
                self._active_string.cached_comment_nl_pos = -1
                self._active_string.cached_line_nl = -1

        while True:
            if self._comment_mode != _COMMENT_NONE and not self._drain_comment(eof):
                break
            phase = self._phase
            if phase == _PHASE_PRE_ROOT:
                if not self._step_pre_root(eof):
                    break
            elif phase == _PHASE_SKIP_FENCE:
                if not self._step_skip_fence(eof):
                    break
            elif phase == _PHASE_SKIP_THINK:
                if not self._step_skip_think(eof):
                    break
            elif phase in (_PHASE_IN_JSON, _PHASE_SPECULATIVE_JSON):
                if not self._step_json(eof):
                    break
            elif phase == _PHASE_POST_PRIMITIVE_SCAN:
                if not self._step_post_primitive(eof):
                    break
            elif phase == _PHASE_POST_CANDIDATE_SCAN:
                if not self._step_post_candidate(eof):
                    break
            else:
                break

        if eof:
            self._finalize_eof()
        else:
            self._compact_buffer()

    def _finalize_eof(self) -> None:
        """Flush any in-flight tokens and close open containers at EOF."""
        self._comment_mode = _COMMENT_NONE
        if self._active_string is not None:
            text = self._active_string.current_text()
            ctx = self._active_string.context
            self._active_string = None
            if ctx == CTX_ROOT_PRIMITIVE:
                self._root = text
                self._parsing_root_primitive = False
            elif ctx == CTX_OBJECT_KEY:
                pass
            else:
                self._attach_value(text, strong=True)

        if self._phase == _PHASE_POST_PRIMITIVE_SCAN and self._saved_primitive is not _SENTINEL:
            self._root = self._saved_primitive
            self._saved_primitive = _SENTINEL
            self._saved_candidate = _SENTINEL
            self._stack.clear()
            self._phase = _PHASE_DONE
            return

        if self._phase == _PHASE_SPECULATIVE_JSON and self._saved_candidate is not _SENTINEL:
            self._root = self._saved_candidate
            self._stack.clear()
            self._phase = _PHASE_DONE
            return

        if self._root is _SENTINEL and self._saved_candidate is not _SENTINEL:
            self._root = self._saved_candidate
        elif self._root is _SENTINEL and self._saved_primitive is not _SENTINEL:
            self._root = self._saved_primitive

        self._stack.clear()
        self._phase = _PHASE_DONE

    def _spine_snapshot(self, inflight: Any) -> Any:
        """Clone only the active open spine in O(depth) using Clone-on-Read CoW subtrees."""
        cache = self._closed_snap_cache
        stack = self._stack
        depth = len(stack)

        # Top-down pass: revert temp keys in-place when unshared (refcount == 2), else detach.
        for idx in range(depth):
            fr = stack[idx]
            if fr.kind == _KIND_OBJECT and fr.snap_mirror is not None:
                if fr.snap_mirror._mutated:
                    fr.snap_mirror = None
                    if fr.snap_temp_keys is not None:
                        fr.snap_temp_keys.clear()
                elif _GETREFCOUNT is not None and _GETREFCOUNT(fr.snap_mirror) == 2:
                    if fr.snap_temp_keys:
                        for tk, had_prev, prev_v in reversed(fr.snap_temp_keys):
                            if had_prev:
                                dict.__setitem__(fr.snap_mirror, tk, prev_v)
                            else:
                                dict.pop(fr.snap_mirror, tk, None)
                        fr.snap_temp_keys.clear()
                else:
                    cloned_m = _CowDict(dict.items(fr.snap_mirror), shared=False)
                    if fr.snap_temp_keys:
                        for tk, had_prev, prev_v in reversed(fr.snap_temp_keys):
                            if had_prev:
                                dict.__setitem__(cloned_m, tk, prev_v)
                            else:
                                dict.pop(cloned_m, tk, None)
                        fr.snap_temp_keys.clear()
                    fr.snap_mirror = cloned_m

        child_clone: Any = _SENTINEL
        for idx in range(depth - 1, -1, -1):
            frame = stack[idx]
            src = frame.container
            has_open_child = idx < depth - 1
            open_child_obj = stack[idx + 1].container if has_open_child else None

            if frame.kind == _KIND_OBJECT:
                ak = frame.attached_key if has_open_child else None
                if frame.snap_mirror is None:
                    mirror_d = _CowDict(shared=False)
                    for k, v in src.items():
                        if has_open_child and k == ak and v is open_child_obj:
                            dict.__setitem__(mirror_d, k, None)
                        else:
                            dict.__setitem__(
                                mirror_d,
                                k,
                                _get_cow_snapshot(v, cache) if type(v) in (dict, list) else v,
                            )
                    frame.snap_mirror = mirror_d
                    if frame.dirty_keys is not None:
                        frame.dirty_keys.clear()
                else:
                    mirror_d = frame.snap_mirror
                    if frame.dirty_keys:
                        for dk in frame.dirty_keys:
                            if dk in src:
                                dv = src[dk]
                                if has_open_child and dk == ak and dv is open_child_obj:
                                    dict.__setitem__(mirror_d, dk, None)
                                else:
                                    dict.__setitem__(
                                        mirror_d,
                                        dk,
                                        (
                                            _get_cow_snapshot(dv, cache)
                                            if type(dv) in (dict, list)
                                            else dv
                                        ),
                                    )
                        frame.dirty_keys.clear()

                if has_open_child and ak is not None and child_clone is not _SENTINEL:
                    had_ak = dict.__contains__(mirror_d, ak)
                    prev_ak = dict.get(mirror_d, ak) if had_ak else None
                    if frame.snap_temp_keys is None:
                        frame.snap_temp_keys = [(ak, had_ak, prev_ak)]
                    else:
                        frame.snap_temp_keys.append((ak, had_ak, prev_ak))
                    dict.__setitem__(mirror_d, ak, child_clone)
                if idx == depth - 1 and inflight is not _SENTINEL and frame.pending_key is not None:
                    pk_inf = frame.pending_key
                    had_pk = dict.__contains__(mirror_d, pk_inf)
                    prev_pk = dict.get(mirror_d, pk_inf) if had_pk else None
                    if frame.snap_temp_keys is None:
                        frame.snap_temp_keys = [(pk_inf, had_pk, prev_pk)]
                    else:
                        frame.snap_temp_keys.append((pk_inf, had_pk, prev_pk))
                    dict.__setitem__(mirror_d, pk_inf, inflight)
                child_clone = mirror_d
            else:
                open_last = has_open_child and bool(src) and src[-1] is open_child_obj
                closed_len = len(src) - (1 if open_last else 0)
                if frame.snap_mirror is None:
                    mirror_l = [
                        (
                            _get_cow_snapshot(src[j], cache)
                            if type(src[j]) in (dict, list)
                            else src[j]
                        )
                        for j in range(closed_len)
                    ]
                    frame.snap_mirror = mirror_l
                    frame.snap_synced = closed_len
                elif frame.snap_synced < closed_len:
                    mirror_l = frame.snap_mirror
                    for j in range(frame.snap_synced, closed_len):
                        vj = src[j]
                        mirror_l.append(
                            _get_cow_snapshot(vj, cache)
                            if type(vj) in (dict, list)
                            else vj
                        )
                    frame.snap_synced = closed_len

                l_out = _CowList(
                    frame.snap_mirror,
                    src_id=-frame.frame_id,
                    shared=False,
                    closed_len=closed_len,
                )
                if has_open_child and child_clone is not _SENTINEL:
                    l_out.append(child_clone)
                if idx == depth - 1 and inflight is not _SENTINEL:
                    l_out.append(inflight)
                child_clone = l_out

        return child_clone

    def snapshot(self) -> Any | None:
        """Return an isolated Python snapshot of the current root, or None if not started."""
        if self._phase == _PHASE_DONE:
            if self._root is _SENTINEL:
                return None
            rt = type(self._root)
            if rt is dict:
                cow = _get_cow_snapshot(self._root, self._closed_snap_cache)
                return _CowDict(cow, src_id=cow._src_id, shared=False)
            if rt is list:
                cow = _get_cow_snapshot(self._root, self._closed_snap_cache)
                return _CowList(cow, src_id=cow._src_id, shared=False)
            return self._root

        if self._root is _SENTINEL and self._saved_candidate is not _SENTINEL:
            sc = self._saved_candidate
            if type(sc) is dict:
                cow_sc = _get_cow_snapshot(sc, self._closed_snap_cache)
                return _CowDict(cow_sc, src_id=cow_sc._src_id, shared=False)
            if type(sc) is list:
                cow_sc = _get_cow_snapshot(sc, self._closed_snap_cache)
                return _CowList(cow_sc, src_id=cow_sc._src_id, shared=False)
            return sc

        if self._root is _SENTINEL:
            # Hold unconfirmed root primitives until fence closure or finalize()
            # so leading prose words/numbers never emit false root types or regress to None.
            return None

        # Attach any in-flight value without emitting phantom incomplete keys
        inflight: Any = _SENTINEL
        if self._active_string is not None:
            if self._active_string.context != CTX_OBJECT_KEY:
                inflight = self._active_string.current_text()
        elif self._stack and self._comment_mode == _COMMENT_NONE and self._pos < len(self._buf):
            top = self._stack[-1]
            if top.state in (_OBJ_EXPECT_VALUE, _ARR_EXPECT_VALUE_OR_END):
                total_rem = (len(self._buf) - self._pos) + self._pending_bw_len
                if self._bw_num_ok or total_rem <= 12:
                    if self._pending_bw:
                        self._buf = self._buf[self._pos :] + "".join(self._pending_bw)
                        self._pending_bw.clear()
                        self._pending_bw_len = 0
                        self._pos = 0
                    m = BAREWORD_RE.match(self._buf, self._pos)
                    if m is not None:
                        inflight, _ = _resolve_bareword(
                            m.group(0),
                            emit_bareword=False,
                            at_true_eof=False,
                        )

        if self._stack:
            return self._spine_snapshot(inflight)
        rt_cur = type(self._root)
        if rt_cur is dict:
            cow_r = _get_cow_snapshot(self._root, self._closed_snap_cache)
            return _CowDict(cow_r, src_id=cow_r._src_id, shared=False)
        if rt_cur is list:
            cow_r = _get_cow_snapshot(self._root, self._closed_snap_cache)
            return _CowList(cow_r, src_id=cow_r._src_id, shared=False)
        return self._root

    def result(self, *, strict: bool = False) -> tuple[bool, Any]:
        """Return (found_json, final_value). Raises RepairError if strict and not found."""
        found = self._root is not _SENTINEL
        if not found:
            if strict:
                raise RepairError("No recoverable JSON structure found in input.")
            return False, {}
        return True, self._root

    def _begin_container(self, ch: str, *, speculative: bool) -> None:
        fid = self._next_frame_id
        self._next_frame_id = fid + 1
        self._root_epoch += 1
        if ch == "{":
            container: Any = {}
            frame = ContainerFrame(
                kind=_KIND_OBJECT,
                container=container,
                state=_OBJ_EXPECT_KEY_OR_END,
                frame_id=fid,
            )
        else:
            container = []
            frame = ContainerFrame(
                kind=_KIND_ARRAY,
                container=container,
                state=_ARR_EXPECT_VALUE_OR_END,
                frame_id=fid,
            )
        self._root = container
        self._stack = [frame]
        self._closed_snap_cache.clear()
        self._retired_containers.clear()
        self._obj_depth = 1 if ch == "{" else 0
        self._arr_depth = 1 if ch != "{" else 0
        self._tuple_depth = 0
        self._saw_kv_pair = False
        self._saw_strong_kv = False
        self._phase = _PHASE_SPECULATIVE_JSON if speculative else _PHASE_IN_JSON

    def _pop_top_frame(self) -> ContainerFrame:
        top = self._stack.pop()
        if top.kind == _KIND_OBJECT:
            self._obj_depth -= 1
        else:
            self._arr_depth -= 1
            if top.is_tuple:
                self._tuple_depth -= 1
        if self._stack:
            parent = self._stack[-1]
            if (
                parent.kind == _KIND_OBJECT
                and parent.snap_mirror is not None
                and parent.attached_key is not None
            ):
                if parent.dirty_keys is None:
                    parent.dirty_keys = [parent.attached_key]
                else:
                    parent.dirty_keys.append(parent.attached_key)
        return top

    def _step_skip_fence(self, eof: bool) -> bool:
        buf = self._buf
        close_idx = buf.find("```", self._pos)
        if close_idx == -1:
            if not eof:
                keep = max(self._pos, len(buf) - 2)
                self._pos = keep
                return False
            self._pos = len(buf)
            self._phase = _PHASE_PRE_ROOT
            return False
        self._pos = close_idx + 3
        self._saw_leading_prose = True
        self._phase = _PHASE_PRE_ROOT
        return True

    def _step_skip_think(self, eof: bool) -> bool:
        buf = self._buf
        n = len(buf)
        close_tag = self._think_close_tag
        tag_len = len(close_tag)
        idx = self._pos
        while True:
            slash = buf.find("</", idx)
            if slash == -1:
                if not eof:
                    keep = n - 1 if (n > self._pos and buf[-1] == "<") else n
                    self._pos = keep
                    return False
                self._pos = n
                self._phase = self._think_return_phase
                return False
            if slash + tag_len <= n:
                if buf[slash : slash + tag_len].lower() == close_tag:
                    self._pos = slash + tag_len
                    self._phase = self._think_return_phase
                    return True
                idx = slash + 2
                continue
            if not eof and close_tag.startswith(buf[slash:n].lower()):
                self._pos = slash
                return False
            idx = slash + 2

    def _handle_think_open_at_pos(self, eof: bool) -> tuple[bool, bool]:
        """Handle '<' at self._pos for <think>/<thinking>. Returns (progressed, entered_think)."""
        buf = self._buf
        rem_low = buf[self._pos : self._pos + 11].lower()
        if rem_low.startswith("<think>"):
            self._pos += 7
            self._think_close_tag = "</think>"
            self._think_return_phase = self._phase
            self._phase = _PHASE_SKIP_THINK
            return True, True
        if rem_low.startswith("<thinking>"):
            self._pos += 10
            self._think_close_tag = "</thinking>"
            self._think_return_phase = self._phase
            self._phase = _PHASE_SKIP_THINK
            return True, True
        if not eof and (
            "<think>".startswith(rem_low) or "<thinking>".startswith(rem_low)
        ):
            return False, False
        return True, False

    def _handle_fence_at_pos(self, eof: bool) -> tuple[bool, bool]:
        """Handle ``` at self._pos. Returns (progressed, entered_json)."""
        buf = self._buf
        n = len(buf)
        if not buf.startswith("```", self._pos):
            if n - self._pos < 3 and "```".startswith(buf[self._pos : n]) and not eof:
                return False, False
            k = self._pos + 1
            while k < n and buf[k] == "`":
                k += 1
            self._pos = k
            self._saw_leading_prose = True
            return True, False

        if self._in_fence:
            self._in_fence = False
            self._pos += 3
            return True, False

        nl_idx = buf.find("\n", self._pos + 3)
        if nl_idx == -1:
            if not eof:
                if n - self._pos > 64:
                    raw_hdr = buf[self._pos + 3 : n]
                    parts = raw_hdr.split(None, 1)
                    if not parts:
                        self._buf = "``` "
                        self._pos = 0
                    elif len(parts) > 1 or raw_hdr[-1].isspace():
                        self._buf = f"```{parts[0][:16]} "
                        self._pos = 0
                    elif len(parts[0]) > 32:
                        self._buf = "```other "
                        self._pos = 0
                return False, False
            self._pos = n
            return False, False

        raw_info = buf[self._pos + 3 : nl_idx].strip()
        tag = raw_info.split(None, 1)[0].lower() if raw_info else ""
        is_explicit_json_tag = tag in ("json", "jsonc", "json5", "jsonl")
        after, _, wait_r = _skip_ws_and_comments(buf, nl_idx + 1, eof)
        if wait_r:
            return False, False
        if after >= n:
            if not eof:
                return False, False
            self._pos = n
            return False, False

        ch = buf[after]
        if (not self._saved_candidate_strong or is_explicit_json_tag) and (
            ch == "{" or (ch == "[" and self._root_hint != "object")
        ):
            self._in_fence = True
            self._saw_leading_prose = False
            self._saved_primitive = _SENTINEL
            self._saved_candidate = _SENTINEL
            self._saved_candidate_strong = False
            self._pos = after + 1
            self._begin_container(ch, speculative=False)
            return True, True

        if tag in ("json", "jsonc", "json5", "jsonl") and _is_root_primitive_starter(buf, after):
            self._in_fence = True
            self._saw_leading_prose = False
            self._saved_primitive = _SENTINEL
            self._pos = after
            self._parsing_root_primitive = True
            self._phase = _PHASE_IN_JSON
            return True, True

        self._pos = after
        self._phase = _PHASE_SKIP_FENCE
        return True, False

    def _step_pre_root(self, eof: bool) -> bool:
        buf = self._buf
        n = len(buf)
        while self._pos < n:
            m = WS_RE.match(buf, self._pos)
            if m is not None:
                self._pos = m.end()
                if self._pos >= n:
                    break

            ch = buf[self._pos]
            if ch == "/":
                if self._pos + 1 >= n:
                    if not eof:
                        return False
                    self._saw_leading_prose = True
                    self._pos = n
                    return False
                nxt_ch = buf[self._pos + 1]
                if nxt_ch == "/":
                    self._pos += 2
                    self._comment_mode = _COMMENT_LINE
                    if not self._drain_comment(eof):
                        return False
                    continue
                if nxt_ch == "*":
                    self._pos += 2
                    self._comment_mode = _COMMENT_BLOCK
                    if not self._drain_comment(eof):
                        return False
                    continue

            if ch == "`":
                progressed, _entered = self._handle_fence_at_pos(eof)
                return progressed

            if ch == "<":
                progressed, entered = self._handle_think_open_at_pos(eof)
                if not progressed:
                    return False
                if entered:
                    return True

            if ch == "{" or (ch == "[" and self._root_hint != "object"):
                self._pos += 1
                self._begin_container(ch, speculative=False)
                return True

            if (
                not self._saw_leading_prose
                and self._saved_primitive is _SENTINEL
                and _is_root_primitive_starter(buf, self._pos)
            ):
                if ch in ('"', "'"):
                    self._active_string = StringScannerState(ch, CTX_ROOT_PRIMITIVE)
                    self._pos += 1
                    self._parsing_root_primitive = True
                    self._phase = _PHASE_IN_JSON
                    return True
                self._parsing_root_primitive = True
                self._phase = _PHASE_IN_JSON
                return True

            self._saw_leading_prose = True
            nxt = self._pos + 1
            best = n
            for needle in ("{", "[", "`", "/", "<"):
                idx = buf.find(needle, nxt)
                if idx != -1 and idx < best:
                    best = idx
            self._pos = best
            if best >= n:
                return False
        return False

    def _step_post_primitive(self, eof: bool) -> bool:
        """Wait after a candidate root primitive to verify no trailing prose/JSON follows."""
        buf = self._buf
        n = len(buf)
        while self._pos < n:
            m = WS_RE.match(buf, self._pos)
            if m is not None:
                self._pos = m.end()
                if self._pos >= n:
                    break
            ch = buf[self._pos]
            if ch == "/":
                if self._pos + 1 >= n:
                    if not eof:
                        return False
                    break
                nxt_ch = buf[self._pos + 1]
                if nxt_ch == "/":
                    self._pos += 2
                    self._comment_mode = _COMMENT_LINE
                    if not self._drain_comment(eof):
                        return False
                    continue
                if nxt_ch == "*":
                    self._pos += 2
                    self._comment_mode = _COMMENT_BLOCK
                    if not self._drain_comment(eof):
                        return False
                    continue
            break

        if self._pos >= len(self._buf):
            if not eof:
                return False
            self._root = self._saved_primitive
            self._saved_primitive = _SENTINEL
            self._phase = _PHASE_DONE
            return False

        buf = self._buf
        n = len(buf)
        if self._in_fence and buf[self._pos] == "`":
            if buf.startswith("```", self._pos):
                self._root = self._saved_primitive
                self._saved_primitive = _SENTINEL
                self._saved_candidate = _SENTINEL
                self._phase = _PHASE_DONE
                return False
            if n - self._pos < 3 and "```".startswith(buf[self._pos : n]) and not eof:
                return False

        # Non-whitespace prose or JSON follows -> demote primitive to leading prose
        self._saved_primitive = _SENTINEL
        self._saw_leading_prose = True
        self._phase = _PHASE_PRE_ROOT
        return True

    def _step_post_candidate(self, eof: bool) -> bool:
        buf = self._buf
        n = len(buf)
        while self._pos < n:
            m = WS_RE.match(buf, self._pos)
            if m is not None:
                self._pos = m.end()
                if self._pos >= n:
                    break

            ch = buf[self._pos]
            if ch == "/":
                if self._pos + 1 >= n:
                    return False
                nxt_ch = buf[self._pos + 1]
                if nxt_ch == "/":
                    self._pos += 2
                    self._comment_mode = _COMMENT_LINE
                    if not self._drain_comment(eof):
                        return False
                    continue
                if nxt_ch == "*":
                    self._pos += 2
                    self._comment_mode = _COMMENT_BLOCK
                    if not self._drain_comment(eof):
                        return False
                    continue

            if ch == "`":
                progressed, entered = self._handle_fence_at_pos(eof)
                if entered and self._root is not _SENTINEL:
                    self._saved_candidate = _SENTINEL
                    self._saved_candidate_strong = False
                return progressed

            if ch == "<":
                progressed, entered = self._handle_think_open_at_pos(eof)
                if not progressed:
                    return False
                if entered:
                    return True

            if not self._saved_candidate_strong and (
                ch == "{" or (ch == "[" and self._root_hint != "object")
            ):
                self._pos += 1
                self._begin_container(ch, speculative=True)
                return True

            nxt = self._pos + 1
            best = n
            needles: tuple[str, ...] = (
                ("`", "/", "<") if self._saved_candidate_strong else ("{", "[", "`", "/", "<")
            )
            for needle in needles:
                idx = buf.find(needle, nxt)
                if idx != -1 and idx < best:
                    best = idx
            self._pos = best
            if best >= n:
                return False
        return False

    def _maybe_promote_speculative(self) -> None:
        if self._phase != _PHASE_SPECULATIVE_JSON:
            return
        if self._saved_candidate_had_kv:
            if self._saw_strong_kv:
                self._saved_candidate = _SENTINEL
                self._phase = _PHASE_IN_JSON
        elif self._saw_kv_pair:
            self._saved_candidate = _SENTINEL
            self._phase = _PHASE_IN_JSON

    def _attach_value(self, value: Any, *, strong: bool) -> None:
        if not self._stack:
            self._root = value
            return
        top = self._stack[-1]
        if top.kind == _KIND_OBJECT:
            if top.pending_key is not None:
                pk = top.pending_key
                if pk in top.container:
                    old_v = top.container[pk]
                    if type(old_v) is dict or type(old_v) is list:
                        self._retired_containers.append(old_v)
                top.container[pk] = value
                top.attached_key = pk
                if top.snap_mirror is not None:
                    if top.dirty_keys is None:
                        top.dirty_keys = [pk]
                    else:
                        top.dirty_keys.append(pk)
                if strong or top.pending_key_quoted:
                    self._saw_strong_kv = True
                    if self._phase == _PHASE_SPECULATIVE_JSON:
                        self._maybe_promote_speculative()
                top.pending_key = None
                top.pending_key_quoted = False
            top.state = _OBJ_AFTER_VALUE
        else:
            top.container.append(value)
            top.state = _ARR_AFTER_VALUE

    def _open_nested(self, ch: str) -> None:
        fid = self._next_frame_id
        self._next_frame_id = fid + 1
        if ch == "{":
            child: Any = {}
            new_frame = ContainerFrame(
                kind=_KIND_OBJECT,
                container=child,
                state=_OBJ_EXPECT_KEY_OR_END,
                frame_id=fid,
            )
            self._attach_value(child, strong=True)
            self._stack.append(new_frame)
            self._obj_depth += 1
        else:
            child = []
            is_tup = ch == "("
            new_frame = ContainerFrame(
                kind=_KIND_ARRAY,
                container=child,
                state=_ARR_EXPECT_VALUE_OR_END,
                frame_id=fid,
                is_tuple=is_tup,
            )
            self._attach_value(child, strong=True)
            self._stack.append(new_frame)
            self._arr_depth += 1
            if is_tup:
                self._tuple_depth += 1

    def _handle_root_closed(self) -> None:
        if self._phase == _PHASE_SPECULATIVE_JSON:
            promoted = (
                self._saw_strong_kv if self._saved_candidate_had_kv else self._saw_kv_pair
            )
            if promoted:
                if self._in_fence or not self._saw_leading_prose:
                    self._saved_candidate = _SENTINEL
                    self._saved_candidate_strong = False
                    self._phase = _PHASE_DONE
                else:
                    self._saved_candidate = self._root
                    self._saved_candidate_had_kv = self._saw_kv_pair
                    self._saved_candidate_strong = self._saw_strong_kv
                    self._root = _SENTINEL
                    self._phase = _PHASE_POST_CANDIDATE_SCAN
            else:
                self._root = _SENTINEL
                self._phase = _PHASE_POST_CANDIDATE_SCAN
            return

        if self._in_fence or not self._saw_leading_prose:
            self._phase = _PHASE_DONE
        else:
            self._saved_candidate = self._root
            self._saved_candidate_had_kv = self._saw_kv_pair
            self._saved_candidate_strong = self._saw_strong_kv
            self._root = _SENTINEL
            self._phase = _PHASE_POST_CANDIDATE_SCAN

    def _finish_frame_close(self) -> None:
        if self._stack:
            parent = self._stack[-1]
            parent.state = (
                _OBJ_AFTER_VALUE if parent.kind == _KIND_OBJECT else _ARR_AFTER_VALUE
            )
        else:
            self._handle_root_closed()

    def _handle_closer(self, closer: str, eof: bool) -> bool:
        """Close current frame (or matching ancestor on mismatch). False -> paused."""
        top = self._stack[-1]
        if closer == ")":
            top_matches = top.kind == _KIND_ARRAY and top.is_tuple
        elif closer == "}":
            top_matches = top.kind == _KIND_OBJECT
        else:
            top_matches = top.kind == _KIND_ARRAY

        if top_matches:
            self._pos += 1
            self._pop_top_frame()
            self._finish_frame_close()
            return True

        # O(1) ancestor existence check before touching self._stack.
        if closer == ")":
            has_ancestor = self._tuple_depth > 0
        elif closer == "}":
            has_ancestor = self._obj_depth > 0
        else:
            has_ancestor = self._arr_depth > 0

        if not has_ancestor or len(self._stack) < 2:
            self._pos += 1
            self._pop_top_frame()
            self._finish_frame_close()
            return True

        # Peek past closer deterministically (pause if buffer ends before deciding!)
        buf = self._buf
        n = len(buf)
        after, _, wait_r = _skip_ws_and_comments(buf, self._pos + 1, eof)
        if wait_r:
            return False
        if after >= n and not eof:
            return False

        if after < n:
            nxt_ch = buf[after]
            parent_below = self._stack[-2]
            if parent_below.kind == _KIND_OBJECT:
                if nxt_ch == ",":
                    after2, _, wr2 = _skip_ws_and_comments(buf, after + 1, eof)
                    if wr2:
                        return False
                    if after2 >= n and not eof:
                        return False
                    if after2 < n and (
                        buf[after2] in ('"', "'")
                        or UNQUOTED_KEY_RE.match(buf, after2) is not None
                    ):
                        self._pos += 1
                        self._pop_top_frame()
                        parent_below.state = _OBJ_AFTER_VALUE
                        return True
                elif nxt_ch in ('"', "'"):
                    self._pos += 1
                    self._pop_top_frame()
                    parent_below.state = _OBJ_AFTER_VALUE
                    return True

        match_idx = -1
        for i in range(len(self._stack) - 2, -1, -1):
            fr = self._stack[i]
            if closer == ")":
                ok = fr.kind == _KIND_ARRAY and fr.is_tuple
            elif closer == "}":
                ok = fr.kind == _KIND_OBJECT
            else:
                ok = fr.kind == _KIND_ARRAY
            if ok:
                match_idx = i
                break

        if match_idx == -1:
            self._pos += 1
            self._pop_top_frame()
            self._finish_frame_close()
            return True

        self._pos += 1
        while len(self._stack) > match_idx:
            self._pop_top_frame()
        self._finish_frame_close()
        return True

    def _step_json(self, eof: bool) -> bool:
        buf = self._buf
        n = len(buf)
        pos = self._pos
        ws_match = WS_RE.match
        uk_match = UNQUOTED_KEY_RE.match
        bw_match = BAREWORD_RE.match
        buf_find = buf.find
        stack = self._stack

        while self._phase in (_PHASE_IN_JSON, _PHASE_SPECULATIVE_JSON):
            # 1. Resume active quoted string
            if self._active_string is not None:
                status, pos = scan_string_step(
                    buf,
                    pos,
                    self._active_string,
                    stack_has_obj=self._obj_depth > 0,
                    stack_has_arr=self._arr_depth > 0,
                    stack_has_tuple=self._tuple_depth > 0,
                    eof=eof,
                )
                if status == SCAN_PAUSED:
                    self._pos = pos
                    return False
                text = self._active_string.current_text()
                ctx = self._active_string.context
                self._active_string = None
                if ctx == CTX_ROOT_PRIMITIVE:
                    self._parsing_root_primitive = False
                    self._saved_primitive = text
                    self._phase = _PHASE_POST_PRIMITIVE_SCAN
                    self._pos = pos
                    return True
                if ctx == CTX_OBJECT_KEY:
                    top = stack[-1]
                    top.pending_key = text
                    top.pending_key_quoted = True
                    top.state = _OBJ_EXPECT_COLON
                else:
                    self._attach_value(text, strong=True)
                continue

            if pos >= n:
                self._pos = pos
                return False

            # 2. Skip whitespace and comments
            ch = buf[pos]
            if ch in (" ", "\t", "\r", "\n"):
                m_ws = ws_match(buf, pos)
                if m_ws is not None:
                    pos = m_ws.end()
                    if pos >= n:
                        self._pos = pos
                        return False
                    ch = buf[pos]

            if ch == "/":
                if pos + 1 >= n:
                    if not eof:
                        self._pos = pos
                        return False
                    self._pos = n
                    return False
                nxt_ch = buf[pos + 1]
                if nxt_ch == "/":
                    self._pos = pos + 2
                    self._comment_mode = _COMMENT_LINE
                    if not self._drain_comment(eof):
                        return False
                    pos = self._pos
                    continue
                if nxt_ch == "*":
                    self._pos = pos + 2
                    self._comment_mode = _COMMENT_BLOCK
                    if not self._drain_comment(eof):
                        return False
                    pos = self._pos
                    continue

            # 3. Root-level primitive candidate
            if self._parsing_root_primitive:
                if ch in ('"', "'"):
                    self._active_string = StringScannerState(ch, CTX_ROOT_PRIMITIVE)
                    pos += 1
                    continue
                m_bw = bw_match(buf, pos)
                if m_bw is not None:
                    if m_bw.end() >= n and not eof:
                        self._pos = pos
                        self._waiting_bw = True
                        self._bw_num_ok = False
                        return False
                    at_eof = eof and m_bw.end() >= n
                    val = _resolve_root_bareword(m_bw.group(0), at_true_eof=at_eof)
                    if val is _SENTINEL:
                        self._parsing_root_primitive = False
                        self._saw_leading_prose = True
                        self._pos = m_bw.end()
                        self._phase = _PHASE_PRE_ROOT
                        return True
                    self._parsing_root_primitive = False
                    self._pos = m_bw.end()
                    self._saved_primitive = val
                    self._phase = _PHASE_POST_PRIMITIVE_SCAN
                    return True
                self._parsing_root_primitive = False
                self._saw_leading_prose = True
                self._pos = pos
                self._phase = _PHASE_PRE_ROOT
                return True

            if not stack:
                self._pos = pos
                return False

            top = stack[-1]
            state = top.state

            # 4. Closing brackets (')' only closes when an active '(' tuple is on the stack)
            if ch == "}":
                if state in (_OBJ_EXPECT_COLON, _OBJ_EXPECT_VALUE):
                    top.pending_key = None
                    top.pending_key_quoted = False
                if top.kind == _KIND_OBJECT:
                    pos += 1
                    stack.pop()
                    self._obj_depth -= 1
                    if stack:
                        parent = stack[-1]
                        if parent.kind == _KIND_OBJECT:
                            if parent.snap_mirror is not None and parent.attached_key is not None:
                                if parent.dirty_keys is None:
                                    parent.dirty_keys = [parent.attached_key]
                                else:
                                    parent.dirty_keys.append(parent.attached_key)
                            parent.state = _OBJ_AFTER_VALUE
                        else:
                            parent.state = _ARR_AFTER_VALUE
                    else:
                        self._handle_root_closed()
                    continue
                self._pos = pos
                if not self._handle_closer("}", eof):
                    return False
                pos = self._pos
                continue

            if ch == "]" or (ch == ")" and self._tuple_depth > 0):
                if state in (_OBJ_EXPECT_COLON, _OBJ_EXPECT_VALUE):
                    top.pending_key = None
                    top.pending_key_quoted = False
                if top.kind == _KIND_ARRAY and (ch == "]" or top.is_tuple):
                    pos += 1
                    stack.pop()
                    self._arr_depth -= 1
                    if top.is_tuple:
                        self._tuple_depth -= 1
                    if stack:
                        parent = stack[-1]
                        if parent.kind == _KIND_OBJECT:
                            if parent.snap_mirror is not None and parent.attached_key is not None:
                                if parent.dirty_keys is None:
                                    parent.dirty_keys = [parent.attached_key]
                                else:
                                    parent.dirty_keys.append(parent.attached_key)
                            parent.state = _OBJ_AFTER_VALUE
                        else:
                            parent.state = _ARR_AFTER_VALUE
                    else:
                        self._handle_root_closed()
                    continue
                self._pos = pos
                if not self._handle_closer(ch, eof):
                    return False
                pos = self._pos
                continue

            # 5. State-specific dispatch
            if state == _OBJ_EXPECT_KEY_OR_END:
                if ch == ",":
                    pos += 1
                    continue
                if ch == '"':
                    start = pos + 1
                    end_q = buf_find('"', start)
                    if end_q != -1 and buf_find("\\", start, end_q) == -1 and end_q + 1 < n:
                        c_after_q = buf[end_q + 1]
                        colon_pos = (
                            end_q + 1
                            if c_after_q == ":"
                            else (
                                end_q + 2
                                if c_after_q == " " and end_q + 2 < n and buf[end_q + 2] == ":"
                                else -1
                            )
                        )
                        if colon_pos != -1:
                            top.pending_key = buf[start:end_q]
                            top.pending_key_quoted = True
                            self._saw_kv_pair = True
                            self._saw_strong_kv = True
                            if self._phase == _PHASE_SPECULATIVE_JSON:
                                self._maybe_promote_speculative()
                            top.state = _OBJ_EXPECT_VALUE
                            nxt_p = colon_pos + 1
                            pos = nxt_p + 1 if (nxt_p < n and buf[nxt_p] == " ") else nxt_p
                            continue
                    self._active_string = StringScannerState('"', CTX_OBJECT_KEY)
                    pos = start
                    continue
                if ch == "'":
                    self._active_string = StringScannerState("'", CTX_OBJECT_KEY)
                    pos += 1
                    continue
                m_key = uk_match(buf, pos)
                if m_key is not None:
                    if m_key.end() >= n and not eof:
                        self._pos = pos
                        self._waiting_bw = True
                        self._bw_num_ok = False
                        return False
                    top.pending_key = m_key.group(0)
                    top.pending_key_quoted = False
                    top.state = _OBJ_EXPECT_COLON
                    pos = m_key.end()
                    continue
                pos += 1
                continue

            if state == _OBJ_EXPECT_COLON:
                if ch == ":":
                    self._saw_kv_pair = True
                    if top.pending_key_quoted:
                        self._saw_strong_kv = True
                    if self._phase == _PHASE_SPECULATIVE_JSON:
                        self._maybe_promote_speculative()
                    top.state = _OBJ_EXPECT_VALUE
                    pos += 1
                    continue
                if ch == ",":
                    top.pending_key = None
                    top.pending_key_quoted = False
                    top.state = _OBJ_EXPECT_KEY_OR_END
                    pos += 1
                    continue
                if _is_value_starter(buf, pos):
                    self._saw_kv_pair = True
                    if top.pending_key_quoted:
                        self._saw_strong_kv = True
                    if self._phase == _PHASE_SPECULATIVE_JSON:
                        self._maybe_promote_speculative()
                    top.state = _OBJ_EXPECT_VALUE
                    continue
                pos += 1
                continue

            if state == _OBJ_EXPECT_VALUE:
                if ch == ":":
                    pos += 1
                    continue
                if ch == ",":
                    top.pending_key = None
                    top.pending_key_quoted = False
                    top.state = _OBJ_EXPECT_KEY_OR_END
                    pos += 1
                    continue
                if ch in ("{", "[", "("):
                    pos += 1
                    self._open_nested(ch)
                    continue
                if ch == '"':
                    start = pos + 1
                    end_q = buf_find('"', start)
                    if (
                        end_q != -1
                        and buf_find("\\", start, end_q) == -1
                        and end_q + 1 < n
                        and (
                            buf[end_q + 1] in (",", "}")
                            or (
                                buf[end_q + 1] == " "
                                and end_q + 2 < n
                                and buf[end_q + 2] in (",", "}")
                            )
                        )
                    ):
                        pk = top.pending_key
                        if pk is not None:
                            if pk in top.container:
                                old_v = top.container[pk]
                                if type(old_v) is dict or type(old_v) is list:
                                    self._retired_containers.append(old_v)
                            top.container[pk] = buf[start:end_q]
                            top.attached_key = pk
                            if top.snap_mirror is not None:
                                if top.dirty_keys is None:
                                    top.dirty_keys = [pk]
                                else:
                                    top.dirty_keys.append(pk)
                            self._saw_strong_kv = True
                            if self._phase == _PHASE_SPECULATIVE_JSON:
                                self._maybe_promote_speculative()
                            top.pending_key = None
                            top.pending_key_quoted = False
                        top.state = _OBJ_AFTER_VALUE
                        pos = end_q + 1
                        continue
                    self._active_string = StringScannerState('"', CTX_OBJECT_VALUE)
                    pos = start
                    continue
                if ch == "'":
                    self._active_string = StringScannerState("'", CTX_OBJECT_VALUE)
                    pos += 1
                    continue
                m_fast = bw_match(buf, pos)
                if m_fast is not None:
                    end_fast = m_fast.end()
                    if (
                        end_fast < n
                        and buf[end_fast] in (",", "}", "]", "\n", "\r")
                        and not (
                            buf[end_fast] == ","
                            and (end_fast + 1 >= n or "0" <= buf[end_fast + 1] <= "9")
                            and _is_short_int_head(buf, pos, end_fast)
                        )
                    ):
                        tok_f = buf[pos:end_fast]
                        if tok_f in _EXACT_KEYWORDS:
                            val_f: Any = _EXACT_KEYWORDS[tok_f]
                            typed_f = True
                        elif "0" <= tok_f[0] <= "9" and tok_f.isascii() and tok_f.isdigit():
                            val_f = (
                                int(tok_f)
                                if len(tok_f) <= 4000
                                else _parse_huge_int(tok_f)
                            )
                            typed_f = True
                        else:
                            at_eof_fast = False
                            if tok_f in _EOF_KEYWORD_PREFIXES and buf[end_fast] in ("\n", "\r"):
                                if _should_pause_eof_kw_prefix(buf, end_fast, eof):
                                    self._pos = pos
                                    return False
                                at_eof_fast = _is_eof_tail(buf, end_fast, eof)
                            val_f, typed_f = _resolve_bareword(
                                tok_f,
                                emit_bareword=True,
                                at_true_eof=at_eof_fast,
                            )
                        pos = end_fast
                        if val_f is not _SENTINEL:
                            pk = top.pending_key
                            if pk is not None:
                                if pk in top.container:
                                    old_v = top.container[pk]
                                    if type(old_v) is dict or type(old_v) is list:
                                        self._retired_containers.append(old_v)
                                top.container[pk] = val_f
                                top.attached_key = pk
                                if top.snap_mirror is not None:
                                    if top.dirty_keys is None:
                                        top.dirty_keys = [pk]
                                    else:
                                        top.dirty_keys.append(pk)
                                if typed_f or top.pending_key_quoted:
                                    self._saw_strong_kv = True
                                    if self._phase == _PHASE_SPECULATIVE_JSON:
                                        self._maybe_promote_speculative()
                                top.pending_key = None
                                top.pending_key_quoted = False
                            top.state = _OBJ_AFTER_VALUE
                        else:
                            top.pending_key = None
                            top.pending_key_quoted = False
                            top.state = _OBJ_EXPECT_KEY_OR_END
                        continue
                tok, new_pos, pure_bw = _scan_value_token(
                    buf,
                    pos,
                    allow_multiword=True,
                    eof=eof,
                )
                if tok is None:
                    self._pos = pos
                    self._waiting_bw = pure_bw
                    self._bw_num_ok = (
                        pure_bw
                        and (n - pos) <= 64
                        and buf[pos] in "0123456789+-."
                        and _NUM_CHARS_RE.fullmatch(buf, pos) is not None
                    )
                    return False
                if tok:
                    if tok in _EOF_KEYWORD_PREFIXES and _should_pause_eof_kw_prefix(
                        buf, new_pos, eof
                    ):
                        self._pos = pos
                        return False
                    val, is_typed = _resolve_bareword(
                        tok,
                        emit_bareword=True,
                        at_true_eof=_is_eof_tail(buf, new_pos, eof),
                    )
                    pos = new_pos
                    if val is not _SENTINEL:
                        pk = top.pending_key
                        if pk is not None:
                            if pk in top.container:
                                old_v = top.container[pk]
                                if type(old_v) is dict or type(old_v) is list:
                                    self._retired_containers.append(old_v)
                            top.container[pk] = val
                            top.attached_key = pk
                            if top.snap_mirror is not None:
                                if top.dirty_keys is None:
                                    top.dirty_keys = [pk]
                                else:
                                    top.dirty_keys.append(pk)
                            if is_typed or top.pending_key_quoted:
                                self._saw_strong_kv = True
                                if self._phase == _PHASE_SPECULATIVE_JSON:
                                    self._maybe_promote_speculative()
                            top.pending_key = None
                            top.pending_key_quoted = False
                        top.state = _OBJ_AFTER_VALUE
                    else:
                        top.pending_key = None
                        top.pending_key_quoted = False
                        top.state = _OBJ_EXPECT_KEY_OR_END
                    continue
                pos += 1
                continue

            if state == _OBJ_AFTER_VALUE:
                if ch == ",":
                    top.state = _OBJ_EXPECT_KEY_OR_END
                    pos += 1
                    continue
                if ch in ('"', "'") or uk_match(buf, pos) is not None:
                    top.state = _OBJ_EXPECT_KEY_OR_END
                    continue
                pos += 1
                continue

            if state == _ARR_EXPECT_VALUE_OR_END:
                if ch == ",":
                    pos += 1
                    continue
                if ch in ("{", "[", "("):
                    pos += 1
                    self._open_nested(ch)
                    continue
                if ch == '"':
                    start = pos + 1
                    end_q = buf_find('"', start)
                    if (
                        end_q != -1
                        and buf_find("\\", start, end_q) == -1
                        and end_q + 1 < n
                        and (
                            buf[end_q + 1] in (",", "]")
                            or (top.is_tuple and buf[end_q + 1] == ")")
                            or (
                                buf[end_q + 1] == " "
                                and end_q + 2 < n
                                and (
                                    buf[end_q + 2] in (",", "]")
                                    or (top.is_tuple and buf[end_q + 2] == ")")
                                )
                            )
                        )
                    ):
                        top.container.append(buf[start:end_q])
                        top.state = _ARR_AFTER_VALUE
                        pos = end_q + 1
                        continue
                    self._active_string = StringScannerState('"', CTX_ARRAY_ELEMENT)
                    pos = start
                    continue
                if ch == "'":
                    self._active_string = StringScannerState("'", CTX_ARRAY_ELEMENT)
                    pos += 1
                    continue
                tok, new_pos, pure_bw = _scan_value_token(
                    buf,
                    pos,
                    allow_multiword=False,
                    eof=eof,
                )
                if tok is None:
                    self._pos = pos
                    self._waiting_bw = pure_bw
                    self._bw_num_ok = (
                        pure_bw
                        and (n - pos) <= 64
                        and buf[pos] in "0123456789+-."
                        and _NUM_CHARS_RE.fullmatch(buf, pos) is not None
                    )
                    return False
                if tok:
                    if tok in _EOF_KEYWORD_PREFIXES and _should_pause_eof_kw_prefix(
                        buf, new_pos, eof
                    ):
                        self._pos = pos
                        return False
                    val, _ = _resolve_bareword(
                        tok,
                        emit_bareword=True,
                        at_true_eof=_is_eof_tail(buf, new_pos, eof),
                    )
                    pos = new_pos
                    if val is not _SENTINEL:
                        top.container.append(val)
                        top.state = _ARR_AFTER_VALUE
                    continue
                pos += 1
                continue

            # _ARR_AFTER_VALUE
            if ch == ",":
                top.state = _ARR_EXPECT_VALUE_OR_END
                pos += 1
                continue
            if _is_value_starter(buf, pos):
                top.state = _ARR_EXPECT_VALUE_OR_END
                continue
            pos += 1

        self._pos = pos
        return (
            self._phase
            in (
                _PHASE_PRE_ROOT,
                _PHASE_POST_PRIMITIVE_SCAN,
                _PHASE_POST_CANDIDATE_SCAN,
                _PHASE_SKIP_FENCE,
                _PHASE_SKIP_THINK,
            )
            and (pos < n or eof)
        )


def parse_raw(
    raw: str,
    *,
    root_hint: str | None = None,
    strict: bool = False,
) -> tuple[bool, Any]:
    """Single-pass parse of a complete raw string."""
    if not isinstance(raw, str):
        raise TypeError(f"Expected str for raw input, got {type(raw).__name__}")
    parser = IncrementalParser(root_hint=root_hint)
    parser.advance(raw, eof=True)
    return parser.result(strict=strict)


class StreamRepairer:
    """Incremental, schema-aware streaming JSON repairer."""

    __slots__ = (
        "_coerce_types",
        "_compiled_schema",
        "_factory_memo",
        "_fill_defaults",
        "_heal_memo",
        "_last_epoch",
        "_normalize_keys",
        "_parser",
        "_raw_chunks",
        "_return_instance",
        "_schema",
        "_strict",
        "_strip_extra_fields",
    )

    def __init__(
        self,
        schema: Any | None = None,
        *,
        coerce_types: bool = True,
        fill_defaults: bool = False,
        strip_extra_fields: bool = False,
        normalize_keys: bool = True,
        return_instance: bool = False,
        strict: bool = False,
    ) -> None:
        self._schema = schema
        self._coerce_types = coerce_types
        self._fill_defaults = fill_defaults
        self._strip_extra_fields = strip_extra_fields
        self._normalize_keys = normalize_keys
        self._return_instance = return_instance
        self._strict = strict

        self._compiled_schema: Any | None = None
        root_hint: str | None = None
        if schema is not None:
            from .schema import compile_schema

            self._compiled_schema = compile_schema(schema)
            if self._compiled_schema.kind in ("object", "array"):
                root_hint = self._compiled_schema.kind

        self._parser = IncrementalParser(root_hint=root_hint)
        self._raw_chunks: list[str] = []
        self._heal_memo: dict[tuple[int, int], Any] = {}
        self._factory_memo: dict[int, Any] = {}
        self._last_epoch = -1

    @property
    def buffer(self) -> str:
        """Returns the raw accumulated stream text received so far."""
        if len(self._raw_chunks) > 1:
            joined = "".join(self._raw_chunks)
            self._raw_chunks = [joined]
            return joined
        return self._raw_chunks[0] if self._raw_chunks else ""

    def feed(self, chunk: str) -> Any | None:
        """Ingest next chunk and return an isolated Python snapshot or None."""
        if not isinstance(chunk, str):
            raise TypeError(f"Expected str for chunk, got {type(chunk).__name__}")
        if chunk:
            self._raw_chunks.append(chunk)
            self._parser.advance(chunk, eof=False)
        snap = self._parser.snapshot()
        if snap is None:
            return None
        if self._compiled_schema is not None:
            from .coercer import heal_value

            if self._parser._root_epoch != self._last_epoch:
                self._heal_memo.clear()
                self._factory_memo.clear()
                self._last_epoch = self._parser._root_epoch

            healed = heal_value(
                snap,
                self._compiled_schema,
                coerce_types=self._coerce_types,
                fill_defaults=self._fill_defaults,
                strip_extra_fields=self._strip_extra_fields,
                normalize_keys=self._normalize_keys,
                return_instance=False,
                memo=self._heal_memo,
                factory_memo=self._factory_memo,
                wrap_shared=_wrap_shared_healed,
            )
            ht = type(healed)
            if ht is _CowDict and healed._shared:
                return _CowDict(healed, src_id=healed._src_id, shared=False)
            if ht is _CowList and healed._shared:
                return _CowList(healed, src_id=healed._src_id, shared=False)
            if ht is dict:
                return _CowDict(healed, shared=False)
            if ht is list:
                return _CowList(healed, shared=False)
            return healed
        return snap

    def finalize(self, *, fill_defaults: bool = True) -> Any:
        """Finalize stream, apply schema healing and return_instance, and return result."""
        self._parser.advance("", eof=True)
        found, value = self._parser.result(strict=self._strict)
        if self._compiled_schema is not None:
            from .coercer import heal_value, synthesize_default

            if not found:
                value = synthesize_default(self._compiled_schema) if fill_defaults else {}
            else:
                value = _clone_json(value)
            return heal_value(
                value,
                self._compiled_schema,
                coerce_types=self._coerce_types,
                fill_defaults=fill_defaults,
                strip_extra_fields=self._strip_extra_fields,
                normalize_keys=self._normalize_keys,
                return_instance=self._return_instance,
                strict=self._strict,
            )
        return _clone_json(value)

    def reset(self) -> None:
        """Clear internal buffers and state so the instance can be reused."""
        self._raw_chunks.clear()
        self._heal_memo.clear()
        self._factory_memo.clear()
        self._last_epoch = -1
        self._parser.reset()
