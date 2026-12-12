"""Stack-based incremental JSON parser, syntax healer, and StreamRepairer."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, SupportsIndex

from .errors import RepairError
from .lexer import (
    BAREWORD_RE,
    CTX_ARRAY_ELEMENT,
    CTX_OBJECT_KEY,
    CTX_OBJECT_VALUE,
    CTX_ROOT_PRIMITIVE,
    SCAN_PAUSED,
    UNQUOTED_KEY_RE,
    URL_TAIL_RE,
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

_COMMENT_NONE = 0
_COMMENT_LINE = 1
_COMMENT_BLOCK = 2


class _CowDict(dict[str, Any]):
    """Copy-on-write dict wrapper for closed off-spine streaming subtrees.

    Behaves identically to built-in dict; if caller mutates a returned snapshot
    in place, evicts itself and any closed ancestors from the snapshot cache so
    subsequent feed() calls rebuild fresh copies from untouched parser state.
    """

    __slots__ = ("_cache", "_evict_gen", "_parent", "_src_id")

    def __init__(
        self,
        data: dict[str, Any],
        cache: dict[int, Any],
        src_id: int,
        evict_gen: list[int],
    ) -> None:
        super().__init__(data)
        self._cache: dict[int, Any] | None = cache
        self._src_id = src_id
        self._parent: Any = None
        self._evict_gen = evict_gen

    def _detach(self) -> None:
        self._evict_gen[0] += 1
        cur: Any = self
        while cur is not None and cur._cache is not None:
            cur._cache.pop(cur._src_id, None)
            cur._cache = None
            parent = cur._parent
            cur._parent = None
            cur = parent

    def __setitem__(self, key: str, value: Any) -> None:
        if self._cache is not None:
            self._detach()
        super().__setitem__(key, value)

    def __delitem__(self, key: str) -> None:
        if self._cache is not None:
            self._detach()
        super().__delitem__(key)

    def clear(self) -> None:
        if self._cache is not None:
            self._detach()
        super().clear()

    def pop(self, *args: Any) -> Any:
        if self._cache is not None:
            self._detach()
        return super().pop(*args)

    def popitem(self) -> tuple[str, Any]:
        if self._cache is not None:
            self._detach()
        return super().popitem()

    def setdefault(self, key: str, default: Any = None) -> Any:
        if self._cache is not None:
            self._detach()
        return super().setdefault(key, default)

    def update(self, *args: Any, **kwargs: Any) -> None:
        if self._cache is not None:
            self._detach()
        super().update(*args, **kwargs)


class _CowList(list[Any]):
    """Copy-on-write list wrapper for closed off-spine streaming subtrees."""

    __slots__ = ("_cache", "_evict_gen", "_parent", "_src_id")

    def __init__(
        self,
        data: list[Any],
        cache: dict[int, Any],
        src_id: int,
        evict_gen: list[int],
    ) -> None:
        super().__init__(data)
        self._cache: dict[int, Any] | None = cache
        self._src_id = src_id
        self._parent: Any = None
        self._evict_gen = evict_gen

    def _detach(self) -> None:
        self._evict_gen[0] += 1
        cur: Any = self
        while cur is not None and cur._cache is not None:
            cur._cache.pop(cur._src_id, None)
            cur._cache = None
            parent = cur._parent
            cur._parent = None
            cur = parent

    def __setitem__(self, index: Any, value: Any) -> None:
        if self._cache is not None:
            self._detach()
        super().__setitem__(index, value)

    def __delitem__(self, index: Any) -> None:
        if self._cache is not None:
            self._detach()
        super().__delitem__(index)

    def append(self, value: Any) -> None:
        if self._cache is not None:
            self._detach()
        super().append(value)

    def extend(self, iterable: Any) -> None:
        if self._cache is not None:
            self._detach()
        super().extend(iterable)

    def insert(self, index: SupportsIndex, value: Any) -> None:
        if self._cache is not None:
            self._detach()
        super().insert(index, value)

    def pop(self, index: SupportsIndex = -1) -> Any:
        if self._cache is not None:
            self._detach()
        return super().pop(index)

    def remove(self, value: Any) -> None:
        if self._cache is not None:
            self._detach()
        super().remove(value)

    def clear(self) -> None:
        if self._cache is not None:
            self._detach()
        super().clear()

    def sort(self, *args: Any, **kwargs: Any) -> None:
        if self._cache is not None:
            self._detach()
        super().sort(*args, **kwargs)

    def reverse(self) -> None:
        if self._cache is not None:
            self._detach()
        super().reverse()

    def __iadd__(self, other: Iterable[Any]) -> _CowList:  # type: ignore[misc]
        if self._cache is not None:
            self._detach()
        super().__iadd__(other)
        return self

    def __imul__(self, other: SupportsIndex) -> _CowList:
        if self._cache is not None:
            self._detach()
        super().__imul__(other)
        return self


def _get_cow_snapshot(root: Any, cache: dict[int, Any], evict_gen: list[int]) -> Any:
    """Iteratively build or fetch cached _CowDict/_CowList for a closed subtree."""
    rt = type(root)
    if rt is not dict and rt is not list:
        return root
    rid = id(root)
    cached = cache.get(rid)
    if cached is not None:
        return cached

    # Post-order iterative build for uncached closed containers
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
                cow_d = _CowDict(d_copy, cache, cid, evict_gen)
                for v in d_copy.values():
                    if type(v) in (_CowDict, _CowList):
                        v._parent = cow_d
                cache[cid] = cow_d
            else:
                l_copy = [
                    (cache[id(v)] if type(v) in (dict, list) else v)
                    for v in cur
                ]
                cow_l = _CowList(l_copy, cache, cid, evict_gen)
                for v in l_copy:
                    if type(v) in (_CowDict, _CowList):
                        v._parent = cow_l
                cache[cid] = cow_l

    return cache[rid]


@dataclass(slots=True)
class ContainerFrame:
    """Explicit stack frame avoiding Python call-stack recursion."""

    kind: int
    container: Any
    state: int
    pending_key: str | None = None
    pending_key_quoted: bool = False
    attached_key: str | None = None
    snap_mirror: Any = None
    snap_synced: int = 0
    snap_gen: int = -1


def _clone_json_iterative(root: Any) -> Any:
    """Iterative deep-cloner for deeply nested JSON structures (>= 180 levels)."""
    if type(root) is dict:
        out: Any = {}
        work: list[tuple[Any, Any]] = [(root, out)]
    elif type(root) is list:
        out = []
        work = [(root, out)]
    else:
        return root

    while work:
        src, dst = work.pop()
        if type(src) is dict:
            for k, v in src.items():
                tv = type(v)
                if tv is dict:
                    child: Any = {}
                    dst[k] = child
                    work.append((v, child))
                elif tv is list:
                    child = []
                    dst[k] = child
                    work.append((v, child))
                else:
                    dst[k] = v
        else:
            for v in src:
                tv = type(v)
                if tv is dict:
                    child = {}
                    dst.append(child)
                    work.append((v, child))
                elif tv is list:
                    child = []
                    dst.append(child)
                    work.append((v, child))
                else:
                    dst.append(v)
    return out


def _clone_json(val: Any, depth: int = 0) -> Any:
    """Fast structural copy of JSON dicts/lists skipping function calls on primitive leaves."""
    t = type(val)
    if t is dict:
        if depth >= 180:
            return _clone_json_iterative(val)
        nd = depth + 1
        return {
            k: (_clone_json(v, nd) if type(v) in (dict, list) else v)
            for k, v in val.items()
        }
    if t is list:
        if depth >= 180:
            return _clone_json_iterative(val)
        nd = depth + 1
        return [
            (_clone_json(x, nd) if type(x) in (dict, list) else x)
            for x in val
        ]
    return val


def _parse_number_token(tok: str) -> int | float | object:
    """Parse an LLM-formatted number token. Returns _SENTINEL if not a number."""
    if not tok:
        return _SENTINEL
    if tok.isascii() and tok.isdigit():
        try:
            return int(tok)
        except ValueError:
            return _SENTINEL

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
            return 0.0 if fval == 0.0 else fval
        return int(normalized)
    except ValueError:
        return _SENTINEL


def _resolve_bareword(tok: str, *, allow_eof_prefix: bool) -> tuple[Any, bool]:
    """Resolve a bareword token. Returns (value, is_typed_literal_or_number)."""
    if tok in _EXACT_KEYWORDS:
        return _EXACT_KEYWORDS[tok], True

    num = _parse_number_token(tok)
    if num is not _SENTINEL:
        return num, True

    if allow_eof_prefix:
        if tok in _EOF_KEYWORD_PREFIXES:
            return _EOF_KEYWORD_PREFIXES[tok], True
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
) -> tuple[str | None, int]:
    """Chunk-invariant scanner for numbers, keywords, unquoted URLs, and multi-word values.

    Returns (token_str, new_pos), or (None, pos) when more input is required.
    """
    n = len(buf)
    m1 = BAREWORD_RE.match(buf, pos)
    if m1 is None:
        return "", pos

    end1 = m1.end()
    if end1 >= n:
        if not eof:
            return None, pos
        return buf[pos:end1], end1

    # Check URI scheme continuation: e.g. https://example.com/a?x=1
    if buf[end1] == ":":
        rem_after_colon = n - (end1 + 1)
        if rem_after_colon == 0:
            if not eof:
                return None, pos
        elif rem_after_colon == 1:
            if buf[end1 + 1] == "/" and not eof:
                return None, pos
        elif buf[end1 + 1 : end1 + 3] == "//":
            m_url = URL_TAIL_RE.match(buf, end1 + 3)
            url_end = m_url.end() if m_url is not None else (end1 + 3)
            if url_end >= n and not eof:
                return None, pos
            return buf[pos:url_end], url_end

    if buf[end1] not in (" ", "\t"):
        return buf[pos:end1], end1

    w1 = buf[pos:end1]
    if not allow_multiword or (end1 - pos) >= 256:
        return w1, end1

    if w1 in _EXACT_KEYWORDS or _parse_number_token(w1) is not _SENTINEL:
        return w1, end1

    # Multi-word unquoted object value (e.g. {color: dark red, size: 2}) vs
    # missing-comma next key (e.g. {a: foo b: bar}).
    cur_end = end1
    while (cur_end - pos) < 256:
        ws_end = _skip_horiz_ws(buf, cur_end)
        if ws_end == cur_end:
            break
        if ws_end >= n:
            if not eof:
                return None, pos
            break
        if buf[ws_end] == "/":
            if ws_end + 1 >= n and not eof:
                return None, pos
            break
        m2 = UNQUOTED_KEY_RE.match(buf, ws_end)
        if m2 is None:
            break
        if m2.end() >= n and not eof:
            return None, pos
        after, _, need_more = _skip_ws_and_comments(buf, m2.end(), eof)
        if need_more:
            return None, pos
        if after >= n and not eof:
            return None, pos
        if after < n and buf[after] == ":":
            # m2 is the next object key (missing comma) -> stop before ws_end
            break
        cur_end = m2.end()

    return buf[pos:cur_end], cur_end


class IncrementalParser:
    """Resumable, linear-time incremental JSON parser with smart root detection."""

    __slots__ = (
        "_active_string",
        "_arr_depth",
        "_buf",
        "_closed_snap_cache",
        "_comment_mode",
        "_evict_gen",
        "_in_fence",
        "_obj_depth",
        "_parsing_root_primitive",
        "_phase",
        "_pos",
        "_root",
        "_root_hint",
        "_saved_candidate",
        "_saved_candidate_had_kv",
        "_saved_primitive",
        "_saw_kv_pair",
        "_saw_leading_prose",
        "_saw_strong_kv",
        "_stack",
    )

    def __init__(self, *, root_hint: str | None = None) -> None:
        self._root_hint = root_hint
        self._buf = ""
        self._pos = 0
        self._phase = _PHASE_PRE_ROOT
        self._comment_mode = _COMMENT_NONE

        # Root-detection bookkeeping
        self._saw_leading_prose = False
        self._in_fence = False
        self._saw_kv_pair = False
        self._saw_strong_kv = False
        self._saved_candidate: Any = _SENTINEL
        self._saved_candidate_had_kv = False
        self._saved_primitive: Any = _SENTINEL

        # Active JSON state
        self._root: Any = _SENTINEL
        self._stack: list[ContainerFrame] = []
        self._obj_depth = 0
        self._arr_depth = 0
        self._active_string: StringScannerState | None = None
        self._parsing_root_primitive = False
        self._closed_snap_cache: dict[int, Any] = {}
        self._evict_gen: list[int] = [0]

    def reset(self) -> None:
        """Reset all parser state for reuse."""
        self._buf = ""
        self._pos = 0
        self._phase = _PHASE_PRE_ROOT
        self._comment_mode = _COMMENT_NONE
        self._saw_leading_prose = False
        self._in_fence = False
        self._saw_kv_pair = False
        self._saw_strong_kv = False
        self._saved_candidate = _SENTINEL
        self._saved_candidate_had_kv = False
        self._saved_primitive = _SENTINEL
        self._root = _SENTINEL
        self._stack.clear()
        self._obj_depth = 0
        self._arr_depth = 0
        self._active_string = None
        self._parsing_root_primitive = False
        self._closed_snap_cache.clear()
        self._evict_gen[0] = 0

    def _compact_buffer(self) -> None:
        if self._pos > 0:
            self._buf = self._buf[self._pos :]
            self._pos = 0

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
        if active_str is not None and active_str.waiting_post_quote_ws:
            if not eof and chunk and WS_RE.fullmatch(chunk) is not None:
                # O(1) lossless buffering of arbitrarily long whitespace runs after a paused quote
                active_str.pending_ws.append(chunk)
                return
            if active_str.pending_ws:
                ws_tail = "".join(active_str.pending_ws)
                active_str.pending_ws.clear()
                active_str.waiting_post_quote_ws = False
                base = "" if self._pos >= len(self._buf) else self._buf[self._pos :]
                self._buf = base + ws_tail + chunk
                self._pos = 0
                chunk = ""
            else:
                active_str.waiting_post_quote_ws = False

        if chunk:
            if self._pos >= len(self._buf):
                self._buf = chunk
                self._pos = 0
            else:
                self._buf = self._buf[self._pos :] + chunk
                self._pos = 0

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
        """Clone only the active open spine in O(depth) Python work using incremental C copies."""
        cache = self._closed_snap_cache
        evict_gen = self._evict_gen
        cur_gen = evict_gen[0]
        stack = self._stack
        depth = len(stack)

        child_clone: Any = _SENTINEL
        for idx in range(depth - 1, -1, -1):
            frame = stack[idx]
            src = frame.container
            has_open_child = idx < depth - 1
            open_child_obj = stack[idx + 1].container if has_open_child else None

            if frame.kind == _KIND_OBJECT:
                ak = frame.attached_key if has_open_child else None
                open_in_src = has_open_child and ak in src and src[ak] is open_child_obj
                closed_target = len(src) - (1 if open_in_src else 0)
                if (
                    frame.snap_mirror is None
                    or frame.snap_gen != cur_gen
                    or frame.snap_synced > closed_target
                ):
                    mirror_d: dict[str, Any] = {}
                    for k, v in src.items():
                        if has_open_child and k == ak and v is open_child_obj:
                            continue
                        mirror_d[k] = (
                            _get_cow_snapshot(v, cache, evict_gen)
                            if type(v) in (dict, list)
                            else v
                        )
                    frame.snap_mirror = mirror_d
                    frame.snap_synced = len(mirror_d)
                    frame.snap_gen = cur_gen
                elif frame.snap_synced < closed_target:
                    mirror_d = frame.snap_mirror
                    for k, v in src.items():
                        if has_open_child and k == ak and v is open_child_obj:
                            continue
                        if k not in mirror_d:
                            mirror_d[k] = (
                                _get_cow_snapshot(v, cache, evict_gen)
                                if type(v) in (dict, list)
                                else v
                            )
                    frame.snap_synced = len(mirror_d)

                if (
                    not has_open_child
                    and frame.attached_key is not None
                    and frame.attached_key in src
                ):
                    lak = frame.attached_key
                    lv = src[lak]
                    frame.snap_mirror[lak] = (
                        _get_cow_snapshot(lv, cache, evict_gen)
                        if type(lv) in (dict, list)
                        else lv
                    )

                d_out: dict[str, Any] = frame.snap_mirror.copy()
                if has_open_child and ak is not None and child_clone is not _SENTINEL:
                    d_out[ak] = child_clone
                if idx == depth - 1 and inflight is not _SENTINEL and frame.pending_key is not None:
                    d_out[frame.pending_key] = inflight
                child_clone = d_out
            else:
                open_last = has_open_child and bool(src) and src[-1] is open_child_obj
                closed_len = len(src) - (1 if open_last else 0)
                if frame.snap_mirror is None or frame.snap_gen != cur_gen:
                    mirror_l = [
                        (
                            _get_cow_snapshot(src[j], cache, evict_gen)
                            if type(src[j]) in (dict, list)
                            else src[j]
                        )
                        for j in range(closed_len)
                    ]
                    frame.snap_mirror = mirror_l
                    frame.snap_synced = closed_len
                    frame.snap_gen = cur_gen
                elif frame.snap_synced < closed_len:
                    mirror_l = frame.snap_mirror
                    for j in range(frame.snap_synced, closed_len):
                        vj = src[j]
                        mirror_l.append(
                            _get_cow_snapshot(vj, cache, evict_gen)
                            if type(vj) in (dict, list)
                            else vj
                        )
                    frame.snap_synced = closed_len

                l_out: list[Any] = frame.snap_mirror.copy()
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
                cow = _get_cow_snapshot(self._root, self._closed_snap_cache, self._evict_gen)
                return dict(cow)
            if rt is list:
                cow = _get_cow_snapshot(self._root, self._closed_snap_cache, self._evict_gen)
                return list(cow)
            return self._root

        if (
            self._phase in (_PHASE_POST_CANDIDATE_SCAN, _PHASE_SPECULATIVE_JSON)
            and self._saved_candidate is not _SENTINEL
        ):
            sc = self._saved_candidate
            if type(sc) is dict:
                return dict(_get_cow_snapshot(sc, self._closed_snap_cache, self._evict_gen))
            if type(sc) is list:
                return list(_get_cow_snapshot(sc, self._closed_snap_cache, self._evict_gen))
            return sc

        if self._phase == _PHASE_POST_PRIMITIVE_SCAN:
            if self._saved_primitive is not _SENTINEL:
                return _clone_json(self._saved_primitive)
            return None

        if self._root is _SENTINEL:
            if self._active_string is not None and self._parsing_root_primitive:
                return self._active_string.current_text()
            if self._parsing_root_primitive and self._pos < len(self._buf):
                m = BAREWORD_RE.match(self._buf, self._pos)
                if m is not None:
                    val = _resolve_root_bareword(m.group(0), at_true_eof=False)
                    return None if val is _SENTINEL else val
            return None

        # Attach any in-flight value without emitting phantom incomplete keys
        inflight: Any = _SENTINEL
        if self._active_string is not None:
            if self._active_string.context != CTX_OBJECT_KEY:
                inflight = self._active_string.current_text()
        elif self._stack and self._comment_mode == _COMMENT_NONE and self._pos < len(self._buf):
            top = self._stack[-1]
            if top.state in (_OBJ_EXPECT_VALUE, _ARR_EXPECT_VALUE_OR_END):
                m = BAREWORD_RE.match(self._buf, self._pos)
                if m is not None:
                    inflight, _ = _resolve_bareword(m.group(0), allow_eof_prefix=False)

        if self._stack:
            return self._spine_snapshot(inflight)
        return _clone_json(self._root)

    def result(self, *, strict: bool = False) -> tuple[bool, Any]:
        """Return (found_json, final_value). Raises RepairError if strict and not found."""
        found = self._root is not _SENTINEL
        if not found:
            if strict:
                raise RepairError("No recoverable JSON structure found in input.")
            return False, {}
        return True, self._root

    def _begin_container(self, ch: str, *, speculative: bool) -> None:
        if ch == "{":
            container: Any = {}
            frame = ContainerFrame(
                kind=_KIND_OBJECT,
                container=container,
                state=_OBJ_EXPECT_KEY_OR_END,
            )
        else:
            container = []
            frame = ContainerFrame(
                kind=_KIND_ARRAY,
                container=container,
                state=_ARR_EXPECT_VALUE_OR_END,
            )
        self._root = container
        self._stack = [frame]
        self._closed_snap_cache.clear()
        self._obj_depth = 1 if ch == "{" else 0
        self._arr_depth = 1 if ch != "{" else 0
        self._saw_kv_pair = False
        self._saw_strong_kv = False
        self._phase = _PHASE_SPECULATIVE_JSON if speculative else _PHASE_IN_JSON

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

    def _handle_fence_at_pos(self, eof: bool) -> tuple[bool, bool]:
        """Handle ``` at self._pos. Returns (progressed, entered_json)."""
        buf = self._buf
        n = len(buf)
        if n - self._pos < 3:
            if not eof:
                return False, False
            self._pos = n
            return False, False

        if self._in_fence:
            # Closing ``` of a demoted fence
            self._in_fence = False
            self._pos += 3
            return True, False

        nl_idx = buf.find("\n", self._pos + 3)
        if nl_idx == -1:
            if not eof:
                if n - self._pos > 32:
                    # Cap unclosed fence tag buffer to O(1) bytes while waiting for newline
                    self._buf = "```other"
                    self._pos = 0
                return False, False
            self._pos = n
            return False, False

        tag = buf[self._pos + 3 : nl_idx].strip().lower()
        after, _, need_more = _skip_ws_and_comments(buf, nl_idx + 1, eof)
        if need_more:
            return False, False
        if after >= n:
            if not eof:
                return False, False
            self._pos = n
            return False, False

        ch = buf[after]
        if ch == "{" or (ch == "[" and self._root_hint != "object"):
            self._in_fence = True
            self._saw_leading_prose = False
            self._saved_primitive = _SENTINEL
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
            for needle in ("{", "[", "`", "/"):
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
                if entered:
                    self._saved_candidate = _SENTINEL
                return progressed

            if ch == "{" or (ch == "[" and self._root_hint != "object"):
                self._pos += 1
                self._begin_container(ch, speculative=True)
                return True

            nxt = self._pos + 1
            best = n
            for needle in ("{", "[", "`", "/"):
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
                top.container[top.pending_key] = value
                top.attached_key = top.pending_key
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
        if ch == "{":
            child: Any = {}
            new_frame = ContainerFrame(
                kind=_KIND_OBJECT,
                container=child,
                state=_OBJ_EXPECT_KEY_OR_END,
            )
            self._attach_value(child, strong=True)
            self._stack.append(new_frame)
            self._obj_depth += 1
        else:
            child = []
            new_frame = ContainerFrame(
                kind=_KIND_ARRAY,
                container=child,
                state=_ARR_EXPECT_VALUE_OR_END,
            )
            self._attach_value(child, strong=True)
            self._stack.append(new_frame)
            self._arr_depth += 1

    def _handle_root_closed(self) -> None:
        if self._phase == _PHASE_SPECULATIVE_JSON:
            promoted = (
                self._saw_strong_kv if self._saved_candidate_had_kv else self._saw_kv_pair
            )
            if promoted:
                self._saved_candidate = _SENTINEL
                self._phase = _PHASE_DONE
            else:
                self._root = _SENTINEL
                self._phase = _PHASE_POST_CANDIDATE_SCAN
            return

        if self._in_fence or not self._saw_leading_prose or self._saw_strong_kv:
            self._phase = _PHASE_DONE
        else:
            self._saved_candidate = self._root
            self._saved_candidate_had_kv = self._saw_kv_pair
            self._root = _SENTINEL
            self._phase = _PHASE_POST_CANDIDATE_SCAN

    def _handle_closer(self, closer: str, eof: bool) -> bool:
        """Close current frame (or matching ancestor on mismatch). False -> paused."""
        desired = _KIND_OBJECT if closer == "}" else _KIND_ARRAY
        top = self._stack[-1]

        if top.kind == desired:
            self._pos += 1
            self._stack.pop()
            if top.kind == _KIND_OBJECT:
                self._obj_depth -= 1
            else:
                self._arr_depth -= 1
            if self._stack:
                parent = self._stack[-1]
                parent.state = (
                    _OBJ_AFTER_VALUE if parent.kind == _KIND_OBJECT else _ARR_AFTER_VALUE
                )
            else:
                self._handle_root_closed()
            return True

        match_idx = -1
        for i in range(len(self._stack) - 2, -1, -1):
            if self._stack[i].kind == desired:
                match_idx = i
                break

        if match_idx == -1:
            self._pos += 1
            self._stack.pop()
            if top.kind == _KIND_OBJECT:
                self._obj_depth -= 1
            else:
                self._arr_depth -= 1
            if self._stack:
                parent = self._stack[-1]
                parent.state = (
                    _OBJ_AFTER_VALUE if parent.kind == _KIND_OBJECT else _ARR_AFTER_VALUE
                )
            else:
                self._handle_root_closed()
            return True

        # Peek past closer deterministically (pause if buffer ends before deciding!)
        buf = self._buf
        n = len(buf)
        after, _, need_more = _skip_ws_and_comments(buf, self._pos + 1, eof)
        if need_more:
            return False
        if after >= n and not eof:
            return False

        if after < n:
            nxt_ch = buf[after]
            parent_below = self._stack[-2]
            if parent_below.kind == _KIND_OBJECT:
                if nxt_ch == ",":
                    after2, _, nm2 = _skip_ws_and_comments(buf, after + 1, eof)
                    if nm2:
                        return False
                    if after2 >= n and not eof:
                        return False
                    if after2 < n and (
                        buf[after2] in ('"', "'")
                        or UNQUOTED_KEY_RE.match(buf, after2) is not None
                    ):
                        self._pos += 1
                        self._stack.pop()
                        if top.kind == _KIND_OBJECT:
                            self._obj_depth -= 1
                        else:
                            self._arr_depth -= 1
                        parent_below.state = _OBJ_AFTER_VALUE
                        return True
                elif nxt_ch in ('"', "'"):
                    self._pos += 1
                    self._stack.pop()
                    if top.kind == _KIND_OBJECT:
                        self._obj_depth -= 1
                    else:
                        self._arr_depth -= 1
                    parent_below.state = _OBJ_AFTER_VALUE
                    return True

        self._pos += 1
        for popped in self._stack[match_idx:]:
            if popped.kind == _KIND_OBJECT:
                self._obj_depth -= 1
            else:
                self._arr_depth -= 1
        del self._stack[match_idx:]
        if self._stack:
            parent = self._stack[-1]
            parent.state = (
                _OBJ_AFTER_VALUE if parent.kind == _KIND_OBJECT else _ARR_AFTER_VALUE
            )
        else:
            self._handle_root_closed()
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

            # 4. Closing brackets (including ')' closing Python tuple frames)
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
                        parent.state = (
                            _OBJ_AFTER_VALUE
                            if parent.kind == _KIND_OBJECT
                            else _ARR_AFTER_VALUE
                        )
                    else:
                        self._handle_root_closed()
                    continue
                self._pos = pos
                if not self._handle_closer("}", eof):
                    return False
                pos = self._pos
                continue

            if ch == "]" or (ch == ")" and self._arr_depth > 0):
                if state in (_OBJ_EXPECT_COLON, _OBJ_EXPECT_VALUE):
                    top.pending_key = None
                    top.pending_key_quoted = False
                if top.kind == _KIND_ARRAY:
                    pos += 1
                    stack.pop()
                    self._arr_depth -= 1
                    if stack:
                        parent = stack[-1]
                        parent.state = (
                            _OBJ_AFTER_VALUE
                            if parent.kind == _KIND_OBJECT
                            else _ARR_AFTER_VALUE
                        )
                    else:
                        self._handle_root_closed()
                    continue
                self._pos = pos
                if not self._handle_closer("]", eof):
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
                    if (
                        end_q != -1
                        and buf_find("\\", start, end_q) == -1
                        and end_q + 1 < n
                        and (
                            buf[end_q + 1] == ":"
                            or (buf[end_q + 1] == " " and end_q + 2 < n and buf[end_q + 2] == ":")
                        )
                    ):
                        top.pending_key = buf[start:end_q]
                        top.pending_key_quoted = True
                        top.state = _OBJ_EXPECT_COLON
                        pos = end_q + 1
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
                    self._open_nested("{" if ch == "{" else "[")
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
                            top.container[pk] = buf[start:end_q]
                            top.attached_key = pk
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
                    if end_fast < n and buf[end_fast] in (",", "}", "]", "\n", "\r"):
                        tok_f = buf[pos:end_fast]
                        if tok_f in _EXACT_KEYWORDS:
                            val_f: Any = _EXACT_KEYWORDS[tok_f]
                            typed_f = True
                        elif tok_f.isascii() and tok_f.isdigit():
                            try:
                                val_f = int(tok_f)
                                typed_f = True
                            except ValueError:
                                val_f, typed_f = _resolve_bareword(tok_f, allow_eof_prefix=True)
                        else:
                            val_f, typed_f = _resolve_bareword(tok_f, allow_eof_prefix=True)
                        pos = end_fast
                        if val_f is not _SENTINEL:
                            pk = top.pending_key
                            if pk is not None:
                                top.container[pk] = val_f
                                top.attached_key = pk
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
                tok, new_pos = _scan_value_token(
                    buf,
                    pos,
                    allow_multiword=True,
                    eof=eof,
                )
                if tok is None:
                    self._pos = pos
                    return False
                if tok:
                    val, is_typed = _resolve_bareword(tok, allow_eof_prefix=True)
                    pos = new_pos
                    if val is not _SENTINEL:
                        pk = top.pending_key
                        if pk is not None:
                            top.container[pk] = val
                            top.attached_key = pk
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
                    self._open_nested("{" if ch == "{" else "[")
                    continue
                if ch == '"':
                    start = pos + 1
                    end_q = buf_find('"', start)
                    if (
                        end_q != -1
                        and buf_find("\\", start, end_q) == -1
                        and end_q + 1 < n
                        and (
                            buf[end_q + 1] in (",", "]", ")")
                            or (
                                buf[end_q + 1] == " "
                                and end_q + 2 < n
                                and buf[end_q + 2] in (",", "]", ")")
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
                tok, new_pos = _scan_value_token(
                    buf,
                    pos,
                    allow_multiword=False,
                    eof=eof,
                )
                if tok is None:
                    self._pos = pos
                    return False
                if tok:
                    val, _ = _resolve_bareword(tok, allow_eof_prefix=True)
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
        "_fill_defaults",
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

            return heal_value(
                snap,
                self._compiled_schema,
                coerce_types=self._coerce_types,
                fill_defaults=self._fill_defaults,
                strip_extra_fields=self._strip_extra_fields,
                normalize_keys=self._normalize_keys,
                return_instance=False,
            )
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
            )
        return _clone_json(value)

    def reset(self) -> None:
        """Clear internal buffers and state so the instance can be reused."""
        self._raw_chunks.clear()
        self._parser.reset()
