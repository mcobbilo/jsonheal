"""Stack-based incremental JSON parser and syntax healer."""

from __future__ import annotations

import json
import math
import re
import sys
from typing import Any

from .cow import (
    _ARR_AFTER_VALUE,
    _ARR_EXPECT_VALUE_OR_END,
    _KIND_ARRAY,
    _KIND_OBJECT,
    _OBJ_AFTER_VALUE,
    _OBJ_EXPECT_COLON,
    _OBJ_EXPECT_KEY_OR_END,
    _OBJ_EXPECT_VALUE,
    _SENTINEL,
    ContainerFrame,
    _CowDict,
    _CowList,
    _get_cow_snapshot,
)
from .diagnostics import (
    _RF_FIXED_MISMATCHED_CLOSER,
    _RF_FIXED_PYTHON_LITERAL,
    _RF_FIXED_SINGLE_QUOTES,
    _RF_FIXED_TRAILING_COMMA,
    _RF_FIXED_UNQUOTED_KEY,
    _RF_SKIPPED_PROSE,
    _RF_SKIPPED_THINK,
    _RF_STRIPPED_COMMENT,
    _RF_STRIPPED_FENCE,
    _RF_TRUNCATED_EOF,
    _RF_TRUNCATED_NUMBER,
)
from .errors import RepairError
from .lexer import (
    BAREWORD_RE,
    CTX_ARRAY_ELEMENT,
    CTX_OBJECT_KEY,
    CTX_OBJECT_VALUE,
    CTX_ROOT_PRIMITIVE,
    SCAN_PAUSED,
    UNQUOTED_KEY_RE,
    WAIT_BLOCK_COMMENT,
    WAIT_LINE_COMMENT,
    WAIT_NONE,
    WAIT_WS,
    WS_RE,
    StringScannerState,
    _skip_ws_and_comments,
    scan_string_step,
)
from .tokens import (
    _EOF_KEYWORD_PREFIXES,
    _EXACT_KEYWORDS,
    _NUM_CHARS_RE,
    _format_huge_int,
    _is_eof_tail,
    _is_root_primitive_starter,
    _is_short_int_head,
    _is_value_starter,
    _parse_huge_int,
    _resolve_bareword,
    _resolve_root_bareword,
    _scan_value_token,
    _should_pause_eof_kw_prefix,
)

__all__ = [
    "IncrementalParser",
    "StreamRepairer",
    "_format_huge_int",
    "_parse_huge_int",
    "parse_raw",
    "parse_raw_with_flags",
]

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

_GETREFCOUNT = getattr(sys, "getrefcount", None)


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
        "_repair_flags",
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
        self._repair_flags = 0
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
        self._repair_flags = 0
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
        self._repair_flags = 0

    @property
    def repair_flags(self) -> int:
        """Bitmask of syntax repair flags recorded during parsing."""
        return self._repair_flags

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
        if self._active_string is not None or self._stack:
            self._repair_flags |= _RF_TRUNCATED_EOF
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
            elif fr.kind == _KIND_ARRAY and fr.snap_mirror is not None:
                if fr.snap_mirror._mutated:
                    fr.snap_mirror = None
                    fr.snap_synced = 0
                elif _GETREFCOUNT is not None and _GETREFCOUNT(fr.snap_mirror) == 2:
                    while len(fr.snap_mirror) > fr.snap_synced:
                        list.pop(fr.snap_mirror)
                else:
                    fr.snap_mirror = _CowList(
                        list.__getitem__(fr.snap_mirror, slice(0, fr.snap_synced)),
                        src_id=-fr.frame_id,
                        shared=False,
                        closed_len=fr.snap_synced,
                    )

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
                    mirror_l = _CowList(
                        [
                            (
                                _get_cow_snapshot(src[j], cache)
                                if type(src[j]) in (dict, list)
                                else src[j]
                            )
                            for j in range(closed_len)
                        ],
                        src_id=-frame.frame_id,
                        shared=False,
                        closed_len=closed_len,
                    )
                    frame.snap_mirror = mirror_l
                    frame.snap_synced = closed_len
                else:
                    mirror_l = frame.snap_mirror
                    if frame.snap_synced < closed_len:
                        for j in range(frame.snap_synced, closed_len):
                            vj = src[j]
                            list.append(
                                mirror_l,
                                _get_cow_snapshot(vj, cache)
                                if type(vj) in (dict, list)
                                else vj,
                            )
                        frame.snap_synced = closed_len
                    mirror_l._closed_len = closed_len

                if has_open_child and child_clone is not _SENTINEL:
                    list.append(mirror_l, child_clone)
                if idx == depth - 1 and inflight is not _SENTINEL:
                    list.append(mirror_l, inflight)
                child_clone = mirror_l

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
        if self._saw_leading_prose:
            self._repair_flags |= _RF_SKIPPED_PROSE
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
            self._repair_flags |= _RF_SKIPPED_THINK
            return True, True
        if rem_low.startswith("<thinking>"):
            self._pos += 10
            self._think_close_tag = "</thinking>"
            self._think_return_phase = self._phase
            self._phase = _PHASE_SKIP_THINK
            self._repair_flags |= _RF_SKIPPED_THINK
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
            if self._saw_leading_prose:
                self._repair_flags |= _RF_SKIPPED_PROSE
            self._repair_flags |= _RF_STRIPPED_FENCE
            self._in_fence = True
            self._saw_leading_prose = False
            self._saved_primitive = _SENTINEL
            self._saved_candidate = _SENTINEL
            self._saved_candidate_strong = False
            self._pos = after + 1
            self._begin_container(ch, speculative=False)
            return True, True

        if tag in ("json", "jsonc", "json5", "jsonl") and _is_root_primitive_starter(buf, after):
            if self._saw_leading_prose:
                self._repair_flags |= _RF_SKIPPED_PROSE
            self._repair_flags |= _RF_STRIPPED_FENCE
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
                    self._repair_flags |= _RF_STRIPPED_COMMENT
                    if not self._drain_comment(eof):
                        return False
                    continue
                if nxt_ch == "*":
                    self._pos += 2
                    self._comment_mode = _COMMENT_BLOCK
                    self._repair_flags |= _RF_STRIPPED_COMMENT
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
                    if ch == "'":
                        self._repair_flags |= _RF_FIXED_SINGLE_QUOTES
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
                    self._repair_flags |= _RF_STRIPPED_COMMENT
                    if not self._drain_comment(eof):
                        return False
                    continue
                if nxt_ch == "*":
                    self._pos += 2
                    self._comment_mode = _COMMENT_BLOCK
                    self._repair_flags |= _RF_STRIPPED_COMMENT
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
                    self._repair_flags |= _RF_STRIPPED_COMMENT
                    if not self._drain_comment(eof):
                        return False
                    continue
                if nxt_ch == "*":
                    self._pos += 2
                    self._comment_mode = _COMMENT_BLOCK
                    self._repair_flags |= _RF_STRIPPED_COMMENT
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

        self._repair_flags |= _RF_FIXED_MISMATCHED_CLOSER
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
                    self._repair_flags |= _RF_STRIPPED_COMMENT
                    if not self._drain_comment(eof):
                        return False
                    pos = self._pos
                    continue
                if nxt_ch == "*":
                    self._pos = pos + 2
                    self._comment_mode = _COMMENT_BLOCK
                    self._repair_flags |= _RF_STRIPPED_COMMENT
                    if not self._drain_comment(eof):
                        return False
                    pos = self._pos
                    continue

            # 3. Root-level primitive candidate
            if self._parsing_root_primitive:
                if ch in ('"', "'"):
                    if ch == "'":
                        self._repair_flags |= _RF_FIXED_SINGLE_QUOTES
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
                    tok_r = m_bw.group(0)
                    val = _resolve_root_bareword(tok_r, at_true_eof=at_eof)
                    if val is _SENTINEL:
                        self._parsing_root_primitive = False
                        self._saw_leading_prose = True
                        self._pos = m_bw.end()
                        self._phase = _PHASE_PRE_ROOT
                        return True
                    if tok_r in _EXACT_KEYWORDS:
                        if tok_r not in ("true", "false", "null"):
                            self._repair_flags |= _RF_FIXED_PYTHON_LITERAL
                    elif at_eof and tok_r in _EOF_KEYWORD_PREFIXES:
                        self._repair_flags |= _RF_TRUNCATED_EOF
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
                    if state == _OBJ_EXPECT_KEY_OR_END and top.container:
                        self._repair_flags |= _RF_FIXED_TRAILING_COMMA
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
                    if state == _ARR_EXPECT_VALUE_OR_END and top.container:
                        self._repair_flags |= _RF_FIXED_TRAILING_COMMA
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
                    self._repair_flags |= _RF_FIXED_TRAILING_COMMA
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
                    self._repair_flags |= _RF_FIXED_SINGLE_QUOTES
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
                    self._repair_flags |= _RF_FIXED_UNQUOTED_KEY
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
                    self._repair_flags |= _RF_FIXED_SINGLE_QUOTES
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
                            if tok_f not in ("true", "false", "null"):
                                self._repair_flags |= _RF_FIXED_PYTHON_LITERAL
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
                                if at_eof_fast:
                                    self._repair_flags |= _RF_TRUNCATED_EOF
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
                    at_true_eof_v = _is_eof_tail(buf, new_pos, eof)
                    if tok in _EXACT_KEYWORDS:
                        if tok not in ("true", "false", "null"):
                            self._repair_flags |= _RF_FIXED_PYTHON_LITERAL
                    elif at_true_eof_v and tok in _EOF_KEYWORD_PREFIXES:
                        self._repair_flags |= _RF_TRUNCATED_EOF
                    val, is_typed = _resolve_bareword(
                        tok,
                        emit_bareword=True,
                        at_true_eof=at_true_eof_v,
                    )
                    if (
                        eof
                        and new_pos >= n
                        and isinstance(val, (int, float))
                        and not isinstance(val, bool)
                    ):
                        self._repair_flags |= _RF_TRUNCATED_NUMBER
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
                    self._repair_flags |= _RF_FIXED_TRAILING_COMMA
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
                    self._repair_flags |= _RF_FIXED_SINGLE_QUOTES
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
                    at_true_eof_a = _is_eof_tail(buf, new_pos, eof)
                    if tok in _EXACT_KEYWORDS:
                        if tok not in ("true", "false", "null"):
                            self._repair_flags |= _RF_FIXED_PYTHON_LITERAL
                    elif at_true_eof_a and tok in _EOF_KEYWORD_PREFIXES:
                        self._repair_flags |= _RF_TRUNCATED_EOF
                    val, _ = _resolve_bareword(
                        tok,
                        emit_bareword=True,
                        at_true_eof=at_true_eof_a,
                    )
                    if (
                        eof
                        and new_pos >= n
                        and isinstance(val, (int, float))
                        and not isinstance(val, bool)
                    ):
                        self._repair_flags |= _RF_TRUNCATED_NUMBER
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


_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _reject_json_constant(_value: str) -> Any:
    raise ValueError("non-RFC JSON constant")


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError("non-finite JSON float")
    return val


_FAST_JSON_DECODER = json.JSONDecoder(
    parse_constant=_reject_json_constant,
    parse_float=_parse_finite_float,
)


def _try_fast_json_parse(raw: str, *, root_hint: str | None = None) -> Any:
    """Fast-path valid RFC 8259 JSON objects/arrays via CPython's C JSONDecoder.

    Returns _SENTINEL when the input is non-JSON, malformed, truncated, a root
    primitive, conflicts with root_hint, contains lone surrogates, non-finite
    floats/constants, or hits recursion/integer limits.
    """
    n = len(raw)
    i = 0
    while i < n and raw[i] in " \t\r\n":
        i += 1
    if i >= n:
        return _SENTINEL
    first = raw[i]
    if first == "{":
        expected_end = "}"
    elif first == "[" and root_hint != "object":
        expected_end = "]"
    else:
        return _SENTINEL
    j = n - 1
    while j > i and raw[j] in " \t\r\n":
        j -= 1
    if raw[j] != expected_end:
        return _SENTINEL
    if "\\ud" in raw or "\\uD" in raw:
        return _SENTINEL
    if not raw.isascii() and _SURROGATE_RE.search(raw) is not None:
        return _SENTINEL
    try:
        return _FAST_JSON_DECODER.decode(raw)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return _SENTINEL


def parse_raw(
    raw: str,
    *,
    root_hint: str | None = None,
    strict: bool = False,
) -> tuple[bool, Any]:
    """Single-pass parse of a complete raw string."""
    if not isinstance(raw, str):
        raise TypeError(f"Expected str for raw input, got {type(raw).__name__}")
    fast_val = _try_fast_json_parse(raw, root_hint=root_hint)
    if fast_val is not _SENTINEL:
        return True, fast_val
    parser = IncrementalParser(root_hint=root_hint)
    parser.advance(raw, eof=True)
    return parser.result(strict=strict)


def parse_raw_with_flags(
    raw: str,
    *,
    root_hint: str | None = None,
    strict: bool = False,
) -> tuple[bool, Any, int]:
    """Single-pass parse returning (found_json, value, repair_flags_bitmask)."""
    if not isinstance(raw, str):
        raise TypeError(f"Expected str for raw input, got {type(raw).__name__}")
    fast_val = _try_fast_json_parse(raw, root_hint=root_hint)
    if fast_val is not _SENTINEL:
        return True, fast_val, 0
    parser = IncrementalParser(root_hint=root_hint)
    parser.advance(raw, eof=True)
    found, value = parser.result(strict=strict)
    return found, value, parser.repair_flags


from .stream import StreamRepairer  # noqa: E402
