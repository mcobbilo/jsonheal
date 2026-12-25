"""Clone-on-Read Copy-on-Write containers, frame dataclass, and iterative JSON cloning."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, SupportsIndex

_SENTINEL = object()

# Integer constants replace Enum classes for minimal overhead on Python 3.10-3.14.
_KIND_OBJECT = 0
_KIND_ARRAY = 1

_OBJ_EXPECT_KEY_OR_END = 0
_OBJ_EXPECT_COLON = 1
_OBJ_EXPECT_VALUE = 2
_OBJ_AFTER_VALUE = 3
_ARR_EXPECT_VALUE_OR_END = 4
_ARR_AFTER_VALUE = 5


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

    __slots__ = ("_backup", "_cache", "_closed_len", "_mutated", "_shared", "_src_id")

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
        self._mutated = False

    def _detach_shared(self) -> None:
        self._backup = list(super().__iter__())
        if self._cache is not None and self._src_id > 0:
            self._cache.pop(self._src_id, None)
            self._cache = None
        self._shared = False
        self._mutated = True

    def __getitem__(self, index: SupportsIndex | slice) -> Any:
        if isinstance(index, slice):
            return [_unshare_child(x) for x in super().__getitem__(index)]
        val = super().__getitem__(index)
        t = type(val)
        if t is _CowDict or t is _CowList:
            if val._shared:
                val = t(val, src_id=val._src_id, shared=False)
                if not self._shared:
                    self._mutated = True
                    super().__setitem__(index, val)
            elif val._backup is not None:
                val = t(val._backup, src_id=val._src_id, shared=False)
                if not self._shared:
                    self._mutated = True
                    super().__setitem__(index, val)
        return val

    def __setitem__(self, index: Any, value: Any) -> None:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().__setitem__(index, value)

    def __delitem__(self, index: Any) -> None:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().__delitem__(index)

    def append(self, value: Any) -> None:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().append(value)

    def extend(self, iterable: Any) -> None:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().extend(iterable)

    def insert(self, index: SupportsIndex, value: Any) -> None:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().insert(index, value)

    def remove(self, value: Any) -> None:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().remove(value)

    def clear(self) -> None:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().clear()

    def sort(self, *args: Any, **kwargs: Any) -> None:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().sort(*args, **kwargs)

    def reverse(self) -> None:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().reverse()

    def __iadd__(self, other: Iterable[Any]) -> _CowList:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
        super().__iadd__(other)
        return self

    def __imul__(self, other: SupportsIndex) -> _CowList:
        if self._shared:
            self._detach_shared()
        else:
            self._mutated = True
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
        else:
            self._mutated = True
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
