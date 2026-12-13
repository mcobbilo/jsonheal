"""Zero-dependency, schema-aware streaming JSON repair for LLM outputs."""

from __future__ import annotations

import dataclasses
import enum
import json
import math
import re
from typing import Any

from .errors import RepairError
from .parser import StreamRepairer, parse_raw

__version__ = "0.1.0"
__all__ = ["RepairError", "StreamRepairer", "__version__", "repair", "repair_to_json"]

_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _sanitize_utf8_str(s: str) -> str:
    return _SURROGATE_RE.sub("\ufffd", s) if _SURROGATE_RE.search(s) is not None else s


def _is_nonfinite_float(val: Any) -> bool:
    return type(val) is float and (math.isnan(val) or math.isinf(val))


def _sanitize_surrogates_tree(val: Any) -> Any:
    """Ensure strings and floats serialize cleanly to RFC 8259 UTF-8 JSON."""
    stack: list[Any] = [val]
    needs_fix = False
    while stack:
        cur = stack.pop()
        t = type(cur)
        if t is str:
            if _SURROGATE_RE.search(cur) is not None:
                needs_fix = True
                break
        elif t is float:
            if math.isnan(cur) or math.isinf(cur):
                needs_fix = True
                break
        elif t is dict:
            for k, v in cur.items():
                if type(k) is str and _SURROGATE_RE.search(k) is not None:
                    needs_fix = True
                    break
                if _is_nonfinite_float(v):
                    needs_fix = True
                    break
                if type(v) in (str, dict, list):
                    stack.append(v)
            if needs_fix:
                break
        elif t is list:
            for item in cur:
                if _is_nonfinite_float(item):
                    needs_fix = True
                    break
                if type(item) in (str, dict, list):
                    stack.append(item)
            if needs_fix:
                break

    if not needs_fix:
        return val

    if type(val) is str:
        return _sanitize_utf8_str(val)
    if _is_nonfinite_float(val):
        return None
    if type(val) is dict:
        out_root: Any = {}
        work: list[tuple[Any, Any]] = [(val, out_root)]
    elif type(val) is list:
        out_root = []
        work = [(val, out_root)]
    else:
        return val

    while work:
        src, dst = work.pop()
        if type(src) is dict:
            for k, v in src.items():
                sk = _sanitize_utf8_str(k) if type(k) is str else k
                tv = type(v)
                if tv is str:
                    dst[sk] = _sanitize_utf8_str(v)
                elif tv is float and (math.isnan(v) or math.isinf(v)):
                    dst[sk] = None
                elif tv is dict:
                    child: Any = {}
                    dst[sk] = child
                    work.append((v, child))
                elif tv is list:
                    child = []
                    dst[sk] = child
                    work.append((v, child))
                else:
                    dst[sk] = v
        else:
            for v in src:
                tv = type(v)
                if tv is str:
                    dst.append(_sanitize_utf8_str(v))
                elif tv is float and (math.isnan(v) or math.isinf(v)):
                    dst.append(None)
                elif tv is dict:
                    child = {}
                    dst.append(child)
                    work.append((v, child))
                elif tv is list:
                    child = []
                    dst.append(child)
                    work.append((v, child))
                else:
                    dst.append(v)

    return out_root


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


def _dumps_iterative(
    root: Any,
    *,
    indent: int | None,
    ensure_ascii: bool,
) -> str:
    """Explicit-stack RFC 8259 JSON serializer for >1000-depth containers & >4300-digit ints."""
    item_sep = ", " if indent is None else ","
    kv_sep = ": "
    pad_unit = (" " * indent) if (indent is not None and indent > 0) else ""
    use_nl = indent is not None

    out: list[str] = []
    # Stack frame: [kind, obj_or_str, items_list, index, depth]
    # kind 0 = value, kind 1 = array_cont, kind 2 = dict_cont, kind 3 = literal_token
    stack: list[Any] = [[0, root, None, 0, 0]]

    while stack:
        frame = stack[-1]
        fkind = frame[0]

        if fkind == 3:
            out.append(frame[1])
            stack.pop()
            continue

        if fkind == 0:
            stack.pop()
            cur = frame[1]
            depth = frame[4]
            if cur is None:
                out.append("null")
            elif cur is True:
                out.append("true")
            elif cur is False:
                out.append("false")
            elif isinstance(cur, int):
                if cur.bit_length() > 13000:
                    out.append(_format_huge_int(cur))
                else:
                    out.append(str(cur))
            elif isinstance(cur, float):
                out.append(json.dumps(cur, allow_nan=False))
            elif isinstance(cur, str):
                out.append(json.dumps(cur, ensure_ascii=ensure_ascii))
            elif isinstance(cur, list):
                if not cur:
                    out.append("[]")
                else:
                    out.append("[")
                    stack.append([1, cur, cur, 0, depth + 1])
            elif isinstance(cur, dict):
                if not cur:
                    out.append("{}")
                else:
                    out.append("{")
                    stack.append([2, cur, list(cur.items()), 0, depth + 1])
            else:
                stack.append([0, _json_fallback_default(cur), None, 0, depth])
            continue

        if fkind == 1:
            arr: list[Any] = frame[2]
            idx: int = frame[3]
            depth = frame[4]
            if idx >= len(arr):
                stack.pop()
                if use_nl:
                    out.append("\n" + pad_unit * (depth - 1) + "]")
                else:
                    out.append("]")
                continue
            if idx > 0:
                out.append(item_sep)
            if use_nl:
                out.append("\n" + pad_unit * depth)
            frame[3] = idx + 1
            stack.append([0, arr[idx], None, 0, depth])
            continue

        # fkind == 2 (dict continuation)
        entries: list[tuple[Any, Any]] = frame[2]
        idx = frame[3]
        depth = frame[4]
        if idx >= len(entries):
            stack.pop()
            if use_nl:
                out.append("\n" + pad_unit * (depth - 1) + "}")
            else:
                out.append("}")
            continue
        if idx > 0:
            out.append(item_sep)
        k_raw, v_raw = entries[idx]
        k_str = k_raw if isinstance(k_raw, str) else str(k_raw)
        prefix = ("\n" + pad_unit * depth) if use_nl else ""
        out.append(prefix + json.dumps(k_str, ensure_ascii=ensure_ascii) + kv_sep)
        frame[3] = idx + 1
        stack.append([0, v_raw, None, 0, depth])

    return "".join(out)


def _json_fallback_default(obj: Any) -> Any:
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, (set, frozenset)):
        try:
            return sorted(obj)
        except TypeError:
            return list(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    return str(obj)


def repair(
    raw: str,
    schema: Any | None = None,
    *,
    coerce_types: bool = True,
    fill_defaults: bool = True,
    strip_extra_fields: bool = False,
    normalize_keys: bool = True,
    return_instance: bool = False,
    strict: bool = False,
) -> Any:
    """Repairs malformed, truncated, or prose-wrapped JSON text into Python objects."""
    if not isinstance(raw, str):
        raise TypeError(f"Expected str for raw input, got {type(raw).__name__}")

    if schema is None:
        _, value = parse_raw(raw, strict=strict)
        return value

    from .coercer import heal_value, synthesize_default
    from .schema import compile_schema

    node = compile_schema(schema)
    root_hint = node.kind if node.kind in ("object", "array") else None
    found, value = parse_raw(raw, root_hint=root_hint, strict=strict)
    if not found:
        value = synthesize_default(node) if fill_defaults else {}
    return heal_value(
        value,
        node,
        coerce_types=coerce_types,
        fill_defaults=fill_defaults,
        strip_extra_fields=strip_extra_fields,
        normalize_keys=normalize_keys,
        return_instance=return_instance,
        strict=strict,
    )


def repair_to_json(
    raw: str,
    schema: Any | None = None,
    *,
    coerce_types: bool = True,
    fill_defaults: bool = True,
    strip_extra_fields: bool = False,
    normalize_keys: bool = True,
    indent: int | None = None,
    ensure_ascii: bool = False,
    strict: bool = False,
) -> str:
    """Repair raw text and serialize to an RFC 8259 compliant UTF-8 JSON string."""
    healed = repair(
        raw,
        schema=schema,
        coerce_types=coerce_types,
        fill_defaults=fill_defaults,
        strip_extra_fields=strip_extra_fields,
        normalize_keys=normalize_keys,
        return_instance=False,
        strict=strict,
    )
    sanitized = _sanitize_surrogates_tree(healed)
    try:
        return json.dumps(
            sanitized,
            indent=indent,
            ensure_ascii=ensure_ascii,
            allow_nan=False,
            default=_json_fallback_default,
        )
    except (RecursionError, ValueError):
        return _dumps_iterative(
            sanitized,
            indent=indent,
            ensure_ascii=ensure_ascii,
        )
