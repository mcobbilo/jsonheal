"""Zero-dependency, schema-aware streaming JSON repair for LLM outputs."""

from __future__ import annotations

import dataclasses
import enum
import json
import re
from typing import Any

from .errors import RepairError
from .parser import StreamRepairer, parse_raw

__version__ = "0.1.0"
__all__ = ["RepairError", "StreamRepairer", "__version__", "repair", "repair_to_json"]

_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _sanitize_utf8_str(s: str) -> str:
    return _SURROGATE_RE.sub("\ufffd", s) if _SURROGATE_RE.search(s) is not None else s


def _sanitize_surrogates_tree(val: Any) -> Any:
    """Ensure strings containing raw lone UTF-16 surrogates encode cleanly to UTF-8."""
    stack: list[Any] = [val]
    has_surrogate = False
    while stack:
        cur = stack.pop()
        t = type(cur)
        if t is str:
            if _SURROGATE_RE.search(cur) is not None:
                has_surrogate = True
                break
        elif t is dict:
            for k, v in cur.items():
                if type(k) is str and _SURROGATE_RE.search(k) is not None:
                    has_surrogate = True
                    break
                if type(v) in (str, dict, list):
                    stack.append(v)
            if has_surrogate:
                break
        elif t is list:
            for item in cur:
                if type(item) in (str, dict, list):
                    stack.append(item)

    if not has_surrogate:
        return val

    if type(val) is str:
        return _sanitize_utf8_str(val)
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
    return json.dumps(
        sanitized,
        indent=indent,
        ensure_ascii=ensure_ascii,
        allow_nan=False,
        default=_json_fallback_default,
    )
