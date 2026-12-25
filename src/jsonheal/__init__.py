"""Zero-dependency, schema-aware streaming JSON repair for LLM outputs."""

from __future__ import annotations

import json
from typing import Any

from .diagnostics import RepairAction, RepairReport, RepairResult, _ReportCollector
from .errors import RepairError
from .parser import parse_raw, parse_raw_with_flags
from .serializer import _dumps_iterative, _json_fallback_default, _sanitize_surrogates_tree
from .stream import StreamRepairer

__version__ = "0.2.2"
__all__ = [
    "RepairAction",
    "RepairError",
    "RepairReport",
    "RepairResult",
    "StreamRepairer",
    "__version__",
    "repair",
    "repair_to_json",
    "repair_with_report",
]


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


def repair_with_report(
    raw: str,
    schema: Any | None = None,
    *,
    coerce_types: bool = True,
    fill_defaults: bool = True,
    strip_extra_fields: bool = False,
    normalize_keys: bool = True,
    return_instance: bool = False,
    strict: bool = False,
) -> RepairResult:
    """Repair raw text and return both the healed Python value and a RepairReport."""
    if not isinstance(raw, str):
        raise TypeError(f"Expected str for raw input, got {type(raw).__name__}")

    collector = _ReportCollector()
    if schema is None:
        found, value, flags = parse_raw_with_flags(raw, strict=strict)
        collector.add_parser_flags(flags, found_json=found)
        return RepairResult(value=value, report=collector.build())

    from .coercer import heal_value, synthesize_default
    from .schema import compile_schema

    node = compile_schema(schema)
    root_hint = node.kind if node.kind in ("object", "array") else None
    found, value, flags = parse_raw_with_flags(raw, root_hint=root_hint, strict=strict)
    collector.add_parser_flags(flags, found_json=found)
    if not found:
        if fill_defaults:
            value = synthesize_default(node)
            collector.record("fallback_default", "$", "No JSON found; synthesized schema default.")
        else:
            value = {}
    healed = heal_value(
        value,
        node,
        coerce_types=coerce_types,
        fill_defaults=fill_defaults,
        strip_extra_fields=strip_extra_fields,
        normalize_keys=normalize_keys,
        return_instance=return_instance,
        strict=strict,
        report=collector,
    )
    return RepairResult(value=healed, report=collector.build())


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
