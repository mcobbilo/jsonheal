"""Scalar normalization, type coercion, exact schema matching, and default synthesis."""

from __future__ import annotations

import copy
import enum
import math
from typing import Any

from .diagnostics import _ReportCollector
from .errors import RepairError
from .schema import SchemaNode
from .tokens import _format_huge_int, _parse_huge_int

_SENTINEL = object()

_TRUE_STRINGS = frozenset({"true", "yes", "y", "1", "on"})
_FALSE_STRINGS = frozenset({"false", "no", "n", "0", "off"})
_CURRENCY_AND_UNDERSCORE = str.maketrans("", "", "$€£¥₹_")

_SCALAR_FIRST_PRIORITY: dict[str, int] = {
    "boolean": 0,
    "integer": 1,
    "number": 2,
    "literal": 3,
    "string": 4,
    "object": 5,
    "array": 6,
    "any": 7,
    "null": 8,
}


def _safe_repr(value: Any, limit: int = 80) -> str:
    """Format value safely for error messages, bypassing 4300-digit int str limits."""
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > 13000:
        s = _format_huge_int(value)
    else:
        try:
            s = repr(value)
        except Exception:
            return f"<{type(value).__name__}>"
    return s if len(s) <= limit else s[:limit] + "..."


def _canonical_key(key: str) -> str:
    return key.replace("_", "").replace("-", "").lower()


def _wrapper_key(key: str) -> str:
    return key.replace("_", "").replace("-", "").replace(" ", "").lower()


def _clean_numeric_string(raw: str) -> str | None:
    s = raw.strip()
    if not s:
        return None
    neg_paren = False
    if len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        neg_paren = True
        s = s[1:-1].strip()
    if s.endswith("%"):
        s = s[:-1].strip()
    s = s.translate(_CURRENCY_AND_UNDERSCORE).strip()
    if not s:
        return None
    if neg_paren:
        if s[0] == "+":
            s = "-" + s[1:].lstrip()
        elif s[0] != "-":
            s = "-" + s

    if "." in s and "," in s:
        if s.rfind(",") > s.rfind("."):
            # Unambiguous European decimal format (e.g. "1.234,56" -> "1234.56")
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        sign = ""
        rest = s
        if rest[0] in ("+", "-"):
            sign = rest[0]
            rest = rest[1:]
        exp_idx = rest.find("e")
        if exp_idx == -1:
            exp_idx = rest.find("E")
        mantissa = rest if exp_idx == -1 else rest[:exp_idx]
        exp_tail = "" if exp_idx == -1 else rest[exp_idx:]
        parts = mantissa.split(",")
        if len(parts) == 2:
            left, right = parts
            if (
                1 <= len(left) <= 3
                and left != "0"
                and len(right) == 3
                and left.isdigit()
                and right.isdigit()
            ):
                mantissa = left + right
            else:
                mantissa = left + "." + right
        elif (
            len(parts) > 2
            and 1 <= len(parts[0]) <= 3
            and parts[0].isdigit()
            and all(len(p) == 3 and p.isdigit() for p in parts[1:])
        ):
            mantissa = "".join(parts)
        else:
            return None
        s = sign + mantissa + exp_tail

    return s if s else None


def _normalize_json_compatible(val: Any) -> Any:
    """Convert Python-only or non-finite default objects into RFC 8259 JSON values."""
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    if isinstance(val, enum.Enum):
        return _normalize_json_compatible(val.value)
    if isinstance(val, (set, frozenset)):
        items = [_normalize_json_compatible(x) for x in val]
        try:
            return sorted(items)
        except TypeError:
            return items
    if isinstance(val, (list, tuple)):
        return [_normalize_json_compatible(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _normalize_json_compatible(v) for k, v in val.items()}
    return val


def synthesize_default(
    node: SchemaNode,
    _seen: set[int] | None = None,
    *,
    factory_memo: dict[int, Any] | None = None,
) -> Any:
    """Synthesize a deterministic, JSON-compatible default or zero-value for a SchemaNode."""
    if node.default_factory is not None:
        if factory_memo is not None:
            nid = id(node)
            if nid not in factory_memo:
                factory_memo[nid] = _normalize_json_compatible(node.default_factory())
            return copy.deepcopy(factory_memo[nid])
        return _normalize_json_compatible(node.default_factory())
    if node.has_default:
        return _normalize_json_compatible(copy.deepcopy(node.default_value))
    if node.nullable:
        return None

    seen = set() if _seen is None else _seen
    node_id = id(node)
    if node_id in seen:
        if node.kind == "object":
            return {}
        if node.kind == "array":
            return []
        return None

    seen.add(node_id)
    try:
        kind = node.kind
        if kind == "string":
            return ""
        if kind == "integer":
            return 0
        if kind == "number":
            return 0.0
        if kind == "boolean":
            return False
        if kind == "null":
            return None
        if kind == "array":
            return []
        if kind == "literal":
            return (
                _normalize_json_compatible(copy.deepcopy(node.literal_values[0]))
                if node.literal_values
                else None
            )
        if kind == "union":
            return (
                synthesize_default(node.variants[0], seen, factory_memo=factory_memo)
                if node.variants
                else None
            )
        if kind == "object":
            out: dict[str, Any] = {}
            for prop_name, prop_node in node.properties.items():
                if prop_name in node.required or (
                    prop_node.has_default or prop_node.default_factory is not None
                ):
                    out[prop_name] = synthesize_default(
                        prop_node, seen, factory_memo=factory_memo
                    )
            return out
        return {}
    finally:
        seen.discard(node_id)


def _exact_literal_match(value: Any, literal_values: tuple[Any, ...]) -> tuple[bool, Any]:
    if isinstance(value, enum.Enum):
        value = value.value
    for cand in literal_values:
        if type(value) is bool or type(cand) is bool:
            if type(value) is bool and type(cand) is bool and value is cand:
                return True, cand
        elif value == cand:
            return True, cand
    return False, value


def _matches_exactly(
    value: Any,
    node: SchemaNode,
    _depth: int = 0,
    _union_seen: frozenset[int] = frozenset(),
) -> bool:
    if _depth > 32:
        return True
    kind = node.kind
    if value is None:
        return kind == "null" or node.nullable
    if kind == "any":
        return True
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "string":
        return isinstance(value, str)
    if kind == "array":
        if not isinstance(value, list):
            return False
        prefix = node.prefix_items
        plen = len(prefix)
        if plen:
            limit = len(value) if len(value) < plen else plen
            for i in range(limit):
                if not _matches_exactly(value[i], prefix[i], _depth + 1):
                    return False
        if node.items is not None:
            for i in range(plen, len(value)):
                if not _matches_exactly(value[i], node.items, _depth + 1):
                    return False
        return True
    if kind == "object":
        if not isinstance(value, dict):
            return False
        for rk in node.required:
            if rk not in value:
                return False
        props = node.properties
        addl = node.additional_properties
        if props or addl is not None:
            deferred: list[tuple[Any, SchemaNode]] | None = None
            for k, v in value.items():
                pnode = props.get(k)
                if pnode is None:
                    if addl is None:
                        if props:
                            return False
                        continue
                    pnode = addl
                if isinstance(v, (dict, list)):
                    if deferred is None:
                        deferred = [(v, pnode)]
                    else:
                        deferred.append((v, pnode))
                elif not _matches_exactly(v, pnode, _depth + 1):
                    return False
            if deferred is not None:
                for dv, dpnode in deferred:
                    if not _matches_exactly(dv, dpnode, _depth + 1):
                        return False
        return True
    if kind == "literal":
        matched, _ = _exact_literal_match(value, node.literal_values)
        return matched
    if kind == "union":
        nid = id(node)
        if nid in _union_seen:
            return False
        next_seen = _union_seen | {nid}
        return any(_matches_exactly(value, v, _depth + 1, next_seen) for v in node.variants)
    return False


def _fallback_on_unparseable(
    value: Any,
    node: SchemaNode,
    *,
    fill_defaults: bool,
    strict: bool = False,
    factory_memo: dict[int, Any] | None = None,
    report: _ReportCollector | None = None,
    path: str = "$",
) -> Any:
    if strict:
        raise RepairError(
            f"Cannot coerce value {_safe_repr(value)} to schema kind {node.kind!r}."
        )
    if node.nullable:
        if report is not None:
            report.record(
                "fallback_default", path, f"Replaced unparseable {node.kind} with null."
            )
        return None
    if node.default_factory is not None:
        if report is not None:
            report.record(
                "fallback_default", path, f"Replaced unparseable {node.kind} with default."
            )
        return synthesize_default(node, factory_memo=factory_memo)
    if node.has_default:
        if report is not None:
            report.record(
                "fallback_default", path, f"Replaced unparseable {node.kind} with default."
            )
        return _normalize_json_compatible(copy.deepcopy(node.default_value))
    if fill_defaults:
        if report is not None:
            report.record(
                "fallback_default", path, f"Replaced unparseable {node.kind} with default."
            )
        return synthesize_default(node, factory_memo=factory_memo)
    return value


def _try_coerce_integer(value: Any) -> int | object:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return _SENTINEL
        return int(value) if value.is_integer() else _SENTINEL
    if isinstance(value, str):
        cleaned = _clean_numeric_string(value)
        if cleaned is None:
            return _SENTINEL
        try:
            return int(cleaned)
        except ValueError:
            neg = cleaned[0] == "-"
            digits = cleaned[1:] if cleaned[0] in ("+", "-") else cleaned
            if len(digits) > 4000 and digits.isascii() and digits.isdigit():
                parsed = _parse_huge_int(digits, neg=neg)
                return parsed if isinstance(parsed, int) else _SENTINEL
            try:
                fval = float(cleaned)
            except (ValueError, OverflowError):
                return _SENTINEL
            if math.isnan(fval) or math.isinf(fval) or not fval.is_integer():
                return _SENTINEL
            return int(fval)
    return _SENTINEL


def _try_coerce_number(value: Any) -> int | float | object:
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, int):
        try:
            fval = float(value)
        except OverflowError:
            return value
        if math.isnan(fval) or math.isinf(fval) or int(fval) != value:
            return value
        return fval
    if isinstance(value, float):
        return _SENTINEL if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, str):
        cleaned = _clean_numeric_string(value)
        if cleaned is None:
            return _SENTINEL
        try:
            fval = float(cleaned)
        except ValueError:
            return _SENTINEL
        return _SENTINEL if (math.isnan(fval) or math.isinf(fval)) else fval
    return _SENTINEL


def _try_coerce_boolean(value: Any) -> bool | object:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value == 1:
            return True
        if value == 0:
            return False
        return _SENTINEL
    if isinstance(value, float):
        if value == 1.0:
            return True
        if value == 0.0:
            return False
        return _SENTINEL
    if isinstance(value, str):
        low = value.strip().lower()
        if low in _TRUE_STRINGS:
            return True
        if low in _FALSE_STRINGS:
            return False
    return _SENTINEL


def _try_coerce_literal(value: Any, node: SchemaNode) -> tuple[bool, Any]:
    if isinstance(value, enum.Enum):
        value = value.value
    matched, exact = _exact_literal_match(value, node.literal_values)
    if matched:
        return True, exact
    if isinstance(value, str):
        stripped = value.strip()
        low = stripped.lower()
        for cand in node.literal_values:
            if isinstance(cand, str) and cand.lower() == low:
                return True, cand
            if isinstance(cand, int) and not isinstance(cand, bool):
                try:
                    if int(stripped) == cand:
                        return True, cand
                except ValueError:
                    pass
        if isinstance(node.target_cls, type) and issubclass(node.target_cls, enum.Enum):
            for member in node.target_cls:
                if member.name.lower() == low:
                    return True, member.value
        if node.literal_enum_map is not None:
            for val_key, member in node.literal_enum_map.items():
                if member.name.lower() == low:
                    return True, val_key
    return False, value


def _can_coerce_cleanly(value: Any, node: SchemaNode, _depth: int = 0) -> bool:
    if _depth > 16:
        return True
    if value is None:
        return node.kind == "null" or node.nullable
    kind = node.kind
    if kind == "any":
        return True
    if kind == "null":
        return False
    if kind == "integer":
        return _try_coerce_integer(value) is not _SENTINEL
    if kind == "number":
        return _try_coerce_number(value) is not _SENTINEL
    if kind == "boolean":
        return _try_coerce_boolean(value) is not _SENTINEL
    if kind == "literal":
        return _try_coerce_literal(value, node)[0]
    if kind == "string":
        return isinstance(value, (str, int, float, bool))
    if kind == "object":
        return isinstance(value, dict) or (
            isinstance(value, str) and value.lstrip().startswith("{")
        )
    if kind == "array":
        return isinstance(value, list) or (
            isinstance(value, str) and value.lstrip().startswith("[")
        )
    if kind == "union":
        return any(_can_coerce_cleanly(value, v, _depth + 1) for v in node.variants)
    return False


def _scalar_fits_element(
    value: Any,
    elem_node: SchemaNode,
    seen_unions: frozenset[int],
) -> bool:
    if value is None:
        return elem_node.kind == "null" or elem_node.nullable
    kind = elem_node.kind
    if kind == "any":
        return True
    if kind in ("boolean", "integer", "number", "literal", "string"):
        return _matches_exactly(value, elem_node) or _can_coerce_cleanly(value, elem_node)
    if kind == "object":
        return isinstance(value, str) and value.lstrip().startswith("{")
    if kind == "array":
        return isinstance(value, str) and value.lstrip().startswith("[")
    if kind == "union":
        nid = id(elem_node)
        if nid in seen_unions:
            return False
        next_seen = seen_unions | {nid}
        return any(_scalar_fits_element(value, sub, next_seen) for sub in elem_node.variants)
    return False


def _can_wrap_scalar_into_array(
    value: Any,
    arr_node: SchemaNode,
    enclosing_union_id: int,
) -> bool:
    """Return True only if scalar value can fit arr_node's element without cyclic wrapping."""
    if value is None or isinstance(value, (list, dict)):
        return False
    elem_node = arr_node.prefix_items[0] if arr_node.prefix_items else arr_node.items
    if elem_node is None:
        return True
    return _scalar_fits_element(value, elem_node, frozenset({enclosing_union_id}))


def _heal_scalar(
    value: Any,
    node: SchemaNode,
    *,
    coerce_types: bool,
    fill_defaults: bool,
    strict: bool = False,
    factory_memo: dict[int, Any] | None = None,
    report: _ReportCollector | None = None,
    path: str = "$",
) -> Any:
    kind = node.kind
    if kind == "any":
        return value
    if kind == "null":
        if value is None:
            return None
        if strict:
            raise RepairError(f"Expected null, got {_safe_repr(value)}.")
        if coerce_types:
            if report is not None:
                report.record("coerced_type", path, f"{type(value).__name__} -> null")
            return None
        return value
    if value is None:
        if node.nullable:
            return None
        if strict and not node.has_default and node.default_factory is None:
            raise RepairError(f"Null value for non-nullable {kind!r} field.")
        if fill_defaults:
            if report is not None:
                report.record("fallback_default", path, f"Replaced null {kind} with default.")
            return synthesize_default(node, factory_memo=factory_memo)
        return None
    if kind == "literal":
        if not coerce_types:
            raw_lit = value.value if isinstance(value, enum.Enum) else value
            if strict and not _exact_literal_match(raw_lit, node.literal_values)[0]:
                raise RepairError(
                    f"Value {_safe_repr(value)} not in allowed literals {node.literal_values!r}."
                )
            return raw_lit
        matched, coerced = _try_coerce_literal(value, node)
        if matched:
            if report is not None and (type(coerced) is not type(value) or coerced != value):
                report.record("coerced_type", path, "Normalized literal/enum value.")
            return coerced
        return _fallback_on_unparseable(
            value,
            node,
            fill_defaults=fill_defaults,
            strict=strict,
            factory_memo=factory_memo,
            report=report,
            path=path,
        )
    if not coerce_types:
        if strict and not _matches_exactly(value, node):
            raise RepairError(
                f"Value {_safe_repr(value)} does not match {kind!r} in strict mode."
            )
        return value
    if kind == "integer":
        res = _try_coerce_integer(value)
        if res is not _SENTINEL:
            if report is not None and type(res) is not type(value):
                report.record("coerced_type", path, f"{type(value).__name__} -> int")
            return res
        if isinstance(value, float) and not strict:
            return value
        return _fallback_on_unparseable(
            value,
            node,
            fill_defaults=fill_defaults,
            strict=strict,
            factory_memo=factory_memo,
            report=report,
            path=path,
        )
    if kind == "number":
        res = _try_coerce_number(value)
        if res is not _SENTINEL:
            if report is not None and type(value) not in (int, float):
                report.record("coerced_type", path, f"{type(value).__name__} -> float")
            return res
        return _fallback_on_unparseable(
            value,
            node,
            fill_defaults=fill_defaults,
            strict=strict,
            factory_memo=factory_memo,
            report=report,
            path=path,
        )
    if kind == "boolean":
        res = _try_coerce_boolean(value)
        if res is not _SENTINEL:
            if report is not None and type(res) is not type(value):
                report.record("coerced_type", path, f"{type(value).__name__} -> bool")
            return res
        return _fallback_on_unparseable(
            value,
            node,
            fill_defaults=fill_defaults,
            strict=strict,
            factory_memo=factory_memo,
            report=report,
            path=path,
        )
    if kind == "string":
        if isinstance(value, str):
            return value
        if isinstance(value, bool):
            if report is not None:
                report.record("coerced_type", path, "bool -> str")
            return "true" if value else "false"
        if isinstance(value, int):
            if report is not None:
                report.record("coerced_type", path, "int -> str")
            return _format_huge_int(value) if value.bit_length() > 13000 else str(value)
        if isinstance(value, float):
            if report is not None:
                report.record("coerced_type", path, "float -> str")
            return str(value)
        if strict:
            raise RepairError(f"Cannot coerce {type(value).__name__} to string in strict mode.")
        return value
    return value
