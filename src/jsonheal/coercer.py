"""Schema-guided key normalization, type coercion, default synthesis, and hydration."""

from __future__ import annotations

import copy
import dataclasses
import enum
import math
from typing import Any

from .errors import RepairError
from .parser import _format_huge_int, _parse_huge_int, parse_raw
from .schema import SchemaNode

_SENTINEL = object()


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

_ITERATIVE_DEPTH_LIMIT = 140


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
) -> Any:
    if strict:
        raise RepairError(
            f"Cannot coerce value {_safe_repr(value)} to schema kind {node.kind!r}."
        )
    if node.nullable:
        return None
    if node.default_factory is not None:
        return synthesize_default(node, factory_memo=factory_memo)
    if node.has_default:
        return _normalize_json_compatible(copy.deepcopy(node.default_value))
    if fill_defaults:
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


def _build_key_alias_map(properties: dict[str, SchemaNode]) -> dict[str, str]:
    """Map canonical keys to unique property names; drop ambiguous collisions."""
    canon_to_props: dict[str, list[str]] = {}
    for prop in properties:
        canon = _canonical_key(prop)
        canon_to_props.setdefault(canon, []).append(prop)
    return {
        canon: names[0]
        for canon, names in canon_to_props.items()
        if len(names) == 1
    }


def _get_key_alias_map(node: SchemaNode) -> dict[str, str]:
    alias_map = node.key_alias_map
    if alias_map is None:
        alias_map = _build_key_alias_map(node.properties)
        if node.extra_key_aliases:
            for canon, target_prop in node.extra_key_aliases.items():
                if canon not in alias_map and target_prop in node.properties:
                    alias_map[canon] = target_prop
        node.key_alias_map = alias_map
    return alias_map


def _prepare_object_dict(
    value: Any,
    node: SchemaNode,
    *,
    coerce_types: bool,
    normalize_keys: bool,
    strip_extra_fields: bool,
) -> Any:
    if isinstance(value, str) and coerce_types and value.lstrip().startswith("{"):
        found, unwrapped = parse_raw(value, root_hint="object")
        if found and isinstance(unwrapped, dict):
            value = unwrapped

    if not isinstance(value, dict):
        return value

    working: dict[str, Any] = (
        dict(dict.items(value)) if type(value) is not dict else dict(value)
    )
    alias_map: dict[str, str] | None = (
        _get_key_alias_map(node) if normalize_keys and node.properties else None
    )

    # Conservative single-key schema-name wrapper unwrapping (e.g. {"TradeAlert": {...}}).
    if node.properties and node.schema_name and len(working) == 1:
        ((only_key, only_val),) = working.items()
        if (
            isinstance(only_key, str)
            and isinstance(only_val, dict)
            and only_key not in node.properties
            and (alias_map is None or _canonical_key(only_key) not in alias_map)
        ):
            if normalize_keys:
                target_wrap = _wrapper_key(node.schema_name)
                key_matches = bool(target_wrap) and _wrapper_key(only_key) == target_wrap
            else:
                key_matches = only_key == node.schema_name
            if key_matches and (
                not only_val
                or any(
                    ik in node.properties
                    or (
                        alias_map is not None
                        and isinstance(ik, str)
                        and _canonical_key(ik) in alias_map
                    )
                    for ik in only_val
                )
            ):
                working = (
                    dict(dict.items(only_val)) if type(only_val) is not dict else dict(only_val)
                )

    if alias_map is not None:
        remapped: dict[str, Any] = {}
        for k, v in working.items():
            if k in node.properties:
                remapped[k] = v
                continue
            target = alias_map.get(_canonical_key(k))
            if target is not None and target not in working and target not in remapped:
                remapped[target] = v
            else:
                remapped[k] = v
        working = remapped

    if (strip_extra_fields or node.forbid_extra) and node.properties:
        working = {k: v for k, v in working.items() if k in node.properties}

    return working


def _score_object_variant(
    raw_dict: dict[str, Any],
    variant: SchemaNode,
    *,
    coerce_types: bool,
    normalize_keys: bool,
) -> tuple[int, int, int, int, int]:
    """Score an object union variant by discriminator literals, normalized keys, and types."""
    norm_d = _prepare_object_dict(
        raw_dict,
        variant,
        coerce_types=False,
        normalize_keys=normalize_keys,
        strip_extra_fields=False,
    )
    if not isinstance(norm_d, dict):
        return (0, -999, 0, 0, -999)

    lit_matches = 0
    lit_mismatches = 0
    prop_hits = 0
    type_ok = 0

    for k, v in norm_d.items():
        pnode = variant.properties.get(k)
        if pnode is None:
            continue
        prop_hits += 1
        if pnode.kind == "literal":
            ok_lit = _exact_literal_match(v, pnode.literal_values)[0] or (
                coerce_types and _try_coerce_literal(v, pnode)[0]
            )
            if ok_lit:
                lit_matches += 1
                type_ok += 1
            else:
                lit_mismatches += 1
        elif isinstance(v, (dict, list)):
            if _can_coerce_cleanly(v, pnode):
                type_ok += 1
        elif _matches_exactly(v, pnode) or (coerce_types and _can_coerce_cleanly(v, pnode)):
            type_ok += 1

    missing_req = sum(1 for rk in variant.required if rk not in norm_d)
    return (lit_matches, -lit_mismatches, prop_hits, type_ok, -missing_req)


def _score_array_variant(items: list[Any], variant: SchemaNode) -> tuple[int, int]:
    exact_c = 0
    coercible_c = 0
    prefix = variant.prefix_items
    for idx, el in enumerate(items):
        inode = prefix[idx] if idx < len(prefix) else variant.items
        if inode is None or _matches_exactly(el, inode):
            exact_c += 1
            coercible_c += 1
        elif _can_coerce_cleanly(el, inode):
            coercible_c += 1
    return (exact_c, coercible_c)


def _inject_object_defaults(
    out: dict[str, Any],
    node: SchemaNode,
    *,
    fill_defaults: bool,
    strict: bool = False,
    factory_memo: dict[int, Any] | None = None,
) -> None:
    """Populate missing required/default fields in deterministic declaration order."""
    if strict:
        for prop_key, prop_node in node.properties.items():
            if prop_key not in node.required:
                continue
            missing = prop_key not in out or (out[prop_key] is None and not prop_node.nullable)
            if (
                missing
                and not prop_node.has_default
                and prop_node.default_factory is None
                and not prop_node.nullable
            ):
                raise RepairError(f"Missing required field {prop_key!r} in strict mode.")
    if not fill_defaults:
        return
    for prop_key, prop_node in node.properties.items():
        is_req = prop_key in node.required
        has_def = prop_node.has_default or prop_node.default_factory is not None
        if not (is_req or has_def):
            continue
        if prop_key not in out or (out[prop_key] is None and not prop_node.nullable):
            out[prop_key] = synthesize_default(prop_node, factory_memo=factory_memo)


def _heal_scalar(
    value: Any,
    node: SchemaNode,
    *,
    coerce_types: bool,
    fill_defaults: bool,
    strict: bool = False,
    factory_memo: dict[int, Any] | None = None,
) -> Any:
    kind = node.kind
    if kind == "any":
        return value
    if kind == "null":
        if value is None:
            return None
        if strict:
            raise RepairError(f"Expected null, got {_safe_repr(value)}.")
        return None if coerce_types else value
    if value is None:
        if node.nullable:
            return None
        if strict and not node.has_default and node.default_factory is None:
            raise RepairError(f"Null value for non-nullable {kind!r} field.")
        return synthesize_default(node, factory_memo=factory_memo) if fill_defaults else None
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
            return coerced
        return _fallback_on_unparseable(
            value,
            node,
            fill_defaults=fill_defaults,
            strict=strict,
            factory_memo=factory_memo,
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
            return res
        if isinstance(value, float) and not strict:
            return value
        return _fallback_on_unparseable(
            value,
            node,
            fill_defaults=fill_defaults,
            strict=strict,
            factory_memo=factory_memo,
        )
    if kind == "number":
        res = _try_coerce_number(value)
        if res is not _SENTINEL:
            return res
        return _fallback_on_unparseable(
            value,
            node,
            fill_defaults=fill_defaults,
            strict=strict,
            factory_memo=factory_memo,
        )
    if kind == "boolean":
        res = _try_coerce_boolean(value)
        if res is not _SENTINEL:
            return res
        return _fallback_on_unparseable(
            value,
            node,
            fill_defaults=fill_defaults,
            strict=strict,
            factory_memo=factory_memo,
        )
    if kind == "string":
        if isinstance(value, str):
            return value
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, int):
            return _format_huge_int(value) if value.bit_length() > 13000 else str(value)
        if isinstance(value, float):
            return str(value)
        if strict:
            raise RepairError(f"Cannot coerce {type(value).__name__} to string in strict mode.")
        return value
    return value


def _heal_iterative(
    root_val: Any,
    root_node: SchemaNode,
    *,
    coerce_types: bool,
    fill_defaults: bool,
    strip_extra_fields: bool,
    normalize_keys: bool,
    strict: bool = False,
    factory_memo: dict[int, Any] | None = None,
) -> Any:
    """Explicit-stack iterative schema healer for arbitrarily deep recursive schemas."""
    holder: list[Any] = [None]
    work: list[tuple[bool, Any, SchemaNode, Any, Any]] = [
        (False, root_val, root_node, holder, 0)
    ]

    while work:
        is_post, val, node, parent, key = work.pop()
        if is_post:
            _inject_object_defaults(
                val,
                node,
                fill_defaults=fill_defaults,
                strict=strict,
                factory_memo=factory_memo,
            )
            continue

        kind = node.kind
        if kind == "union":
            if val is None:
                if node.nullable:
                    parent[key] = None
                elif strict:
                    raise RepairError("Null value for non-nullable union in strict mode.")
                else:
                    parent[key] = (
                        synthesize_default(node, factory_memo=factory_memo)
                        if fill_defaults
                        else None
                    )
                continue
            exact_matches = [v for v in node.variants if _matches_exactly(val, v)]
            if exact_matches:
                chosen = exact_matches[0]
                if isinstance(val, dict) and len(exact_matches) > 1:
                    chosen = max(
                        exact_matches,
                        key=lambda v: _score_object_variant(
                            val, v, coerce_types=coerce_types, normalize_keys=normalize_keys
                        ),
                    )
                if chosen is node:
                    parent[key] = val
                else:
                    work.append((False, val, chosen, parent, key))
                continue
            if not coerce_types:
                if strict:
                    raise RepairError(
                        f"Value {_safe_repr(val)} matches no union variant in strict mode."
                    )
                parent[key] = val
                continue

            dict_cand: dict[str, Any] | None = val if isinstance(val, dict) else None
            if dict_cand is None and isinstance(val, str) and val.lstrip().startswith("{"):
                f_obj, u_obj = parse_raw(val, root_hint="object")
                if f_obj and isinstance(u_obj, dict):
                    dict_cand = u_obj
            if dict_cand is not None:
                obj_vars = [v for v in node.variants if v.kind == "object"]
                if obj_vars:
                    best_obj = max(
                        obj_vars,
                        key=lambda v: _score_object_variant(
                            dict_cand, v, coerce_types=True, normalize_keys=normalize_keys
                        ),
                    )
                    work.append((False, dict_cand, best_obj, parent, key))
                    continue

            list_cand: list[Any] | None = val if isinstance(val, list) else None
            if list_cand is None and isinstance(val, str) and val.lstrip().startswith("["):
                f_arr, u_arr = parse_raw(val, root_hint="array")
                if f_arr and isinstance(u_arr, list):
                    list_cand = u_arr
            if list_cand is not None:
                arr_vars = [v for v in node.variants if v.kind == "array"]
                if arr_vars:
                    best_arr = max(
                        arr_vars, key=lambda av: _score_array_variant(list_cand, av)
                    )
                    work.append((False, list_cand, best_arr, parent, key))
                    continue

            ordered = sorted(node.variants, key=lambda v: _SCALAR_FIRST_PRIORITY.get(v.kind, 9))
            matched_var: SchemaNode | None = None
            coerced_val: Any = val
            union_id = id(node)
            for variant in ordered:
                if variant.kind == "object" or variant is node:
                    continue
                if variant.kind == "array":
                    if _can_wrap_scalar_into_array(val, variant, union_id):
                        matched_var = variant
                        break
                else:
                    cand = _heal_scalar(
                        val,
                        variant,
                        coerce_types=True,
                        fill_defaults=False,
                        strict=False,
                        factory_memo=factory_memo,
                    )
                    if _matches_exactly(cand, variant):
                        coerced_val = cand
                        matched_var = variant
                        break
            if matched_var is not None:
                if matched_var.kind == "array":
                    work.append((False, val, matched_var, parent, key))
                else:
                    parent[key] = coerced_val
            elif strict:
                raise RepairError(
                    f"Value {_safe_repr(val)} matches no union variant in strict mode."
                )
            elif fill_defaults:
                parent[key] = synthesize_default(node, factory_memo=factory_memo)
            else:
                parent[key] = val
            continue

        if kind == "object":
            prepped = _prepare_object_dict(
                val,
                node,
                coerce_types=coerce_types,
                normalize_keys=normalize_keys,
                strip_extra_fields=strip_extra_fields,
            )
            if not isinstance(prepped, dict):
                if prepped is None:
                    if node.nullable:
                        parent[key] = None
                    elif strict:
                        raise RepairError("Null value for non-nullable object in strict mode.")
                    else:
                        parent[key] = (
                            synthesize_default(node, factory_memo=factory_memo)
                            if fill_defaults
                            else None
                        )
                elif strict:
                    raise RepairError(f"Expected object, got {type(prepped).__name__}.")
                else:
                    parent[key] = prepped
                continue

            out_obj: dict[str, Any] = {}
            parent[key] = out_obj
            work.append((True, out_obj, node, None, None))
            items_rev = list(prepped.items())
            items_rev.reverse()
            for k, v in items_rev:
                prop_node = node.properties.get(k) or node.additional_properties
                if prop_node is not None:
                    out_obj[k] = None
                    work.append((False, v, prop_node, out_obj, k))
                else:
                    out_obj[k] = v
            continue

        if kind == "array":
            arr_val = val
            if isinstance(arr_val, str) and coerce_types:
                if arr_val.lstrip().startswith("["):
                    found, unwrapped = parse_raw(arr_val, root_hint="array")
                    arr_val = unwrapped if found and isinstance(unwrapped, list) else [arr_val]
                else:
                    arr_val = [arr_val]
            elif not isinstance(arr_val, list):
                if arr_val is None:
                    if node.nullable:
                        parent[key] = None
                    elif strict:
                        raise RepairError("Null value for non-nullable array in strict mode.")
                    else:
                        parent[key] = (
                            synthesize_default(node, factory_memo=factory_memo)
                            if fill_defaults
                            else None
                        )
                    continue
                if coerce_types:
                    arr_val = [arr_val]
                elif strict:
                    raise RepairError(f"Expected array, got {type(arr_val).__name__}.")
                else:
                    parent[key] = arr_val
                    continue

            out_arr: list[Any] = list(arr_val)
            parent[key] = out_arr
            prefix = node.prefix_items
            for idx in range(len(out_arr) - 1, -1, -1):
                item_node = prefix[idx] if idx < len(prefix) else node.items
                if item_node is not None:
                    work.append((False, out_arr[idx], item_node, out_arr, idx))
            continue

        parent[key] = _heal_scalar(
            val,
            node,
            coerce_types=coerce_types,
            fill_defaults=fill_defaults,
            strict=strict,
            factory_memo=factory_memo,
        )

    return holder[0]


def _heal_object(
    value: Any,
    node: SchemaNode,
    *,
    coerce_types: bool,
    fill_defaults: bool,
    strip_extra_fields: bool,
    normalize_keys: bool,
    strict: bool,
    depth: int,
    memo: dict[tuple[int, int], Any] | None,
    factory_memo: dict[int, Any] | None,
    wrap_shared: Any | None,
) -> Any:
    working = _prepare_object_dict(
        value,
        node,
        coerce_types=coerce_types,
        normalize_keys=normalize_keys,
        strip_extra_fields=strip_extra_fields,
    )
    if not isinstance(working, dict):
        if working is None:
            if node.nullable:
                return None
            if strict:
                raise RepairError("Null value for non-nullable object in strict mode.")
            return synthesize_default(node, factory_memo=factory_memo) if fill_defaults else None
        if strict:
            raise RepairError(f"Expected object, got {type(working).__name__}.")
        return working

    out: dict[str, Any] = {}
    for k, v in working.items():
        prop_node = node.properties.get(k) or node.additional_properties
        if prop_node is not None:
            out[k] = _heal_recursive(
                v,
                prop_node,
                coerce_types=coerce_types,
                fill_defaults=fill_defaults,
                strip_extra_fields=strip_extra_fields,
                normalize_keys=normalize_keys,
                strict=strict,
                depth=depth + 1,
                memo=memo,
                factory_memo=factory_memo,
                wrap_shared=wrap_shared,
            )
        else:
            out[k] = v

    _inject_object_defaults(
        out,
        node,
        fill_defaults=fill_defaults,
        strict=strict,
        factory_memo=factory_memo,
    )
    return wrap_shared(out, 0) if wrap_shared is not None else out


def _heal_array(
    value: Any,
    node: SchemaNode,
    *,
    coerce_types: bool,
    fill_defaults: bool,
    strip_extra_fields: bool,
    normalize_keys: bool,
    strict: bool,
    depth: int,
    memo: dict[tuple[int, int], Any] | None,
    factory_memo: dict[int, Any] | None,
    wrap_shared: Any | None,
) -> Any:
    if isinstance(value, str) and coerce_types:
        if value.lstrip().startswith("["):
            found, unwrapped = parse_raw(value, root_hint="array")
            value = unwrapped if found and isinstance(unwrapped, list) else [value]
        else:
            value = [value]
    elif not isinstance(value, list):
        if value is None:
            if node.nullable:
                return None
            if strict:
                raise RepairError("Null value for non-nullable array in strict mode.")
            return synthesize_default(node, factory_memo=factory_memo) if fill_defaults else None
        if coerce_types:
            value = [value]
        else:
            if strict:
                raise RepairError(f"Expected array, got {type(value).__name__}.")
            return value

    out: list[Any] = []
    prefix = node.prefix_items
    spine_id = getattr(value, "_src_id", 0) if memo is not None else 0
    closed_n = getattr(value, "_closed_len", 0) if spine_id < 0 else 0
    if memo is not None and spine_id < 0 and closed_n > 0:
        skey = (spine_id, id(node))
        prev_prefix: list[Any] | None = memo.get(skey)
        if prev_prefix is None:
            prev_prefix = []
            memo[skey] = prev_prefix
        start_prev = len(prev_prefix)
        if start_prev > closed_n:
            del prev_prefix[closed_n:]
            start_prev = closed_n
        for j in range(start_prev, closed_n):
            raw_item = list.__getitem__(value, j)
            inode = prefix[j] if j < len(prefix) else node.items
            healed_item = (
                _heal_recursive(
                    raw_item,
                    inode,
                    coerce_types=coerce_types,
                    fill_defaults=fill_defaults,
                    strip_extra_fields=strip_extra_fields,
                    normalize_keys=normalize_keys,
                    strict=strict,
                    depth=depth + 1,
                    memo=memo,
                    factory_memo=factory_memo,
                    wrap_shared=wrap_shared,
                )
                if inode is not None
                else raw_item
            )
            prev_prefix.append(
                wrap_shared(healed_item, -1) if wrap_shared is not None else healed_item
            )
        out = prev_prefix.copy()
        for j in range(closed_n, len(value)):
            raw_item = list.__getitem__(value, j)
            inode = prefix[j] if j < len(prefix) else node.items
            out.append(
                _heal_recursive(
                    raw_item,
                    inode,
                    coerce_types=coerce_types,
                    fill_defaults=fill_defaults,
                    strip_extra_fields=strip_extra_fields,
                    normalize_keys=normalize_keys,
                    strict=strict,
                    depth=depth + 1,
                    memo=memo,
                    factory_memo=factory_memo,
                    wrap_shared=wrap_shared,
                )
                if inode is not None
                else raw_item
            )
        return wrap_shared(out, 0) if wrap_shared is not None else out

    iter_items = list.__iter__(value) if isinstance(value, list) else iter(value)
    for idx, item in enumerate(iter_items):
        item_node = prefix[idx] if idx < len(prefix) else node.items
        if item_node is not None:
            out.append(
                _heal_recursive(
                    item,
                    item_node,
                    coerce_types=coerce_types,
                    fill_defaults=fill_defaults,
                    strip_extra_fields=strip_extra_fields,
                    normalize_keys=normalize_keys,
                    strict=strict,
                    depth=depth + 1,
                    memo=memo,
                    factory_memo=factory_memo,
                    wrap_shared=wrap_shared,
                )
            )
        else:
            out.append(item)
    return wrap_shared(out, 0) if wrap_shared is not None else out


def _heal_union(
    value: Any,
    node: SchemaNode,
    *,
    coerce_types: bool,
    fill_defaults: bool,
    strip_extra_fields: bool,
    normalize_keys: bool,
    strict: bool,
    depth: int,
    memo: dict[tuple[int, int], Any] | None,
    factory_memo: dict[int, Any] | None,
    wrap_shared: Any | None,
) -> Any:
    if value is None:
        if node.nullable:
            return None
        if strict:
            raise RepairError("Null value for non-nullable union in strict mode.")
        if fill_defaults:
            return synthesize_default(node, factory_memo=factory_memo)
        return None

    exact_matches = [v for v in node.variants if _matches_exactly(value, v)]
    if exact_matches:
        chosen = exact_matches[0]
        if isinstance(value, dict) and len(exact_matches) > 1:
            chosen = max(
                exact_matches,
                key=lambda v: _score_object_variant(
                    value, v, coerce_types=coerce_types, normalize_keys=normalize_keys
                ),
            )
        if chosen is node:
            return value
        return _heal_recursive(
            value,
            chosen,
            coerce_types=coerce_types,
            fill_defaults=fill_defaults,
            strip_extra_fields=strip_extra_fields,
            normalize_keys=normalize_keys,
            strict=strict,
            depth=depth + 1,
            memo=memo,
            factory_memo=factory_memo,
            wrap_shared=wrap_shared,
        )

    if not coerce_types:
        if strict:
            raise RepairError(
                f"Value {_safe_repr(value)} matches no union variant in strict mode."
            )
        return value

    # Object or double-encoded JSON object against object variants
    dict_cand: dict[str, Any] | None = value if isinstance(value, dict) else None
    if dict_cand is None and isinstance(value, str) and value.lstrip().startswith("{"):
        f_obj, u_obj = parse_raw(value, root_hint="object")
        if f_obj and isinstance(u_obj, dict):
            dict_cand = u_obj
    if dict_cand is not None:
        obj_vars = [v for v in node.variants if v.kind == "object"]
        if obj_vars:
            best_obj = max(
                obj_vars,
                key=lambda v: _score_object_variant(
                    dict_cand, v, coerce_types=True, normalize_keys=normalize_keys
                ),
            )
            return _heal_object(
                dict_cand,
                best_obj,
                coerce_types=True,
                fill_defaults=fill_defaults,
                strip_extra_fields=strip_extra_fields,
                normalize_keys=normalize_keys,
                strict=strict,
                depth=depth + 1,
                memo=memo,
                factory_memo=factory_memo,
                wrap_shared=wrap_shared,
            )

    # Array or double-encoded JSON array against array variants
    list_cand: list[Any] | None = value if isinstance(value, list) else None
    if list_cand is None and isinstance(value, str) and value.lstrip().startswith("["):
        f_arr, u_arr = parse_raw(value, root_hint="array")
        if f_arr and isinstance(u_arr, list):
            list_cand = u_arr
    if list_cand is not None:
        arr_vars = [v for v in node.variants if v.kind == "array"]
        for arr_var in arr_vars:
            healed_arr = _heal_array(
                list_cand,
                arr_var,
                coerce_types=True,
                fill_defaults=False,
                strip_extra_fields=strip_extra_fields,
                normalize_keys=normalize_keys,
                strict=False,
                depth=depth + 1,
                memo=memo,
                factory_memo=factory_memo,
                wrap_shared=wrap_shared,
            )
            if _matches_exactly(healed_arr, arr_var):
                return (
                    _heal_array(
                        list_cand,
                        arr_var,
                        coerce_types=True,
                        fill_defaults=True,
                        strip_extra_fields=strip_extra_fields,
                        normalize_keys=normalize_keys,
                        strict=strict,
                        depth=depth + 1,
                        memo=memo,
                        factory_memo=factory_memo,
                        wrap_shared=wrap_shared,
                    )
                    if (fill_defaults or strict)
                    else healed_arr
                )
        if arr_vars:
            return _heal_array(
                list_cand,
                arr_vars[0],
                coerce_types=True,
                fill_defaults=fill_defaults,
                strip_extra_fields=strip_extra_fields,
                normalize_keys=normalize_keys,
                strict=strict,
                depth=depth + 1,
                memo=memo,
                factory_memo=factory_memo,
                wrap_shared=wrap_shared,
            )

    # Scalar inputs: try scalar variants before non-cyclic scalar-to-1-element-array wrapping
    ordered = sorted(node.variants, key=lambda v: _SCALAR_FIRST_PRIORITY.get(v.kind, 9))
    union_id = id(node)
    for variant in ordered:
        if variant is node:
            continue
        if variant.kind == "array" and not _can_wrap_scalar_into_array(value, variant, union_id):
            continue
        healed = _heal_recursive(
            value,
            variant,
            coerce_types=True,
            fill_defaults=False,
            strip_extra_fields=strip_extra_fields,
            normalize_keys=normalize_keys,
            strict=False,
            depth=depth + 1,
            memo=memo,
            factory_memo=factory_memo,
            wrap_shared=wrap_shared,
        )
        if _matches_exactly(healed, variant):
            if (fill_defaults or strict) and variant.kind == "object":
                return _heal_object(
                    healed,
                    variant,
                    coerce_types=True,
                    fill_defaults=fill_defaults,
                    strip_extra_fields=strip_extra_fields,
                    normalize_keys=normalize_keys,
                    strict=strict,
                    depth=depth + 1,
                    memo=memo,
                    factory_memo=factory_memo,
                    wrap_shared=wrap_shared,
                )
            return healed

    if strict:
        raise RepairError(f"Value {_safe_repr(value)} matches no union variant in strict mode.")
    if fill_defaults:
        return synthesize_default(node, factory_memo=factory_memo)
    return value


def _heal_recursive(
    value: Any,
    node: SchemaNode,
    *,
    coerce_types: bool,
    fill_defaults: bool,
    strip_extra_fields: bool,
    normalize_keys: bool,
    strict: bool = False,
    depth: int = 0,
    memo: dict[tuple[int, int], Any] | None = None,
    factory_memo: dict[int, Any] | None = None,
    wrap_shared: Any | None = None,
) -> Any:
    if depth >= _ITERATIVE_DEPTH_LIMIT:
        return _heal_iterative(
            value,
            node,
            coerce_types=coerce_types,
            fill_defaults=fill_defaults,
            strip_extra_fields=strip_extra_fields,
            normalize_keys=normalize_keys,
            strict=strict,
            factory_memo=factory_memo,
        )

    src_id = getattr(value, "_src_id", 0) if memo is not None else 0
    if src_id > 0 and memo is not None:
        mkey = (src_id, id(node))
        cached = memo.get(mkey, _SENTINEL)
        if cached is not _SENTINEL:
            return cached

    kind = node.kind
    if kind == "union":
        res = _heal_union(
            value,
            node,
            coerce_types=coerce_types,
            fill_defaults=fill_defaults,
            strip_extra_fields=strip_extra_fields,
            normalize_keys=normalize_keys,
            strict=strict,
            depth=depth,
            memo=memo,
            factory_memo=factory_memo,
            wrap_shared=wrap_shared,
        )
    elif kind == "object":
        res = _heal_object(
            value,
            node,
            coerce_types=coerce_types,
            fill_defaults=fill_defaults,
            strip_extra_fields=strip_extra_fields,
            normalize_keys=normalize_keys,
            strict=strict,
            depth=depth,
            memo=memo,
            factory_memo=factory_memo,
            wrap_shared=wrap_shared,
        )
    elif kind == "array":
        res = _heal_array(
            value,
            node,
            coerce_types=coerce_types,
            fill_defaults=fill_defaults,
            strip_extra_fields=strip_extra_fields,
            normalize_keys=normalize_keys,
            strict=strict,
            depth=depth,
            memo=memo,
            factory_memo=factory_memo,
            wrap_shared=wrap_shared,
        )
    else:
        res = _heal_scalar(
            value,
            node,
            coerce_types=coerce_types,
            fill_defaults=fill_defaults,
            strict=strict,
            factory_memo=factory_memo,
        )

    if src_id > 0 and memo is not None:
        wrapped = wrap_shared(res, src_id) if wrap_shared is not None else res
        memo[(src_id, id(node))] = wrapped
        return wrapped
    return res


def _choose_hydration_variant(value: Any, node: SchemaNode) -> SchemaNode | None:
    exact = [v for v in node.variants if _matches_exactly(value, v)]
    if exact:
        if isinstance(value, dict) and len(exact) > 1:
            return max(
                exact,
                key=lambda v: _score_object_variant(
                    value, v, coerce_types=True, normalize_keys=True
                ),
            )
        return exact[0]
    if isinstance(value, dict):
        obj_vars = [v for v in node.variants if v.kind == "object"]
        if obj_vars:
            return max(
                obj_vars,
                key=lambda v: _score_object_variant(
                    value, v, coerce_types=True, normalize_keys=True
                ),
            )
    if isinstance(value, list):
        arr_vars = [v for v in node.variants if v.kind == "array"]
        if arr_vars:
            return arr_vars[0]
    return None


def _hydrate_iterative(
    root_val: Any,
    root_node: SchemaNode,
    *,
    fill_defaults: bool = True,
    strict: bool = False,
) -> Any:
    """Explicit post-order stack hydrator for deeply nested dataclasses, enums, and containers."""
    holder: list[Any] = [None]
    work: list[tuple[bool, Any, SchemaNode, Any, Any]] = [
        (False, root_val, root_node, holder, 0)
    ]

    while work:
        is_post, val, node, parent, key = work.pop()
        if is_post:
            cls_post = node.target_cls
            if isinstance(cls_post, type) and dataclasses.is_dataclass(cls_post):
                try:
                    parent[key] = cls_post(**val)
                except Exception as exc:
                    raise RepairError(f"Cannot instantiate {cls_post.__name__}: {exc}") from exc
            elif node.kind == "array":
                if node.container_cls in (set, frozenset, tuple):
                    try:
                        parent[key] = node.container_cls(val)
                    except TypeError as exc:
                        if strict:
                            raise RepairError(
                                f"Cannot instantiate {node.container_cls.__name__}: {exc}"
                            ) from exc
                        parent[key] = val
                else:
                    parent[key] = val
            continue

        if val is None:
            parent[key] = None
            continue

        cls = node.target_cls
        if cls is not None and hasattr(cls, "model_validate") and callable(cls.model_validate):
            try:
                parent[key] = cls.model_validate(val)
            except Exception as exc:
                raise RepairError(f"Validation failed for {cls}: {exc}") from exc
            continue

        if isinstance(cls, type) and issubclass(cls, enum.Enum):
            if isinstance(val, cls):
                parent[key] = val
            else:
                try:
                    parent[key] = cls(val)
                except Exception as exc:
                    if strict or not fill_defaults:
                        raise RepairError(
                            f"Invalid value {val!r} for enum {cls.__name__}."
                        ) from exc
                    parent[key] = val
            continue

        if node.literal_enum_map is not None:
            if not isinstance(val, (dict, list, set)) and val in node.literal_enum_map:
                parent[key] = node.literal_enum_map[val]
            elif strict:
                raise RepairError(f"Invalid literal value {_safe_repr(val)}.")
            else:
                parent[key] = val
            continue

        if isinstance(cls, type) and dataclasses.is_dataclass(cls) and isinstance(val, dict):
            kw_holder: dict[str, Any] = {}
            work.append((True, kw_holder, node, parent, key))
            fields_rev = list(dataclasses.fields(cls))
            fields_rev.reverse()
            for f in fields_rev:
                if not f.init:
                    continue
                prop_node = node.properties.get(f.name)
                if f.name in val:
                    if prop_node is not None:
                        kw_holder[f.name] = None
                        work.append((False, val[f.name], prop_node, kw_holder, f.name))
                    else:
                        kw_holder[f.name] = val[f.name]
                elif (
                    fill_defaults
                    and not strict
                    and f.default is dataclasses.MISSING
                    and f.default_factory is dataclasses.MISSING
                ):
                    synth = synthesize_default(prop_node) if prop_node is not None else None
                    if prop_node is not None:
                        kw_holder[f.name] = None
                        work.append((False, synth, prop_node, kw_holder, f.name))
                    else:
                        kw_holder[f.name] = synth
            continue

        if node.kind == "array" and isinstance(val, list):
            arr_holder: list[Any] = list(val)
            work.append((True, arr_holder, node, parent, key))
            prefix = node.prefix_items
            for idx in range(len(arr_holder) - 1, -1, -1):
                item_node = prefix[idx] if idx < len(prefix) else node.items
                if item_node is not None:
                    work.append((False, arr_holder[idx], item_node, arr_holder, idx))
            continue

        if node.kind == "object" and isinstance(val, dict):
            obj_holder: dict[str, Any] = dict(val)
            parent[key] = obj_holder
            if node.properties or node.additional_properties is not None:
                entries = list(val.items())
                entries.reverse()
                for k, v in entries:
                    pnode = node.properties.get(k) or node.additional_properties
                    if pnode is not None:
                        work.append((False, v, pnode, obj_holder, k))
            continue

        if node.kind == "union":
            chosen_var = _choose_hydration_variant(val, node)
            if chosen_var is not None:
                work.append((False, val, chosen_var, parent, key))
            else:
                parent[key] = val
            continue

        parent[key] = val

    return holder[0]


def _hydrate_instance(
    value: Any,
    node: SchemaNode,
    depth: int = 0,
    *,
    fill_defaults: bool = True,
    strict: bool = False,
) -> Any:
    """Hydrate dataclass, Enum, container, or duck-typed Pydantic v2 models."""
    if value is None:
        return None
    if depth >= _ITERATIVE_DEPTH_LIMIT:
        return _hydrate_iterative(
            value,
            node,
            fill_defaults=fill_defaults,
            strict=strict,
        )

    cls = node.target_cls
    if cls is not None and hasattr(cls, "model_validate") and callable(cls.model_validate):
        try:
            return cls.model_validate(value)
        except Exception as exc:
            raise RepairError(f"Validation failed for {cls}: {exc}") from exc

    if isinstance(cls, type) and issubclass(cls, enum.Enum):
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except Exception as exc:
            if strict or not fill_defaults:
                raise RepairError(
                    f"Invalid value {_safe_repr(value)} for enum {cls.__name__}."
                ) from exc
            return value

    if node.literal_enum_map is not None:
        if not isinstance(value, (dict, list, set)) and value in node.literal_enum_map:
            return node.literal_enum_map[value]
        if strict:
            raise RepairError(f"Invalid literal value {_safe_repr(value)}.")
        return value

    if isinstance(cls, type) and dataclasses.is_dataclass(cls) and isinstance(value, dict):
        kwargs: dict[str, Any] = {}
        for f in dataclasses.fields(cls):
            if not f.init:
                continue
            prop_node = node.properties.get(f.name)
            if f.name in value:
                kwargs[f.name] = (
                    _hydrate_instance(
                        value[f.name],
                        prop_node,
                        depth + 1,
                        fill_defaults=fill_defaults,
                        strict=strict,
                    )
                    if prop_node is not None
                    else value[f.name]
                )
            elif (
                fill_defaults
                and not strict
                and f.default is dataclasses.MISSING
                and f.default_factory is dataclasses.MISSING
            ):
                synth = synthesize_default(prop_node) if prop_node is not None else None
                kwargs[f.name] = (
                    _hydrate_instance(
                        synth,
                        prop_node,
                        depth + 1,
                        fill_defaults=fill_defaults,
                        strict=strict,
                    )
                    if prop_node is not None
                    else synth
                )
        try:
            return cls(**kwargs)
        except Exception as exc:
            raise RepairError(f"Cannot instantiate {cls.__name__}: {exc}") from exc

    if node.kind == "array" and isinstance(value, list):
        prefix = node.prefix_items
        out: list[Any] = []
        for idx, item in enumerate(value):
            item_node = prefix[idx] if idx < len(prefix) else node.items
            out.append(
                _hydrate_instance(
                    item,
                    item_node,
                    depth + 1,
                    fill_defaults=fill_defaults,
                    strict=strict,
                )
                if item_node is not None
                else item
            )
        if node.container_cls in (set, frozenset, tuple):
            try:
                return node.container_cls(out)
            except TypeError as exc:
                if strict:
                    raise RepairError(
                        f"Cannot instantiate {node.container_cls.__name__}: {exc}"
                    ) from exc
                return out
        return out

    if node.kind == "object" and isinstance(value, dict):
        if node.properties or node.additional_properties is not None:
            out_obj: dict[str, Any] = {}
            for k, v in value.items():
                pnode = node.properties.get(k) or node.additional_properties
                out_obj[k] = (
                    _hydrate_instance(
                        v,
                        pnode,
                        depth + 1,
                        fill_defaults=fill_defaults,
                        strict=strict,
                    )
                    if pnode is not None
                    else v
                )
            return out_obj
        return value

    if node.kind == "union":
        chosen = _choose_hydration_variant(value, node)
        if chosen is not None:
            return _hydrate_instance(
                value,
                chosen,
                depth + 1,
                fill_defaults=fill_defaults,
                strict=strict,
            )

    return value


def heal_value(
    value: Any,
    node: SchemaNode,
    *,
    coerce_types: bool = True,
    fill_defaults: bool = True,
    strip_extra_fields: bool = False,
    normalize_keys: bool = True,
    return_instance: bool = False,
    strict: bool = False,
    memo: dict[tuple[int, int], Any] | None = None,
    factory_memo: dict[int, Any] | None = None,
    wrap_shared: Any | None = None,
) -> Any:
    """Recursively heal a parsed Python value against a compiled SchemaNode."""
    healed = _heal_recursive(
        value,
        node,
        coerce_types=coerce_types,
        fill_defaults=fill_defaults,
        strip_extra_fields=strip_extra_fields,
        normalize_keys=normalize_keys,
        strict=strict,
        memo=memo,
        factory_memo=factory_memo,
        wrap_shared=wrap_shared,
    )
    if return_instance:
        return _hydrate_instance(
            healed,
            node,
            fill_defaults=fill_defaults,
            strict=strict,
        )
    return healed
