"""Schema-guided key normalization, type coercion, default synthesis, and hydration."""

from __future__ import annotations

import copy
import dataclasses
import enum
import math
from typing import Any

from .parser import parse_raw
from .schema import SchemaNode

_SENTINEL = object()

_TRUE_STRINGS = frozenset({"true", "yes", "y", "1", "on"})
_FALSE_STRINGS = frozenset({"false", "no", "n", "0", "off"})
_CURRENCY_AND_UNDERSCORE = str.maketrans("", "", "$€£¥₹_")

_UNION_PRIORITY: dict[str, int] = {
    "object": 0,
    "array": 1,
    "boolean": 2,
    "integer": 3,
    "number": 4,
    "literal": 5,
    "string": 6,
    "any": 7,
    "null": 8,
}

_ITERATIVE_DEPTH_LIMIT = 140


def _canonical_key(key: str) -> str:
    return key.replace("_", "").replace("-", "").lower()


def _clean_numeric_string(raw: str) -> str | None:
    s = raw.strip()
    if not s:
        return None
    if s.endswith("%"):
        s = s[:-1].strip()
    s = s.translate(_CURRENCY_AND_UNDERSCORE).strip()
    if not s:
        return None
    if "." in s and "," in s and s.rfind(",") > s.rfind("."):
        # Unambiguous European decimal format (e.g. "1.234,56" -> "1234.56")
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", "")
    return s if s else None


def _normalize_json_compatible(val: Any) -> Any:
    """Convert Python-only default objects (Enum, set, frozenset, tuple) into JSON values."""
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


def synthesize_default(node: SchemaNode, _seen: set[int] | None = None) -> Any:
    """Synthesize a deterministic, JSON-compatible default or zero-value for a SchemaNode."""
    if node.default_factory is not None:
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
            return synthesize_default(node.variants[0], seen) if node.variants else None
        if kind == "object":
            out: dict[str, Any] = {}
            for prop_name, prop_node in node.properties.items():
                if prop_name in node.required or (
                    prop_node.has_default or prop_node.default_factory is not None
                ):
                    out[prop_name] = synthesize_default(prop_node, seen)
            return out
        return {}
    finally:
        seen.discard(node_id)


def _exact_literal_match(value: Any, literal_values: tuple[Any, ...]) -> tuple[bool, Any]:
    for cand in literal_values:
        if type(value) is bool or type(cand) is bool:
            if type(value) is bool and type(cand) is bool and value is cand:
                return True, cand
        elif value == cand:
            return True, cand
    return False, value


def _matches_exactly(value: Any, node: SchemaNode) -> bool:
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
        return isinstance(value, list)
    if kind == "object":
        return isinstance(value, dict)
    if kind == "literal":
        matched, _ = _exact_literal_match(value, node.literal_values)
        return matched
    if kind == "union":
        return any(_matches_exactly(value, v) for v in node.variants)
    return False


def _fallback_on_unparseable(
    value: Any,
    node: SchemaNode,
    *,
    fill_defaults: bool,
) -> Any:
    if node.nullable:
        return None
    if node.default_factory is not None:
        return _normalize_json_compatible(node.default_factory())
    if node.has_default:
        return _normalize_json_compatible(copy.deepcopy(node.default_value))
    if fill_defaults:
        return synthesize_default(node)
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
            try:
                fval = float(cleaned)
            except ValueError:
                return _SENTINEL
            if math.isnan(fval) or math.isinf(fval) or not fval.is_integer():
                return _SENTINEL
            return int(fval)
    return _SENTINEL


def _try_coerce_number(value: Any) -> float | object:
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, (int, float)):
        fval = float(value)
        return _SENTINEL if (math.isnan(fval) or math.isinf(fval)) else fval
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
    return False, value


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

    working: dict[str, Any] = dict(value)
    if normalize_keys and node.properties:
        alias_map = _build_key_alias_map(node.properties)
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

    if strip_extra_fields and node.properties:
        working = {k: v for k, v in working.items() if k in node.properties}

    return working


def _inject_object_defaults(
    out: dict[str, Any],
    node: SchemaNode,
    *,
    fill_defaults: bool,
) -> None:
    """Populate missing required/default fields in deterministic declaration order."""
    if not fill_defaults:
        return
    for prop_key, prop_node in node.properties.items():
        is_req = prop_key in node.required
        has_def = prop_node.has_default or prop_node.default_factory is not None
        if not (is_req or has_def):
            continue
        if prop_key not in out or (out[prop_key] is None and not prop_node.nullable):
            out[prop_key] = synthesize_default(prop_node)


def _heal_scalar(
    value: Any,
    node: SchemaNode,
    *,
    coerce_types: bool,
    fill_defaults: bool,
) -> Any:
    kind = node.kind
    if kind == "any":
        return value
    if kind == "null":
        return None if value is None or coerce_types else value
    if value is None:
        if node.nullable:
            return None
        return synthesize_default(node) if fill_defaults else None
    if kind == "literal":
        if not coerce_types:
            return value.value if isinstance(value, enum.Enum) else value
        matched, coerced = _try_coerce_literal(value, node)
        if matched:
            return coerced
        return _fallback_on_unparseable(value, node, fill_defaults=fill_defaults)
    if not coerce_types:
        return value
    if kind == "integer":
        res = _try_coerce_integer(value)
        if res is not _SENTINEL:
            return res
        if isinstance(value, float):
            return value
        return _fallback_on_unparseable(value, node, fill_defaults=fill_defaults)
    if kind == "number":
        res = _try_coerce_number(value)
        if res is not _SENTINEL:
            return res
        return _fallback_on_unparseable(value, node, fill_defaults=fill_defaults)
    if kind == "boolean":
        res = _try_coerce_boolean(value)
        if res is not _SENTINEL:
            return res
        return _fallback_on_unparseable(value, node, fill_defaults=fill_defaults)
    if kind == "string":
        if isinstance(value, str):
            return value
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return str(value)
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
) -> Any:
    """Explicit-stack iterative schema healer for arbitrarily deep recursive schemas."""
    holder: list[Any] = [None]
    # Stack items: (is_post, val_or_out, node, target_container, target_key)
    work: list[tuple[bool, Any, SchemaNode, Any, Any]] = [
        (False, root_val, root_node, holder, 0)
    ]

    while work:
        is_post, val, node, parent, key = work.pop()
        if is_post:
            _inject_object_defaults(val, node, fill_defaults=fill_defaults)
            continue

        kind = node.kind
        if kind == "union":
            if val is None:
                parent[key] = (
                    None
                    if node.nullable
                    else (synthesize_default(node) if fill_defaults else None)
                )
                continue
            exact_matches = [v for v in node.variants if _matches_exactly(val, v)]
            if exact_matches:
                chosen = exact_matches[0]
                if isinstance(val, dict) and len(exact_matches) > 1:
                    chosen = max(
                        exact_matches,
                        key=lambda v: sum(1 for k in val if k in v.properties),
                    )
                work.append((False, val, chosen, parent, key))
                continue
            if not coerce_types:
                parent[key] = val
                continue
            ordered = sorted(node.variants, key=lambda v: _UNION_PRIORITY.get(v.kind, 9))
            matched_var: SchemaNode | None = None
            coerced_val: Any = val
            for variant in ordered:
                if variant.kind in ("object", "array"):
                    if (
                        variant.kind == "object"
                        and isinstance(val, str)
                        and val.lstrip().startswith("{")
                    ):
                        matched_var = variant
                        break
                    if variant.kind == "array" and (isinstance(val, str) or val is not None):
                        matched_var = variant
                        break
                else:
                    cand = _heal_scalar(
                        val, variant, coerce_types=True, fill_defaults=False
                    )
                    if _matches_exactly(cand, variant):
                        coerced_val = cand
                        matched_var = variant
                        break
            if matched_var is not None:
                if matched_var.kind in ("object", "array"):
                    work.append((False, val, matched_var, parent, key))
                else:
                    parent[key] = coerced_val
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
                    parent[key] = (
                        None
                        if node.nullable
                        else (synthesize_default(node) if fill_defaults else None)
                    )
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
                    parent[key] = (
                        None
                        if node.nullable
                        else (synthesize_default(node) if fill_defaults else None)
                    )
                    continue
                if coerce_types:
                    arr_val = [arr_val]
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
    depth: int,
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
            return synthesize_default(node) if fill_defaults else None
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
                depth=depth + 1,
            )
        else:
            out[k] = v

    _inject_object_defaults(out, node, fill_defaults=fill_defaults)
    return out


def _heal_array(
    value: Any,
    node: SchemaNode,
    *,
    coerce_types: bool,
    fill_defaults: bool,
    strip_extra_fields: bool,
    normalize_keys: bool,
    depth: int,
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
            return synthesize_default(node) if fill_defaults else None
        if coerce_types:
            value = [value]
        else:
            return value

    out: list[Any] = []
    prefix = node.prefix_items
    for idx, item in enumerate(value):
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
                    depth=depth + 1,
                )
            )
        else:
            out.append(item)
    return out


def _heal_union(
    value: Any,
    node: SchemaNode,
    *,
    coerce_types: bool,
    fill_defaults: bool,
    strip_extra_fields: bool,
    normalize_keys: bool,
    depth: int,
) -> Any:
    if value is None:
        if node.nullable:
            return None
        if fill_defaults:
            return synthesize_default(node)
        return None

    exact_matches = [v for v in node.variants if _matches_exactly(value, v)]
    if exact_matches:
        chosen = exact_matches[0]
        if isinstance(value, dict) and len(exact_matches) > 1:
            chosen = max(
                exact_matches,
                key=lambda v: sum(1 for k in value if k in v.properties),
            )
        return _heal_recursive(
            value,
            chosen,
            coerce_types=coerce_types,
            fill_defaults=fill_defaults,
            strip_extra_fields=strip_extra_fields,
            normalize_keys=normalize_keys,
            depth=depth + 1,
        )

    if not coerce_types:
        return value

    ordered = sorted(node.variants, key=lambda v: _UNION_PRIORITY.get(v.kind, 9))
    for variant in ordered:
        healed = _heal_recursive(
            value,
            variant,
            coerce_types=True,
            fill_defaults=False,
            strip_extra_fields=strip_extra_fields,
            normalize_keys=normalize_keys,
            depth=depth + 1,
        )
        if _matches_exactly(healed, variant):
            if fill_defaults and variant.kind == "object":
                return _heal_object(
                    healed,
                    variant,
                    coerce_types=True,
                    fill_defaults=True,
                    strip_extra_fields=strip_extra_fields,
                    normalize_keys=normalize_keys,
                    depth=depth + 1,
                )
            return healed

    return value


def _heal_recursive(
    value: Any,
    node: SchemaNode,
    *,
    coerce_types: bool,
    fill_defaults: bool,
    strip_extra_fields: bool,
    normalize_keys: bool,
    depth: int = 0,
) -> Any:
    if depth >= _ITERATIVE_DEPTH_LIMIT:
        return _heal_iterative(
            value,
            node,
            coerce_types=coerce_types,
            fill_defaults=fill_defaults,
            strip_extra_fields=strip_extra_fields,
            normalize_keys=normalize_keys,
        )

    kind = node.kind
    if kind == "union":
        return _heal_union(
            value,
            node,
            coerce_types=coerce_types,
            fill_defaults=fill_defaults,
            strip_extra_fields=strip_extra_fields,
            normalize_keys=normalize_keys,
            depth=depth,
        )
    if kind == "object":
        return _heal_object(
            value,
            node,
            coerce_types=coerce_types,
            fill_defaults=fill_defaults,
            strip_extra_fields=strip_extra_fields,
            normalize_keys=normalize_keys,
            depth=depth,
        )
    if kind == "array":
        return _heal_array(
            value,
            node,
            coerce_types=coerce_types,
            fill_defaults=fill_defaults,
            strip_extra_fields=strip_extra_fields,
            normalize_keys=normalize_keys,
            depth=depth,
        )
    return _heal_scalar(
        value,
        node,
        coerce_types=coerce_types,
        fill_defaults=fill_defaults,
    )


def _hydrate_instance(value: Any, node: SchemaNode, depth: int = 0) -> Any:
    """Hydrate dataclass, Enum, container, or duck-typed Pydantic v2 models."""
    if value is None or depth >= _ITERATIVE_DEPTH_LIMIT:
        return value

    cls = node.target_cls
    if cls is not None and hasattr(cls, "model_validate") and callable(cls.model_validate):
        return cls.model_validate(value)

    if isinstance(cls, type) and issubclass(cls, enum.Enum):
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except Exception:
            return value

    if isinstance(cls, type) and dataclasses.is_dataclass(cls) and isinstance(value, dict):
        kwargs: dict[str, Any] = {}
        for f in dataclasses.fields(cls):
            if not f.init:
                continue
            prop_node = node.properties.get(f.name)
            if f.name in value:
                kwargs[f.name] = (
                    _hydrate_instance(value[f.name], prop_node, depth + 1)
                    if prop_node is not None
                    else value[f.name]
                )
            elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                # Synthesize required init field when fill_defaults=False with return_instance=True
                synth = synthesize_default(prop_node) if prop_node is not None else None
                kwargs[f.name] = (
                    _hydrate_instance(synth, prop_node, depth + 1)
                    if prop_node is not None
                    else synth
                )
        return cls(**kwargs)

    if node.kind == "array" and isinstance(value, list):
        prefix = node.prefix_items
        out: list[Any] = []
        for idx, item in enumerate(value):
            item_node = prefix[idx] if idx < len(prefix) else node.items
            out.append(
                _hydrate_instance(item, item_node, depth + 1)
                if item_node is not None
                else item
            )
        if node.container_cls in (set, frozenset, tuple):
            try:
                return node.container_cls(out)
            except TypeError:
                return out
        return out

    if node.kind == "object" and isinstance(value, dict) and node.additional_properties is not None:
        return {
            k: _hydrate_instance(v, node.additional_properties, depth + 1)
            for k, v in value.items()
        }

    if node.kind == "union":
        for variant in node.variants:
            if _matches_exactly(value, variant):
                return _hydrate_instance(value, variant, depth + 1)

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
) -> Any:
    """Recursively heal a parsed Python value against a compiled SchemaNode."""
    healed = _heal_recursive(
        value,
        node,
        coerce_types=coerce_types,
        fill_defaults=fill_defaults,
        strip_extra_fields=strip_extra_fields,
        normalize_keys=normalize_keys,
    )
    if return_instance:
        return _hydrate_instance(healed, node)
    return healed
