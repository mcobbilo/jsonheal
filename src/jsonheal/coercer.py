"""Schema-guided object/array/union healing orchestrator (delegates scalars & hydration)."""

from __future__ import annotations

from typing import Any

from .diagnostics import _ReportCollector
from .errors import RepairError
from .hydrate import _ITERATIVE_DEPTH_LIMIT, _hydrate_instance
from .parser import parse_raw
from .scalars import (
    _SCALAR_FIRST_PRIORITY,
    _SENTINEL,
    _can_coerce_cleanly,
    _can_wrap_scalar_into_array,
    _canonical_key,
    _exact_literal_match,
    _heal_scalar,
    _matches_exactly,
    _safe_repr,
    _try_coerce_literal,
    _wrapper_key,
    synthesize_default,
)
from .schema import SchemaNode

__all__ = ["heal_value", "synthesize_default"]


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
    report: _ReportCollector | None = None,
    path: str = "$",
) -> Any:
    if isinstance(value, str) and coerce_types and value.lstrip().startswith("{"):
        found, unwrapped = parse_raw(value, root_hint="object")
        if found and isinstance(unwrapped, dict):
            if report is not None:
                report.record("unwrapped_json_string", path, "Parsed double-encoded JSON object.")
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
                if report is not None:
                    report.record("unwrapped_schema_key", path, only_key)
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
                if report is not None:
                    report.record("normalized_key", f"{path}.{target}", f"{k} -> {target}")
                remapped[target] = v
            else:
                remapped[k] = v
        working = remapped

    if (strip_extra_fields or node.forbid_extra) and node.properties:
        if report is not None:
            for k in working:
                if k not in node.properties:
                    report.record(
                        "stripped_extra_field", f"{path}.{k}", f"Removed extra key {k!r}."
                    )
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


def _inject_object_defaults(
    out: dict[str, Any],
    node: SchemaNode,
    *,
    fill_defaults: bool,
    strict: bool = False,
    factory_memo: dict[int, Any] | None = None,
    report: _ReportCollector | None = None,
    path: str = "$",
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
            if report is not None:
                if has_def:
                    report.record(
                        "filled_default",
                        f"{path}.{prop_key}",
                        "Filled omitted field with schema default.",
                    )
                else:
                    report.record(
                        "filled_missing_required",
                        f"{path}.{prop_key}",
                        "Synthesized default for missing required field.",
                    )
            out[prop_key] = synthesize_default(prop_node, factory_memo=factory_memo)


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
    report: _ReportCollector | None = None,
    root_path: str = "$",
) -> Any:
    """Explicit-stack iterative schema healer for arbitrarily deep recursive schemas."""
    holder: list[Any] = [None]
    work: list[tuple[bool, Any, SchemaNode, Any, Any, str]] = [
        (False, root_val, root_node, holder, 0, root_path)
    ]

    while work:
        is_post, val, node, parent, key, path = work.pop()
        if is_post:
            _inject_object_defaults(
                val,
                node,
                fill_defaults=fill_defaults,
                strict=strict,
                factory_memo=factory_memo,
                report=report,
                path=path,
            )
            continue

        kind = node.kind
        if kind == "union":
            if val is None:
                if node.nullable:
                    parent[key] = None
                elif strict:
                    raise RepairError("Null value for non-nullable union in strict mode.")
                elif fill_defaults:
                    if report is not None:
                        report.record(
                            "fallback_default", path, "Replaced null union with default."
                        )
                    parent[key] = synthesize_default(node, factory_memo=factory_memo)
                else:
                    parent[key] = None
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
                    work.append((False, val, chosen, parent, key, path))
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
                    if report is not None:
                        report.record(
                            "unwrapped_json_string",
                            path,
                            "Parsed double-encoded JSON object.",
                        )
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
                    work.append((False, dict_cand, best_obj, parent, key, path))
                    continue

            list_cand: list[Any] | None = val if isinstance(val, list) else None
            if list_cand is None and isinstance(val, str) and val.lstrip().startswith("["):
                f_arr, u_arr = parse_raw(val, root_hint="array")
                if f_arr and isinstance(u_arr, list):
                    if report is not None:
                        report.record(
                            "unwrapped_json_string",
                            path,
                            "Parsed double-encoded JSON array.",
                        )
                    list_cand = u_arr
            if list_cand is not None:
                arr_vars = [v for v in node.variants if v.kind == "array"]
                if arr_vars:
                    best_arr = max(
                        arr_vars, key=lambda av: _score_array_variant(list_cand, av)
                    )
                    work.append((False, list_cand, best_arr, parent, key, path))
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
                    work.append((False, val, matched_var, parent, key, path))
                else:
                    if report is not None and (
                        type(coerced_val) is not type(val) or coerced_val != val
                    ):
                        report.record(
                            "coerced_type",
                            path,
                            f"{type(val).__name__} -> {matched_var.kind}",
                        )
                    parent[key] = coerced_val
            elif strict:
                raise RepairError(
                    f"Value {_safe_repr(val)} matches no union variant in strict mode."
                )
            elif fill_defaults:
                if report is not None:
                    report.record(
                        "fallback_default", path, "Replaced unmatched union with default."
                    )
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
                report=report,
                path=path,
            )
            if not isinstance(prepped, dict):
                if prepped is None:
                    if node.nullable:
                        parent[key] = None
                    elif strict:
                        raise RepairError("Null value for non-nullable object in strict mode.")
                    elif fill_defaults:
                        if report is not None:
                            report.record(
                                "fallback_default", path, "Replaced null object with default."
                            )
                        parent[key] = synthesize_default(node, factory_memo=factory_memo)
                    else:
                        parent[key] = None
                elif strict:
                    raise RepairError(f"Expected object, got {type(prepped).__name__}.")
                else:
                    parent[key] = prepped
                continue

            out_obj: dict[str, Any] = {}
            parent[key] = out_obj
            work.append((True, out_obj, node, None, None, path))
            items_rev = list(prepped.items())
            items_rev.reverse()
            for k, v in items_rev:
                prop_node = node.properties.get(k) or node.additional_properties
                if prop_node is not None:
                    out_obj[k] = None
                    work.append((False, v, prop_node, out_obj, k, f"{path}.{k}"))
                else:
                    out_obj[k] = v
            continue

        if kind == "array":
            arr_val = val
            if isinstance(arr_val, str) and coerce_types:
                if arr_val.lstrip().startswith("["):
                    found, unwrapped = parse_raw(arr_val, root_hint="array")
                    if found and isinstance(unwrapped, list):
                        if report is not None:
                            report.record(
                                "unwrapped_json_string",
                                path,
                                "Parsed double-encoded JSON array.",
                            )
                        arr_val = unwrapped
                    else:
                        if report is not None:
                            report.record("coerced_type", path, "Wrapped scalar into array.")
                        arr_val = [arr_val]
                else:
                    if report is not None:
                        report.record("coerced_type", path, "Wrapped scalar into array.")
                    arr_val = [arr_val]
            elif not isinstance(arr_val, list):
                if arr_val is None:
                    if node.nullable:
                        parent[key] = None
                    elif strict:
                        raise RepairError("Null value for non-nullable array in strict mode.")
                    elif fill_defaults:
                        if report is not None:
                            report.record(
                                "fallback_default", path, "Replaced null array with default."
                            )
                        parent[key] = synthesize_default(node, factory_memo=factory_memo)
                    else:
                        parent[key] = None
                    continue
                if coerce_types:
                    if report is not None:
                        report.record("coerced_type", path, "Wrapped scalar into array.")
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
                    work.append((False, out_arr[idx], item_node, out_arr, idx, f"{path}[{idx}]"))
            continue

        parent[key] = _heal_scalar(
            val,
            node,
            coerce_types=coerce_types,
            fill_defaults=fill_defaults,
            strict=strict,
            factory_memo=factory_memo,
            report=report,
            path=path,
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
    report: _ReportCollector | None = None,
    path: str = "$",
) -> Any:
    working = _prepare_object_dict(
        value,
        node,
        coerce_types=coerce_types,
        normalize_keys=normalize_keys,
        strip_extra_fields=strip_extra_fields,
        report=report,
        path=path,
    )
    if not isinstance(working, dict):
        if working is None:
            if node.nullable:
                return None
            if strict:
                raise RepairError("Null value for non-nullable object in strict mode.")
            if fill_defaults:
                if report is not None:
                    report.record("fallback_default", path, "Replaced null object with default.")
                return synthesize_default(node, factory_memo=factory_memo)
            return None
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
                report=report,
                path=f"{path}.{k}",
            )
        else:
            out[k] = v

    _inject_object_defaults(
        out,
        node,
        fill_defaults=fill_defaults,
        strict=strict,
        factory_memo=factory_memo,
        report=report,
        path=path,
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
    report: _ReportCollector | None = None,
    path: str = "$",
) -> Any:
    if isinstance(value, str) and coerce_types:
        if value.lstrip().startswith("["):
            found, unwrapped = parse_raw(value, root_hint="array")
            if found and isinstance(unwrapped, list):
                if report is not None:
                    report.record(
                        "unwrapped_json_string", path, "Parsed double-encoded JSON array."
                    )
                value = unwrapped
            else:
                if report is not None:
                    report.record("coerced_type", path, "Wrapped scalar into array.")
                value = [value]
        else:
            if report is not None:
                report.record("coerced_type", path, "Wrapped scalar into array.")
            value = [value]
    elif not isinstance(value, list):
        if value is None:
            if node.nullable:
                return None
            if strict:
                raise RepairError("Null value for non-nullable array in strict mode.")
            if fill_defaults:
                if report is not None:
                    report.record("fallback_default", path, "Replaced null array with default.")
                return synthesize_default(node, factory_memo=factory_memo)
            return None
        if coerce_types:
            if report is not None:
                report.record("coerced_type", path, "Wrapped scalar into array.")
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
                    report=report,
                    path=f"{path}[{j}]",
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
                    report=report,
                    path=f"{path}[{j}]",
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
                    report=report,
                    path=f"{path}[{idx}]",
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
    report: _ReportCollector | None = None,
    path: str = "$",
) -> Any:
    if value is None:
        if node.nullable:
            return None
        if strict:
            raise RepairError("Null value for non-nullable union in strict mode.")
        if fill_defaults:
            if report is not None:
                report.record("fallback_default", path, "Replaced null union with default.")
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
            report=report,
            path=path,
        )

    if not coerce_types:
        if strict:
            raise RepairError(
                f"Value {_safe_repr(value)} matches no union variant in strict mode."
            )
        return value

    dict_cand: dict[str, Any] | None = value if isinstance(value, dict) else None
    if dict_cand is None and isinstance(value, str) and value.lstrip().startswith("{"):
        f_obj, u_obj = parse_raw(value, root_hint="object")
        if f_obj and isinstance(u_obj, dict):
            if report is not None:
                report.record("unwrapped_json_string", path, "Parsed double-encoded JSON object.")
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
                report=report,
                path=path,
            )

    list_cand: list[Any] | None = value if isinstance(value, list) else None
    if list_cand is None and isinstance(value, str) and value.lstrip().startswith("["):
        f_arr, u_arr = parse_raw(value, root_hint="array")
        if f_arr and isinstance(u_arr, list):
            if report is not None:
                report.record("unwrapped_json_string", path, "Parsed double-encoded JSON array.")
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
                        report=report,
                        path=path,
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
                report=report,
                path=path,
            )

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
                    report=report,
                    path=path,
                )
            if report is not None:
                if variant.kind == "array":
                    report.record("coerced_type", path, "Wrapped scalar into array.")
                elif type(healed) is not type(value) or healed != value:
                    report.record(
                        "coerced_type", path, f"{type(value).__name__} -> {variant.kind}"
                    )
            return healed

    if strict:
        raise RepairError(f"Value {_safe_repr(value)} matches no union variant in strict mode.")
    if fill_defaults:
        if report is not None:
            report.record("fallback_default", path, "Replaced unmatched union with default.")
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
    report: _ReportCollector | None = None,
    path: str = "$",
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
            report=report,
            root_path=path,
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
            report=report,
            path=path,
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
            report=report,
            path=path,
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
            report=report,
            path=path,
        )
    else:
        res = _heal_scalar(
            value,
            node,
            coerce_types=coerce_types,
            fill_defaults=fill_defaults,
            strict=strict,
            factory_memo=factory_memo,
            report=report,
            path=path,
        )

    if src_id > 0 and memo is not None:
        wrapped = wrap_shared(res, src_id) if wrap_shared is not None else res
        memo[(src_id, id(node))] = wrapped
        return wrapped
    return res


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
    report: _ReportCollector | None = None,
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
        report=report,
        path="$",
    )
    if return_instance:
        return _hydrate_instance(
            healed,
            node,
            choose_variant=_choose_hydration_variant,
            fill_defaults=fill_defaults,
            strict=strict,
        )
    return healed
