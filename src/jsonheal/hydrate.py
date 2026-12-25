"""Dataclass, Enum, container, and duck-typed Pydantic v2 instance hydration."""

from __future__ import annotations

import dataclasses
import enum
from typing import Any

from .errors import RepairError
from .scalars import _safe_repr, synthesize_default
from .schema import SchemaNode

_ITERATIVE_DEPTH_LIMIT = 140


def _hydrate_iterative(
    root_val: Any,
    root_node: SchemaNode,
    *,
    choose_variant: Any,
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
            chosen_var = choose_variant(val, node)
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
    choose_variant: Any,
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
            choose_variant=choose_variant,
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
                        choose_variant=choose_variant,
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
                        choose_variant=choose_variant,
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
                    choose_variant=choose_variant,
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
                        choose_variant=choose_variant,
                        fill_defaults=fill_defaults,
                        strict=strict,
                    )
                    if pnode is not None
                    else v
                )
            return out_obj
        return value

    if node.kind == "union":
        chosen = choose_variant(value, node)
        if chosen is not None:
            return _hydrate_instance(
                value,
                chosen,
                depth + 1,
                choose_variant=choose_variant,
                fill_defaults=fill_defaults,
                strict=strict,
            )

    return value
