"""Zero-dependency schema introspector compiling schemas into a SchemaNode AST."""

from __future__ import annotations

import builtins
import dataclasses
import enum
import importlib
import sys
import types
import typing
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Union, get_args, get_origin

_CLASS_CACHE: weakref.WeakKeyDictionary[type[Any], SchemaNode] = weakref.WeakKeyDictionary()
_UNION_ORIGINS: tuple[Any, ...] = (Union, types.UnionType)

_JSON_TYPE_MAP: dict[str, str] = {
    "object": "object",
    "array": "array",
    "string": "string",
    "integer": "integer",
    "number": "number",
    "boolean": "boolean",
    "null": "null",
}


@dataclass(slots=True)
class SchemaNode:
    """Normalized internal AST node representing a target schema constraint."""

    kind: str
    properties: dict[str, SchemaNode] = field(default_factory=dict)
    required: set[str] = field(default_factory=set)
    items: SchemaNode | None = None
    variants: list[SchemaNode] = field(default_factory=list)
    literal_values: tuple[Any, ...] = ()
    has_default: bool = False
    default_value: Any = None
    default_factory: Any | None = None
    nullable: bool = False
    target_cls: Any | None = None
    additional_properties: SchemaNode | None = None
    forbid_extra: bool = False
    prefix_items: tuple[SchemaNode, ...] = ()
    container_cls: type[Any] | None = None
    literal_enum_map: dict[Any, enum.Enum] | None = None
    extra_key_aliases: dict[str, str] | None = None
    key_alias_map: dict[str, str] | None = None
    schema_name: str | None = None
    _placeholder_src: SchemaNode | None = None
    _all_of_sources: tuple[SchemaNode, ...] = ()


def _copy_node_into(src: SchemaNode, dst: SchemaNode) -> None:
    """Populate a placeholder SchemaNode in-place for recursive $ref cycles."""
    dst.kind = src.kind
    dst.properties = src.properties
    dst.required = src.required
    dst.items = src.items
    dst.variants = src.variants
    dst.literal_values = src.literal_values
    dst.has_default = src.has_default
    dst.default_value = src.default_value
    dst.default_factory = src.default_factory
    dst.nullable = src.nullable
    dst.target_cls = src.target_cls
    dst.additional_properties = src.additional_properties
    dst.forbid_extra = src.forbid_extra
    dst.prefix_items = src.prefix_items
    dst.container_cls = src.container_cls
    dst.literal_enum_map = src.literal_enum_map
    dst.extra_key_aliases = src.extra_key_aliases
    dst.key_alias_map = src.key_alias_map
    dst.schema_name = src.schema_name
    dst._all_of_sources = src._all_of_sources
    dst._placeholder_src = None


def _resolve_placeholders(root: SchemaNode) -> None:
    """Propagate populated recursive definitions into any derived replace() wrappers."""
    visited: set[int] = set()
    all_nodes: list[SchemaNode] = []
    stack: list[SchemaNode] = [root]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in visited:
            continue
        visited.add(cid)
        all_nodes.append(cur)

        src = cur._placeholder_src
        if src is not None and src is not cur:
            while src._placeholder_src is not None and src._placeholder_src is not src:
                src = src._placeholder_src
            cur.kind = src.kind
            cur.properties = src.properties
            cur.required = src.required
            cur.items = src.items
            cur.variants = src.variants
            cur.literal_values = src.literal_values
            if not cur.has_default and src.has_default:
                cur.has_default = True
                cur.default_value = src.default_value
            if cur.default_factory is None and src.default_factory is not None:
                cur.default_factory = src.default_factory
            cur.nullable = cur.nullable or src.nullable
            if cur.target_cls is None:
                cur.target_cls = src.target_cls
            if cur.additional_properties is None:
                cur.additional_properties = src.additional_properties
            cur.forbid_extra = cur.forbid_extra or src.forbid_extra
            if not cur.prefix_items:
                cur.prefix_items = src.prefix_items
            if cur.container_cls is None:
                cur.container_cls = src.container_cls
            if cur.literal_enum_map is None:
                cur.literal_enum_map = src.literal_enum_map
            if cur.extra_key_aliases is None:
                cur.extra_key_aliases = src.extra_key_aliases
            cur.key_alias_map = src.key_alias_map
            if cur.schema_name is None:
                cur.schema_name = src.schema_name
            cur._placeholder_src = None
        elif src is cur:
            cur._placeholder_src = None

        if cur._all_of_sources:
            merged_props: dict[str, SchemaNode] = {}
            merged_req: set[str] = set()
            merged_kind = cur.kind
            merged_addl = cur.additional_properties
            merged_forbid = cur.forbid_extra
            merged_name = cur.schema_name
            for sn in cur._all_of_sources:
                real_sn = sn
                while (
                    real_sn._placeholder_src is not None
                    and real_sn._placeholder_src is not real_sn
                ):
                    real_sn = real_sn._placeholder_src
                if real_sn.kind != "any":
                    merged_kind = real_sn.kind
                merged_props.update(real_sn.properties)
                merged_req.update(real_sn.required)
                if real_sn.additional_properties is not None:
                    merged_addl = real_sn.additional_properties
                if real_sn.forbid_extra:
                    merged_forbid = True
                if merged_name is None and real_sn.schema_name is not None:
                    merged_name = real_sn.schema_name
            if merged_props or merged_req:
                merged_kind = "object"
            cur.kind = merged_kind
            cur.properties = merged_props
            cur.required = merged_req
            cur.additional_properties = merged_addl
            cur.forbid_extra = merged_forbid
            cur.schema_name = merged_name
            cur._all_of_sources = ()

        for prop in cur.properties.values():
            if id(prop) not in visited:
                stack.append(prop)
        if cur.items is not None and id(cur.items) not in visited:
            stack.append(cur.items)
        for var in cur.variants:
            if id(var) not in visited:
                stack.append(var)
        if cur.additional_properties is not None and id(cur.additional_properties) not in visited:
            stack.append(cur.additional_properties)
        for p_item in cur.prefix_items:
            if id(p_item) not in visited:
                stack.append(p_item)

    # Flatten unguarded union -> union edges and break direct self-referential union cycles.
    for u in all_nodes:
        if u.kind != "union":
            continue
        seen_unions: set[int] = {id(u)}
        flat_variants: list[SchemaNode] = []
        seen_leaves: set[int] = set()
        u_stack: list[SchemaNode] = list(reversed(u.variants))
        nullable = u.nullable
        while u_stack:
            cand = u_stack.pop()
            if cand.kind == "union":
                if cand.nullable:
                    nullable = True
                cand_id = id(cand)
                if cand_id in seen_unions:
                    continue
                seen_unions.add(cand_id)
                for sub_v in reversed(cand.variants):
                    u_stack.append(sub_v)
            elif cand.kind == "null":
                nullable = True
            else:
                if cand.nullable:
                    nullable = True
                leaf_id = id(cand)
                if leaf_id not in seen_leaves:
                    seen_leaves.add(leaf_id)
                    flat_variants.append(cand)
        if not flat_variants:
            u.kind = "null" if nullable else "any"
            u.variants = []
            u.nullable = True
        elif len(flat_variants) == 1:
            keep_def = u.has_default
            def_val = u.default_value
            def_fac = u.default_factory
            _copy_node_into(flat_variants[0], u)
            u.nullable = u.nullable or nullable
            if keep_def:
                u.has_default = True
                u.default_value = def_val
            if def_fac is not None and u.default_factory is None:
                u.default_factory = def_fac
        else:
            u.variants = flat_variants
            u.nullable = nullable


def _resolve_json_pointer(root: dict[str, Any], ref: str) -> dict[str, Any] | None:
    """Resolve an internal JSON pointer such as '#' or '#/$defs/Node'."""
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        return None
    parts = ref[2:].split("/")
    cur: Any = root
    for raw_part in parts:
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur if isinstance(cur, dict) else None


def _compile_json_schema(
    schema: dict[str, Any],
    root: dict[str, Any],
    ref_cache: dict[str, SchemaNode],
    model_registry: dict[str, Any] | None = None,
) -> SchemaNode:
    """Compile a JSON Schema dictionary with local $ref resolution and cycle protection."""
    if "$ref" in schema and isinstance(schema["$ref"], str):
        ref = schema["$ref"]
        if ref in ref_cache:
            target_node = ref_cache[ref]
        else:
            placeholder = SchemaNode(kind="any")
            placeholder._placeholder_src = placeholder
            ref_cache[ref] = placeholder
            target_dict = _resolve_json_pointer(root, ref)
            if target_dict is not None:
                compiled_target = _compile_json_schema(
                    target_dict, root, ref_cache, model_registry
                )
                if model_registry is not None and (
                    ref.startswith("#/$defs/") or ref.startswith("#/definitions/")
                ):
                    def_name = ref.rsplit("/", 1)[-1]
                    sub_cls = model_registry.get(def_name)
                    if sub_cls is not None and compiled_target.properties:
                        aliases = _extract_field_alias_pairs(
                            sub_cls, compiled_target.properties
                        )
                        if aliases:
                            compiled_target.extra_key_aliases = aliases
                if (
                    compiled_target.schema_name is None
                    and (ref.startswith("#/$defs/") or ref.startswith("#/definitions/"))
                ):
                    def_name = ref.rsplit("/", 1)[-1]
                    if def_name:
                        compiled_target.schema_name = def_name
                _copy_node_into(compiled_target, placeholder)
            else:
                placeholder._placeholder_src = None
            target_node = placeholder
        if "default" in schema:
            return replace(target_node, has_default=True, default_value=schema["default"])
        return target_node

    raw_title = schema.get("title")
    title_name = (
        raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else None
    )

    node: SchemaNode | None = None

    if "const" in schema:
        const_val = schema["const"]
        node = SchemaNode(
            kind="literal",
            literal_values=(const_val,),
            nullable=(const_val is None),
        )
    elif "enum" in schema and isinstance(schema["enum"], list):
        vals = tuple(schema["enum"])
        node = SchemaNode(
            kind="literal",
            literal_values=vals,
            nullable=(None in vals),
        )
    elif "allOf" in schema and isinstance(schema["allOf"], list):
        sub_nodes = [
            _compile_json_schema(sub, root, ref_cache, model_registry)
            for sub in schema["allOf"]
            if isinstance(sub, dict)
        ]
        if len(sub_nodes) == 1:
            node = replace(sub_nodes[0])
        else:
            merged_props: dict[str, SchemaNode] = {}
            merged_req: set[str] = set()
            merged_kind = "any"
            merged_addl: SchemaNode | None = None
            merged_forbid = False
            merged_name = title_name
            has_pending = False
            for sub_node in sub_nodes:
                if sub_node._placeholder_src is not None:
                    has_pending = True
                if sub_node.kind != "any":
                    merged_kind = sub_node.kind
                merged_props.update(sub_node.properties)
                merged_req.update(sub_node.required)
                if sub_node.additional_properties is not None:
                    merged_addl = sub_node.additional_properties
                if sub_node.forbid_extra:
                    merged_forbid = True
                if merged_name is None and sub_node.schema_name is not None:
                    merged_name = sub_node.schema_name
            if merged_props or merged_req:
                merged_kind = "object"
            node = SchemaNode(
                kind=merged_kind,
                properties=merged_props,
                required=merged_req,
                additional_properties=merged_addl,
                forbid_extra=merged_forbid,
                schema_name=merged_name,
                _all_of_sources=tuple(sub_nodes) if has_pending else (),
            )
    elif "anyOf" in schema or "oneOf" in schema:
        raw_variants = schema.get("anyOf") or schema.get("oneOf")
        if isinstance(raw_variants, list):
            compiled_variants: list[SchemaNode] = []
            nullable = False
            for var in raw_variants:
                if isinstance(var, dict):
                    vn = _compile_json_schema(var, root, ref_cache, model_registry)
                    if vn.kind == "null":
                        nullable = True
                    else:
                        if vn.nullable:
                            nullable = True
                        compiled_variants.append(vn)
            if len(compiled_variants) == 1 and nullable:
                node = replace(compiled_variants[0], nullable=True)
            elif len(compiled_variants) == 1:
                node = compiled_variants[0]
            elif compiled_variants:
                node = SchemaNode(
                    kind="union",
                    variants=compiled_variants,
                    nullable=nullable,
                )
            else:
                node = SchemaNode(kind="null", nullable=True)

    if node is None:
        raw_type = schema.get("type")
        if isinstance(raw_type, list):
            non_null = [t for t in raw_type if t != "null"]
            nullable = "null" in raw_type
            if len(non_null) == 1:
                sub_schema = dict(schema)
                sub_schema["type"] = non_null[0]
                compiled = _compile_json_schema(sub_schema, root, ref_cache, model_registry)
                node = replace(compiled, nullable=nullable)
            elif len(non_null) > 1:
                variants: list[SchemaNode] = []
                for t in non_null:
                    sub_schema = dict(schema)
                    sub_schema["type"] = t
                    variants.append(
                        _compile_json_schema(sub_schema, root, ref_cache, model_registry)
                    )
                node = SchemaNode(kind="union", variants=variants, nullable=nullable)
            else:
                node = SchemaNode(kind="null", nullable=True)
        else:
            kind = _JSON_TYPE_MAP.get(raw_type, "any") if isinstance(raw_type, str) else "any"
            if kind == "any" and ("properties" in schema or "required" in schema):
                kind = "object"
            elif kind == "any" and ("items" in schema or "prefixItems" in schema):
                kind = "array"

            if kind == "object":
                props: dict[str, SchemaNode] = {}
                raw_props = schema.get("properties")
                if isinstance(raw_props, dict):
                    for k, v in raw_props.items():
                        if isinstance(v, dict):
                            props[str(k)] = _compile_json_schema(
                                v, root, ref_cache, model_registry
                            )
                raw_req = schema.get("required")
                req_set = {str(x) for x in raw_req} if isinstance(raw_req, list) else set()
                addl = schema.get("additionalProperties")
                addl_node = (
                    _compile_json_schema(addl, root, ref_cache, model_registry)
                    if isinstance(addl, dict)
                    else None
                )
                node = SchemaNode(
                    kind="object",
                    properties=props,
                    required=req_set,
                    additional_properties=addl_node,
                    forbid_extra=(addl is False),
                    schema_name=title_name,
                )
            elif kind == "array":
                items_raw = schema.get("items")
                items_node = (
                    _compile_json_schema(items_raw, root, ref_cache, model_registry)
                    if isinstance(items_raw, dict)
                    else None
                )
                prefix_raw = schema.get("prefixItems")
                prefix_nodes: tuple[SchemaNode, ...] = ()
                if isinstance(prefix_raw, list):
                    prefix_nodes = tuple(
                        _compile_json_schema(p, root, ref_cache, model_registry)
                        for p in prefix_raw
                        if isinstance(p, dict)
                    )
                node = SchemaNode(
                    kind="array",
                    items=items_node,
                    prefix_items=prefix_nodes,
                )
            else:
                node = SchemaNode(kind=kind, nullable=(kind == "null"))

    if "default" in schema:
        node = replace(node, has_default=True, default_value=schema["default"])
    return node


def _unwrap_annotated_and_req(tp: Any) -> tuple[Any, bool | None]:
    """Unwrap Annotated/Required/NotRequired wrappers without importing Python 3.11+ symbols."""
    req_override: bool | None = None
    cur = tp
    req_sym = getattr(typing, "Required", None)
    not_req_sym = getattr(typing, "NotRequired", None)

    while True:
        if hasattr(cur, "__supertype__"):
            cur = cur.__supertype__
            continue
        origin = get_origin(cur)
        if origin is None:
            break
        origin_name = getattr(origin, "__name__", "")
        if origin is typing.Annotated or origin_name == "Annotated":
            args = get_args(cur)
            if args:
                cur = args[0]
                continue
            break
        if (req_sym is not None and origin is req_sym) or origin_name == "Required":
            req_override = True
            args = get_args(cur)
            if args:
                cur = args[0]
                continue
            break
        if (not_req_sym is not None and origin is not_req_sym) or origin_name == "NotRequired":
            req_override = False
            args = get_args(cur)
            if args:
                cur = args[0]
                continue
            break
        break
    return cur, req_override


def _safe_type_hints(cls: Any) -> dict[str, Any]:
    try:
        return typing.get_type_hints(cls, include_extras=True)
    except NameError:
        try:
            return typing.get_type_hints(cls, localns=vars(typing), include_extras=True)
        except Exception:
            pass
    except Exception:
        pass

    # Per-field fallback so a single TYPE_CHECKING-only symbol never downgrades sibling fields.
    globalns: dict[str, Any] = {}
    globalns.update(vars(builtins))
    globalns.update(vars(typing))
    localns: dict[str, Any] = {}
    merged_ann: dict[str, Any] = {}

    ann_mod = importlib.import_module("annotationlib") if sys.version_info >= (3, 14) else None
    mro = getattr(cls, "__mro__", None)
    bases: tuple[Any, ...] = tuple(reversed(mro)) if isinstance(mro, tuple) else (cls,)
    for base in bases:
        bname = getattr(base, "__name__", None)
        if isinstance(bname, str) and bname:
            localns[bname] = base
        mod_name = getattr(base, "__module__", None)
        if isinstance(mod_name, str):
            mod = sys.modules.get(mod_name)
            if mod is not None:
                globalns.update(vars(mod))
        raw_b_ann: Any = None
        try:
            if ann_mod is not None:
                raw_b_ann = ann_mod.get_annotations(base, format=ann_mod.Format.FORWARDREF)
            else:
                raw_b_ann = getattr(base, "__annotations__", None)
        except Exception:
            raw_b_ann = None
        if isinstance(raw_b_ann, dict):
            merged_ann.update(raw_b_ann)

    resolved: dict[str, Any] = {}
    for fname, raw_ann in merged_ann.items():
        if isinstance(raw_ann, typing.ForwardRef):
            try:
                resolved[fname] = eval(raw_ann.__forward_arg__, globalns, localns)
            except Exception:
                resolved[fname] = Any
        elif not isinstance(raw_ann, str):
            resolved[fname] = raw_ann
        else:
            try:
                resolved[fname] = eval(raw_ann, globalns, localns)
            except Exception:
                resolved[fname] = Any
    return resolved


def _compile_typed_dict(cls: Any, seen: dict[type[Any], SchemaNode]) -> SchemaNode:
    cname = getattr(cls, "__name__", None) or None
    placeholder = SchemaNode(kind="object", schema_name=cname)
    placeholder._placeholder_src = placeholder
    seen[cls] = placeholder
    hints = _safe_type_hints(cls)
    raw_req: frozenset[str] = getattr(cls, "__required_keys__", frozenset())
    raw_opt: frozenset[str] = getattr(cls, "__optional_keys__", frozenset())
    props: dict[str, SchemaNode] = {}
    req: set[str] = set()

    for name, ann in hints.items():
        inner, req_override = _unwrap_annotated_and_req(ann)
        props[name] = _compile_type(inner, seen)
        if req_override is True:
            req.add(name)
        elif req_override is False:
            continue
        elif name in raw_req or (name not in raw_opt and getattr(cls, "__total__", True)):
            req.add(name)

    compiled = SchemaNode(kind="object", properties=props, required=req, schema_name=cname)
    _copy_node_into(compiled, placeholder)
    return placeholder


def _compile_dataclass(cls: type[Any], seen: dict[type[Any], SchemaNode]) -> SchemaNode:
    cname = getattr(cls, "__name__", None) or None
    placeholder = SchemaNode(kind="object", target_cls=cls, schema_name=cname)
    placeholder._placeholder_src = placeholder
    seen[cls] = placeholder
    hints = _safe_type_hints(cls)
    props: dict[str, SchemaNode] = {}
    req: set[str] = set()

    for f in dataclasses.fields(cls):
        if not f.init:
            continue
        ann = hints.get(f.name, f.type if not isinstance(f.type, str) else Any)
        inner, _ = _unwrap_annotated_and_req(ann)
        field_node = _compile_type(inner, seen)
        if f.default is not dataclasses.MISSING:
            field_node = replace(field_node, has_default=True, default_value=f.default)
        elif f.default_factory is not dataclasses.MISSING:
            field_node = replace(field_node, default_factory=f.default_factory)
        else:
            req.add(f.name)
        props[f.name] = field_node

    compiled = SchemaNode(
        kind="object",
        properties=props,
        required=req,
        target_cls=cls,
        schema_name=cname,
    )
    _copy_node_into(compiled, placeholder)
    return placeholder


def _compile_type(tp: Any, seen: dict[type[Any], SchemaNode]) -> SchemaNode:
    tp, _ = _unwrap_annotated_and_req(tp)

    if tp is Any or isinstance(tp, typing.ForwardRef):
        return SchemaNode(kind="any", nullable=True)
    if tp is None or tp is type(None):
        return SchemaNode(kind="null", nullable=True)

    # Check bool BEFORE int because bool subclasses int in Python
    if tp is bool:
        return SchemaNode(kind="boolean")
    if tp is int:
        return SchemaNode(kind="integer")
    if tp is float:
        return SchemaNode(kind="number")
    if tp is str:
        return SchemaNode(kind="string")

    if isinstance(tp, type):
        if tp in seen:
            return seen[tp]
        if tp in _CLASS_CACHE:
            return _CLASS_CACHE[tp]
        if issubclass(tp, enum.Enum):
            node = SchemaNode(
                kind="literal",
                literal_values=tuple(member.value for member in tp),
                target_cls=tp,
            )
            _CLASS_CACHE[tp] = node
            return node
        if typing.is_typeddict(tp):
            is_root = not seen
            node = _compile_typed_dict(tp, seen)
            if is_root:
                _resolve_placeholders(node)
                _CLASS_CACHE[tp] = node
            return node
        if dataclasses.is_dataclass(tp):
            is_root = not seen
            node = _compile_dataclass(tp, seen)
            if is_root:
                _resolve_placeholders(node)
                _CLASS_CACHE[tp] = node
            return node
        if hasattr(tp, "model_json_schema") and callable(tp.model_json_schema):
            raw_js = tp.model_json_schema()
            if isinstance(raw_js, dict):
                registry = _collect_duck_models(tp)
                compiled = _compile_root_json_schema(raw_js, registry)
                node = _attach_pydantic_duck_metadata(compiled, tp)
                _CLASS_CACHE[tp] = node
                return node
        if tp is list:
            return SchemaNode(kind="array")
        if tp in (set, frozenset, tuple):
            return SchemaNode(kind="array", container_cls=tp)
        if tp is dict:
            return SchemaNode(kind="object")

    origin = get_origin(tp)
    if origin is None:
        return SchemaNode(kind="any")

    args = get_args(tp)
    if origin in _UNION_ORIGINS:
        nullable = any(a is type(None) or a is None for a in args)
        non_none = [a for a in args if a is not type(None) and a is not None]
        if len(non_none) == 1:
            inner = _compile_type(non_none[0], seen)
            return replace(inner, nullable=True) if nullable else inner
        variants = [_compile_type(a, seen) for a in non_none]
        return SchemaNode(
            kind="union",
            variants=variants,
            nullable=nullable or any(v.nullable for v in variants),
        )

    if origin is Literal:
        norm_vals: list[Any] = []
        enum_map: dict[Any, enum.Enum] = {}
        for arg in args:
            if isinstance(arg, enum.Enum):
                norm_vals.append(arg.value)
                enum_map[arg.value] = arg
            else:
                norm_vals.append(arg)
        return SchemaNode(
            kind="literal",
            literal_values=tuple(norm_vals),
            nullable=(None in norm_vals),
            literal_enum_map=enum_map or None,
        )

    if origin in (list, set, frozenset):
        item_node = _compile_type(args[0], seen) if args else None
        c_cls = origin if origin in (set, frozenset) else None
        return SchemaNode(kind="array", items=item_node, container_cls=c_cls)

    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return SchemaNode(
                kind="array",
                items=_compile_type(args[0], seen),
                container_cls=tuple,
            )
        if args:
            return SchemaNode(
                kind="array",
                prefix_items=tuple(_compile_type(a, seen) for a in args),
                container_cls=tuple,
            )
        return SchemaNode(kind="array", container_cls=tuple)

    if origin is dict:
        val_node = _compile_type(args[1], seen) if len(args) >= 2 else None
        return SchemaNode(kind="object", additional_properties=val_node)

    return SchemaNode(kind="any")


def _extract_field_alias_pairs(
    schema_cls: Any,
    props: dict[str, SchemaNode],
) -> dict[str, str] | None:
    model_fields = getattr(schema_cls, "model_fields", None)
    if not isinstance(model_fields, dict) or not props:
        return None
    alias_pairs: dict[str, str] = {}
    for fname, finfo in model_fields.items():
        if not isinstance(fname, str):
            continue
        alias = getattr(finfo, "alias", None)
        if isinstance(alias, str) and alias in props and fname != alias:
            canon = fname.replace("_", "").replace("-", "").lower()
            if canon:
                alias_pairs[canon] = alias
    return alias_pairs or None


def _collect_duck_models(root_cls: Any) -> dict[str, Any]:
    """Discover reachable duck-typed Pydantic model classes for $defs alias attachment."""
    registry: dict[str, Any] = {}
    visited: set[int] = set()
    stack: list[Any] = [root_cls]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in visited:
            continue
        visited.add(cid)
        mfields = getattr(cur, "model_fields", None)
        if isinstance(mfields, dict):
            cname = getattr(cur, "__name__", None)
            if isinstance(cname, str) and cname:
                registry[cname] = cur
            hints = _safe_type_hints(cur) if isinstance(cur, type) else {}
            for fname, finfo in mfields.items():
                ann = hints.get(fname, getattr(finfo, "annotation", None))
                if ann is not None and id(ann) not in visited:
                    stack.append(ann)
        for sub_arg in get_args(cur):
            if id(sub_arg) not in visited:
                stack.append(sub_arg)
    return registry


def _compile_root_json_schema(
    raw_js: dict[str, Any],
    model_registry: dict[str, Any] | None = None,
) -> SchemaNode:
    """Compile a root JSON Schema dict with support for self-root '#' $ref pointers."""
    root_ph = SchemaNode(kind="any")
    root_ph._placeholder_src = root_ph
    ref_cache: dict[str, SchemaNode] = {"#": root_ph}
    compiled = _compile_json_schema(raw_js, raw_js, ref_cache, model_registry)
    _copy_node_into(compiled, root_ph)
    _resolve_placeholders(root_ph)
    return root_ph


def _attach_pydantic_duck_metadata(compiled: SchemaNode, schema_cls: Any) -> SchemaNode:
    """Attach target_cls and any duck-typed model_fields alias mappings (zero pydantic import)."""
    extra_aliases = _extract_field_alias_pairs(schema_cls, compiled.properties)
    sname = (
        compiled.schema_name
        if compiled.schema_name is not None
        else (getattr(schema_cls, "__name__", None) or None)
    )
    return replace(
        compiled,
        target_cls=schema_cls,
        extra_key_aliases=extra_aliases,
        schema_name=sname,
    )


def compile_schema(schema: Any) -> SchemaNode:
    """Compile any supported schema object into a normalized SchemaNode AST."""
    if isinstance(schema, SchemaNode):
        return schema

    if isinstance(schema, dict):
        return _compile_root_json_schema(schema)

    if hasattr(schema, "model_json_schema") and callable(schema.model_json_schema):
        if isinstance(schema, type) and schema in _CLASS_CACHE:
            return _CLASS_CACHE[schema]
        raw_js = schema.model_json_schema()
        if isinstance(raw_js, dict):
            registry = _collect_duck_models(schema)
            compiled = _compile_root_json_schema(raw_js, registry)
            node = _attach_pydantic_duck_metadata(compiled, schema)
            if isinstance(schema, type):
                _CLASS_CACHE[schema] = node
            return node

    compiled_tp = _compile_type(schema, {})
    _resolve_placeholders(compiled_tp)
    return compiled_tp
