"""Tests for schema compilation, key normalization, coercion, defaults, and hydration."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Any, ClassVar, Literal, NewType, Optional, TypedDict, Union

import pytest

from jsonheal import RepairError, repair


class Action(str, Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass
class Address:
    city: str
    zip_code: int = 10001


@dataclass
class UserProfile:
    full_name: str
    age: int
    address: Address
    action: Action = Action.BUY
    tags: list[str] = field(default_factory=list)


class TypedUser(TypedDict):
    user_name: str
    score: int


class PartialTypedUser(TypedDict, total=False):
    nickname: str
    level: int


class MockPydanticModel:
    """Duck-typed Pydantic v2 model without importing pydantic."""

    def __init__(self, **data: Any) -> None:
        self.data = data

    @classmethod
    def model_json_schema(cls) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "item_name": {"type": "string"},
                "price": {"type": "number"},
                "in_stock": {"type": "boolean", "default": True},
            },
            "required": ["item_name", "price"],
        }

    @classmethod
    def model_validate(cls, data: Any) -> MockPydanticModel:
        return cls(**data)


def test_json_schema_basic_and_nullable_type_list() -> None:
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "bio": {"type": ["string", "null"]},
        },
        "required": ["name", "bio"],
    }
    assert repair('{"name": 123, "bio": null}', schema=schema) == {
        "name": "123",
        "bio": None,
    }


def test_json_schema_defs_and_ref_and_cycle_guard() -> None:
    schema = {
        "type": "object",
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "val": {"type": "integer"},
                    "next": {"$ref": "#/$defs/Node"},
                },
                "required": ["val"],
            }
        },
        "properties": {"head": {"$ref": "#/$defs/Node"}},
        "required": ["head"],
    }
    raw = '{"head": {"val": "10", "next": {"val": "20"}}}'
    assert repair(raw, schema=schema) == {"head": {"val": 10, "next": {"val": 20}}}

    # Recursive schema with missing head must still terminate cleanly
    healed_empty = repair("{}", schema=schema)
    assert healed_empty == {"head": {"val": 0}}


def test_json_schema_definitions_allof_anyof_oneof_const() -> None:
    schema = {
        "definitions": {
            "Base": {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "required": ["id"],
            }
        },
        "allOf": [
            {"$ref": "#/definitions/Base"},
            {
                "type": "object",
                "properties": {
                    "kind": {"const": "order"},
                    "amount": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    "mode": {"oneOf": [{"type": "boolean"}, {"type": "integer"}]},
                },
                "required": ["kind"],
            },
        ],
    }
    raw = '{"id": "42", "kind": "order", "amount": "7", "mode": "yes"}'
    assert repair(raw, schema=schema) == {
        "id": 42,
        "kind": "order",
        "amount": 7,
        "mode": True,
    }


def test_typeddict_required_and_optional() -> None:
    assert repair('{"userName": "ada", "score": "99"}', schema=TypedUser) == {
        "user_name": "ada",
        "score": 99,
    }
    # total=False keys are optional and must remain omitted when missing
    assert repair("{}", schema=PartialTypedUser) == {}


def test_typeddict_required_not_required_311_plus() -> None:
    if sys.version_info < (3, 11):
        pytest.skip("Required/NotRequired added to stdlib typing in 3.11")
    from typing import NotRequired, Required

    class AccountTD(TypedDict):
        id: Required[int]
        note: NotRequired[str]

    healed = repair("{}", schema=AccountTD)
    assert healed == {"id": 0}
    assert "note" not in healed


def test_typeddict_annotated() -> None:
    class AnnotatedTD(TypedDict):
        age: Annotated[int, "meta"]

    assert repair('{"age": "30"}', schema=AnnotatedTD) == {"age": 30}


def test_dataclass_nested_defaults_and_return_instance() -> None:
    raw = (
        '{"fullName": "Ada Lovelace", "age": "36", '
        '"address": {"city": "London", "zipCode": "12345"}, '
        '"action": "SELL ", "tags": "math", "extra": "ignored"}'
    )
    inst = repair(raw, schema=UserProfile, return_instance=True)
    assert isinstance(inst, UserProfile)
    assert inst.full_name == "Ada Lovelace"
    assert inst.age == 36
    assert isinstance(inst.address, Address)
    assert inst.address.city == "London"
    assert inst.address.zip_code == 12345
    assert inst.action is Action.SELL
    assert inst.tags == ["math"]


def test_dataclass_missing_required_defaults_and_factory() -> None:
    inst = repair("{}", schema=UserProfile, return_instance=True)
    assert isinstance(inst, UserProfile)
    assert inst.full_name == ""
    assert inst.age == 0
    assert inst.address == Address(city="", zip_code=10001)
    assert inst.action is Action.BUY
    assert inst.tags == []


def test_mock_pydantic_v2_duck_typed_dict_and_instance() -> None:
    raw = '{"itemName": "Keyboard", "price": "$1,250.50"}'
    as_dict = repair(raw, schema=MockPydanticModel)
    assert as_dict == {"item_name": "Keyboard", "price": 1250.5, "in_stock": True}

    inst = repair(raw, schema=MockPydanticModel, return_instance=True)
    assert isinstance(inst, MockPydanticModel)
    assert inst.data == {"item_name": "Keyboard", "price": 1250.5, "in_stock": True}


def test_key_normalization_variants_and_collision_safety() -> None:
    schema = {
        "type": "object",
        "properties": {
            "user_name": {"type": "string"},
            "first_day": {"type": "integer"},
        },
    }
    raw = '{"User-Name": "alice", "FIRSTDAY": 3}'
    assert repair(raw, schema=schema) == {"user_name": "alice", "first_day": 3}

    # Exact match must not be overwritten by normalized alias
    raw2 = '{"user_name": "exact", "userName": "alias"}'
    assert repair(raw2, schema=schema) == {"user_name": "exact", "userName": "alias"}

    # Disable normalize_keys
    assert repair('{"userName": "alice"}', schema=schema, normalize_keys=False) == {
        "userName": "alice"
    }


def test_key_normalization_ambiguous_properties_left_untouched() -> None:
    schema = {
        "type": "object",
        "properties": {
            "user_id": {"type": "integer"},
            "userid": {"type": "integer"},
        },
    }
    assert repair('{"user-id": 5}', schema=schema) == {"user-id": 5}


def test_coercion_integer_bool_trap_and_cleaning() -> None:
    assert repair("42.0", schema=int) == 42
    assert repair('"$1,250"', schema=int) == 1250
    assert repair('"50%"', schema=int) == 50
    assert repair('"42.0"', schema=int) == 42
    assert repair("true", schema=int) == 1
    assert type(repair("true", schema=int)) is int
    # Fractional float is not losslessly convertible -> untouched
    assert repair("42.7", schema=int) == 42.7
    # Unparseable string with fill_defaults=True falls back to zero-value 0
    assert repair('"N/A"', schema=int) == 0
    # In union with bool, True must stay bool
    assert repair("true", schema=bool | int) is True


def test_coercion_number_currency_strings() -> None:
    assert repair('"$1,250.50"', schema=float) == 1250.5
    assert repair('"€99.95"', schema=float) == 99.95
    assert repair('"-$1,000.25"', schema=float) == -1000.25
    assert repair("10", schema=float) == 10.0


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('"yes"', True),
        ('"Y"', True),
        ('"1"', True),
        ('"on"', True),
        ('"TRUE"', True),
        ("1", True),
        ('"no"', False),
        ('"n"', False),
        ('"0"', False),
        ('"off"', False),
        ('"FALSE"', False),
        ("0", False),
    ],
)
def test_coercion_boolean_variants(raw: str, expected: bool) -> None:
    assert repair(raw, schema=bool) is expected


def test_coercion_string_variants() -> None:
    assert repair("42", schema=str) == "42"
    assert repair("true", schema=str) == "true"
    assert repair("false", schema=str) == "false"
    assert repair("null", schema=str, fill_defaults=True) == ""
    assert repair("null", schema=Optional[str]) is None  # noqa: UP045


def test_coercion_array_double_encoded_and_scalar_wrap() -> None:
    assert repair('"[1, 2, 3]"', schema=list[int]) == [1, 2, 3]
    assert repair('"[1, 2,"', schema=list[int]) == [1, 2]
    assert repair('"apple"', schema=list[str]) == ["apple"]
    assert repair("42", schema=list[int]) == [42]


def test_coercion_object_double_encoded() -> None:
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    raw = '\'{"x": "10"}\''
    assert repair(raw, schema=schema) == {"x": 10}


def test_coercion_literal_and_enum_case_insensitive() -> None:
    assert repair('"BUY "', schema=Literal["buy", "sell"]) == "buy"
    assert repair('"sell"', schema=Action) == "sell"
    assert repair('"SELL"', schema=Action, return_instance=True) is Action.SELL


def test_coercion_union_two_pass_no_over_coercion() -> None:
    # Pass 1 exact match preserves "42" as str when int | str
    assert repair('"42"', schema=Union[int, str]) == "42"  # noqa: UP007
    # Pass 2 coerces "true" to True when bool | int
    assert repair('"true"', schema=bool | int) is True


def test_coercion_dict_and_tuple_annotations() -> None:
    assert repair('{"a": "1", "b": "2"}', schema=dict[str, int]) == {"a": 1, "b": 2}
    assert repair('["1", "hello"]', schema=tuple[int, str]) == [1, "hello"]
    assert repair('["1", "2", "3"]', schema=tuple[int, ...]) == [1, 2, 3]


def test_strip_extra_fields_after_normalize() -> None:
    schema = {
        "type": "object",
        "properties": {"user_id": {"type": "integer"}},
        "required": ["user_id"],
    }
    raw = '{"userId": "7", "secret": "drop_me"}'
    assert repair(raw, schema=schema, strip_extra_fields=True) == {"user_id": 7}


def test_coerce_types_false_and_fill_defaults_false() -> None:
    schema = {
        "type": "object",
        "properties": {"count": {"type": "integer"}, "name": {"type": "string"}},
        "required": ["count", "name"],
    }
    assert repair('{"count": "5"}', schema=schema, coerce_types=False, fill_defaults=False) == {
        "count": "5"
    }


def test_strict_with_schema_raises_on_unrecoverable() -> None:
    with pytest.raises(RepairError):
        repair("no json at all", schema=TypedUser, strict=True)


def test_optional_nested_object_defaults_to_none() -> None:
    @dataclass
    class ProfileWithOptionalAddress:
        name: str
        address: Optional[Address]  # noqa: UP045

    inst = repair('{"name": "Ada"}', schema=ProfileWithOptionalAddress, return_instance=True)
    assert isinstance(inst, ProfileWithOptionalAddress)
    assert inst.name == "Ada"
    assert inst.address is None


def test_additional_properties_false_auto_strips_extra_fields() -> None:
    strict_schema = {
        "type": "object",
        "properties": {"api_host": {"type": "string"}, "max_retries": {"type": "integer"}},
        "required": ["api_host"],
        "additionalProperties": False,
    }
    raw = '{"apiHost": "localhost", "maxRetries": "5", "hallucinatedField": "ignore"}'
    assert repair(raw, schema=strict_schema) == {"api_host": "localhost", "max_retries": 5}


def test_pydantic_v2_duck_typed_field_aliases_remap_python_names() -> None:
    class _FakeFieldInfo:
        def __init__(self, alias: str | None = None) -> None:
            self.alias = alias

    class _AliasedModel:
        model_fields: ClassVar[dict[str, _FakeFieldInfo]] = {
            "internal_id": _FakeFieldInfo(alias="id"),
            "full_name": _FakeFieldInfo(alias="fullName"),
        }

        def __init__(self, **data: Any) -> None:
            self.internal_id = data["id"]
            self.full_name = data["fullName"]

        @classmethod
        def model_json_schema(cls) -> dict[str, Any]:
            return {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "fullName": {"type": "string"},
                },
                "required": ["id", "fullName"],
                "additionalProperties": False,
            }

        @classmethod
        def model_validate(cls, obj: Any) -> _AliasedModel:
            if set(obj.keys()) - {"id", "fullName"}:
                raise ValueError("extra_forbidden")
            return cls(**obj)

    inst = repair(
        '{"internal_id": "42", "full_name": "Ada", "extra": 1}',
        schema=_AliasedModel,
        return_instance=True,
    )
    assert isinstance(inst, _AliasedModel)
    assert inst.internal_id == 42
    assert inst.full_name == "Ada"


def test_newtype_and_root_hash_ref_resolution() -> None:
    user_id_type = NewType("UserId", int)
    assert repair('"$105"', schema=user_id_type) == 105

    root_ref_schema = {
        "type": "object",
        "properties": {
            "val": {"type": "integer"},
            "next": {"anyOf": [{"$ref": "#"}, {"type": "null"}], "default": None},
        },
        "required": ["val"],
    }
    assert repair('{"val": "1", "next": {"val": "2"}}', schema=root_ref_schema) == {
        "val": 1,
        "next": {"val": 2, "next": None},
    }


