from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints


def to_json_dict(value: Any) -> Any:
    if is_dataclass(value):
        return {field.name: to_json_dict(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [to_json_dict(item) for item in value]
    if isinstance(value, dict):
        return {str(key): to_json_dict(item) for key, item in value.items()}
    return value


def from_json_dict(cls: type, payload: Any) -> Any:
    return _convert(cls, payload)


def _convert(annotation: Any, value: Any) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)

    if annotation is Any or annotation is object:
        return value

    if origin in (Union, UnionType):
        if value is None and type(None) in args:
            return None
        candidates = [arg for arg in args if arg is not type(None)]
        errors: list[TypeError | ValueError] = []
        for candidate in candidates:
            try:
                return _convert(candidate, value)
            except (TypeError, ValueError) as exc:
                errors.append(exc)
        expected = " or ".join(_annotation_name(candidate) for candidate in candidates)
        raise TypeError(f"expected {expected}, got {_value_shape(value)}") from (
            errors[-1] if errors else None
        )

    if value is None:
        if annotation is type(None):
            return None
        raise TypeError(f"non-optional {_annotation_name(annotation)} cannot be null")

    if origin is list:
        if not isinstance(value, list):
            raise TypeError(f"expected list, got {_value_shape(value)}")
        item_type = args[0] if args else Any
        return [_convert(item_type, item) for item in value]

    if origin is dict:
        if not isinstance(value, dict):
            raise TypeError(f"expected dict, got {_value_shape(value)}")
        key_type = args[0] if len(args) == 2 else Any
        value_type = args[1] if len(args) == 2 else Any
        return {
            _convert(key_type, key): _convert(value_type, item)
            for key, item in value.items()
        }

    if annotation is Path:
        if not isinstance(value, str):
            raise TypeError(f"expected path string, got {_value_shape(value)}")
        return Path(value)

    if isinstance(annotation, type) and issubclass(annotation, Enum):
        try:
            return annotation(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid {annotation.__name__} value: {value!r}") from exc

    if isinstance(annotation, type) and is_dataclass(annotation):
        if not isinstance(value, dict):
            raise TypeError(
                f"expected object for {annotation.__name__}, got {_value_shape(value)}"
            )
        hints = get_type_hints(annotation)
        kwargs = {
            field.name: _convert(hints.get(field.name, Any), value.get(field.name))
            for field in fields(annotation)
            if field.name in value
        }
        return annotation(**kwargs)

    if annotation is str:
        if type(value) is not str:
            raise TypeError(f"expected str, got {_value_shape(value)}")
        return value

    if annotation is bool:
        if type(value) is not bool:
            raise TypeError(f"expected bool, got {_value_shape(value)}")
        return value

    if annotation is int:
        if type(value) is not int:
            raise TypeError(f"expected int, got {_value_shape(value)}")
        return value

    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"expected float, got {_value_shape(value)}")
        return float(value)

    return value


def _annotation_name(annotation: Any) -> str:
    return getattr(annotation, "__name__", str(annotation))


def _value_shape(value: Any) -> str:
    return "null" if value is None else type(value).__name__
