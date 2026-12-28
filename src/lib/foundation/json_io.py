"""Reads and writes JSON in the format of stored documents. It accepts all that Python's own `json` accepts."""

import json
from typing import Any

import orjson


def load_json(content: bytes) -> Any:  # noqa: ANN401 - untyped until the caller checks it
    """Parse *content*, ValueError when it is malformed."""
    try:
        return orjson.loads(content)
    except orjson.JSONDecodeError:
        # NaN, Infinity, escaped lone surrogates and a BOM are valid here only.
        return json.loads(content)


def dump_json(data: dict[str, Any] | list[Any]) -> bytes:
    """*data* as compact UTF-8, ValueError when a text cannot be encoded."""
    try:
        return orjson.dumps(data)
    except orjson.JSONEncodeError:
        # Integers beyond 64 bit and non-string keys are valid here only.
        return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
