"""The codec of stored JSON documents, shared by ``JsonDocs`` and atomic multi-document writes.

orjson does the work; what it refuses goes through stdlib ``json``, so every document that can be stored or read stays so.
"""

import json
from typing import Any

import orjson


def load_json(content: bytes) -> Any:  # noqa: ANN401 - untyped until the caller checks it
    """Parse a stored document. ValueError when it is malformed."""
    try:
        return orjson.loads(content)
    except orjson.JSONDecodeError:
        # NaN, Infinity, escaped lone surrogates and a BOM are valid here only.
        return json.loads(content)


def dump_json(data: dict[str, Any] | list[Any]) -> bytes:
    """Serialize *data* in the stored format: compact, unescaped unicode, UTF-8. ValueError when a text cannot be encoded."""
    try:
        return orjson.dumps(data)
    except orjson.JSONEncodeError:
        # Integers beyond 64 bit and non-string keys are valid here only.
        return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
