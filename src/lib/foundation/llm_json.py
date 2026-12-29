"""Reads the JSON object out of a language model's answer."""

import json
from typing import Any


def extract_json_from_llm(text: str) -> dict[str, Any]:
    """The first JSON object in *text*, without the prose or code fence around it. ValueError when none parses."""
    start = text.find("{")
    if start < 0:
        raise ValueError("No JSON object found in LLM response")
    payload, _end = json.JSONDecoder().raw_decode(text, start)
    return payload
