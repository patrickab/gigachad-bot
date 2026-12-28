"""Reads the JSON object out of a language model's answer."""

import json
from typing import Any


def extract_json_from_llm(text: str) -> dict[str, Any]:
    """The first JSON object in *text*, without the prose or code fence around it. ValueError when none parses."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()

    start = stripped.find("{")
    if start < 0:
        raise ValueError("No JSON object found in LLM response")
    payload, _end = json.JSONDecoder().raw_decode(stripped, start)
    return payload
