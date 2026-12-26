"""Pi's `models.json`, where `ollama_models` keeps the provider `ollama`: the only thing this app writes into Pi's agent dir.

- Consumes `config.pi_agent_dir`, the folder Pi itself reads
- Provides `update`, a locked read-change-write of the file's `providers` that keeps every other key, and
  `write_json`, the atomic write it uses

genai-host's gateway reloads `models.json` when it changes, Pi sessions pick it up like Pi's own `/model` does.
"""

from __future__ import annotations

import json
import threading
from typing import TYPE_CHECKING, Any

from config import pi_agent_dir
from lib.foundation.atomic_write import write_atomically

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# The sync reads, changes and rewrites the whole file: one at a time.
lock = threading.RLock()


class ModelsJsonError(RuntimeError):
    """`models.json` cannot be read as Pi's config (left untouched) or cannot be written."""


def models_json_path() -> Path:
    return pi_agent_dir() / "models.json"


def write_json(path: Path, data: object) -> None:
    """Replace *path* with *data* in one rename, keeping an existing file's mode (new files are owner-only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o600
    content = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    write_atomically(path, content.encode("utf-8"), mode=mode)


def update(change: Callable[[dict[str, Any]], dict[str, Any] | None]) -> bool:
    """Replace the file's `providers` with `change(providers)` unless it returns None, True when the file was rewritten.

    A missing file reads as no providers. Raises `ModelsJsonError` for a file Pi could not read either (never overwritten)
    or a failed write.
    """
    path = models_json_path()
    with lock:
        try:
            config = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except (OSError, ValueError) as exc:
            raise ModelsJsonError(f"could not read Pi's {path}") from exc
        if not isinstance(config, dict) or not isinstance(config.get("providers", {}), dict):
            raise ModelsJsonError(f"Pi's {path} has no providers object")
        providers = change(config.get("providers", {}))
        if providers is None:
            return False
        try:
            write_json(path, {**config, "providers": providers})
        except OSError as exc:
            raise ModelsJsonError(f"could not write Pi's {path}") from exc
        return True
