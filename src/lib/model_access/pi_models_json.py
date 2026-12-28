"""Changes the providers in Pi's `models.json`. Pi and genai-host take a change over by themselves."""

from __future__ import annotations

import json
import threading
from typing import TYPE_CHECKING, Any

from config import pi_agent_dir
from lib.foundation.atomic_write import write_atomically

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_lock = threading.Lock()


class ModelsJsonError(RuntimeError):
    """`models.json` cannot be read as Pi's config, or cannot be written."""


def models_json_path() -> Path:
    return pi_agent_dir() / "models.json"


def _write_json(path: Path, data: object) -> None:
    """Replace *path* with *data*, keeping an existing file's mode; a new file is the owner's alone."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o600
    content = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    write_atomically(path, content.encode("utf-8"), mode=mode)


def update(change: Callable[[dict[str, Any]], dict[str, Any] | None]) -> bool:
    """Replace the file's providers with `change(providers)`, unless that is None. Returns whether the file was rewritten.

    A missing file holds no providers; an unreadable one stays as it is and raises `ModelsJsonError`.
    """
    path = models_json_path()
    with _lock:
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
            _write_json(path, {**config, "providers": providers})
        except OSError as exc:
            raise ModelsJsonError(f"could not write Pi's {path}") from exc
        return True
