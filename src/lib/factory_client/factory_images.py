"""Stores images attached to a factory task's request or message on the host, where the coder can open them.

The factory takes text only, so the text names each image by its path."""

from datetime import datetime
from pathlib import Path
import re
import uuid

IMAGES_DIRECTORY = Path("~/.cache/gigachad/factory-images").expanduser()
MAX_IMAGE_BYTES = 20 * 1024 * 1024
IMAGE_SUFFIXES = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp"}
_ALIASES = {".jpeg": ".jpg"}


def image_suffix(filename: str, content_type: str | None) -> str:
    """The suffix to store the image under; ValueError for anything but png, jpg, gif and webp."""
    suffix = Path(filename).suffix.lower()
    suffix = _ALIASES.get(suffix, suffix) or IMAGE_SUFFIXES.get(content_type or "", "")
    if suffix not in IMAGE_SUFFIXES.values():
        raise ValueError("Only png, jpg, gif and webp images can be attached")
    return suffix


def store_image(filename: str, suffix: str, content: bytes, now: datetime, directory: Path | None = None) -> Path:
    """Store the image under a new name built from *filename*, in `IMAGES_DIRECTORY` by default, and return its path."""
    target = directory or IMAGES_DIRECTORY
    # Nothing a path or an `@` mention in the text splits on.
    stem = re.sub(r"[^\w.-]+", "_", Path(filename).stem)[:60].strip("._") or "image"
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}-{stem}{suffix}"
    path.write_bytes(content)
    return path
