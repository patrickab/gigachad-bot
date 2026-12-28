"""Videos pasted into an agent thread's message, stored in the thread's folder so that an `@` mention shows them to the agent."""

import contextlib
from datetime import datetime
from pathlib import Path
import re

from lib.host_files.file_roots import FileRoots

PASTES_DIRECTORY = Path(".pi") / "pastes"
MAX_PASTE_BYTES = 200 * 1024 * 1024
# What the user's Pi extension `video-paste.ts` turns into frames, by the MIME types browsers give it.
VIDEO_SUFFIXES = {"video/mp4": ".mp4", "video/webm": ".webm", "video/quicktime": ".mov", "video/x-matroska": ".mkv"}


class UnknownFolder(LookupError):
    """The folder is relative, missing or outside the file roots."""


def paste_suffix(filename: str, content_type: str | None) -> str:
    """The video suffix of *filename*, else of *content_type*; `ValueError` for an unsupported format."""
    suffix = Path(filename).suffix.lower() or VIDEO_SUFFIXES.get(content_type or "", "")
    if suffix not in VIDEO_SUFFIXES.values():
        raise ValueError("Only mp4, webm, mov and mkv videos can be pasted")
    return suffix


def paste_mention(filename: str, suffix: str, now: datetime) -> Path:
    """The path in the thread's folder under which a paste is stored and mentioned, free of what would end an `@` mention."""
    stem = re.sub(r"[^\w.-]+", "_", Path(filename).stem)[:80].strip("._") or "video"
    return PASTES_DIRECTORY / f"{now:%Y%m%d-%H%M%S}-{stem}{suffix}"


def store_paste(roots: FileRoots, folder: Path, mention: Path, content: bytes) -> Path:
    """Create the file `folder / mention`, kept out of git.

    Raises `FileExistsError` when it exists, `ValueError` when the way to it is a symlink.
    """
    if not folder.is_absolute():
        raise UnknownFolder(f"Unknown folder {folder}")
    folder = folder.resolve()
    if not (folder.is_dir() and roots.contains(folder)):
        raise UnknownFolder(f"Unknown folder {folder}")
    pastes = folder / mention.parent
    ignore = pastes / ".gitignore"
    for part in (folder / mention.parts[0], pastes, ignore):
        if part.is_symlink():
            raise ValueError(f"{part} is a symlink")
    pastes.mkdir(parents=True, exist_ok=True)
    if not ignore.exists():
        with contextlib.suppress(FileExistsError):
            roots.create(str(ignore), "*\n")
    return roots.create(str(folder / mention), content)
