"""What the API says about a document by its path alone, and which stored document a path names."""

from pathlib import Path, PurePosixPath

from config import DOCUMENTS
from lib.foundation.mime import mime_for
from lib.storage.data_store import InvalidStorageKey, validate_key


def document_meta(path: str | Path) -> dict[str, str]:
    """Path, name and MIME type of the document at the storage key or absolute *path*."""
    p = Path(path)
    return {"path": str(p), "name": p.name, "mime": mime_for(p)}


def storage_key(path: str | Path) -> str | None:
    """The storage key *path* names, itself a key or an absolute path below `DOCUMENTS`. None for any other path."""
    text = str(path)
    if not text:
        return None
    if PurePosixPath(text).is_absolute():
        try:
            text = Path(text).resolve().relative_to(DOCUMENTS.resolve()).as_posix()
        except ValueError:
            return None
    try:
        return validate_key(text)
    except InvalidStorageKey:
        return None
