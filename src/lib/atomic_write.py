"""Replace a file in one rename, so a reader sees the old content or the whole new one, never half a file.

- The temporary file lies beside the target under a name unique per write: concurrent writers of one target never share it
- Without `mode` the file gets the mode a plain `open` would give it (0o666 minus the umask)
- The temporary file never outlives the call, also when the write fails or `unless` holds
- Callers: the workspace, Jupyter, preview, LearnHarness, Pi models and asset mirror writes in `src/lib`
"""

from __future__ import annotations

import os
import secrets
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_DEFAULT_CREATE_MODE = 0o666


def write_atomically(
    path: Path, content: bytes, *, mode: int | None = None, unless: Callable[[], bool] | None = None
) -> bool:
    """Replace *path* with *content*, False instead when *unless* holds after the write, right before the rename.

    *path*'s directory must exist. *mode* sets the file's permission bits exactly, regardless of the umask.
    """
    # The target's name stays out: a long one plus a suffix would exceed the file system's name limit.
    staging = path.with_name(f".{secrets.token_hex(8)}.tmp")
    try:
        # Never wider than *mode*, not even before the `fchmod`: the content may be a secret.
        create_mode = _DEFAULT_CREATE_MODE if mode is None else mode
        descriptor = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, create_mode)
        with os.fdopen(descriptor, "wb") as file:
            if mode is not None:
                os.fchmod(file.fileno(), mode)
            file.write(content)
        if unless is not None and unless():
            return False
        os.replace(staging, path)
        return True
    finally:
        staging.unlink(missing_ok=True)
