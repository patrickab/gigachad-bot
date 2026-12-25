"""Which folder on disk is a project's: the one the user linked, else the mount named like the project's slug.

- A linked project is never matched by name, also while its linked folder is not mounted
- Pure rules over `linked_root` of `project.json` and mounted folders: `project_store`, `project_rename`, `plugins`,
  `architecture_workspace` and the plugin routes decide with them
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


def belongs_to(slug: str, linked_root: str | None, folder: str) -> bool:
    """Whether the project is linked to *folder*, or is unlinked and named like it."""
    if linked_root:
        return linked_root == folder
    return PurePosixPath(folder).name == slug


def project_folder(slug: str, linked_root: str | None, mounts: Iterable[str]) -> str | None:
    """The project's linked root, else the first mount named like it, else None."""
    if linked_root:
        return linked_root
    return next((mount for mount in mounts if belongs_to(slug, None, mount)), None)
