"""File roots over fixed mounts, without the database (package host_files)."""

from pathlib import Path
from types import SimpleNamespace

from lib.host_files.file_roots import FileRoots


def mounted_roots(*directories: Path | str, host_access: bool = False) -> FileRoots:
    """File roots whose saved mounts are *directories*; saving more mounts is discarded."""
    repository = SimpleNamespace(
        load=lambda: [str(directory) for directory in directories],
        add=lambda folder: None,
        add_unless_removed=lambda folders: folders,
        remove=lambda folder, registered_as: None,
    )
    return FileRoots(repository=repository, host_access=host_access)
