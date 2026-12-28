"""Kinds and disk layout of workbench documents: `<root>/<kind>/<slug>/<stem>/<stem>.<ext>` is one of project `slug`."""

from __future__ import annotations

from contextlib import contextmanager
from itertools import takewhile
import logging
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Literal, get_args

from lib.foundation.naming import segment

if TYPE_CHECKING:
    from collections.abc import Iterator

Kind = Literal["latex", "markdown", "pdf", "canvas"]
KINDS: tuple[Kind, ...] = get_args(Kind)
_KIND_BY_SUFFIX: dict[str, Kind] = {
    ".tex": "latex", ".bib": "latex", ".sty": "latex", ".cls": "latex", ".md": "markdown", ".pdf": "pdf",
}
NEW_DOCUMENT_SUFFIXES: dict[Kind, str] = {"latex": ".tex", "markdown": ".md"}

log = logging.getLogger(__name__)


class UnsupportedPath(ValueError):
    """The workbench does not work on what the path names. The message is fit for the user."""


def kind_of(path: str | Path) -> Kind | None:
    """The kind of *path* by its suffix, None for a file the workbench does not edit."""
    return _KIND_BY_SUFFIX.get(Path(path).suffix.lower())


def require_kind(path: str | Path) -> Kind:
    kind = kind_of(path)
    if kind is None:
        raise UnsupportedPath("The workbench edits only .tex, .bib, .sty, .cls and .md files")
    return kind


def kind_directory(root: Path, kind: Kind) -> Path:
    """The folder of all *kind* documents, also where chats without a folder of their own run."""
    return root / kind


def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path:
    """The folder of document *stem* of project *slug*, ValueError when either cannot name a folder."""
    return kind_directory(root, kind) / segment(slug) / segment(stem)


@contextmanager
def new_folder(folder: Path) -> Iterator[Path]:
    """Create *folder* with its missing parents. When the block raises, what was created goes again with everything inside."""
    created = list(takewhile(lambda directory: not directory.exists(), (folder, *folder.parents)))
    folder.mkdir(parents=True, exist_ok=True)
    try:
        yield folder
    except BaseException:
        if created:
            shutil.rmtree(created[-1], ignore_errors=True)
        raise


def project_directories(root: Path, slug: str) -> list[Path]:
    """The existing directories of project *slug*, at most one per kind."""
    segment(slug)
    return [directory for kind in KINDS if (directory := kind_directory(root, kind) / slug).is_dir()]


def directory_moves(root: Path, old: str, new: str) -> list[tuple[str, str]]:
    """`(old, new)` paths of every kind when project *old* becomes *new*, whether they exist on disk or not."""
    return [(str(kind_directory(root, kind) / old), str(kind_directory(root, kind) / new)) for kind in KINDS]


def _remove_empty_tree(directory: Path) -> bool:
    """Remove *directory* when it holds nothing but empty directories, and say whether it did."""
    if directory.is_symlink() or not directory.is_dir():
        return False
    inside = list(directory.rglob("*"))
    if any(path.is_symlink() or not path.is_dir() for path in inside):
        return False
    for path in sorted(inside, key=lambda path: len(path.parts), reverse=True):
        path.rmdir()
    directory.rmdir()
    return True


def move_project_directories(root: Path, old: str, new: str) -> list[tuple[Path, Path]]:
    """Move all directories of project *old* to *new*, or none when one fails. Returns the `(old, new)` paths.

    An existing destination raises FileExistsError, unless it holds only empty directories.
    """
    segment(new)
    done: list[tuple[Path, Path]] = []
    try:
        for source in project_directories(root, old):
            target = source.with_name(new)
            if target.exists() and not _remove_empty_tree(target):
                raise FileExistsError(f"Workbench folder already exists: {target}")
            source.rename(target)
            done.append((source, target))
    except OSError:
        restore_directories(done)
        raise
    return done


def restore_directories(moves: list[tuple[Path, Path]]) -> None:
    """Undo *moves* of `move_project_directories`. One that cannot be undone is only logged."""
    for source, target in reversed(moves):
        try:
            target.rename(source)
        except OSError:
            log.exception("Could not move workbench folder %s back to %s", target, source)
