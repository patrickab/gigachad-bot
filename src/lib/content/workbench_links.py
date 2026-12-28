"""Remembers which agent threads belong to each workbench file, canvas or LaTeX project folder of a user.

A linked id is not checked: its thread may be lost or no longer the user's.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from lib.content.workbench import kind_of
from lib.host_files import latex
from lib.storage.data_store import ABSENT, DataStore, Revision, StorageConflictError, StorageNotFoundError
from lib.storage.json_docs import JsonDocs
from lib.storage.storage_namespace import WORKBENCH_CHATS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from lib.host_files.file_roots import FileRoots

_ATTEMPTS = 10


@dataclass(frozen=True)
class Link:
    """The threads of one file: the active one (None: a new one starts), all in the order they were linked, and in `moved`
    those still to be told the file's new path."""

    active: str | None = None
    threads: tuple[str, ...] = ()
    moved: tuple[str, ...] = ()

    @classmethod
    def parse(cls, value: object) -> Link:
        """The link stored as *value*, an empty one when it is none."""
        if isinstance(value, str):  # links stored before a file kept all its threads
            return cls(active=value, threads=(value,))
        if not isinstance(value, dict):
            return cls()
        threads = tuple(thread_id for thread_id in value.get("sessions", []) if isinstance(thread_id, str))
        moved = tuple(thread_id for thread_id in value.get("moved", []) if thread_id in threads)
        active = value.get("active")
        return cls(active=active if isinstance(active, str) else None, threads=threads, moved=moved)

    def stored(self) -> dict[str, object]:
        stored: dict[str, object] = {"active": self.active, "sessions": list(self.threads)}
        return {**stored, "moved": list(self.moved)} if self.moved else stored


class ThreadLinks:
    """One user's thread links. Changes of other writers are kept.

    - Raises `StorageConflictError` when others keep changing the links during a change
    - Raises `ValueError` for unreadable stored links and leaves them as they are
    """

    def __init__(self, docs: DataStore) -> None:
        self._json = JsonDocs(docs)

    def of(self, path: str, roots: FileRoots) -> Link:
        """The link of *path*. A LaTeX project folder without one takes over the links of the LaTeX files inside it, with
        the active thread of the project's root file, else of the first file linked."""
        def adopting(links: dict) -> tuple[dict | None, Link]:
            if path not in links:
                adopted = _adopted(links, path, roots)
                if adopted is not None:
                    return adopted
            return None, Link.parse(links.get(path))
        return self._change(adopting)

    def activate(self, path: str, thread_id: str | None, *, owes_path: bool = False) -> Link:
        """Make *thread_id* the active thread of *path* and link it when it is not yet. None: the next chat starts a new one.

        *owes_path*: a newly linked thread is still to be told the path.
        """
        def activated(current: Link) -> Link:
            if thread_id is None or thread_id in current.threads:
                return replace(current, active=thread_id)
            moved = (*current.moved, thread_id) if owes_path else current.moved
            return replace(current, active=thread_id, threads=(*current.threads, thread_id), moved=moved)
        return self._update(path, activated)

    def inform(self, path: str, thread_id: str) -> Link:
        """Record that *thread_id* knows where the file *path* is now."""
        return self._update(path, lambda current: replace(current, moved=tuple(owed for owed in current.moved if owed != thread_id)))

    def discard(self, path: str, thread_id: str) -> Link:
        """Unlink *thread_id* from the file *path*."""
        def discarded(current: Link) -> Link:
            return Link(
                active=None if current.active == thread_id else current.active,
                threads=tuple(kept for kept in current.threads if kept != thread_id),
                moved=tuple(owed for owed in current.moved if owed != thread_id),
            )
        return self._update(path, discarded)

    def rename(self, path: str, renamed: Mapping[str, str]) -> Link:
        """Replace the ids linked to *path* by those *renamed* maps them to."""
        def renaming(current: Link) -> Link:
            return Link(
                active=None if current.active is None else renamed.get(current.active, current.active),
                threads=tuple(dict.fromkeys(renamed.get(thread_id, thread_id) for thread_id in current.threads)),
                moved=tuple(dict.fromkeys(renamed.get(owed, owed) for owed in current.moved)),
            )
        return self._update(path, renaming)

    def forget_inside(self, folders: list[Path]) -> None:
        """Remove the links of *folders* and of the files inside them."""
        def outside(links: dict) -> tuple[dict | None, None]:
            kept = {key: link for key, link in links.items() if not any(Path(key).is_relative_to(folder) for folder in folders)}
            return (kept if kept != links else None), None
        self._change(outside)

    def _read(self) -> tuple[dict, Revision]:
        try:
            links, revision = self._json.read_with_revision(WORKBENCH_CHATS)
        except StorageNotFoundError:
            return {}, ABSENT
        if not isinstance(links, dict):
            raise ValueError(f"{WORKBENCH_CHATS} must hold a mapping of paths to links, got {type(links).__name__}")
        return links, revision

    def _update(self, path: str, change: Callable[[Link], Link]) -> Link:
        """Store what *change* makes of the link of *path*, and return it."""
        def updated(links: dict) -> tuple[dict | None, Link]:
            current = Link.parse(links.get(path))
            link = change(current)
            if link != current or not isinstance(links.get(path), dict):
                return {**links, path: link.stored()}, link
            return None, link
        return self._change(updated)

    def _change[Result](self, change: Callable[[dict], tuple[dict | None, Result]]) -> Result:
        """Store the links *change* returns for the current ones (None: unchanged) and return its result.

        *change* runs again on the new links when another writer was faster.
        """
        for _ in range(_ATTEMPTS):
            links, revision = self._read()
            changed, result = change(links)
            if changed is None:
                return result
            try:
                self._json.write(WORKBENCH_CHATS, changed, expected=revision)
            except StorageConflictError:
                continue
            return result
        raise StorageConflictError(f"{WORKBENCH_CHATS} kept changing while it was updated")


def _root_key(files: Iterable[str], roots: FileRoots) -> str | None:
    """The one of *files* that is the root document of their LaTeX project."""
    keys = tuple(files)
    for key in keys:
        try:
            root = latex.project_of(Path(key), ceiling=roots.ceiling_of(Path(key))).root
        except OSError:
            continue
        if root is not None and str(root) in keys:
            return str(root)
    return None


def _adopted(links: dict, folder: str, roots: FileRoots) -> tuple[dict, Link] | None:
    """*links* with those of the LaTeX files inside *folder* merged into one of *folder*, and that one. None without any."""
    prefix = f"{folder.rstrip('/')}/"
    files = {key: Link.parse(value) for key, value in links.items() if key.startswith(prefix) and kind_of(key) == "latex"}
    if not files:
        return None
    leading = files.get(_root_key(files, roots) or "") or next(iter(files.values()))
    merged = Link(
        active=leading.active,
        threads=tuple(dict.fromkeys(thread_id for link in files.values() for thread_id in link.threads)),
        moved=tuple(dict.fromkeys(thread_id for link in files.values() for thread_id in link.moved)),
    )
    return {**{key: value for key, value in links.items() if key not in files}, folder: merged.stored()}, merged


def owe_new_paths(before: object, after: object) -> object:
    """The stored links *after* a relocation, with every thread of a file whose path changed still to be told the new one."""
    if not isinstance(before, dict) or not isinstance(after, dict):
        return after
    return {path: link if path in before else _owing_every_thread(link) for path, link in after.items()}


def _owing_every_thread(link: object) -> object:
    if isinstance(link, str):  # links stored before a file kept all its threads
        return {"active": link, "sessions": [link], "moved": [link]}
    if not isinstance(link, dict):
        return link
    return {**link, "moved": [thread_id for thread_id in link.get("sessions", []) if isinstance(thread_id, str)]}
