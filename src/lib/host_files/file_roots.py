"""Access seam for file roots: directories of Attachment-compatible files.

A user can register several file roots (an Obsidian vault is just one flavor of file root). The list of roots is the
single source of truth for file locations (nothing is configured in ``config.py``): it lives in ``vault_roots`` rows
for the authenticated user (``file_roots_repository``). With no registry the roots are empty until the user adds one, or
until Pi sessions are listed: their git repositories are mounted then (``mount_repositories_of``), but those the user
unmounted. Mounting and unmounting write only their own folder: another request may have changed the rest since the load.

Listings (flat list, tree, relocation) honor ``.gitignore`` files (``file_walk``). Explicit paths (attach, read, write)
are not filtered, only validated against the roots. A root that is a git clone also admits its worktrees (``git_worktree``).

Root files are used as **live references**: attaching one to a chat stores its path, never a copy. Edits through the
app replace the actual file whole (``atomic_write``) and keep its CRLF line endings. All paths handed to the UI are
absolute, and every read/write is validated to live under one of the roots. Logins with host access also reach the
rest of the file system, except credential stores and system runtime folders (``host_access``).
"""

from __future__ import annotations

import os
from pathlib import Path
import stat
from typing import TYPE_CHECKING

from lib.foundation import git_worktree
from lib.foundation.atomic_write import write_atomically
from lib.foundation.git import remembered_main_checkout
from lib.host_files.file_walk import build_tree, walk_files
from lib.host_files.host_access import host_readable, linked_worktree_of
from lib.host_files.wiki_links import resolve_wiki_content

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from lib.host_files.file_roots_repository import FileRootRepository


def _writable_mode(file: Path) -> int | None:
    """The permission bits of *file*, None when it does not exist yet. PermissionError when it is write-protected.

    Replacing a file needs no write permission on it, so its protection is checked here.
    """
    if not file.exists():
        return None
    if not os.access(file, os.W_OK):
        raise PermissionError(f"File is write-protected: {file}")
    return stat.S_IMODE(file.stat().st_mode)


def _has_windows_line_endings(file: Path) -> bool:
    """Whether every line of *file* ends in CRLF. False when it does not exist, has no line ending or mixes them."""
    if not file.is_file():
        return False
    content = file.read_bytes()
    windows_endings = content.count(b"\r\n")
    return windows_endings > 0 and windows_endings == content.count(b"\n")


def _with_windows_line_endings(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\n", "\r\n")


def _resolved(path: str) -> Path:
    return Path(path).expanduser().resolve()


def folders_shown(expanded: Iterable[str], whole: Iterable[str]) -> Callable[[str], bool]:
    """Which folders `FileRoots.tree` lists: the *expanded* ones, everything in the *whole* ones, and the way to both.

    The folders directly in an expanded one are listed too, so that opening one of them next needs no wait.
    The paths are only compared with those of listed folders, so one outside the roots shows nothing.
    """
    whole_folders = {Path(path) for path in whole}
    expanded_folders = {Path(path) for path in expanded}
    targets = expanded_folders | whole_folders
    listed = targets.union(*(path.parents for path in targets))

    def is_open(path: str) -> bool:
        folder = Path(path)
        return folder in listed or folder.parent in expanded_folders or not whole_folders.isdisjoint(folder.parents)

    return is_open


class FileRoots:
    """All access to the user's file-root roots goes through this class."""

    def __init__(self, *, repository: FileRootRepository, host_access: bool = False) -> None:
        self._repository = repository
        self._host_access = host_access
        self._roots: list[Path] = []
        self._worktrees: dict[Path, list[Path]] | None = None
        for entry in self._repository.load():
            path = _resolved(entry)
            if path not in self._roots:
                self._roots.append(path)

    # ─── roots management ───

    @property
    def enabled(self) -> bool:
        return any(r.is_dir() for r in self._roots)

    def roots(self) -> list[str]:
        return [str(r) for r in self._roots]

    def add_root(self, path: str) -> Path:
        """Mount *path*, returning the resolved folder."""
        resolved = _resolved(path)
        if not resolved.is_dir():
            raise ValueError(f"Not a directory: {path}")
        if resolved not in self._roots:
            self._roots.append(resolved)
        self._repository.add(str(resolved))
        return resolved

    def mount_repositories_of(self, folders: Iterable[str]) -> list[Path]:
        """Mount the primary checkout (`main_checkout`) of each git repository holding one of *folders*, return the new mounts.

        - Several folders of one repository, its worktrees included, share one mount; a mounted checkout stays as it is
        - A folder outside every git work tree, or a checkout outside the home directory or in a credential store, is never mounted
        - A checkout the user unmounted stays so until `add_root` mounts it
        """
        checkouts = {remembered_main_checkout(Path(folder)) for folder in set(folders)}
        home = Path.home().resolve()
        resolved = {checkout.resolve() for checkout in checkouts if checkout is not None}
        mountable = {checkout for checkout in resolved if checkout.is_relative_to(home) and host_readable(checkout)}
        missing = sorted(mountable - set(self._roots))
        if not missing:
            return []
        added = [Path(folder) for folder in self._repository.add_unless_removed([str(checkout) for checkout in missing])]
        self._roots.extend(added)
        return added

    def remove_root(self, path: str) -> None:
        """Unmount *path*, whatever spelling it was registered in."""
        resolved = _resolved(path)
        self._roots = [r for r in self._roots if r != resolved]
        registered_as = [entry for entry in self._repository.load() if _resolved(entry) == resolved]
        self._repository.remove(str(resolved), registered_as)

    # ─── path safety ───

    def worktrees_of(self, root: Path) -> list[Path]:
        """Linked worktrees of a registered clone root, empty for other roots. Read once per instance."""
        if self._worktrees is None:
            self._worktrees = {candidate: git_worktree.linked_worktree_paths(candidate) for candidate in self._roots}
        return self._worktrees.get(root, [])

    def _accessible_roots(self, target: Path) -> list[Path]:
        """Registered roots holding *target*, else the clone worktrees holding it, read only then."""
        holding = [root for root in self._roots if target.is_relative_to(root)]
        return holding or [worktree for root in self._roots for worktree in self.worktrees_of(root) if target.is_relative_to(worktree)]

    def _root_for(self, path: str) -> Path:
        """Resolve *path*, rejecting anything outside all roots and their worktrees, unless host access reaches it."""
        target = Path(path).expanduser().resolve()
        if (self._host_access and host_readable(target)) or self._accessible_roots(target):
            return target
        raise ValueError(f"Path outside file roots: {path}")

    def contains(self, abs_path: Path) -> bool:
        try:
            self._root_for(str(abs_path))
            return True
        except ValueError:
            return False

    def root_of(self, path: str) -> Path:
        """Innermost registered root or clone worktree, else (host access) any linked git worktree holding *path*, else ValueError."""
        target = Path(path).expanduser().resolve()
        holding = self._accessible_roots(target)
        if not holding and self._host_access and (worktree := linked_worktree_of(target)):
            holding = [worktree]
        if not holding:
            raise ValueError(f"Path outside file roots: {path}")
        return max(holding, key=lambda root: len(root.parts))

    def ceiling_of(self, path: Path) -> Path:
        """`root_of` *path*, else the home directory or the file system's root when only host access reaches it, else ValueError."""
        try:
            return self.root_of(str(path))
        except ValueError:
            target = self._root_for(str(path))
            home = Path.home()
            return home if target.is_relative_to(home.resolve()) else Path(target.anchor)

    def notebook_directory(self, notebook: Path) -> Path:
        """Where the kernel and the chat of *notebook* run: the root or worktree holding it (`root_of`), so repo-relative
        paths resolve, else its folder."""
        try:
            return self.root_of(str(notebook))
        except ValueError:
            return notebook.parent

    # ─── listing ───

    def list_files(self) -> list[dict[str, str]]:
        """Flat, searchable list of every file-root file as ``{path, name}`` (absolute paths) for the picker/attach flow.

        A file under two nested roots is listed once. Both are walked, as the outer one can ignore files of the inner one.
        """
        names = {entry.path: entry.name for root in self._roots if root.is_dir() for entry in walk_files(root)}
        return [{"path": path, "name": names[path]} for path in sorted(names, key=str.lower)]

    def files_under(self, paths: list[str]) -> list[Path]:
        """Files among *paths*, expanding folders recursively. Deduplicated, order kept."""
        found: dict[Path, None] = {}
        for path in paths:
            target = self._root_for(path)
            if target.is_dir():
                found.update(dict.fromkeys(Path(entry.path) for entry in walk_files(target)))
            elif target.is_file():
                found[target] = None
        return list(found)

    def relocate(self, path: str) -> Path | None:
        """Where the missing file *path* moved: the one visible file with its name in the root that held it, else None.

        - Several files with that name are ambiguous, and a path outside every root has no mount to search, so None rather than a guess
        """
        try:
            root = self.root_of(path)
        except ValueError:
            return None
        name = Path(path).name
        matches = {Path(entry.path) for entry in walk_files(root) if entry.name == name} if root.is_dir() else set()
        return matches.pop() if len(matches) == 1 else None

    def resolve_reference(self, path: str) -> Path:
        """`resolve` *path*, following the file to its new place when it moved. FileNotFoundError when it is gone or ambiguous."""
        try:
            return self.resolve(path)
        except FileNotFoundError:
            moved = self.relocate(path)
            if moved is None:
                raise
            return self.resolve(str(moved))

    def tree(self, active_worktrees: Iterable[str] = (), is_open: Callable[[str], bool] | None = None) -> list[dict]:
        """Nested folder/file tree per root for the sidebar FileTree. Empty folders are pruned.

        - A root listed with one of its worktrees in *active_worktrees* shows that worktree's files and path
        - `mount` always holds the registered root path
        - With *is_open* a folder below a root has `children` only when its path is accepted (`folders_shown`)
        """
        active = {Path(path).expanduser().resolve() for path in active_worktrees}
        nodes = []
        for root in self._roots:
            if not root.is_dir():
                continue
            shown = next((worktree for worktree in self.worktrees_of(root) if worktree in active), root) if active else root
            children = build_tree(shown, is_open=is_open)
            nodes.append({"name": root.name, "path": str(shown), "mount": str(root), "type": "root", "children": children})
        return nodes

    # ─── file access ───

    def resolve(self, path: str) -> Path:
        """Validate *path* against the roots and require it to be an existing file."""
        resolved = self._root_for(path)
        if not resolved.is_file():
            raise FileNotFoundError(path)
        return resolved

    def resolve_folder(self, path: str) -> Path:
        """Validate *path* against the roots and require it to be an existing directory."""
        resolved = self._root_for(path)
        if not resolved.is_dir():
            raise NotADirectoryError(path)
        return resolved

    def read(self, path: str) -> str:
        """Return the text content of a file-root file."""
        return self.resolve(path).read_text(encoding="utf-8")

    def write(self, path: str, content: str) -> Path:
        """Replace a file-root file whole or, on a failure, not at all (validated under a file root), returning its resolved path.

        - The file keeps its mode, and a symlink its place: the file it points to is replaced
        - A CRLF file keeps its line endings whichever *content* has, as `read` and the editors hand out LF
        """
        target = self._root_for(path)
        mode = _writable_mode(target)
        if _has_windows_line_endings(target):
            content = _with_windows_line_endings(content)
        write_atomically(target, content.encode("utf-8"), mode=mode)
        return target

    def create(self, path: str, data: str | bytes) -> Path:
        """Create the file-root file *path* with *data*, validated like `write`, returning its resolved path.
        FileExistsError when taken."""
        target = self._root_for(path)
        if isinstance(data, str):
            with target.open("x", encoding="utf-8") as file:
                file.write(data)
        else:
            with target.open("xb") as file:
                file.write(data)
        return target

    def rename(self, path: str, new_name: str) -> Path:
        """Rename the file-root file *path* inside its folder (validated like `write`), returning the new path.

        Raises FileNotFoundError when *path* is no file, FileExistsError when *new_name* is taken
        and ValueError for a name with a separator.
        """
        if not new_name or Path(new_name).name != new_name:
            raise ValueError(f"Invalid file name: {new_name}")
        source = Path(path)
        folder = self._root_for(str(source.parent))
        target = folder / new_name
        self._root_for(str(target))
        entry = folder / source.name
        # The entry itself, not what a symlink points at: renaming a credential store would make it readable
        if not host_readable(entry) and not self._accessible_roots(entry):
            raise ValueError(f"Path outside file roots: {path}")
        if not entry.is_file():
            raise FileNotFoundError(path)
        if target.exists() or target.is_symlink():
            raise FileExistsError(str(target))
        entry.rename(target)
        return target

    def resolve_wiki_content(self, content: str, source_path: str) -> str:
        """Rewrite ``![[embed]]``, ``[[link]]``, and relative images of *content* to standard markdown links to root files."""
        return resolve_wiki_content(content, source_path, self._roots, self.contains)
