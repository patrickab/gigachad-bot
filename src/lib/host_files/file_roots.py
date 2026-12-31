"""A user's file roots: the host folders they mounted, and the only way to list, read and write files in them.

- Listings leave out what `.gitignore` files ignore; a path given explicitly only has to lie in a root
- A mounted git clone also admits its worktrees
- With host access the rest of the file system is reachable too, except credentials and system runtime folders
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
from lib.host_files.host_access import host_readable, worktree_or_submodule_of
from lib.host_files.wiki_links import resolve_wiki_content

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from lib.host_files.file_roots_repository import FileRootRepository


def _writable_mode(file: Path) -> int | None:
    """The permission bits of *file*, None when it does not exist yet. PermissionError when it is write-protected."""
    if not file.exists():
        return None
    # Replacing a file whole would succeed without write permission on it
    if not os.access(file, os.W_OK):
        raise PermissionError(f"File is write-protected: {file}")
    return stat.S_IMODE(file.stat().st_mode)


def _has_windows_line_endings(file: Path) -> bool:
    """Whether every line ending of *file* is CRLF. False when it does not exist or has none."""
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
    """The folders a tree lists: *expanded* ones and the folders directly in them, all in *whole* ones, and the way to both."""
    whole_folders = {Path(path) for path in whole}
    expanded_folders = {Path(path) for path in expanded}
    targets = expanded_folders | whole_folders
    listed = targets.union(*(path.parents for path in targets))

    def is_open(path: str) -> bool:
        folder = Path(path)
        return folder in listed or folder.parent in expanded_folders or not whole_folders.isdisjoint(folder.parents)

    return is_open


class FileRoots:
    def __init__(self, *, repository: FileRootRepository, host_access: bool = False) -> None:
        self._repository = repository
        self._host_access = host_access
        self._roots: list[Path] = []
        self._worktrees: dict[Path, list[Path]] | None = None
        for entry in self._repository.load():
            path = _resolved(entry)
            if path not in self._roots:
                self._roots.append(path)

    @property
    def enabled(self) -> bool:
        return any(r.is_dir() for r in self._roots)

    def roots(self) -> list[str]:
        return [str(r) for r in self._roots]

    def add_root(self, path: str) -> Path:
        """Mount *path* and return the resolved folder."""
        resolved = _resolved(path)
        if not resolved.is_dir():
            raise ValueError(f"Not a directory: {path}")
        if resolved not in self._roots:
            self._roots.append(resolved)
        self._repository.add(str(resolved))
        return resolved

    def mount_repositories_of(self, folders: Iterable[str]) -> list[Path]:
        """Mount the main checkout of each git repository that holds one of *folders* and return the new mounts.

        Left out are checkouts outside the home directory, in a credential store, or unmounted by the user before.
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
        """Unmount *path*, however its registered path is spelled."""
        resolved = _resolved(path)
        self._roots = [r for r in self._roots if r != resolved]
        registered_as = [entry for entry in self._repository.load() if _resolved(entry) == resolved]
        self._repository.remove(str(resolved), registered_as)

    def worktrees_of(self, root: Path) -> list[Path]:
        """Linked worktrees of a mounted clone, empty for anything else."""
        if self._worktrees is None:
            self._worktrees = {candidate: git_worktree.linked_worktree_paths(candidate) for candidate in self._roots}
        return self._worktrees.get(root, [])

    def _accessible_roots(self, target: Path) -> list[Path]:
        """The mounts that hold *target*, else the worktrees of mounted clones that do."""
        if holding := [root for root in self._roots if target.is_relative_to(root)]:
            return holding
        if worktree := git_worktree.confirmed_worktree(target, self._roots):
            return [worktree]
        # A record may name a folder whose `.git` file does not point back: only reading every record finds that
        return [worktree for root in self._roots for worktree in self.worktrees_of(root) if target.is_relative_to(worktree)]

    def _root_for(self, path: str) -> Path:
        """Resolve *path*. ValueError when neither a root, a worktree of one nor host access reaches it."""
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
        """The innermost root or worktree that holds *path*, ValueError when there is none.

        With host access a linked worktree or submodule outside every mount counts too.
        """
        target = Path(path).expanduser().resolve()
        holding = self._accessible_roots(target)
        if not holding and self._host_access and (checkout := worktree_or_submodule_of(target)):
            holding = [checkout]
        if not holding:
            raise ValueError(f"Path outside file roots: {path}")
        return max(holding, key=lambda root: len(root.parts))

    def ceiling_of(self, path: Path) -> Path:
        """`root_of` *path*, or the home directory or `/` when only host access reaches it. ValueError when nothing does."""
        try:
            return self.root_of(str(path))
        except ValueError:
            target = self._root_for(str(path))
            home = Path.home()
            return home if target.is_relative_to(home.resolve()) else Path(target.anchor)

    def notebook_directory(self, notebook: Path) -> Path:
        """Where the kernel and the chat of *notebook* run: the root or worktree that holds it, else its folder."""
        try:
            return self.root_of(str(notebook))
        except ValueError:
            return notebook.parent

    def list_files(self) -> list[dict[str, str]]:
        """Every listed file as `{path, name}`, sorted by its absolute path. A file in two nested roots appears once."""
        # Nested roots are both walked: the outer one can ignore files of the inner one
        names = {entry.path: entry.name for root in self._roots if root.is_dir() for entry in walk_files(root)}
        return [{"path": path, "name": names[path]} for path in sorted(names, key=str.lower)]

    def files_under(self, paths: list[str]) -> list[Path]:
        """The files among *paths* and all listed files in the folders among them, each once and in order."""
        found: dict[Path, None] = {}
        for path in paths:
            target = self._root_for(path)
            if target.is_dir():
                found.update(dict.fromkeys(Path(entry.path) for entry in walk_files(target)))
            elif target.is_file():
                found[target] = None
        return list(found)

    def relocate(self, path: str) -> Path | None:
        """Where the missing file *path* moved within its root. None unless exactly one listed file has its name."""
        try:
            root = self.root_of(path)
        except ValueError:
            return None
        name = Path(path).name
        matches = {Path(entry.path) for entry in walk_files(root) if entry.name == name} if root.is_dir() else set()
        return matches.pop() if len(matches) == 1 else None

    def resolve_reference(self, path: str) -> Path:
        """`resolve` *path*, or the place `relocate` finds for it. FileNotFoundError when there is neither."""
        try:
            return self.resolve(path)
        except FileNotFoundError:
            moved = self.relocate(path)
            if moved is None:
                raise
            return self.resolve(str(moved))

    def tree(self, active_worktrees: Iterable[str] = (), is_open: Callable[[str], bool] | None = None) -> list[dict]:
        """One node per root with its files and folders nested in `children`. Folders without listed files are left out.

        - A root with a worktree in *active_worktrees* shows that worktree's path and files; `mount` keeps the root's path
        - With *is_open* only folders whose path it accepts have `children`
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

    def resolve(self, path: str) -> Path:
        """The existing file *path*. ValueError outside the roots, FileNotFoundError when it is no file."""
        resolved = self._root_for(path)
        if not resolved.is_file():
            raise FileNotFoundError(path)
        return resolved

    def resolve_folder(self, path: str) -> Path:
        """The existing folder *path*. ValueError outside the roots, NotADirectoryError when it is no folder."""
        resolved = self._root_for(path)
        if not resolved.is_dir():
            raise NotADirectoryError(path)
        return resolved

    def read(self, path: str) -> str:
        return self.resolve(path).read_text(encoding="utf-8")

    def write(self, path: str, content: str) -> Path:
        """Create or replace the file *path* whole, or on a failure not at all, and return its resolved path.

        - The file keeps its mode, and a symlink stays: the file it points to is replaced
        - A file with CRLF line endings keeps them, whichever *content* has
        """
        target = self._root_for(path)
        mode = _writable_mode(target)
        if _has_windows_line_endings(target):
            content = _with_windows_line_endings(content)
        write_atomically(target, content.encode("utf-8"), mode=mode)
        return target

    def create(self, path: str, data: str | bytes) -> Path:
        """Create the file *path* and return its resolved path. FileExistsError when it is taken."""
        target = self._root_for(path)
        if isinstance(data, str):
            with target.open("x", encoding="utf-8") as file:
                file.write(data)
        else:
            with target.open("xb") as file:
                file.write(data)
        return target

    def rename(self, path: str, new_name: str) -> Path:
        """Rename the file *path* inside its folder and return the new path.

        ValueError when *new_name* is no plain file name, FileExistsError when it is taken.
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
        """Rewrite the wiki links of *content*, read at *source_path*, to standard markdown links to root files."""
        return resolve_wiki_content(content, source_path, self._roots, self.contains)
