# `src/lib/host_files`

Reads, lists, watches and writes the host's files and mounted folders, and builds LaTeX projects.

These modules are how the app works with real files on the host's disk: the folders a user mounted, their git changes, and LaTeX sources with their builds and templates. The backend's routes and other packages of `src/lib` call them. Of the database package only the change log's user scope is imported, and only for type checking.

## Boundaries

- May import the `foundation` package, and from `storage` only `UserScope` under `TYPE_CHECKING`; the root's `pyproject.toml` holds and checks the rule

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                                 | Description |
| -------------------------------------------------------------------- | --- |
| [`__init__.py`](host_files/__init__.py.md)                           | ? |
| [`checkout_watch.py`](host_files/checkout_watch.py.md)               | Watches git checkouts and reports changes of their git state and further saves of changed files. |
| [`disk_files.py`](host_files/disk_files.py.md)                       | Writes of file-root files that tell the user's other devices. |
| [`file_roots.py`](host_files/file_roots.py.md)                       | The mounted host folders of a user: which they are, what lies in them and which paths may be read or written. |
| [`file_roots_repository.py`](host_files/file_roots_repository.py.md) | Stores which folders a user has mounted and which they unmounted, as database rows per user. |
| [`file_search.py`](host_files/file_search.py.md)                     | Fuzzy search over the names and paths of all mounted files, run on the host for clients that cannot rank them all. |
| [`file_walk.py`](host_files/file_walk.py.md)                         | Lists a folder's files the way git would ignore them, for the file tree, file lists and search. |
| [`file_watch.py`](host_files/file_watch.py.md)                       | Reports changed files live from a set of watched files and folders that the caller can swap at any time. |
| [`git_diff.py`](host_files/git_diff.py.md)                           | Computes a folder's uncommitted git changes for the diff viewer: changed files, line counts, patches and both versions. |
| [`host_access.py`](host_files/host_access.py.md)                     | Decides which host files privileged logins may open outside their mounted folders: all but secrets and system folders. |
| [`latex.py`](host_files/latex.py.md)                                 | Builds LaTeX documents with latexmk and finds the root document of a LaTeX project. |
| [`latex_references.py`](host_files/latex_references.py.md)           | Repoints the references a LaTeX project holds to a file that was renamed. |
| [`latex_templates.py`](host_files/latex_templates.py.md)             | LaTeX template sets in `templates/latex`: Beamer presentations with slide primitives and plain document templates such… |
| [`os_theme.py`](host_files/os_theme.py.md)                           | Turns the user's system-wide colour palette file into CSS that overrides the app's built-in colours |
| [`project_folder.py`](host_files/project_folder.py.md)               | Which folder on disk is a project's: the one the user linked, else the mount named like the project's slug. |
| [`pyproject.toml`](host_files/pyproject.toml.md)                     | ? |
| [`synctex.py`](host_files/synctex.py.md)                             | SyncTeX lookups between a built PDF and its LaTeX sources. |
| [`tex_source.py`](host_files/tex_source.py.md)                       | Plain-text helpers for LaTeX sources. |
| [`wiki_links.py`](host_files/wiki_links.py.md)                       | Obsidian-style markdown to standard markdown: `![[embed]]`, `[[link]]` and relative images point at mounted files. |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/foundation/`](foundation.md)
- [`src/lib/storage/`](storage.md)

## Imported by

- [`factory/`](../../factory.md)
- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)
- [`src/lib/content/`](content.md)
- [`src/lib/host_programs/`](host_programs.md)
- [`src/lib/threads/`](threads.md)
- [`templates/latex/`](../../templates/latex.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileRoots`](host_files/file_roots.py.md#interface-FileRoots) | class | ×20 | ×85 | All access to the user's file-root roots goes through this class. | `src/lib/host_files/file_roots.py:85-327` |
| [`DiskFiles`](host_files/disk_files.py.md#interface-DiskFiles) | class | ×6 | ×13 | Creates and overwrites files under the file roots and records the change. | `src/lib/host_files/disk_files.py:23-68` |
| [`project_folder`](host_files/project_folder.py.md#interface-project_folder) | function | ×4 | ×4 | The project's linked root, else the first mount named like it, else None. | `src/lib/host_files/project_folder.py:24-28` |
| [`FileWatcher`](host_files/file_watch.py.md#interface-FileWatcher) | class | ×2 | ×4 | Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole. | `src/lib/host_files/file_watch.py:131-213` |
| [`PostgresFileRootRepository`](host_files/file_roots_repository.py.md#interface-PostgresFileRootRepository) | class | ×2 | ×2 | The registry is ``vault_roots`` rows for one authenticated user. | `src/lib/host_files/file_roots_repository.py:41-99` |
| [`belongs_to`](host_files/project_folder.py.md#interface-belongs_to) | function | ×2 | ×2 | Whether the project is linked to *folder*, or is unlinked and named like it. | `src/lib/host_files/project_folder.py:17-21` |
| [`CheckoutReport`](host_files/checkout_watch.py.md#interface-CheckoutReport) | class | ×1 | ×1 | What the watch tells of a checkout. | `src/lib/host_files/checkout_watch.py:55-60` |
| [`CheckoutWatcher`](host_files/checkout_watch.py.md#interface-CheckoutWatcher) | class | ×1 | ×2 | Tells *on_report* of the checkouts of one watch set, by the paths the caller gave; `replace` swaps the set. | `src/lib/host_files/checkout_watch.py:265-308` |
| [`all_mounted_folders`](host_files/file_roots_repository.py.md#interface-all_mounted_folders) | function | ×1 | ×1 | The mounted folders of every user, as registered: `~` may stand for the home directory. | `src/lib/host_files/file_roots_repository.py:18-22` |
| [`build_tree`](host_files/file_walk.py.md#interface-build_tree) | function | ×1 | ×1 | Folder and file nodes below *directory*, folders without listed files pruned. | `src/lib/host_files/file_walk.py:193-214` |
| [`fill_placeholder`](host_files/tex_source.py.md#interface-fill_placeholder) | function | ×1 | ×1 | *line* with its first `PLACEHOLDER` replaced by *path* taken literally, None without one. | `src/lib/host_files/tex_source.py:82-85` |
| [`folders_shown`](host_files/file_roots.py.md#interface-folders_shown) | function | ×1 | ×1 | Which folders `FileRoots.tree` lists: the *expanded* ones, everything in the *whole* ones, and the way to both. | `src/lib/host_files/file_roots.py:67-82` |
| [`frame_insertion`](host_files/tex_source.py.md#interface-frame_insertion) | function | ×1 | ×1 | Place the beamer *frame* in the source *lines* whose cursor is on *cursor_row*. | `src/lib/host_files/tex_source.py:61-79` |
| [`holds_root_document`](host_files/latex.py.md#interface-holds_root_document) | function | ×1 | ×1 | Whether *folder* itself holds a root `.tex` document, so it is a LaTeX project folder. | `src/lib/host_files/latex.py:430-432` |
| [`list_directories`](host_files/host_access.py.md#interface-list_directories) | function | ×1 | ×1 | Resolve *path* (`~` expanded) and list its subdirectory names, hidden ones included. | `src/lib/host_files/host_access.py:101-112` |
| [`prepare_search`](host_files/file_search.py.md#interface-prepare_search) | function | ×1 | ×1 | Have a listing ready for the searches about to come. | `src/lib/host_files/file_search.py:70-72` |
| [`render_theme_css`](host_files/os_theme.py.md#interface-render_theme_css) | function | ×1 | ×1 | CSS overriding the fallback scheme, or None when there is no usable palette file. | `src/lib/host_files/os_theme.py:16-28` |
| [`search_files`](host_files/file_search.py.md#interface-search_files) | function | ×1 | ×1 | The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in… | `src/lib/host_files/file_search.py:92-108` |
| [`walk_files`](host_files/file_walk.py.md#interface-walk_files) | function | ×1 | ×1 | Yield listed files below *base*, skipping ignored entries and not following directory symlinks. | `src/lib/host_files/file_walk.py:168-175` |

**`FileRoots`** · `src/lib/host_files/file_roots.py:85-327` · class · ×20 files · ×85 uses

```python
class FileRoots
```

All access to the user's file-root roots goes through this class.

**`DiskFiles`** · `src/lib/host_files/disk_files.py:23-68` · class · ×6 files · ×13 uses

```python
class DiskFiles
```

Creates and overwrites files under the file roots and records the change.

**`project_folder`** · `src/lib/host_files/project_folder.py:24-28` · function · ×4 files · ×4 uses

```python
def project_folder(slug: str, linked_root: str | None, mounts: Iterable[str]) -> str | None
```

The project's linked root, else the first mount named like it, else None.

**`FileWatcher`** · `src/lib/host_files/file_watch.py:131-213` · class · ×2 files · ×4 uses

```python
class FileWatcher
```

Reports changed paths to *on_change* for one watch set that `replace` swaps as a whole.

Every watch blocks a thread of its own, started here and never taken from the event loop's executor or anyio's shared
pool, which sync routes depend on. A watch ends within a polling step of its folder leaving the set or `close`.

**`PostgresFileRootRepository`** · `src/lib/host_files/file_roots_repository.py:41-99` · class · ×2 files · ×2 uses

```python
class PostgresFileRootRepository
```

The registry is ``vault_roots`` rows for one authenticated user.

Stored paths are whatever spelling the caller registered; ``FileRoots``
re-resolves them on load, so a row migrated from another host is resolved
against *this* host's filesystem.

**`belongs_to`** · `src/lib/host_files/project_folder.py:17-21` · function · ×2 files · ×2 uses

```python
def belongs_to(slug: str, linked_root: str | None, folder: str) -> bool
```

Whether the project is linked to *folder*, or is unlinked and named like it.

**`CheckoutReport`** · `src/lib/host_files/checkout_watch.py:55-60` · class · ×1 files · ×1 uses

```python
class CheckoutReport(StrEnum)
```

What the watch tells of a checkout.

**`CheckoutWatcher`** · `src/lib/host_files/checkout_watch.py:265-308` · class · ×1 files · ×2 uses

```python
class CheckoutWatcher
```

Tells *on_report* of the checkouts of one watch set, by the paths the caller gave; `replace` swaps the set.

**`all_mounted_folders`** · `src/lib/host_files/file_roots_repository.py:18-22` · function · ×1 files · ×1 uses

```python
def all_mounted_folders(pool: ConnectionPool) -> list[str]
```

The mounted folders of every user, as registered: `~` may stand for the home directory.

**`build_tree`** · `src/lib/host_files/file_walk.py:193-214` · function · ×1 files · ×1 uses

```python
def build_tree(
    directory: Path | str, inherited: _IgnoreLayers = (), is_open: Callable[[str], bool] | None = None
) -> list[dict]
```

Folder and file nodes below *directory*, folders without listed files pruned.

With *is_open*, only the folders whose path it accepts have `children`: the others are not listed.

**`fill_placeholder`** · `src/lib/host_files/tex_source.py:82-85` · function · ×1 files · ×1 uses

```python
def fill_placeholder(line: str, path: str) -> str | None
```

*line* with its first `PLACEHOLDER` replaced by *path* taken literally, None without one.

**`folders_shown`** · `src/lib/host_files/file_roots.py:67-82` · function · ×1 files · ×1 uses

```python
def folders_shown(expanded: Iterable[str], whole: Iterable[str]) -> Callable[[str], bool]
```

Which folders `FileRoots.tree` lists: the *expanded* ones, everything in the *whole* ones, and the way to both.

The folders directly in an expanded one are listed too, so that opening one of them next needs no wait.
The paths are only compared with those of listed folders, so one outside the roots shows nothing.

**`frame_insertion`** · `src/lib/host_files/tex_source.py:61-79` · function · ×1 files · ×1 uses

```python
def frame_insertion(lines: list[str], cursor_row: int, frame: list[str]) -> FrameInsertion
```

Place the beamer *frame* in the source *lines* whose cursor is on *cursor_row*.

It goes after the frame enclosing the cursor, else below the cursor. From the preamble it goes before `\end{document}`
(below `\begin{document}` without one), from `\end{document}` or after it right before it. A blank line parts it from a
non-blank neighbour, the cursor lands on its `\begin{frame}` line (its first without one).

**`holds_root_document`** · `src/lib/host_files/latex.py:430-432` · function · ×1 files · ×1 uses

```python
def holds_root_document(folder: Path) -> bool
```

Whether *folder* itself holds a root `.tex` document, so it is a LaTeX project folder.

**`list_directories`** · `src/lib/host_files/host_access.py:101-112` · function · ×1 files · ×1 uses

```python
def list_directories(path: str) -> tuple[Path, list[str]]
```

Resolve *path* (`~` expanded) and list its subdirectory names, hidden ones included.

- Used to pick a new root, so it browses the whole host, not only registered roots
- Raises NotADirectoryError for a missing or non-directory path, PermissionError when unreadable

**`prepare_search`** · `src/lib/host_files/file_search.py:70-72` · function · ×1 files · ×1 uses

```python
def prepare_search(roots: FileRoots) -> None
```

Have a listing ready for the searches about to come.

**`render_theme_css`** · `src/lib/host_files/os_theme.py:16-28` · function · ×1 files · ×1 uses

```python
def render_theme_css(path: Path = PALETTE_FILE) -> str | None
```

CSS overriding the fallback scheme, or None when there is no usable palette file.

**`search_files`** · `src/lib/host_files/file_search.py:92-108` · function · ×1 files · ×1 uses

```python
def search_files(roots: FileRoots, query: str, folder: str | None, limit: int) -> list[dict[str, str]]
```

The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in it.

**`walk_files`** · `src/lib/host_files/file_walk.py:168-175` · function · ×1 files · ×1 uses

```python
def walk_files(base: Path | str, inherited: _IgnoreLayers = ()) -> Iterator[os.DirEntry]
```

Yield listed files below *base*, skipping ignored entries and not following directory symlinks.
