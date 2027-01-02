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
| [`__init__.py`](host_files/__init__.py.md)                           | Empty file that marks the folder for work on the host's files as a Python package. |
| [`checkout_watch.py`](host_files/checkout_watch.py.md)               | Watches git checkouts and reports changes of their git state and further saves of changed files. |
| [`disk_files.py`](host_files/disk_files.py.md)                       | Writes files in the mounted folders and records each change so the user's other devices learn of it. |
| [`file_roots.py`](host_files/file_roots.py.md)                       | The mounted host folders of a user: which they are, what lies in them and which paths may be read or written. |
| [`file_roots_repository.py`](host_files/file_roots_repository.py.md) | Stores which folders a user has mounted and which they unmounted, as database rows per user. |
| [`file_search.py`](host_files/file_search.py.md)                     | Fuzzy search over the names and paths of all mounted files, run on the host for clients that cannot rank them all. |
| [`file_walk.py`](host_files/file_walk.py.md)                         | Lists a folder's files the way git would ignore them, for the file tree, file lists and search. |
| [`file_watch.py`](host_files/file_watch.py.md)                       | Reports changed files live from a set of watched files and folders that the caller can swap at any time. |
| [`git_diff.py`](host_files/git_diff.py.md)                           | Computes a folder's uncommitted git changes for the diff viewer: changed files, line counts, patches and both versions. |
| [`host_access.py`](host_files/host_access.py.md)                     | Decides which host files privileged logins may open outside their mounted folders: all but secrets and system folders. |
| [`latex.py`](host_files/latex.py.md)                                 | Builds LaTeX documents with latexmk and finds the root document of a LaTeX project. |
| [`latex_references.py`](host_files/latex_references.py.md)           | Updates the references in a LaTeX project's sources after a file they point to was renamed. |
| [`latex_templates.py`](host_files/latex_templates.py.md)             | Reads the LaTeX template sets and their ready-made slides, and starts new documents from them. |
| [`os_theme.py`](host_files/os_theme.py.md)                           | Turns the user's system-wide colour palette file into CSS that overrides the app's built-in colours |
| [`project_folder.py`](host_files/project_folder.py.md)               | Decides which folder on disk belongs to a project. |
| [`pyproject.toml`](host_files/pyproject.toml.md)                     | Package manifest of the backend's library for reading and writing the host's files. |
| [`synctex.py`](host_files/synctex.py.md)                             | Maps between places in a built LaTeX PDF and lines in its sources, in both directions. |
| [`tex_source.py`](host_files/tex_source.py.md)                       | Text helpers for LaTeX sources: comments, slide (beamer frame) boundaries, image placeholders and words. |
| [`wiki_links.py`](host_files/wiki_links.py.md)                       | Rewrites Obsidian-style embeds, wiki links and relative images in markdown to point at mounted files. |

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
| [`FileRoots`](host_files/file_roots.py.md#interface-FileRoots) | class | ×20 | ×85 |  | `src/lib/host_files/file_roots.py:69-296` |
| [`DiskFiles`](host_files/disk_files.py.md#interface-DiskFiles) | class | ×6 | ×13 |  | `src/lib/host_files/disk_files.py:48-93` |
| [`project_folder`](host_files/project_folder.py.md#interface-project_folder) | function | ×4 | ×4 |  | `src/lib/host_files/project_folder.py:22-25` |
| [`FileWatcher`](host_files/file_watch.py.md#interface-FileWatcher) | class | ×2 | ×5 | Tells *on_change* the changed paths of one watch set, spelled as the caller gave them. | `src/lib/host_files/file_watch.py:122-206` |
| [`PostgresFileRootRepository`](host_files/file_roots_repository.py.md#interface-PostgresFileRootRepository) | class | ×2 | ×2 |  | `src/lib/host_files/file_roots_repository.py:40-90` |
| [`belongs_to`](host_files/project_folder.py.md#interface-belongs_to) | function | ×2 | ×2 | Whether the project is linked to *folder*, or is unlinked and named like it. | `src/lib/host_files/project_folder.py:15-19` |
| [`CheckoutReport`](host_files/checkout_watch.py.md#interface-CheckoutReport) | class | ×1 | ×1 | What the watch tells of a checkout. | `src/lib/host_files/checkout_watch.py:45-55` |
| [`CheckoutWatcher`](host_files/checkout_watch.py.md#interface-CheckoutWatcher) | class | ×1 | ×2 | Watches a set of checkouts and tells *on_report* about each by the path the caller gave. | `src/lib/host_files/checkout_watch.py:262-305` |
| [`FileGoneError`](host_files/disk_files.py.md#interface-FileGoneError) | class | ×1 | ×1 | The file a text was made from is not there any more. | `src/lib/host_files/disk_files.py:21-22` |
| [`all_mounted_folders`](host_files/file_roots_repository.py.md#interface-all_mounted_folders) | function | ×1 | ×1 | The mounted folders of every user as registered, some with `~` for the home directory. | `src/lib/host_files/file_roots_repository.py:14-18` |
| [`build_tree`](host_files/file_walk.py.md#interface-build_tree) | function | ×1 | ×1 | Nodes of the folders and files below *directory*, folders first. Folders without listed files are left out. | `src/lib/host_files/file_walk.py:173-193` |
| [`fill_placeholder`](host_files/tex_source.py.md#interface-fill_placeholder) | function | ×1 | ×1 | *line* with *path* in place of its first image placeholder, None without one. | `src/lib/host_files/tex_source.py:71-74` |
| [`folders_shown`](host_files/file_roots.py.md#interface-folders_shown) | function | ×1 | ×1 | The folders a tree lists: *expanded* ones and the folders directly in them, all in *whole* ones, and the way to both. | `src/lib/host_files/file_roots.py:55-66` |
| [`frame_insertion`](host_files/tex_source.py.md#interface-frame_insertion) | function | ×1 | ×1 | Place a new beamer *frame* after the frame around the cursor, else below the cursor. | `src/lib/host_files/tex_source.py:51-68` |
| [`holds_root_document`](host_files/latex.py.md#interface-holds_root_document) | function | ×1 | ×1 |  | `src/lib/host_files/latex.py:396-397` |
| [`list_directories`](host_files/host_access.py.md#interface-list_directories) | function | ×1 | ×1 | The resolved *path* anywhere on the host, `~` expanded, and the names of its subdirectories, hidden ones included. | `src/lib/host_files/host_access.py:93-100` |
| [`prepare_search`](host_files/file_search.py.md#interface-prepare_search) | function | ×1 | ×1 | List the files now, so that the first search need not wait for it. | `src/lib/host_files/file_search.py:67-69` |
| [`render_theme_css`](host_files/os_theme.py.md#interface-render_theme_css) | function | ×1 | ×1 | CSS that overrides the app's own color variables, None when there is no usable palette file. | `src/lib/host_files/os_theme.py:12-24` |
| [`search_files`](host_files/file_search.py.md#interface-search_files) | function | ×1 | ×1 | The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in… | `src/lib/host_files/file_search.py:89-105` |
| [`walk_files`](host_files/file_walk.py.md#interface-walk_files) | function | ×1 | ×1 | Yield the listed files at any depth below *base*. | `src/lib/host_files/file_walk.py:148-155` |

**`FileRoots`** · `src/lib/host_files/file_roots.py:69-296` · class · ×20 files · ×85 uses

```python
class FileRoots
```

**`DiskFiles`** · `src/lib/host_files/disk_files.py:48-93` · class · ×6 files · ×13 uses

```python
class DiskFiles
```

**`project_folder`** · `src/lib/host_files/project_folder.py:22-25` · function · ×4 files · ×4 uses

```python
def project_folder(slug: str, linked_root: str | None, mounts: Iterable[str]) -> str | None
```

**`FileWatcher`** · `src/lib/host_files/file_watch.py:122-206` · class · ×2 files · ×5 uses

```python
class FileWatcher
```

Tells *on_change* the changed paths of one watch set, spelled as the caller gave them.

**`PostgresFileRootRepository`** · `src/lib/host_files/file_roots_repository.py:40-90` · class · ×2 files · ×2 uses

```python
class PostgresFileRootRepository
```

**`belongs_to`** · `src/lib/host_files/project_folder.py:15-19` · function · ×2 files · ×2 uses

```python
def belongs_to(slug: str, linked_root: str | None, folder: str) -> bool
```

Whether the project is linked to *folder*, or is unlinked and named like it.

**`CheckoutReport`** · `src/lib/host_files/checkout_watch.py:45-55` · class · ×1 files · ×1 uses

```python
class CheckoutReport(StrEnum)
```

What the watch tells of a checkout.

- `CHANGED`: git's status, the commit or a branch differs, or the watch just started
- `SAVED`: the git state is the same, but a file that counts as changed was written again
- `UNWATCHED`: more than `MAX_FOLDERS` folders, the last report of this checkout

**`CheckoutWatcher`** · `src/lib/host_files/checkout_watch.py:262-305` · class · ×1 files · ×2 uses

```python
class CheckoutWatcher
```

Watches a set of checkouts and tells *on_report* about each by the path the caller gave.

**`FileGoneError`** · `src/lib/host_files/disk_files.py:21-22` · class · ×1 files · ×1 uses

```python
class FileGoneError(Exception)
```

The file a text was made from is not there any more.

**`all_mounted_folders`** · `src/lib/host_files/file_roots_repository.py:14-18` · function · ×1 files · ×1 uses

```python
def all_mounted_folders(pool: ConnectionPool) -> list[str]
```

The mounted folders of every user as registered, some with `~` for the home directory.

**`build_tree`** · `src/lib/host_files/file_walk.py:173-193` · function · ×1 files · ×1 uses

```python
def build_tree(
    directory: Path | str, inherited: _IgnoreLayers = (), is_open: Callable[[str], bool] | None = None
) -> list[dict]
```

Nodes of the folders and files below *directory*, folders first. Folders without listed files are left out.

With *is_open* only folders whose path it accepts have `children`.

**`fill_placeholder`** · `src/lib/host_files/tex_source.py:71-74` · function · ×1 files · ×1 uses

```python
def fill_placeholder(line: str, path: str) -> str | None
```

*line* with *path* in place of its first image placeholder, None without one.

**`folders_shown`** · `src/lib/host_files/file_roots.py:55-66` · function · ×1 files · ×1 uses

```python
def folders_shown(expanded: Iterable[str], whole: Iterable[str]) -> Callable[[str], bool]
```

The folders a tree lists: *expanded* ones and the folders directly in them, all in *whole* ones, and the way to both.

**`frame_insertion`** · `src/lib/host_files/tex_source.py:51-68` · function · ×1 files · ×1 uses

```python
def frame_insertion(lines: list[str], cursor_row: int, frame: list[str]) -> FrameInsertion
```

Place a new beamer *frame* after the frame around the cursor, else below the cursor.

From the preamble or behind the document it goes to the document's end, or right below `\begin{document}` when the end is
missing. Blank lines part it from its neighbours, the cursor lands on its `\begin{frame}` line.

**`holds_root_document`** · `src/lib/host_files/latex.py:396-397` · function · ×1 files · ×1 uses

```python
def holds_root_document(folder: Path) -> bool
```

**`list_directories`** · `src/lib/host_files/host_access.py:93-100` · function · ×1 files · ×1 uses

```python
def list_directories(path: str) -> tuple[Path, list[str]]
```

The resolved *path* anywhere on the host, `~` expanded, and the names of its subdirectories, hidden ones included.

**`prepare_search`** · `src/lib/host_files/file_search.py:67-69` · function · ×1 files · ×1 uses

```python
def prepare_search(roots: FileRoots) -> None
```

List the files now, so that the first search need not wait for it.

**`render_theme_css`** · `src/lib/host_files/os_theme.py:12-24` · function · ×1 files · ×1 uses

```python
def render_theme_css() -> str | None
```

CSS that overrides the app's own color variables, None when there is no usable palette file.

**`search_files`** · `src/lib/host_files/file_search.py:89-105` · function · ×1 files · ×1 uses

```python
def search_files(roots: FileRoots, query: str, folder: str | None, limit: int) -> list[dict[str, str]]
```

The *limit* best matches of *query* as ``{path, name}``, best first. Within *folder* only its files, by their path in it.

**`walk_files`** · `src/lib/host_files/file_walk.py:148-155` · function · ×1 files · ×1 uses

```python
def walk_files(base: Path | str, inherited: _IgnoreLayers = ()) -> Iterator[os.DirEntry]
```

Yield the listed files at any depth below *base*.
