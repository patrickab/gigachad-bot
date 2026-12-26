# `src/lib/file_walk.py`

Lists the files of a folder for the file tree and picker, leaving out git-ignored files, build output and app internals.

Consumes:
- `.gitignore` files from the listed folder downward
- The LaTeX module's rules for what counts as build output
- pathspec's verdict on a path, and the regular expression text of each of its patterns

Provides:
- A recursive file iterator and a nested tree, folders first and without empty folders
- A tree can leave chosen folders closed: they come without children, only when they hold a listed file at any depth, and marked when a `.tex` file lies directly in them
- A `.gitignore` line pathspec rejects is logged with its file and ignores nothing; the file's other lines still apply

Invariants:
- The last matching pattern wins and deeper `.gitignore` files override shallower ones, as in git
- An ignored folder is never entered, so nothing inside it can be re-included
- Directory symlinks are never followed
- The combined expression of a `.gitignore` matches every path one of its patterns matches: a path it misses never reaches pathspec

State:
- Process-wide cache of compiled `.gitignore` files keyed by path and stat values, cleared whole at 1024 entries

Facts:
- pathspec raises `ValueError` for a lone `!` or a trailing backslash but `re.error` for a reversed range such as `[z-a]`; both are caught per line
- An invalid line is logged when its file is compiled, not on listings served from the cache
- pathspec tests patterns one by one, so one combined expression per `.gitignore` first sorts out the paths no pattern matches
- The combined expression drops pathspec's internal group name `ps_d`, which cannot repeat in one expression; a pathspec release that names groups differently makes compiling fail with `re.error`
- `.gitignore` files above the listed folder are not read, so listing a subfolder can show files its repository ignores
- Linked git worktrees below the listed folder are dropped because they repeat the clone; the listed folder itself may be one
- Submodules stay listed while their `.git` file points into `.git/modules/`; a pointer with `/worktrees/` in it marks the folder as a linked worktree and drops it
- The build output rule is repeated here against the scanned siblings to save a stat per entry; keep it in line with `latex.is_build_output`
- Paths are sliced as strings because pathlib's `relative_to` was most of a listing's cost
- Unreadable folders list as empty instead of raising

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/latex.py`](latex.py.md)

## Imported by

- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/schemas.py`](../backend/routes/schemas.py.md)
- [`src/lib/file_roots.py`](file_roots.py.md)
- [`src/lib/wiki_links.py`](wiki_links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`walk_files`](#interface-walk_files) | function | ×3 | ×5 | Yield listed files below *base*, skipping ignored entries and not following directory symlinks. | `src/lib/file_walk.py:168-175` |
| [`build_tree`](#interface-build_tree) | function | ×2 | ×2 | Folder and file nodes below *directory*, folders without listed files pruned. | `src/lib/file_walk.py:193-214` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/file_walk.py:30` |

<a id="interface-walk_files"></a>

**`walk_files`** · `src/lib/file_walk.py:168-175` · function · ×3 files · ×5 uses

```python
def walk_files(base: Path | str, inherited: _IgnoreLayers = ()) -> Iterator[os.DirEntry]
```

Yield listed files below *base*, skipping ignored entries and not following directory symlinks.

<a id="interface-build_tree"></a>

**`build_tree`** · `src/lib/file_walk.py:193-214` · function · ×2 files · ×2 uses

```python
def build_tree(
    directory: Path | str, inherited: _IgnoreLayers = (), is_open: Callable[[str], bool] | None = None
) -> list[dict]
```

Folder and file nodes below *directory*, folders without listed files pruned.

With *is_open*, only the folders whose path it accepts have `children`: the others are not listed.

<a id="interface-log"></a>

**`log`** · `src/lib/file_walk.py:30` · constant · ×0 files · ×0 uses

```python
log
```
