# `src/lib/file_roots.py`

Guards and serves every access to the folders a user has mounted: listing, reading, writing and renaming their files.

A file root is a folder on the host that a user registered, such as a git clone or an Obsidian vault. The app works on the real files there instead of copies, so every path coming from the UI has to pass one check that it lies inside a root. The sidebar tree, the file picker, chat attachments and saves all rely on that check.

Consumes:
- The user's list of root paths from a file root repository, loaded once when the object is created
- Git's worktree listing, so a mounted clone also admits files in its linked worktrees
- The host access rules, which let some logins reach their home directory minus credential stores

Provides:
- A path check (roots, their worktrees, optionally home) that raises ValueError for anything outside
- Ignore-aware flat lists and trees of the mounted files, always with absolute paths
- Following a moved file by its name inside the root that held it
- Automatic mounting of the primary checkout of git repositories that hold given folders

Invariants:
- Every read, write, create and rename resolves symlinks first and checks the resolved path
- Explicit paths are checked against the roots only; `.gitignore` filters listings, never direct access
- Relocation answers only when exactly one visible file has the name; several matches count as not found

State:
- The root list lives in memory per instance and is saved whole on every change
- The worktree listing is cached per instance, so worktrees created later are not seen by the same object

Facts:
- The picker lists a file under nested roots once, but every root is still walked: an outer root's `.gitignore` can hide files the inner root shows
- The tree shows nested roots in full, so a file appears under each of them
- The tree can show a worktree's files in place of the clone's; the node's `mount` still names the registered root
- `create` fails on an existing file, `write` overwrites it without any revision check
- Worktrees are looked up only when no registered root holds the path, which keeps git calls rare
- A clone whose worktrees git cannot list is treated as having none, without an error

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/file_roots_repository.py`](file_roots_repository.py.md)
- [`src/lib/file_walk.py`](file_walk.py.md)
- [`src/lib/git.py`](git.py.md)
- [`src/lib/git_worktree.py`](git_worktree.py.md)
- [`src/lib/host_access.py`](host_access.py.md)
- [`src/lib/wiki_links.py`](wiki_links.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../backend/routes/documents.py.md)
- [`src/backend/routes/file_attach.py`](../backend/routes/file_attach.py.md)
- [`src/backend/routes/file_git.py`](../backend/routes/file_git.py.md)
- [`src/backend/routes/file_roots.py`](../backend/routes/file_roots.py.md)
- [`src/backend/routes/file_watch.py`](../backend/routes/file_watch.py.md)
- [`src/backend/routes/fileviewer.py`](../backend/routes/fileviewer.py.md)
- [`src/backend/routes/jupyter.py`](../backend/routes/jupyter.py.md)
- [`src/backend/routes/latex.py`](../backend/routes/latex.py.md)
- [`src/backend/routes/neovim.py`](../backend/routes/neovim.py.md)
- [`src/backend/routes/pi.py`](../backend/routes/pi.py.md)
- [`src/backend/routes/plugins.py`](../backend/routes/plugins.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/disk_files.py`](disk_files.py.md)
- [`src/lib/document_service.py`](document_service.py.md)
- [`src/lib/pi_pastes.py`](pi_pastes.py.md)
- [`src/lib/workbench/links.py`](workbench/links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileRoots`](#interface-FileRoots) | class | ×18 | ×78 | All access to the user's file-root roots goes through this class. | `src/lib/file_roots.py:34-262` |

<a id="interface-FileRoots"></a>

**`FileRoots`** · `src/lib/file_roots.py:34-262` · class · ×18 files · ×78 uses

```python
class FileRoots
```

All access to the user's file-root roots goes through this class.
