# `src/lib/file_roots.py`

Guards and serves access to the folders a user has mounted: listing, reading, writing and renaming their files.

A file root is a folder on the host that a user registered, such as a git clone or an Obsidian vault. The app works on the real files there instead of copies, so a path coming from the UI has to pass a check that it lies inside a root, one of its worktrees or, with host access, the home directory. Chat attachments and saves rely on that check; the sidebar tree and the file picker walk the mounted roots themselves.

Consumes:
- The user's list of root paths from a file root repository, loaded once when the object is created
- The worktrees recorded in a mounted clone's git folder, so the clone also admits files in its linked worktrees
- The host access rules, which let some logins reach their home directory minus credential stores

Provides:
- A path check (roots, their worktrees, with host access also home) that raises ValueError for anything outside
- Ignore-aware flat lists and trees of the mounted files, with absolute paths; a tree can list only chosen folders
- Following a moved file by its name inside the root that held it
- Mounting the primary checkout of the git repositories that hold given folders, one mount per repository; worktrees of a bare clone are mounted one by one; one the user unmounted is skipped until it is mounted by hand
- Wiki links, embeds and relative images in markdown rewritten to links to root files
- Writes that leave the old file whole when they fail, and keep its permission bits, its CRLF line endings and a symlink to it
- The folder a notebook's kernel and chat run in: the root or worktree holding it, else its own folder

Invariants:
- Read, write and create resolve symlinks first and check and use the resolved path
- Rename checks the resolved folder, the new path and the entry itself, then renames the entry, so a symlink is renamed and not its target, and an unmounted credential store cannot be renamed into a readable name
- `.gitignore` filters listings and folder expansion, never access to an explicitly named path
- Relocation answers only when exactly one visible file has the name; several matches count as not found

State:
- The root list lives in memory per instance, as loaded plus its own changes; each mount or unmount writes only its own folder, so another request's changes stay stored but are not seen by this object
- The worktrees are cached per instance, so worktrees created later are not seen by the same object

Facts:
- The flat file list walks every root on each call and keeps no cache
- `read` turns CRLF into LF, so `write` restores CRLF when every line ending on disk is CRLF; a file with mixed endings is written as sent and so loses its CRLF when the text came from `read`
- A path inside a mounted root is admitted even where the host access rules would refuse it
- Adding a root by hand checks only that it is a folder; mounting repositories skips checkouts host access cannot read
- The picker lists a file under nested roots once, but every root is still walked: an outer root's `.gitignore` can hide files the inner root shows
- The tree shows nested roots in full, so a file appears under each of them
- The tree can show an active worktree's files in place of the clone's; the node's `mount` still names the registered root
- `create` fails on an existing file, `write` replaces it without any revision check
- A write replaces the file by a rename: the folder must be writable, hard links to the old file are cut and the file then belongs to the app's user
- A write checks write protection itself, because a rename would ignore it
- The path check reads worktrees only when no registered root holds the path, and starts no git process

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/atomic_write.py`](atomic_write.py.md)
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
- [`src/backend/routes/projects.py`](../backend/routes/projects.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/disk_files.py`](disk_files.py.md)
- [`src/lib/document_service.py`](document_service.py.md)
- [`src/lib/file_search.py`](file_search.py.md)
- [`src/lib/pi_pastes.py`](pi_pastes.py.md)
- [`src/lib/workbench/chats.py`](workbench/chats.py.md)
- [`src/lib/workbench/links.py`](workbench/links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileRoots`](#interface-FileRoots) | class | ×21 | ×84 | All access to the user's file-root roots goes through this class. | `src/lib/file_roots.py:85-325` |
| [`folders_shown`](#interface-folders_shown) | function | ×1 | ×1 | Which folders `FileRoots.tree` lists: the *expanded* ones, everything in the *whole* ones, and the way to both. | `src/lib/file_roots.py:67-82` |

<a id="interface-FileRoots"></a>

**`FileRoots`** · `src/lib/file_roots.py:85-325` · class · ×21 files · ×84 uses

```python
class FileRoots
```

All access to the user's file-root roots goes through this class.

<a id="interface-folders_shown"></a>

**`folders_shown`** · `src/lib/file_roots.py:67-82` · function · ×1 files · ×1 uses

```python
def folders_shown(expanded: Iterable[str], whole: Iterable[str]) -> Callable[[str], bool]
```

Which folders `FileRoots.tree` lists: the *expanded* ones, everything in the *whole* ones, and the way to both.

The folders directly in an expanded one are listed too, so that opening one of them next needs no wait.
The paths are only compared with those of listed folders, so one outside the roots shows nothing.
