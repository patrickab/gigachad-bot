# `src/lib/host_files/file_roots.py`

The mounted host folders of a user: which they are, what lies in them and which paths may be read or written.

Consumes:
- The user's stored root list
- The ignore-aware folder walk

Provides:
- Mounting and unmounting folders, also the repositories of the user's threads
- Flat file list and tree of all roots
- Validated read, write, create and rename of files under a root

Invariants:
- Paths handed in are accepted only inside a root or its worktrees, or, for host access, where the host may read

State:
- Loads the roots per instance; a request builds its own instance

Facts:
- The flat file list walks every root and sorts all paths on each call, without a cache
- Writes replace the file atomically and keep its CRLF line endings

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imports

- [`src/lib/foundation/atomic_write.py`](../foundation/atomic_write.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/foundation/git_worktree.py`](../foundation/git_worktree.py.md)
- [`src/lib/host_files/file_roots_repository.py`](file_roots_repository.py.md)
- [`src/lib/host_files/file_walk.py`](file_walk.py.md)
- [`src/lib/host_files/host_access.py`](host_access.py.md)
- [`src/lib/host_files/wiki_links.py`](wiki_links.py.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../../backend/routes/documents.py.md)
- [`src/backend/routes/file_attach.py`](../../backend/routes/file_attach.py.md)
- [`src/backend/routes/file_git.py`](../../backend/routes/file_git.py.md)
- [`src/backend/routes/file_roots.py`](../../backend/routes/file_roots.py.md)
- [`src/backend/routes/file_watch.py`](../../backend/routes/file_watch.py.md)
- [`src/backend/routes/fileviewer.py`](../../backend/routes/fileviewer.py.md)
- [`src/backend/routes/jupyter.py`](../../backend/routes/jupyter.py.md)
- [`src/backend/routes/latex.py`](../../backend/routes/latex.py.md)
- [`src/backend/routes/neovim.py`](../../backend/routes/neovim.py.md)
- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/plugins.py`](../../backend/routes/plugins.py.md)
- [`src/backend/routes/projects.py`](../../backend/routes/projects.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/lib/content/document_service.py`](../content/document_service.py.md)
- [`src/lib/content/workbench_links.py`](../content/workbench_links.py.md)
- [`src/lib/host_files/disk_files.py`](disk_files.py.md)
- [`src/lib/host_files/file_search.py`](file_search.py.md)
- [`src/lib/threads/pi_pastes.py`](../threads/pi_pastes.py.md)
- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileRoots`](#interface-FileRoots) | class | ×22 | ×90 | All access to the user's file-root roots goes through this class. | `src/lib/host_files/file_roots.py:85-325` |
| [`folders_shown`](#interface-folders_shown) | function | ×1 | ×1 | Which folders `FileRoots.tree` lists: the *expanded* ones, everything in the *whole* ones, and the way to both. | `src/lib/host_files/file_roots.py:67-82` |

<a id="interface-FileRoots"></a>

**`FileRoots`** · `src/lib/host_files/file_roots.py:85-325` · class · ×22 files · ×90 uses

```python
class FileRoots
```

All access to the user's file-root roots goes through this class.

<a id="interface-folders_shown"></a>

**`folders_shown`** · `src/lib/host_files/file_roots.py:67-82` · function · ×1 files · ×1 uses

```python
def folders_shown(expanded: Iterable[str], whole: Iterable[str]) -> Callable[[str], bool]
```

Which folders `FileRoots.tree` lists: the *expanded* ones, everything in the *whole* ones, and the way to both.

The folders directly in an expanded one are listed too, so that opening one of them next needs no wait.
The paths are only compared with those of listed folders, so one outside the roots shows nothing.
