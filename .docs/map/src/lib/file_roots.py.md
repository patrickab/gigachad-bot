# `src/lib/file_roots.py`

Access seam for file roots: directories of Attachment-compatible files.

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
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/disk_files.py`](disk_files.py.md)
- [`src/lib/document_service.py`](document_service.py.md)
- [`src/lib/pi_pastes.py`](pi_pastes.py.md)
- [`src/lib/workbench/links.py`](workbench/links.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileRoots`](#interface-FileRoots) | class | ×17 | ×78 | All access to the user's file-root roots goes through this class. | `src/lib/file_roots.py:34-260` |

<a id="interface-FileRoots"></a>

**`FileRoots`** · `src/lib/file_roots.py:34-260` · class · ×17 files · ×78 uses

```python
class FileRoots
```

All access to the user's file-root roots goes through this class.
