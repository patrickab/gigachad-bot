# `src/lib/content/workbench_links.py`

Remembers which agent threads belong to each workbench file or LaTeX project folder of a user.

Consumes:
- The user's data store (`workbench/chats.json`) and the file roots, to find a LaTeX project's root file

Provides:
- The active and earlier threads of a path, and which of them still have to be told a moved path

Facts:
- The names say session but every id is an agent thread id; old stored values may be a bare id or a Pi session id
- Missing or malformed links read as empty without a revision, so the next write is unguarded and replaces the file
- The in-process lock does not exclude the other backend workers on that first write

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/content/workbench.py`](workbench.py.md)
- [`src/lib/host_files/file_roots.py`](../host_files/file_roots.py.md)
- [`src/lib/host_files/latex.py`](../host_files/latex.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/json_docs.py`](../storage/json_docs.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`src/lib/content/project_rename.py`](project_rename.py.md)
- [`src/lib/content/references.py`](references.py.md)
- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionLinks`](#interface-SessionLinks) | class | ×2 | ×3 | One user's thread links (`WORKBENCH_CHATS`). | `src/lib/content/workbench_links.py:65-167` |
| [`Link`](#interface-Link) | class | ×1 | ×2 | The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path. | `src/lib/content/workbench_links.py:40-62` |
| [`owe_new_paths`](#interface-owe_new_paths) | function | ×1 | ×1 | The stored links *after* a relocation, every file whose path changed owing each of its sessions the new path (`moved`). | `src/lib/content/workbench_links.py:198-205` |

<a id="interface-SessionLinks"></a>

**`SessionLinks`** · `src/lib/content/workbench_links.py:65-167` · class · ×2 files · ×3 uses

```python
class SessionLinks
```

One user's thread links (`WORKBENCH_CHATS`).

Every change rereads the links and retries when another process wrote them meanwhile, raising
`StorageConflictError` only when they keep changing.

<a id="interface-Link"></a>

**`Link`** · `src/lib/content/workbench_links.py:40-62` · class · ×1 files · ×2 uses

```python
class Link
```

The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path.

<a id="interface-owe_new_paths"></a>

**`owe_new_paths`** · `src/lib/content/workbench_links.py:198-205` · function · ×1 files · ×1 uses

```python
def owe_new_paths(before: object, after: object) -> object
```

The stored links *after* a relocation, every file whose path changed owing each of its sessions the new path (`moved`).

A session told its file's path earlier would edit the old one, so its next message names the file again
