# `src/lib/workbench/links.py`

Remembers which agent chats belong to each workbench file or LaTeX project folder, and which one is active.

Opening a document in the workbench brings back its chat, and earlier chats of that document stay reachable. When a file moves, its chats are marked as owed the new path, because an agent told the old path would go on editing there. A chat that began elsewhere and is attached to a document is owed the path as well.

Consumes:
- The user's `DataStore`, written against the revision that was read
- The mounted file roots, to find the root document of a LaTeX project

Provides:
- Per path: the active thread, every linked thread and the threads that still have to be told the path
- Marking the links of relocated files so that each of their threads is told the new path

Invariants:
- Changes made through this file take turns within one process, because the very first write has no revision that would guard it; project renames and relocations (`lib/project_rename.py`) rewrite the links past that lock
- A write that conflicts with another process is redone on freshly read links, ten attempts in all, then raises `StorageConflictError`

State:
- One user's links in `workbench/chats.json`: absolute path or stored canvas key to active, linked and still-to-tell threads

Facts:
- Activating a thread marks it as owed the path only when the caller asks for it and the thread was not linked to the file before
- The names say "session" for historical reasons; an id is an agent thread id, or a Pi session id stored before chats were threads, which `lib.workbench.chats` replaces once that session has an imported thread
- A stored id may name a thread the user no longer owns or one that is gone: `lib.workbench.chats` checks that, not this file
- Reading a LaTeX project folder without a link can write: it takes over the links of the LaTeX files inside it once
- A link stored as a bare thread id is still read and is rewritten in the current shape on its next change

## Directory

- [`src/lib/workbench/`](../workbench.md)

## Imports

- [`src/lib/data_store.py`](../data_store.py.md)
- [`src/lib/file_roots.py`](../file_roots.py.md)
- [`src/lib/json_docs.py`](../json_docs.py.md)
- [`src/lib/latex.py`](../latex.py.md)
- [`src/lib/storage_namespace.py`](../storage_namespace.py.md)
- [`src/lib/workbench/__init__.py`](__init__.py.md)

## Imported by

- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)
- [`src/lib/project_rename.py`](../project_rename.py.md)
- [`src/lib/references.py`](../references.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionLinks`](#interface-SessionLinks) | class | ×2 | ×5 | One user's thread links (`WORKBENCH_CHATS`). | `src/lib/workbench/links.py:65-167` |
| [`Link`](#interface-Link) | class | ×1 | ×3 | The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path. | `src/lib/workbench/links.py:40-62` |
| [`owe_new_paths`](#interface-owe_new_paths) | function | ×1 | ×1 | The stored links *after* a relocation, every file whose path changed owing each of its sessions the new path (`moved`). | `src/lib/workbench/links.py:198-205` |

<a id="interface-SessionLinks"></a>

**`SessionLinks`** · `src/lib/workbench/links.py:65-167` · class · ×2 files · ×5 uses

```python
class SessionLinks
```

One user's thread links (`WORKBENCH_CHATS`).

Every change rereads the links and retries when another process wrote them meanwhile, raising
`StorageConflictError` only when they keep changing.

<a id="interface-Link"></a>

**`Link`** · `src/lib/workbench/links.py:40-62` · class · ×1 files · ×3 uses

```python
class Link
```

The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path.

<a id="interface-owe_new_paths"></a>

**`owe_new_paths`** · `src/lib/workbench/links.py:198-205` · function · ×1 files · ×1 uses

```python
def owe_new_paths(before: object, after: object) -> object
```

The stored links *after* a relocation, every file whose path changed owing each of its sessions the new path (`moved`).

A session told its file's path earlier would edit the old one, so its next message names the file again
