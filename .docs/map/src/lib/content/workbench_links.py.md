# `src/lib/content/workbench_links.py`

Remembers which agent threads belong to each workbench file, canvas or LaTeX project folder of a user.

Consumes:
- The user's data store (`workbench/chats.json`) and the file roots, to find a LaTeX project's root file

Provides:
- The active and earlier threads of a path, and which of them still have to be told a moved path
- Changes that survive concurrent writers: a conflicting write is read again and reapplied, `StorageConflictError` only after repeated conflicts

Invariants:
- Every write is guarded by the revision read, `ABSENT` for the first one, as that alone excludes other backend workers

Facts:
- The stored field of a file's thread ids is named `sessions` while the code calls them threads; renaming it would lose stored links
- A stored value that is no object reads as an empty link, and linked ids are not checked here
- Missing links read as empty; a malformed file or one that is no mapping raises `ValueError` and stays as it is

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
| [`ThreadLinks`](#interface-ThreadLinks) | class | ×2 | ×3 | One user's thread links. Changes of other writers are kept. | `src/lib/content/workbench_links.py:47-132` |
| [`Link`](#interface-Link) | class | ×1 | ×1 | The threads of one file: the active one (None: a new one starts), all in the order they were linked, and in `moved`… | `src/lib/content/workbench_links.py:24-44` |
| [`owe_new_paths`](#interface-owe_new_paths) | function | ×1 | ×1 | The stored links *after* a relocation, with every thread of a file whose path changed still to be told the new one. | `src/lib/content/workbench_links.py:163-167` |

<a id="interface-ThreadLinks"></a>

**`ThreadLinks`** · `src/lib/content/workbench_links.py:47-132` · class · ×2 files · ×3 uses

```python
class ThreadLinks
```

One user's thread links. Changes of other writers are kept.

- Raises `StorageConflictError` when others keep changing the links during a change
- Raises `ValueError` for unreadable stored links and leaves them as they are

<a id="interface-Link"></a>

**`Link`** · `src/lib/content/workbench_links.py:24-44` · class · ×1 files · ×1 uses

```python
class Link
```

The threads of one file: the active one (None: a new one starts), all in the order they were linked, and in `moved`
those still to be told the file's new path.

<a id="interface-owe_new_paths"></a>

**`owe_new_paths`** · `src/lib/content/workbench_links.py:163-167` · function · ×1 files · ×1 uses

```python
def owe_new_paths(before: object, after: object) -> object
```

The stored links *after* a relocation, with every thread of a file whose path changed still to be told the new one.
