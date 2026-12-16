# `src/lib/workbench/links.py`

The Pi `document` sessions linked to each workbench file or LaTeX project folder, one user's in `workbench/chats.json`…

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
| [`SessionLinks`](#interface-SessionLinks) | class | ×2 | ×4 | One user's session links (`WORKBENCH_CHATS`). | `src/lib/workbench/links.py:61-150` |
| [`Link`](#interface-Link) | class | ×1 | ×1 | The active session (None: a new one), every session the file had (first linked first) and those owed its new path. | `src/lib/workbench/links.py:36-58` |
| [`owe_new_paths`](#interface-owe_new_paths) | function | ×1 | ×1 | The stored links *after* a relocation, every file whose path changed owing each of its sessions the new path (`moved`). | `src/lib/workbench/links.py:181-188` |

<a id="interface-SessionLinks"></a>

**`SessionLinks`** · `src/lib/workbench/links.py:61-150` · class · ×2 files · ×4 uses

```python
class SessionLinks
```

One user's session links (`WORKBENCH_CHATS`).

Every change rereads the links and retries when another process wrote them meanwhile, raising
`StorageConflictError` only when they keep changing.

<a id="interface-Link"></a>

**`Link`** · `src/lib/workbench/links.py:36-58` · class · ×1 files · ×1 uses

```python
class Link
```

The active session (None: a new one), every session the file had (first linked first) and those owed its new path.

<a id="interface-owe_new_paths"></a>

**`owe_new_paths`** · `src/lib/workbench/links.py:181-188` · function · ×1 files · ×1 uses

```python
def owe_new_paths(before: object, after: object) -> object
```

The stored links *after* a relocation, every file whose path changed owing each of its sessions the new path (`moved`).

A session told its file's path earlier would edit the old one, so its next message names the file again
