# `src/lib/project_folder.py`

Which folder on disk is a project's: the one the user linked, else the mount named like the project's slug.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/plugins.py`](../backend/routes/plugins.py.md)
- [`src/lib/architecture_workspace.py`](architecture_workspace.py.md)
- [`src/lib/plugins.py`](plugins.py.md)
- [`src/lib/project_rename.py`](project_rename.py.md)
- [`src/lib/project_store.py`](project_store.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`project_folder`](#interface-project_folder) | function | ×4 | ×4 | The project's linked root, else the first mount named like it, else None. | `src/lib/project_folder.py:24-28` |
| [`belongs_to`](#interface-belongs_to) | function | ×2 | ×2 | Whether the project is linked to *folder*, or is unlinked and named like it. | `src/lib/project_folder.py:17-21` |

<a id="interface-project_folder"></a>

**`project_folder`** · `src/lib/project_folder.py:24-28` · function · ×4 files · ×4 uses

```python
def project_folder(slug: str, linked_root: str | None, mounts: Iterable[str]) -> str | None
```

The project's linked root, else the first mount named like it, else None.

<a id="interface-belongs_to"></a>

**`belongs_to`** · `src/lib/project_folder.py:17-21` · function · ×2 files · ×2 uses

```python
def belongs_to(slug: str, linked_root: str | None, folder: str) -> bool
```

Whether the project is linked to *folder*, or is unlinked and named like it.
