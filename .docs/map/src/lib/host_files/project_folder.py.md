# `src/lib/host_files/project_folder.py`

Decides which folder on disk belongs to a project.

Provides:
- The folder the user linked, else the first mount whose name equals the project's slug, else None
- A test whether a given folder belongs to a project

Facts:
- A linked project is never matched by name, also while its linked folder is not mounted

## Directory

- [`src/lib/host_files/`](../host_files.md)

## Imported by

- [`src/backend/routes/plugins.py`](../../backend/routes/plugins.py.md)
- [`src/lib/content/architecture_workspace.py`](../content/architecture_workspace.py.md)
- [`src/lib/content/project_rename.py`](../content/project_rename.py.md)
- [`src/lib/content/project_store.py`](../content/project_store.py.md)
- [`src/lib/host_programs/plugins.py`](../host_programs/plugins.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`project_folder`](#interface-project_folder) | function | ×4 | ×4 |  | `src/lib/host_files/project_folder.py:22-25` |
| [`belongs_to`](#interface-belongs_to) | function | ×2 | ×2 | Whether the project is linked to *folder*, or is unlinked and named like it. | `src/lib/host_files/project_folder.py:15-19` |

<a id="interface-project_folder"></a>

**`project_folder`** · `src/lib/host_files/project_folder.py:22-25` · function · ×4 files · ×4 uses

```python
def project_folder(slug: str, linked_root: str | None, mounts: Iterable[str]) -> str | None
```

<a id="interface-belongs_to"></a>

**`belongs_to`** · `src/lib/host_files/project_folder.py:15-19` · function · ×2 files · ×2 uses

```python
def belongs_to(slug: str, linked_root: str | None, folder: str) -> bool
```

Whether the project is linked to *folder*, or is unlinked and named like it.
