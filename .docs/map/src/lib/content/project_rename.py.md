# `src/lib/content/project_rename.py`

Rewrites every stored reference in one transaction when a project is renamed or a document moves.

Consumes:
- Documents, assets and canvas mutation logs of one user, and the workbench folders

Provides:
- Project rename and document relocation, both all-or-nothing in the database
- A destination already in use raises `NameTaken`

Invariants:
- Only documents whose stored text holds the old key or slug are fetched, so a new kind of reference must name it literally or percent-encoded
- The pattern for rewritable document keys is matched by both Python and PostgreSQL, so it must keep to syntax both understand alike

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/content/canvas_store.py`](canvas_store.py.md)
- [`src/lib/content/project_store.py`](project_store.py.md)
- [`src/lib/content/workbench.py`](workbench.py.md)
- [`src/lib/content/workbench_links.py`](workbench_links.py.md)
- [`src/lib/foundation/clock.py`](../foundation/clock.py.md)
- [`src/lib/foundation/json_io.py`](../foundation/json_io.py.md)
- [`src/lib/host_files/project_folder.py`](../host_files/project_folder.py.md)
- [`src/lib/storage/changes.py`](../storage/changes.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PostgresProjectRenamer`](#interface-PostgresProjectRenamer) | class | ×2 | ×3 | Renames projects of one user. | `src/lib/content/project_rename.py:235-314` |
| [`PostgresKeyRelocator`](#interface-PostgresKeyRelocator) | class | ×1 | ×1 | Moves single documents of one user together with every stored reference to them. | `src/lib/content/project_rename.py:317-372` |
| [`CONTENT_NAMESPACES`](#interface-CONTENT_NAMESPACES) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:44` |
| [`HISTORY_FIELDS`](#interface-HISTORY_FIELDS) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:42` |
| [`JSON_SUFFIXES`](#interface-JSON_SUFFIXES) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:47` |
| [`KeyReference`](#interface-KeyReference) | class | ×0 | ×0 | Rewrite what refers to the key or disk path `old`, JSON object keys included, so that it refers to `new`. | `src/lib/content/project_rename.py:118-136` |
| [`ProjectReferences`](#interface-ProjectReferences) | class | ×0 | ×0 | Rewrite what refers to project `old` so that it refers to project `new`. | `src/lib/content/project_rename.py:64-115` |
| [`REWRITABLE_PARAMS`](#interface-REWRITABLE_PARAMS) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:56` |
| [`REWRITABLE_SQL`](#interface-REWRITABLE_SQL) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:55` |
| [`SLUG_END`](#interface-SLUG_END) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:46` |
| [`SLUG_FIELDS`](#interface-SLUG_FIELDS) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:41` |
| [`TEXT_SUFFIXES`](#interface-TEXT_SUFFIXES) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:48` |
| [`renamed_documents`](#interface-renamed_documents) | function | ×0 | ×0 | Yield `(source_key, target_key, content)` for each document the rename changes. | `src/lib/content/project_rename.py:207-232` |
| [`rewritable`](#interface-rewritable) | function | ×0 | ×0 | Whether the document at *key* may hold references a move rewrites. | `src/lib/content/project_rename.py:59-61` |

<a id="interface-PostgresProjectRenamer"></a>

**`PostgresProjectRenamer`** · `src/lib/content/project_rename.py:235-314` · class · ×2 files · ×3 uses

```python
class PostgresProjectRenamer
```

Renames projects of one user.

<a id="interface-PostgresKeyRelocator"></a>

**`PostgresKeyRelocator`** · `src/lib/content/project_rename.py:317-372` · class · ×1 files · ×1 uses

```python
class PostgresKeyRelocator
```

Moves single documents of one user together with every stored reference to them.

<a id="interface-CONTENT_NAMESPACES"></a>

**`CONTENT_NAMESPACES`** · `src/lib/content/project_rename.py:44` · constant · ×0 files · ×0 uses

```python
CONTENT_NAMESPACES
```

<a id="interface-HISTORY_FIELDS"></a>

**`HISTORY_FIELDS`** · `src/lib/content/project_rename.py:42` · constant · ×0 files · ×0 uses

```python
HISTORY_FIELDS
```

<a id="interface-JSON_SUFFIXES"></a>

**`JSON_SUFFIXES`** · `src/lib/content/project_rename.py:47` · constant · ×0 files · ×0 uses

```python
JSON_SUFFIXES
```

<a id="interface-KeyReference"></a>

**`KeyReference`** · `src/lib/content/project_rename.py:118-136` · class · ×0 files · ×0 uses

```python
class KeyReference
```

Rewrite what refers to the key or disk path `old`, JSON object keys included, so that it refers to `new`.

<a id="interface-ProjectReferences"></a>

**`ProjectReferences`** · `src/lib/content/project_rename.py:64-115` · class · ×0 files · ×0 uses

```python
class ProjectReferences
```

Rewrite what refers to project `old` so that it refers to project `new`.

- Rewritten: the project's storage keys, links and asset URLs, slug fields, and disk paths under a moved directory of
  `directories`, given as `(old, new)` pairs
- Prose, other disk paths and similarly named projects stay unchanged

<a id="interface-REWRITABLE_PARAMS"></a>

**`REWRITABLE_PARAMS`** · `src/lib/content/project_rename.py:56` · constant · ×0 files · ×0 uses

```python
REWRITABLE_PARAMS
```

<a id="interface-REWRITABLE_SQL"></a>

**`REWRITABLE_SQL`** · `src/lib/content/project_rename.py:55` · constant · ×0 files · ×0 uses

```python
REWRITABLE_SQL
```

<a id="interface-SLUG_END"></a>

**`SLUG_END`** · `src/lib/content/project_rename.py:46` · constant · ×0 files · ×0 uses

```python
SLUG_END
```

<a id="interface-SLUG_FIELDS"></a>

**`SLUG_FIELDS`** · `src/lib/content/project_rename.py:41` · constant · ×0 files · ×0 uses

```python
SLUG_FIELDS
```

<a id="interface-TEXT_SUFFIXES"></a>

**`TEXT_SUFFIXES`** · `src/lib/content/project_rename.py:48` · constant · ×0 files · ×0 uses

```python
TEXT_SUFFIXES
```

<a id="interface-renamed_documents"></a>

**`renamed_documents`** · `src/lib/content/project_rename.py:207-232` · function · ×0 files · ×0 uses

```python
def renamed_documents(
    rows: Iterable[tuple[str, bytes | None, bool]], refs: ProjectReferences, name: str, linked_roots: Iterable[str],
) -> Iterator[tuple[str, str, bytes | None]]
```

Yield `(source_key, target_key, content)` for each document the rename changes.

- `rows` are `(key, content, is_dir)` of every document of the user. Content is None where it cannot change, never for
  the catalog and the old `project.json`
- A disk folder linked by having the old slug's name stays linked

<a id="interface-rewritable"></a>

**`rewritable`** · `src/lib/content/project_rename.py:59-61` · function · ×0 files · ×0 uses

```python
def rewritable(key: str) -> bool
```

Whether the document at *key* may hold references a move rewrites.
