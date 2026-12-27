# `src/lib/content/project_rename.py`

Rewrites every stored reference in one transaction when a project is renamed or a document moves.

Consumes:
- Documents, assets and canvas mutation logs of one user, and the workbench folders

Provides:
- Project rename and document relocation, both all-or-nothing in the database

Invariants:
- Only documents whose stored text holds the old key or slug are fetched, so a new kind of reference must name it literally or percent-encoded
- Which documents may be rewritten is stated twice, in SQL and in Python, and both must agree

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
| [`PostgresProjectRenamer`](#interface-PostgresProjectRenamer) | class | ×2 | ×3 | Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations. | `src/lib/content/project_rename.py:255-340` |
| [`PostgresKeyRelocator`](#interface-PostgresKeyRelocator) | class | ×1 | ×1 | Relocates stored documents of one user, rewriting every reference to them in a single Postgres transaction. | `src/lib/content/project_rename.py:343-402` |
| [`CONTENT_NAMESPACES`](#interface-CONTENT_NAMESPACES) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:53` |
| [`HISTORY_FIELDS`](#interface-HISTORY_FIELDS) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:51` |
| [`JSON_SUFFIXES`](#interface-JSON_SUFFIXES) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:56` |
| [`KeyReference`](#interface-KeyReference) | class | ×0 | ×0 | Map the key or disk path `old` to `new` in JSON strings, JSON object keys and app-relative links. | `src/lib/content/project_rename.py:123-141` |
| [`ProjectReferences`](#interface-ProjectReferences) | class | ×0 | ×0 | Map keys, JSON fields and app-relative links of project `old` to project `new`. | `src/lib/content/project_rename.py:67-120` |
| [`REWRITABLE_PARAMS`](#interface-REWRITABLE_PARAMS) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:60` |
| [`REWRITABLE_SQL`](#interface-REWRITABLE_SQL) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:59` |
| [`SLUG_END`](#interface-SLUG_END) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:55` |
| [`SLUG_FIELDS`](#interface-SLUG_FIELDS) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:50` |
| [`TEXT_SUFFIXES`](#interface-TEXT_SUFFIXES) | constant | ×0 | ×0 |  | `src/lib/content/project_rename.py:57` |
| [`renamed_documents`](#interface-renamed_documents) | function | ×0 | ×0 | Yield `(source_key, target_key, content)` for each document row the rename changes. | `src/lib/content/project_rename.py:226-252` |
| [`rewritable`](#interface-rewritable) | function | ×0 | ×0 |  | `src/lib/content/project_rename.py:63-64` |

<a id="interface-PostgresProjectRenamer"></a>

**`PostgresProjectRenamer`** · `src/lib/content/project_rename.py:255-340` · class · ×2 files · ×3 uses

```python
class PostgresProjectRenamer
```

Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations.

Workbench folders under `config.WORKBENCH` that may move with the project do so first and move back when the transaction fails.

<a id="interface-PostgresKeyRelocator"></a>

**`PostgresKeyRelocator`** · `src/lib/content/project_rename.py:343-402` · class · ×1 files · ×1 uses

```python
class PostgresKeyRelocator
```

Relocates stored documents of one user, rewriting every reference to them in a single Postgres transaction.

<a id="interface-CONTENT_NAMESPACES"></a>

**`CONTENT_NAMESPACES`** · `src/lib/content/project_rename.py:53` · constant · ×0 files · ×0 uses

```python
CONTENT_NAMESPACES
```

<a id="interface-HISTORY_FIELDS"></a>

**`HISTORY_FIELDS`** · `src/lib/content/project_rename.py:51` · constant · ×0 files · ×0 uses

```python
HISTORY_FIELDS
```

<a id="interface-JSON_SUFFIXES"></a>

**`JSON_SUFFIXES`** · `src/lib/content/project_rename.py:56` · constant · ×0 files · ×0 uses

```python
JSON_SUFFIXES
```

<a id="interface-KeyReference"></a>

**`KeyReference`** · `src/lib/content/project_rename.py:123-141` · class · ×0 files · ×0 uses

```python
class KeyReference
```

Map the key or disk path `old` to `new` in JSON strings, JSON object keys and app-relative links.

<a id="interface-ProjectReferences"></a>

**`ProjectReferences`** · `src/lib/content/project_rename.py:67-120` · class · ×0 files · ×0 uses

```python
class ProjectReferences
```

Map keys, JSON fields and app-relative links of project `old` to project `new`.

- Owned namespaces: `chat/`, `project/`, `graph/`, `attachment/project/`
- Asset URLs `/api/assets/attachment/project/<old>/...`, root-relative or with any http(s) origin, follow too
- Absolute paths under a moved directory of `directories` (`(old, new)` pairs) follow it, also as JSON object keys
- Prose, other absolute disk paths and similarly named projects stay unchanged

<a id="interface-REWRITABLE_PARAMS"></a>

**`REWRITABLE_PARAMS`** · `src/lib/content/project_rename.py:60` · constant · ×0 files · ×0 uses

```python
REWRITABLE_PARAMS
```

<a id="interface-REWRITABLE_SQL"></a>

**`REWRITABLE_SQL`** · `src/lib/content/project_rename.py:59` · constant · ×0 files · ×0 uses

```python
REWRITABLE_SQL
```

<a id="interface-SLUG_END"></a>

**`SLUG_END`** · `src/lib/content/project_rename.py:55` · constant · ×0 files · ×0 uses

```python
SLUG_END
```

<a id="interface-SLUG_FIELDS"></a>

**`SLUG_FIELDS`** · `src/lib/content/project_rename.py:50` · constant · ×0 files · ×0 uses

```python
SLUG_FIELDS
```

<a id="interface-TEXT_SUFFIXES"></a>

**`TEXT_SUFFIXES`** · `src/lib/content/project_rename.py:57` · constant · ×0 files · ×0 uses

```python
TEXT_SUFFIXES
```

<a id="interface-renamed_documents"></a>

**`renamed_documents`** · `src/lib/content/project_rename.py:226-252` · function · ×0 files · ×0 uses

```python
def renamed_documents(
    rows: Iterable[tuple[str, bytes | None, bool]], refs: ProjectReferences, name: str, linked_roots: Iterable[str],
) -> Iterator[tuple[str, str, bytes | None]]
```

Yield `(source_key, target_key, content)` for each document row the rename changes.

- `rows` are `(key, content, is_dir)` of every document of the user, content None where it cannot change (kept as is).
  The catalog and the old `project.json` always come with theirs
- The catalog entry takes the new name
- A disk folder linked by the old slug's folder name stays linked through `linked_root`

<a id="interface-rewritable"></a>

**`rewritable`** · `src/lib/content/project_rename.py:63-64` · function · ×0 files · ×0 uses

```python
def rewritable(key: str) -> bool
```
