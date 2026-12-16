# `src/lib/project_rename.py`

Rewrite stored references in one transaction: rename a project, or relocate one stored document to a new key or disk…

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/clock.py`](clock.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/json_io.py`](json_io.py.md)
- [`src/lib/memory_context.py`](memory_context.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)
- [`src/lib/workbench/__init__.py`](workbench/__init__.py.md)
- [`src/lib/workbench/links.py`](workbench/links.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PostgresKeyRelocator`](#interface-PostgresKeyRelocator) | class | ×1 | ×1 | Relocates stored documents of one user, rewriting every reference to them in a single Postgres transaction. | `src/lib/project_rename.py:288-342` |
| [`PostgresProjectRenamer`](#interface-PostgresProjectRenamer) | class | ×1 | ×2 | Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations. | `src/lib/project_rename.py:194-285` |
| [`CONTENT_NAMESPACES`](#interface-CONTENT_NAMESPACES) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:47` |
| [`HISTORY_FIELDS`](#interface-HISTORY_FIELDS) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:45` |
| [`JSON_SUFFIXES`](#interface-JSON_SUFFIXES) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:48` |
| [`KeyReference`](#interface-KeyReference) | class | ×0 | ×0 | Map the key or disk path `old` to `new` in JSON strings, JSON object keys and app-relative links. | `src/lib/project_rename.py:107-125` |
| [`ProjectReferences`](#interface-ProjectReferences) | class | ×0 | ×0 | Map keys, JSON fields and app-relative links of project `old` to project `new`. | `src/lib/project_rename.py:59-104` |
| [`REWRITABLE_PARAMS`](#interface-REWRITABLE_PARAMS) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:52` |
| [`REWRITABLE_SQL`](#interface-REWRITABLE_SQL) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:51` |
| [`SLUG_FIELDS`](#interface-SLUG_FIELDS) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:44` |
| [`TEXT_SUFFIXES`](#interface-TEXT_SUFFIXES) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:49` |
| [`renamed_documents`](#interface-renamed_documents) | function | ×0 | ×0 | Yield `(source_key, target_key, content)` for each document row the rename changes. | `src/lib/project_rename.py:166-191` |
| [`rewritable`](#interface-rewritable) | function | ×0 | ×0 |  | `src/lib/project_rename.py:55-56` |

<a id="interface-PostgresKeyRelocator"></a>

**`PostgresKeyRelocator`** · `src/lib/project_rename.py:288-342` · class · ×1 files · ×1 uses

```python
class PostgresKeyRelocator
```

Relocates stored documents of one user, rewriting every reference to them in a single Postgres transaction.

<a id="interface-PostgresProjectRenamer"></a>

**`PostgresProjectRenamer`** · `src/lib/project_rename.py:194-285` · class · ×1 files · ×2 uses

```python
class PostgresProjectRenamer
```

Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations.

Workbench folders under `config.WORKBENCH` move first and move back when the transaction fails.
The project's memory_store in *memory_root* (the login's memory root) follows after the transaction commits.

<a id="interface-CONTENT_NAMESPACES"></a>

**`CONTENT_NAMESPACES`** · `src/lib/project_rename.py:47` · constant · ×0 files · ×0 uses

```python
CONTENT_NAMESPACES
```

<a id="interface-HISTORY_FIELDS"></a>

**`HISTORY_FIELDS`** · `src/lib/project_rename.py:45` · constant · ×0 files · ×0 uses

```python
HISTORY_FIELDS
```

<a id="interface-JSON_SUFFIXES"></a>

**`JSON_SUFFIXES`** · `src/lib/project_rename.py:48` · constant · ×0 files · ×0 uses

```python
JSON_SUFFIXES
```

<a id="interface-KeyReference"></a>

**`KeyReference`** · `src/lib/project_rename.py:107-125` · class · ×0 files · ×0 uses

```python
class KeyReference
```

Map the key or disk path `old` to `new` in JSON strings, JSON object keys and app-relative links.

<a id="interface-ProjectReferences"></a>

**`ProjectReferences`** · `src/lib/project_rename.py:59-104` · class · ×0 files · ×0 uses

```python
class ProjectReferences
```

Map keys, JSON fields and app-relative links of project `old` to project `new`.

- Owned namespaces: `chat/`, `project/`, `graph/`, `attachment/project/`
- Absolute paths under a moved directory of `directories` (`(old, new)` pairs) follow it, also as JSON object keys
- Prose, other absolute disk paths and similarly named projects stay unchanged

<a id="interface-REWRITABLE_PARAMS"></a>

**`REWRITABLE_PARAMS`** · `src/lib/project_rename.py:52` · constant · ×0 files · ×0 uses

```python
REWRITABLE_PARAMS
```

<a id="interface-REWRITABLE_SQL"></a>

**`REWRITABLE_SQL`** · `src/lib/project_rename.py:51` · constant · ×0 files · ×0 uses

```python
REWRITABLE_SQL
```

<a id="interface-SLUG_FIELDS"></a>

**`SLUG_FIELDS`** · `src/lib/project_rename.py:44` · constant · ×0 files · ×0 uses

```python
SLUG_FIELDS
```

<a id="interface-TEXT_SUFFIXES"></a>

**`TEXT_SUFFIXES`** · `src/lib/project_rename.py:49` · constant · ×0 files · ×0 uses

```python
TEXT_SUFFIXES
```

<a id="interface-renamed_documents"></a>

**`renamed_documents`** · `src/lib/project_rename.py:166-191` · function · ×0 files · ×0 uses

```python
def renamed_documents(
    rows: Iterable[tuple[str, bytes | None, bool]], refs: ProjectReferences, name: str, linked_roots: Iterable[str],
) -> Iterator[tuple[str, str, bytes | None]]
```

Yield `(source_key, target_key, content)` for each document row the rename changes.

- `rows` are `(key, content, is_dir)` of every document of the user, content None where it cannot change (kept as is)
- The catalog entry takes the new name
- A disk folder linked by the old slug's folder name stays linked through `linked_root`

<a id="interface-rewritable"></a>

**`rewritable`** · `src/lib/project_rename.py:55-56` · function · ×0 files · ×0 uses

```python
def rewritable(key: str) -> bool
```
