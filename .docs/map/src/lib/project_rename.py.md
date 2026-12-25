# `src/lib/project_rename.py`

Renames a project or moves one stored document, rewriting references to it in the app's documents in one transaction.

Projects and documents are linked from chats, notes, canvases and workbench files by key, path or upload URL, so a plain rename would leave dead links. A project rename also moves the project's workbench folders (its document folders on the server's disk) and follows absolute paths into them, when those folders are the renaming user's to move and no other user's document names a path into them.

Consumes:
- The documents, assets, canvas_mutations and vault_roots tables of one user
- The documents of every other user, read by a project rename to find paths into the workbench folders
- Whether the renaming login has host access, given to the project renamer
- The project store's rule for whether the host's folders of a slug may move with a rename
- Workbench folder moves and their undo from the workbench library
- Foreign keys with ON UPDATE CASCADE that carry canvas shares and canvas log keys along with a document's key

Provides:
- A project rename that is all or nothing across rows, with moved folders put back when the transaction fails
- A rename without host access, of a slug another user also has, or of folders another user's document names a path into, leaves the workbench folders and the paths into them unchanged
- Relocation of a document to a new key, or to a disk path, after which the stored row is deleted and the file is read from disk
- Change events for every touched document and asset, so open clients follow a move
- A storage conflict error when the destination key or folder is already taken, or when a document to rekey was moved or deleted meanwhile

Invariants:
- The Python check for rewritable documents and its SQL counterpart must select the same keys
- Only documents in the listed app namespaces with a known JSON or text suffix are rewritten; other content moves by key alone
- Every rewritten reference contains the old key or slug, literally or percent-encoded: PostgreSQL searches the stored text for it and only matching documents and canvas log values are fetched
- A project rename always fetches the project catalog and the old project.json, which are parsed whether or not they match
- Folders that may move do so before the database changes, and one that cannot move aborts the rename
- Paths are rewritten into a new workbench folder only when the folders move
- The lookups for other users' projects and paths run before the rows are renamed and exclude the renaming user

Facts:
- Prose and similarly named projects must stay untouched: matching depends on the boundary patterns around keys and paths
- A path into a workbench folder mentioned only in another user's prose also keeps the folders in place; other users' canvas log values are not searched
- Callers check that a document exists before the transaction, so another device can move or delete it in between: rekeying then finds no row and rolls back
- Relocating to a disk path does not check that the stored row still exists
- Stored uploads are named by asset URL with whatever origin was active at upload time, so URLs match below any http(s) origin; the same path below a disk directory is left alone
- Asset URLs hold the slug percent-encoded, so canvas log values are searched for that form of a non-ASCII slug too
- Stored file viewer URLs (`/api/fileviewer/raw?path=...`) hold a document's key percent-encoded and are not rewritten by a rename or a relocation
- The catalog entry is looked up by the new slug, because the generic rewrite has already changed its slug field
- Canvas log values are rewritten too, otherwise replaying a canvas log would bring old references back
- A search text holding quotes, backslashes or control characters reads every rewritable document and canvas log value, since JSON text escapes them; one with non-ASCII characters reads every rewritable document only, since jsonb text keeps them
- The byte search sits in a CASE because PostgreSQL would otherwise run it before the key check, also through large binary documents
- For an absolute old path the caller renames the file on disk; only references and change events are handled here
- Relocating one document records its new key or disk path on the old key's change event, so other devices follow; a project rename records no new home

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/canvas_store.py`](canvas_store.py.md)
- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/clock.py`](clock.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/json_io.py`](json_io.py.md)
- [`src/lib/project_folder.py`](project_folder.py.md)
- [`src/lib/project_store.py`](project_store.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)
- [`src/lib/workbench/__init__.py`](workbench/__init__.py.md)
- [`src/lib/workbench/links.py`](workbench/links.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PostgresKeyRelocator`](#interface-PostgresKeyRelocator) | class | ×1 | ×1 | Relocates stored documents of one user, rewriting every reference to them in a single Postgres transaction. | `src/lib/project_rename.py:343-402` |
| [`PostgresProjectRenamer`](#interface-PostgresProjectRenamer) | class | ×1 | ×2 | Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations. | `src/lib/project_rename.py:255-340` |
| [`CONTENT_NAMESPACES`](#interface-CONTENT_NAMESPACES) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:53` |
| [`HISTORY_FIELDS`](#interface-HISTORY_FIELDS) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:51` |
| [`JSON_SUFFIXES`](#interface-JSON_SUFFIXES) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:56` |
| [`KeyReference`](#interface-KeyReference) | class | ×0 | ×0 | Map the key or disk path `old` to `new` in JSON strings, JSON object keys and app-relative links. | `src/lib/project_rename.py:123-141` |
| [`ProjectReferences`](#interface-ProjectReferences) | class | ×0 | ×0 | Map keys, JSON fields and app-relative links of project `old` to project `new`. | `src/lib/project_rename.py:67-120` |
| [`REWRITABLE_PARAMS`](#interface-REWRITABLE_PARAMS) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:60` |
| [`REWRITABLE_SQL`](#interface-REWRITABLE_SQL) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:59` |
| [`SLUG_END`](#interface-SLUG_END) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:55` |
| [`SLUG_FIELDS`](#interface-SLUG_FIELDS) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:50` |
| [`TEXT_SUFFIXES`](#interface-TEXT_SUFFIXES) | constant | ×0 | ×0 |  | `src/lib/project_rename.py:57` |
| [`renamed_documents`](#interface-renamed_documents) | function | ×0 | ×0 | Yield `(source_key, target_key, content)` for each document row the rename changes. | `src/lib/project_rename.py:226-252` |
| [`rewritable`](#interface-rewritable) | function | ×0 | ×0 |  | `src/lib/project_rename.py:63-64` |

<a id="interface-PostgresKeyRelocator"></a>

**`PostgresKeyRelocator`** · `src/lib/project_rename.py:343-402` · class · ×1 files · ×1 uses

```python
class PostgresKeyRelocator
```

Relocates stored documents of one user, rewriting every reference to them in a single Postgres transaction.

<a id="interface-PostgresProjectRenamer"></a>

**`PostgresProjectRenamer`** · `src/lib/project_rename.py:255-340` · class · ×1 files · ×2 uses

```python
class PostgresProjectRenamer
```

Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations.

Workbench folders under `config.WORKBENCH` that may move with the project do so first and move back when the transaction fails.

<a id="interface-CONTENT_NAMESPACES"></a>

**`CONTENT_NAMESPACES`** · `src/lib/project_rename.py:53` · constant · ×0 files · ×0 uses

```python
CONTENT_NAMESPACES
```

<a id="interface-HISTORY_FIELDS"></a>

**`HISTORY_FIELDS`** · `src/lib/project_rename.py:51` · constant · ×0 files · ×0 uses

```python
HISTORY_FIELDS
```

<a id="interface-JSON_SUFFIXES"></a>

**`JSON_SUFFIXES`** · `src/lib/project_rename.py:56` · constant · ×0 files · ×0 uses

```python
JSON_SUFFIXES
```

<a id="interface-KeyReference"></a>

**`KeyReference`** · `src/lib/project_rename.py:123-141` · class · ×0 files · ×0 uses

```python
class KeyReference
```

Map the key or disk path `old` to `new` in JSON strings, JSON object keys and app-relative links.

<a id="interface-ProjectReferences"></a>

**`ProjectReferences`** · `src/lib/project_rename.py:67-120` · class · ×0 files · ×0 uses

```python
class ProjectReferences
```

Map keys, JSON fields and app-relative links of project `old` to project `new`.

- Owned namespaces: `chat/`, `project/`, `graph/`, `attachment/project/`
- Asset URLs `/api/assets/attachment/project/<old>/...`, root-relative or with any http(s) origin, follow too
- Absolute paths under a moved directory of `directories` (`(old, new)` pairs) follow it, also as JSON object keys
- Prose, other absolute disk paths and similarly named projects stay unchanged

<a id="interface-REWRITABLE_PARAMS"></a>

**`REWRITABLE_PARAMS`** · `src/lib/project_rename.py:60` · constant · ×0 files · ×0 uses

```python
REWRITABLE_PARAMS
```

<a id="interface-REWRITABLE_SQL"></a>

**`REWRITABLE_SQL`** · `src/lib/project_rename.py:59` · constant · ×0 files · ×0 uses

```python
REWRITABLE_SQL
```

<a id="interface-SLUG_END"></a>

**`SLUG_END`** · `src/lib/project_rename.py:55` · constant · ×0 files · ×0 uses

```python
SLUG_END
```

<a id="interface-SLUG_FIELDS"></a>

**`SLUG_FIELDS`** · `src/lib/project_rename.py:50` · constant · ×0 files · ×0 uses

```python
SLUG_FIELDS
```

<a id="interface-TEXT_SUFFIXES"></a>

**`TEXT_SUFFIXES`** · `src/lib/project_rename.py:57` · constant · ×0 files · ×0 uses

```python
TEXT_SUFFIXES
```

<a id="interface-renamed_documents"></a>

**`renamed_documents`** · `src/lib/project_rename.py:226-252` · function · ×0 files · ×0 uses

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

**`rewritable`** · `src/lib/project_rename.py:63-64` · function · ×0 files · ×0 uses

```python
def rewritable(key: str) -> bool
```
