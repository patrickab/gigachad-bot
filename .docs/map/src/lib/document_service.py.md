# `src/lib/document_service.py`

Writes, moves and renames notes and project documents while keeping every reference to them intact.

A document belongs either to the notes collection or to one project, and chats, canvases and projects point at it by its key or disk path. This module changes where a document lives and makes those references follow, for stored documents as well as for files on disk. It also decides which stored keys may be added to a project: library PDFs, architecture sources and files a project already lists; any other key is answered as not found.

Consumes:
- A relocate callback that repoints every reference and then rekeys or deletes the stored document
- The project store for file lists and display names, the data and asset stores for content
- File roots decide where renaming on disk is allowed
- The LaTeX helpers find a file's tex project and rewrite references inside it

Provides:
- Moves between notes and projects that keep the name the user sees
- Renames of stored documents and of files on disk, with references following
- Moving a stored project file out into a folder on disk, after which it is a mounted file
- Domain errors for not found, name conflict, unknown project and invalid name, for the caller to map
- Creating a new document, refused with a name conflict when the name is taken; ordinary writes keep overwriting

Invariants:
- A move or rename that finds a document at the destination raises a name conflict instead of overwriting it
- A disk rename or a move to a folder is undone when the references cannot follow
- Of the stored documents, only notes and project documents can be renamed; library PDFs and architecture sources cannot
- A creation never changes a stored document, listed in the project or not: the store's insert decides, not a check beforehand

Facts:
- A name is rejected with a slash, a backslash or a control character, and gets the old suffixes back when it lacks the last one
- Overwriting a project document also refreshes the chat attachment copies of the same file name
- A failure while rewriting LaTeX references is only logged: the rename stays in place
- Renaming a .tex file discards its build outputs under both names so the next build starts clean
- Removing a note deletes it outright; a project file is released only once nothing else references it
- Canvases cannot be moved to a folder: they are reported as not found
- Listing an extraction in a project keeps a document it finds stored there under the same name
- A creation is also refused when another file of the project is shown under that name, ignoring case
- A created document its project cannot list is removed again, else its invisible file would keep the name taken
- A creation leaves chat attachments of that file name alone, unlike an overwriting write

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/asset_store.py`](asset_store.py.md)
- [`src/lib/attachment_materialize.py`](attachment_materialize.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/disk_files.py`](disk_files.py.md)
- [`src/lib/file_roots.py`](file_roots.py.md)
- [`src/lib/latex.py`](latex.py.md)
- [`src/lib/latex_references.py`](latex_references.py.md)
- [`src/lib/project_store.py`](project_store.py.md)
- [`src/lib/references.py`](references.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../backend/routes/documents.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Relocate`](#interface-Relocate) | constant | ×3 | ×5 |  | `src/lib/document_service.py:31` |
| [`DocumentNameConflict`](#interface-DocumentNameConflict) | class | ×2 | ×2 | Another document already has the destination name. | `src/lib/document_service.py:42-43` |
| [`DocumentNotFound`](#interface-DocumentNotFound) | class | ×2 | ×3 | The document is unknown, outside the scope it was named in, or not stored. | `src/lib/document_service.py:38-39` |
| [`under`](#interface-under) | function | ×2 | ×3 | Whether *key* is *prefix* itself or lies below it. | `src/lib/document_service.py:54-56` |
| [`DocumentScope`](#interface-DocumentScope) | class | ×1 | ×5 | The notes collection (empty slug) or one project's documents: where its files are stored and how they are referenced. | `src/lib/document_service.py:60-120` |
| [`InvalidDocumentName`](#interface-InvalidDocumentName) | class | ×1 | ×1 | A rename target without a usable file name. | `src/lib/document_service.py:50-51` |
| [`ProjectNotFound`](#interface-ProjectNotFound) | class | ×1 | ×1 | A project scope names a project the catalog does not have. | `src/lib/document_service.py:46-47` |
| [`add_extraction`](#interface-add_extraction) | function | ×0 | ×0 | List the MinerU *markdown* of a PDF in project *slug*'s files as `&lt;stem>.md`. | `src/lib/document_service.py:178-186` |
| [`create`](#interface-create) | function | ×0 | ×0 | Store the new text document *name* in *scope*, returning its key. | `src/lib/document_service.py:136-155` |
| [`file_name`](#interface-file_name) | function | ×0 | ×0 | The file name the stored project file *key* takes on disk: the name it is shown under. | `src/lib/document_service.py:334-342` |
| [`follow_library_pdf`](#interface-follow_library_pdf) | function | ×0 | ×0 | Give the renamed PDF its library copy under *new_name* and let go of the one under *old_name* once nothing uses it. | `src/lib/document_service.py:323-331` |
| [`is_known`](#interface-is_known) | function | ×0 | ×0 | Whether *key* is a library PDF, an architecture source or referenced by any project. | `src/lib/document_service.py:123-128` |
| [`is_name_taken`](#interface-is_name_taken) | function | ×0 | ×0 | Whether another file of *scope*'s project is shown as *name*, ignoring case. | `src/lib/document_service.py:225-229` |
| [`is_stored`](#interface-is_stored) | function | ×0 | ×0 | Whether *key* is a stored document file or holds an asset. | `src/lib/document_service.py:131-133` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/document_service.py:29` |
| [`move`](#interface-move) | function | ×0 | ×0 | Move the stored document *key* from *source* to *target*, keeping the name it is shown under, returning its new key. | `src/lib/document_service.py:189-206` |
| [`move_to_folder`](#interface-move_to_folder) | function | ×0 | ×0 | Write the stored project file *key* into *folder* and relocate every reference to it there, returning the new file. | `src/lib/document_service.py:345-363` |
| [`rename`](#interface-rename) | function | ×0 | ×0 | Rename the stored document *key* of *scope* to *name* (see `renamed`), returning its new key and file name. | `src/lib/document_service.py:232-255` |
| [`rename_on_disk`](#interface-rename_on_disk) | function | ×0 | ×0 | Rename the file at the absolute *path* inside its folder (see `renamed`), then repoint every reference to it. | `src/lib/document_service.py:258-295` |
| [`renamed`](#interface-renamed) | function | ×0 | ×0 | *name* as the new name of the file *file_name*, which keeps its suffixes unless *name* ends in its last one. | `src/lib/document_service.py:209-222` |
| [`write`](#interface-write) | function | ×0 | ×0 | Create or overwrite the text document *name* in *scope*, returning its key. | `src/lib/document_service.py:158-175` |

<a id="interface-Relocate"></a>

**`Relocate`** · `src/lib/document_service.py:31` · constant · ×3 files · ×5 uses

```python
Relocate
```

<a id="interface-DocumentNameConflict"></a>

**`DocumentNameConflict`** · `src/lib/document_service.py:42-43` · class · ×2 files · ×2 uses

```python
class DocumentNameConflict(Exception)
```

Another document already has the destination name.

<a id="interface-DocumentNotFound"></a>

**`DocumentNotFound`** · `src/lib/document_service.py:38-39` · class · ×2 files · ×3 uses

```python
class DocumentNotFound(Exception)
```

The document is unknown, outside the scope it was named in, or not stored.

<a id="interface-under"></a>

**`under`** · `src/lib/document_service.py:54-56` · function · ×2 files · ×3 uses

```python
def under(key: str, prefix: str) -> bool
```

Whether *key* is *prefix* itself or lies below it.

<a id="interface-DocumentScope"></a>

**`DocumentScope`** · `src/lib/document_service.py:60-120` · class · ×1 files · ×5 uses

```python
class DocumentScope
```

The notes collection (empty slug) or one project's documents: where its files are stored and how they are referenced.

Notes are referenced by their location alone, a project additionally lists its files in its catalog entry.

<a id="interface-InvalidDocumentName"></a>

**`InvalidDocumentName`** · `src/lib/document_service.py:50-51` · class · ×1 files · ×1 uses

```python
class InvalidDocumentName(ValueError)
```

A rename target without a usable file name.

<a id="interface-ProjectNotFound"></a>

**`ProjectNotFound`** · `src/lib/document_service.py:46-47` · class · ×1 files · ×1 uses

```python
class ProjectNotFound(Exception)
```

A project scope names a project the catalog does not have.

<a id="interface-add_extraction"></a>

**`add_extraction`** · `src/lib/document_service.py:178-186` · function · ×0 files · ×0 uses

```python
def add_extraction(store: ProjectStore, docs: DataStore, slug: str, stem: str, markdown: str) -> None
```

List the MinerU *markdown* of a PDF in project *slug*'s files as `<stem>.md`.

A document already stored under that name is kept.

<a id="interface-create"></a>

**`create`** · `src/lib/document_service.py:136-155` · function · ×0 files · ×0 uses

```python
def create(store: ProjectStore, docs: DataStore, scope: DocumentScope, name: str, content: str) -> str
```

Store the new text document *name* in *scope*, returning its key.

- A stored document of that name, listed or not, or another project file shown under it raises DocumentNameConflict
- A document its project cannot list is removed again, so a retry does not meet a name taken by an invisible file

<a id="interface-file_name"></a>

**`file_name`** · `src/lib/document_service.py:334-342` · function · ×0 files · ×0 uses

```python
def file_name(store: ProjectStore, docs: DataStore, key: str) -> str
```

The file name the stored project file *key* takes on disk: the name it is shown under.

- Canvases live in the app, so they raise DocumentNotFound like any key that is not a stored project file

<a id="interface-follow_library_pdf"></a>

**`follow_library_pdf`** · `src/lib/document_service.py:323-331` · function · ×0 files · ×0 uses

```python
def follow_library_pdf(assets: AssetStore, references: References, old_name: str, new_name: str, content: Callable[[], bytes]) -> None
```

Give the renamed PDF its library copy under *new_name* and let go of the one under *old_name* once nothing uses it.

A PDF that was never synced into the library gets no copy.

<a id="interface-is_known"></a>

**`is_known`** · `src/lib/document_service.py:123-128` · function · ×0 files · ×0 uses

```python
def is_known(store: ProjectStore, key: str) -> bool
```

Whether *key* is a library PDF, an architecture source or referenced by any project.

Anything else must look absent, so another user's documents stay undiscoverable.

<a id="interface-is_name_taken"></a>

**`is_name_taken`** · `src/lib/document_service.py:225-229` · function · ×0 files · ×0 uses

```python
def is_name_taken(store: ProjectStore, scope: DocumentScope, path: str, name: str) -> bool
```

Whether another file of *scope*'s project is shown as *name*, ignoring case.

<a id="interface-is_stored"></a>

**`is_stored`** · `src/lib/document_service.py:131-133` · function · ×0 files · ×0 uses

```python
def is_stored(docs: DataStore, assets: AssetStore, key: str) -> bool
```

Whether *key* is a stored document file or holds an asset.

<a id="interface-logger"></a>

**`logger`** · `src/lib/document_service.py:29` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-move"></a>

**`move`** · `src/lib/document_service.py:189-206` · function · ×0 files · ×0 uses

```python
def move(store: ProjectStore, docs: DataStore, relocate: Relocate, key: str, source: DocumentScope, target: DocumentScope) -> str
```

Move the stored document *key* from *source* to *target*, keeping the name it is shown under, returning its new key.

- A project keeps the file name in the key and the shown name as display name, a note is stored under the shown name
- Chats, canvases and other projects referencing *key* follow it to the new key

<a id="interface-move_to_folder"></a>

**`move_to_folder`** · `src/lib/document_service.py:345-363` · function · ×0 files · ×0 uses

```python
def move_to_folder(store: ProjectStore, docs: DataStore, relocate: Relocate, key: str, folder: Path) -> Path
```

Write the stored project file *key* into *folder* and relocate every reference to it there, returning the new file.

- From then on it is a mounted file: projects, chats and canvases read it from disk, and it is never deleted
- The file takes the name the document is shown under (`file_name`), an existing file of that name raises DocumentNameConflict

<a id="interface-rename"></a>

**`rename`** · `src/lib/document_service.py:232-255` · function · ×0 files · ×0 uses

```python
def rename(store: ProjectStore, docs: DataStore, relocate: Relocate, scope: DocumentScope, key: str, name: str) -> tuple[str, str]
```

Rename the stored document *key* of *scope* to *name* (see `renamed`), returning its new key and file name.

- The key moves, so its file name is the shown name, and a display name any project gave it is dropped
- Chats, canvases and projects referencing the key follow it, an existing document of that name raises DocumentNameConflict
- Only notes and project documents can be renamed: anything else raises InvalidDocumentName

<a id="interface-rename_on_disk"></a>

**`rename_on_disk`** · `src/lib/document_service.py:258-295` · function · ×0 files · ×0 uses

```python
def rename_on_disk(
    store: ProjectStore, relocate: Relocate, roots: FileRoots, files: DiskFiles, scope: DocumentScope, path: str, name: str,
) -> tuple[Path, list[Path]]
```

Rename the file at the absolute *path* inside its folder (see `renamed`), then repoint every reference to it.

Returns the new path and the other files whose content the references followed into (empty when none did).

- Allowed where saving is: *roots* decides, and a project scope must reference the file
- An existing file of that name raises DocumentNameConflict. The move is undone when the references cannot follow
- References: project file lists, `workbench/chats.json`, chats, canvases and their mutation log, notes
- A `.tex` file leaves its build outputs behind, so they are discarded and the next build starts clean
- Inside a tex project, its `.tex` and `.bib` files follow the new name (`latex_references`) and each is recorded as changed
  through *files*, one failing record leaves the others recorded. A failure there is logged and leaves the rename in place
- A `.tex` file without a root of its own follows in the nearest folder above that holds a root document

<a id="interface-renamed"></a>

**`renamed`** · `src/lib/document_service.py:209-222` · function · ×0 files · ×0 uses

```python
def renamed(file_name: str, name: str) -> str
```

*name* as the new name of the file *file_name*, which keeps its suffixes unless *name* ends in its last one.

Raises InvalidDocumentName for an empty name, a path separator or a control character.

<a id="interface-write"></a>

**`write`** · `src/lib/document_service.py:158-175` · function · ×0 files · ×0 uses

```python
def write(store: ProjectStore, docs: DataStore, assets: AssetStore, scope: DocumentScope, name: str, content: str) -> str
```

Create or overwrite the text document *name* in *scope*, returning its key.

A project document name is validated as one key segment, and its chat attachment copies with that file name are refreshed.
