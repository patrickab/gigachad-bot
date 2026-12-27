# `src/lib/content/document_service.py`

Creates, writes, moves and renames notes and project documents while keeping every reference to them in step.

Consumes:
- The project store, the data and asset stores, and a relocate function that repoints references

Provides:
- Scoped create, write with merge, rename, move to a folder, and the list of PDF extractions

Facts:
- Extractions stored without a mark are recognised by name and unchanged library text

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/content/attachment_materialize.py`](attachment_materialize.py.md)
- [`src/lib/content/project_store.py`](project_store.py.md)
- [`src/lib/content/references.py`](references.py.md)
- [`src/lib/content/workbench.py`](workbench.py.md)
- [`src/lib/foundation/text_merge.py`](../foundation/text_merge.py.md)
- [`src/lib/host_files/disk_files.py`](../host_files/disk_files.py.md)
- [`src/lib/host_files/file_roots.py`](../host_files/file_roots.py.md)
- [`src/lib/host_files/latex.py`](../host_files/latex.py.md)
- [`src/lib/host_files/latex_references.py`](../host_files/latex_references.py.md)
- [`src/lib/storage/asset_store.py`](../storage/asset_store.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/documents.py`](../../backend/routes/documents.py.md)
- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Relocate`](#interface-Relocate) | constant | ×3 | ×5 |  | `src/lib/content/document_service.py:46` |
| [`DocumentNameConflict`](#interface-DocumentNameConflict) | class | ×2 | ×2 | Another document already has the destination name. | `src/lib/content/document_service.py:57-58` |
| [`DocumentNotFound`](#interface-DocumentNotFound) | class | ×2 | ×3 | The document is unknown, outside the scope it was named in, or not stored. | `src/lib/content/document_service.py:53-54` |
| [`under`](#interface-under) | function | ×2 | ×3 | Whether *key* is *prefix* itself or lies below it. | `src/lib/content/document_service.py:69-71` |
| [`DocumentScope`](#interface-DocumentScope) | class | ×1 | ×6 | The notes collection (empty slug) or one project's documents: where its files are stored and how they are referenced. | `src/lib/content/document_service.py:75-135` |
| [`InvalidDocumentName`](#interface-InvalidDocumentName) | class | ×1 | ×1 | A rename target without a usable file name. | `src/lib/content/document_service.py:65-66` |
| [`ProjectNotFound`](#interface-ProjectNotFound) | class | ×1 | ×1 | A project scope names a project the catalog does not have. | `src/lib/content/document_service.py:61-62` |
| [`add_extraction`](#interface-add_extraction) | function | ×0 | ×0 | List the MinerU *markdown* of the PDF at *pdf* in project *slug*'s files as `&lt;stem>.md`, marked as its extraction. | `src/lib/content/document_service.py:221-232` |
| [`create`](#interface-create) | function | ×0 | ×0 | Store the new document *name* in *scope*, returning its key. | `src/lib/content/document_service.py:151-170` |
| [`extractions`](#interface-extractions) | function | ×0 | ×0 | The PDF each extraction listed in project *slug* was made from, by the Markdown's path. | `src/lib/content/document_service.py:235-262` |
| [`file_name`](#interface-file_name) | function | ×0 | ×0 | The file name the stored project file *key* takes on disk: the name it is shown under. | `src/lib/content/document_service.py:418-426` |
| [`follow_library_pdf`](#interface-follow_library_pdf) | function | ×0 | ×0 | Give the renamed PDF its library copy under *new_name* and let go of the one under *old_name* once nothing uses it. | `src/lib/content/document_service.py:407-415` |
| [`is_known`](#interface-is_known) | function | ×0 | ×0 | Whether *key* is a library PDF, an architecture source or referenced by any project. | `src/lib/content/document_service.py:138-143` |
| [`is_name_taken`](#interface-is_name_taken) | function | ×0 | ×0 | Whether another file of *scope*'s project is shown as *name*, ignoring case. | `src/lib/content/document_service.py:309-313` |
| [`is_stored`](#interface-is_stored) | function | ×0 | ×0 | Whether *key* is a stored document file or holds an asset. | `src/lib/content/document_service.py:146-148` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/content/document_service.py:44` |
| [`move`](#interface-move) | function | ×0 | ×0 | Move the stored document *key* from *source* to *target*, keeping the name it is shown under, returning its new key. | `src/lib/content/document_service.py:272-290` |
| [`move_to_folder`](#interface-move_to_folder) | function | ×0 | ×0 | Write the stored project file *key* into *folder* and relocate every reference to it there, returning the new file. | `src/lib/content/document_service.py:429-447` |
| [`rename`](#interface-rename) | function | ×0 | ×0 | Rename the stored document *key* of *scope* to *name* (see `renamed`), returning its new key and file name. | `src/lib/content/document_service.py:316-339` |
| [`rename_on_disk`](#interface-rename_on_disk) | function | ×0 | ×0 | Rename the file at the absolute *path* inside its folder (see `renamed`), then repoint every reference to it. | `src/lib/content/document_service.py:342-379` |
| [`renamed`](#interface-renamed) | function | ×0 | ×0 | *name* as the new name of the file *file_name*, which keeps its suffixes unless *name* ends in its last one. | `src/lib/content/document_service.py:293-306` |
| [`write`](#interface-write) | function | ×0 | ×0 | Create or overwrite the text document *name* in *scope*, returning its key and the stored text. | `src/lib/content/document_service.py:194-218` |

<a id="interface-Relocate"></a>

**`Relocate`** · `src/lib/content/document_service.py:46` · constant · ×3 files · ×5 uses

```python
Relocate
```

<a id="interface-DocumentNameConflict"></a>

**`DocumentNameConflict`** · `src/lib/content/document_service.py:57-58` · class · ×2 files · ×2 uses

```python
class DocumentNameConflict(Exception)
```

Another document already has the destination name.

<a id="interface-DocumentNotFound"></a>

**`DocumentNotFound`** · `src/lib/content/document_service.py:53-54` · class · ×2 files · ×3 uses

```python
class DocumentNotFound(Exception)
```

The document is unknown, outside the scope it was named in, or not stored.

<a id="interface-under"></a>

**`under`** · `src/lib/content/document_service.py:69-71` · function · ×2 files · ×3 uses

```python
def under(key: str, prefix: str) -> bool
```

Whether *key* is *prefix* itself or lies below it.

<a id="interface-DocumentScope"></a>

**`DocumentScope`** · `src/lib/content/document_service.py:75-135` · class · ×1 files · ×6 uses

```python
class DocumentScope
```

The notes collection (empty slug) or one project's documents: where its files are stored and how they are referenced.

Notes are referenced by their location alone, a project additionally lists its files in its catalog entry.

<a id="interface-InvalidDocumentName"></a>

**`InvalidDocumentName`** · `src/lib/content/document_service.py:65-66` · class · ×1 files · ×1 uses

```python
class InvalidDocumentName(ValueError)
```

A rename target without a usable file name.

<a id="interface-ProjectNotFound"></a>

**`ProjectNotFound`** · `src/lib/content/document_service.py:61-62` · class · ×1 files · ×1 uses

```python
class ProjectNotFound(Exception)
```

A project scope names a project the catalog does not have.

<a id="interface-add_extraction"></a>

**`add_extraction`** · `src/lib/content/document_service.py:221-232` · function · ×0 files · ×0 uses

```python
def add_extraction(store: ProjectStore, docs: DataStore, slug: str, pdf: str, markdown: str) -> None
```

List the MinerU *markdown* of the PDF at *pdf* in project *slug*'s files as `<stem>.md`, marked as its extraction.

- A document already stored under that name is kept, and not marked
- Nor is one whose PDF left *pdf* meanwhile: `extractions` finds it by its text if the PDF kept its file name

<a id="interface-create"></a>

**`create`** · `src/lib/content/document_service.py:151-170` · function · ×0 files · ×0 uses

```python
def create(store: ProjectStore, docs: DataStore, scope: DocumentScope, name: str, content: bytes) -> str
```

Store the new document *name* in *scope*, returning its key.

- A stored document of that name, listed or not, or another project file shown under it raises DocumentNameConflict
- A document its project cannot list is removed again, so a retry does not meet a name taken by an invisible file

<a id="interface-extractions"></a>

**`extractions`** · `src/lib/content/document_service.py:235-262` · function · ×0 files · ×0 uses

```python
def extractions(store: ProjectStore, docs: DataStore, assets: AssetStore, slug: str) -> dict[str, str]
```

The PDF each extraction listed in project *slug* was made from, by the Markdown's path.

- Marked by `add_extraction`
- Stored before marks existed: `<stem>.md` of a listed PDF, while its text is still the library's Markdown of that PDF

<a id="interface-file_name"></a>

**`file_name`** · `src/lib/content/document_service.py:418-426` · function · ×0 files · ×0 uses

```python
def file_name(store: ProjectStore, docs: DataStore, key: str) -> str
```

The file name the stored project file *key* takes on disk: the name it is shown under.

- Canvases live in the app, so they raise DocumentNotFound like any key that is not a stored project file

<a id="interface-follow_library_pdf"></a>

**`follow_library_pdf`** · `src/lib/content/document_service.py:407-415` · function · ×0 files · ×0 uses

```python
def follow_library_pdf(assets: AssetStore, references: References, old_name: str, new_name: str, content: Callable[[], bytes]) -> None
```

Give the renamed PDF its library copy under *new_name* and let go of the one under *old_name* once nothing uses it.

A PDF that was never synced into the library gets no copy.

<a id="interface-is_known"></a>

**`is_known`** · `src/lib/content/document_service.py:138-143` · function · ×0 files · ×0 uses

```python
def is_known(store: ProjectStore, key: str) -> bool
```

Whether *key* is a library PDF, an architecture source or referenced by any project.

Anything else must look absent, so another user's documents stay undiscoverable.

<a id="interface-is_name_taken"></a>

**`is_name_taken`** · `src/lib/content/document_service.py:309-313` · function · ×0 files · ×0 uses

```python
def is_name_taken(store: ProjectStore, scope: DocumentScope, path: str, name: str) -> bool
```

Whether another file of *scope*'s project is shown as *name*, ignoring case.

<a id="interface-is_stored"></a>

**`is_stored`** · `src/lib/content/document_service.py:146-148` · function · ×0 files · ×0 uses

```python
def is_stored(docs: DataStore, assets: AssetStore, key: str) -> bool
```

Whether *key* is a stored document file or holds an asset.

<a id="interface-logger"></a>

**`logger`** · `src/lib/content/document_service.py:44` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-move"></a>

**`move`** · `src/lib/content/document_service.py:272-290` · function · ×0 files · ×0 uses

```python
def move(store: ProjectStore, docs: DataStore, relocate: Relocate, key: str, source: DocumentScope, target: DocumentScope) -> str
```

Move the stored document *key* from *source* to *target*, keeping the name it is shown under, returning its new key.

- A project keeps the file name in the key and the shown name as display name, a note is stored under the shown name
- Chats, canvases and other projects referencing *key* follow it to the new key

<a id="interface-move_to_folder"></a>

**`move_to_folder`** · `src/lib/content/document_service.py:429-447` · function · ×0 files · ×0 uses

```python
def move_to_folder(store: ProjectStore, docs: DataStore, relocate: Relocate, key: str, folder: Path) -> Path
```

Write the stored project file *key* into *folder* and relocate every reference to it there, returning the new file.

- From then on it is a mounted file: projects, chats and canvases read it from disk, and it is never deleted
- The file takes the name the document is shown under (`file_name`), an existing file of that name raises DocumentNameConflict

<a id="interface-rename"></a>

**`rename`** · `src/lib/content/document_service.py:316-339` · function · ×0 files · ×0 uses

```python
def rename(store: ProjectStore, docs: DataStore, relocate: Relocate, scope: DocumentScope, key: str, name: str) -> tuple[str, str]
```

Rename the stored document *key* of *scope* to *name* (see `renamed`), returning its new key and file name.

- The key moves, so its file name is the shown name, and a display name any project gave it is dropped
- Chats, canvases and projects referencing the key follow it, an existing document of that name raises DocumentNameConflict
- Only notes and project documents can be renamed: anything else raises InvalidDocumentName

<a id="interface-rename_on_disk"></a>

**`rename_on_disk`** · `src/lib/content/document_service.py:342-379` · function · ×0 files · ×0 uses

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

**`renamed`** · `src/lib/content/document_service.py:293-306` · function · ×0 files · ×0 uses

```python
def renamed(file_name: str, name: str) -> str
```

*name* as the new name of the file *file_name*, which keeps its suffixes unless *name* ends in its last one.

Raises InvalidDocumentName for an empty name, a path separator or a control character.

<a id="interface-write"></a>

**`write`** · `src/lib/content/document_service.py:194-218` · function · ×0 files · ×0 uses

```python
def write(
    store: ProjectStore, docs: DataStore, assets: AssetStore, scope: DocumentScope, name: str, content: str, base: str | None = None,
) -> tuple[str, str]
```

Create or overwrite the text document *name* in *scope*, returning its key and the stored text.

- With *base*, the text *content* was made from, changes the document got since are merged in (see `text_over`)
- A project document name is validated as one key segment, and its chat attachment copies with that file name are refreshed
