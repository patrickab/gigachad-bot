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
| [`Relocate`](#interface-Relocate) | constant | ×3 | ×5 |  | `src/lib/content/document_service.py:44` |
| [`DocumentNameConflict`](#interface-DocumentNameConflict) | class | ×2 | ×2 | Another document already has the destination name. | `src/lib/content/document_service.py:51-52` |
| [`DocumentNotFound`](#interface-DocumentNotFound) | class | ×2 | ×3 | The document is unknown, outside the scope it was named in, or not stored. | `src/lib/content/document_service.py:47-48` |
| [`under`](#interface-under) | function | ×2 | ×3 | Whether *key* is *prefix* itself or lies below it. | `src/lib/content/document_service.py:63-65` |
| [`DocumentScope`](#interface-DocumentScope) | class | ×1 | ×6 | The notes (empty slug) or the documents of one project. | `src/lib/content/document_service.py:69-122` |
| [`InvalidDocumentName`](#interface-InvalidDocumentName) | class | ×1 | ×1 | A rename target without a usable file name. | `src/lib/content/document_service.py:59-60` |
| [`ProjectNotFound`](#interface-ProjectNotFound) | class | ×1 | ×1 | A project scope names a project the catalog does not have. | `src/lib/content/document_service.py:55-56` |
| [`add_extraction`](#interface-add_extraction) | function | ×0 | ×0 | Add the *markdown* extracted from the PDF at *pdf* to the project as `&lt;stem>.md`, marked as its extraction. | `src/lib/content/document_service.py:204-215` |
| [`create`](#interface-create) | function | ×0 | ×0 | Store the new document *name* in *scope*, returning its key. All or nothing. | `src/lib/content/document_service.py:135-153` |
| [`extractions`](#interface-extractions) | function | ×0 | ×0 | The PDF each extraction listed in project *slug* was made from, by the Markdown's path. | `src/lib/content/document_service.py:218-244` |
| [`file_name`](#interface-file_name) | function | ×0 | ×0 | The file name the stored project document *key* takes on disk: the name it is shown under. | `src/lib/content/document_service.py:388-396` |
| [`follow_library_pdf`](#interface-follow_library_pdf) | function | ×0 | ×0 | Move the library copy of a renamed PDF to its new name. The old copy stays while something else uses it. | `src/lib/content/document_service.py:380-385` |
| [`is_known`](#interface-is_known) | function | ×0 | ×0 | Whether *key* is a library PDF, an architecture source or referenced by any project. | `src/lib/content/document_service.py:125-127` |
| [`is_name_taken`](#interface-is_name_taken) | function | ×0 | ×0 | Whether another file of *scope*'s project is shown as *name*, ignoring case. | `src/lib/content/document_service.py:289-293` |
| [`is_stored`](#interface-is_stored) | function | ×0 | ×0 | Whether *key* holds a document or an asset. | `src/lib/content/document_service.py:130-132` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/content/document_service.py:41` |
| [`move`](#interface-move) | function | ×0 | ×0 | Move the stored document *key* from *source* to *target*, keeping the name it is shown under, returning its new key. | `src/lib/content/document_service.py:253-270` |
| [`move_to_folder`](#interface-move_to_folder) | function | ×0 | ×0 | Move the stored project document *key* into *folder* on disk under its shown name, returning the new file. | `src/lib/content/document_service.py:399-416` |
| [`rename`](#interface-rename) | function | ×0 | ×0 | Rename the stored document *key* of *scope* to `renamed(..., name)`, returning its new key and file name. | `src/lib/content/document_service.py:296-318` |
| [`rename_on_disk`](#interface-rename_on_disk) | function | ×0 | ×0 | Rename the file at the absolute *path* to `renamed(..., name)`, returning its new path and the other files rewritten… | `src/lib/content/document_service.py:321-352` |
| [`renamed`](#interface-renamed) | function | ×0 | ×0 | *name* with the suffixes of *file_name* added, unless it ends in the last of them. | `src/lib/content/document_service.py:273-286` |
| [`write`](#interface-write) | function | ×0 | ×0 | Create or overwrite the text document *name* in *scope*, returning its key and the stored text. | `src/lib/content/document_service.py:177-201` |

<a id="interface-Relocate"></a>

**`Relocate`** · `src/lib/content/document_service.py:44` · constant · ×3 files · ×5 uses

```python
Relocate
```

<a id="interface-DocumentNameConflict"></a>

**`DocumentNameConflict`** · `src/lib/content/document_service.py:51-52` · class · ×2 files · ×2 uses

```python
class DocumentNameConflict(Exception)
```

Another document already has the destination name.

<a id="interface-DocumentNotFound"></a>

**`DocumentNotFound`** · `src/lib/content/document_service.py:47-48` · class · ×2 files · ×3 uses

```python
class DocumentNotFound(Exception)
```

The document is unknown, outside the scope it was named in, or not stored.

<a id="interface-under"></a>

**`under`** · `src/lib/content/document_service.py:63-65` · function · ×2 files · ×3 uses

```python
def under(key: str, prefix: str) -> bool
```

Whether *key* is *prefix* itself or lies below it.

<a id="interface-DocumentScope"></a>

**`DocumentScope`** · `src/lib/content/document_service.py:69-122` · class · ×1 files · ×6 uses

```python
class DocumentScope
```

The notes (empty slug) or the documents of one project.

<a id="interface-InvalidDocumentName"></a>

**`InvalidDocumentName`** · `src/lib/content/document_service.py:59-60` · class · ×1 files · ×1 uses

```python
class InvalidDocumentName(ValueError)
```

A rename target without a usable file name.

<a id="interface-ProjectNotFound"></a>

**`ProjectNotFound`** · `src/lib/content/document_service.py:55-56` · class · ×1 files · ×1 uses

```python
class ProjectNotFound(Exception)
```

A project scope names a project the catalog does not have.

<a id="interface-add_extraction"></a>

**`add_extraction`** · `src/lib/content/document_service.py:204-215` · function · ×0 files · ×0 uses

```python
def add_extraction(store: ProjectStore, docs: DataStore, slug: str, pdf: str, markdown: str) -> None
```

Add the *markdown* extracted from the PDF at *pdf* to the project as `<stem>.md`, marked as its extraction.

- A document already stored under that name is kept, and not marked
- Not marked either when the project no longer lists *pdf*

<a id="interface-create"></a>

**`create`** · `src/lib/content/document_service.py:135-153` · function · ×0 files · ×0 uses

```python
def create(store: ProjectStore, docs: DataStore, scope: DocumentScope, name: str, content: bytes) -> str
```

Store the new document *name* in *scope*, returning its key. All or nothing.

DocumentNameConflict when a document of that name is stored, listed or not, or a project file is shown under it.

<a id="interface-extractions"></a>

**`extractions`** · `src/lib/content/document_service.py:218-244` · function · ×0 files · ×0 uses

```python
def extractions(store: ProjectStore, docs: DataStore, assets: AssetStore, slug: str) -> dict[str, str]
```

The PDF each extraction listed in project *slug* was made from, by the Markdown's path.

An unmarked `<stem>.md` of a listed PDF counts too while its text is what was extracted from that PDF.

<a id="interface-file_name"></a>

**`file_name`** · `src/lib/content/document_service.py:388-396` · function · ×0 files · ×0 uses

```python
def file_name(store: ProjectStore, docs: DataStore, key: str) -> str
```

The file name the stored project document *key* takes on disk: the name it is shown under.

DocumentNotFound for a canvas, which cannot leave the app, and for anything else that is no such document.

<a id="interface-follow_library_pdf"></a>

**`follow_library_pdf`** · `src/lib/content/document_service.py:380-385` · function · ×0 files · ×0 uses

```python
def follow_library_pdf(assets: AssetStore, references: References, old_name: str, new_name: str, content: Callable[[], bytes]) -> None
```

Move the library copy of a renamed PDF to its new name. The old copy stays while something else uses it.

<a id="interface-is_known"></a>

**`is_known`** · `src/lib/content/document_service.py:125-127` · function · ×0 files · ×0 uses

```python
def is_known(store: ProjectStore, key: str) -> bool
```

Whether *key* is a library PDF, an architecture source or referenced by any project.

<a id="interface-is_name_taken"></a>

**`is_name_taken`** · `src/lib/content/document_service.py:289-293` · function · ×0 files · ×0 uses

```python
def is_name_taken(store: ProjectStore, scope: DocumentScope, path: str, name: str) -> bool
```

Whether another file of *scope*'s project is shown as *name*, ignoring case.

<a id="interface-is_stored"></a>

**`is_stored`** · `src/lib/content/document_service.py:130-132` · function · ×0 files · ×0 uses

```python
def is_stored(docs: DataStore, assets: AssetStore, key: str) -> bool
```

Whether *key* holds a document or an asset.

<a id="interface-logger"></a>

**`logger`** · `src/lib/content/document_service.py:41` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-move"></a>

**`move`** · `src/lib/content/document_service.py:253-270` · function · ×0 files · ×0 uses

```python
def move(store: ProjectStore, docs: DataStore, relocate: Relocate, key: str, source: DocumentScope, target: DocumentScope) -> str
```

Move the stored document *key* from *source* to *target*, keeping the name it is shown under, returning its new key.

Whatever references *key* follows. DocumentNameConflict when *target* has a document of that name.

<a id="interface-move_to_folder"></a>

**`move_to_folder`** · `src/lib/content/document_service.py:399-416` · function · ×0 files · ×0 uses

```python
def move_to_folder(store: ProjectStore, docs: DataStore, relocate: Relocate, key: str, folder: Path) -> Path
```

Move the stored project document *key* into *folder* on disk under its shown name, returning the new file.

Whatever references the document follows. DocumentNameConflict when *folder* has a file of that name.

<a id="interface-rename"></a>

**`rename`** · `src/lib/content/document_service.py:296-318` · function · ×0 files · ×0 uses

```python
def rename(store: ProjectStore, docs: DataStore, relocate: Relocate, scope: DocumentScope, key: str, name: str) -> tuple[str, str]
```

Rename the stored document *key* of *scope* to `renamed(..., name)`, returning its new key and file name.

- Whatever references the key follows, and every project shows the document under its new file name
- DocumentNameConflict for a taken name, InvalidDocumentName for anything but a note or project document

<a id="interface-rename_on_disk"></a>

**`rename_on_disk`** · `src/lib/content/document_service.py:321-352` · function · ×0 files · ×0 uses

```python
def rename_on_disk(
    store: ProjectStore, relocate: Relocate, roots: FileRoots, files: DiskFiles, scope: DocumentScope, path: str, name: str,
) -> tuple[Path, list[Path]]
```

Rename the file at the absolute *path* to `renamed(..., name)`, returning its new path and the other files rewritten for it.

- Whatever references the path follows, else the file keeps its old name. DocumentNameConflict for a taken name
- Refused where *roots* refuses saving, DocumentNotFound for a file the project of *scope* does not reference
- The rewritten files are the `.tex` and `.bib` files of the same LaTeX project. A failure there leaves the rename in place

<a id="interface-renamed"></a>

**`renamed`** · `src/lib/content/document_service.py:273-286` · function · ×0 files · ×0 uses

```python
def renamed(file_name: str, name: str) -> str
```

*name* with the suffixes of *file_name* added, unless it ends in the last of them.

InvalidDocumentName for an empty name, a path separator or a control character.

<a id="interface-write"></a>

**`write`** · `src/lib/content/document_service.py:177-201` · function · ×0 files · ×0 uses

```python
def write(
    store: ProjectStore, docs: DataStore, assets: AssetStore, scope: DocumentScope, name: str, content: str, base: str | None = None,
) -> tuple[str, str]
```

Create or overwrite the text document *name* in *scope*, returning its key and the stored text.

- With *base*, the text *content* was made from, changes the document got since are merged in (`text_over`)
- Copies of a project document attached to the project's chats are refreshed
