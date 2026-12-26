# `src/backend/routes/workbench.py`

HTTP routes of the workbench: open LaTeX, Markdown and PDF files, create the first two, each with its own agent chats.

The workbench is where a user edits a document on disk beside an agent that works on the same file. These routes bring a stored project document onto the disk, create new ones, store pasted images and open or list the agent threads linked to a file.

Consumes:
- The document, project and asset stores, and the allowed file roots that bound the disk paths a request opens or pastes into
- `lib.threads.workbench_chats`, which holds the rules of the chats; this file maps its refusals to 400, 403 and 404
- LaTeX template sets for presentations and letters, including the image macro a set may have

Provides:
- For any supported path or stored key, the file to open and its kind
- HTTP access to the chats of a file: open, list, and note that a thread was told the new path

Invariants:
- All routes need host access
- A folder made for a create or a move is removed again when the operation fails; a create never adopts an existing folder (409), a move uses one that holds no file of that name

Facts:
- Opening a stored project document moves it to a folder on disk; stored PDFs and canvases stay stored, and notes are refused with 400
- A stored PDF is read from its library copy on disk, which is written again when missing; a PDF given by its disk path is read in place
- Preparing a project PDF first brings the library and its disk copy to that document's bytes, because the library holds one PDF per name
- Turning a LaTeX file into a project folder cannot be undone
- Pasting an image into LaTeX can also edit the root file: `graphicx` is added when it is not loaded

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/config.py`](../../config.py.md)
- [`src/lib/assistant/plot_image.py`](../../lib/assistant/plot_image.py.md)
- [`src/lib/content/attachment_materialize.py`](../../lib/content/attachment_materialize.py.md)
- [`src/lib/content/document_service.py`](../../lib/content/document_service.py.md)
- [`src/lib/content/project_store.py`](../../lib/content/project_store.py.md)
- [`src/lib/content/references.py`](../../lib/content/references.py.md)
- [`src/lib/content/workbench.py`](../../lib/content/workbench.py.md)
- [`src/lib/host_files/disk_files.py`](../../lib/host_files/disk_files.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_files/latex.py`](../../lib/host_files/latex.py.md)
- [`src/lib/host_files/latex_templates.py`](../../lib/host_files/latex_templates.py.md)
- [`src/lib/storage/asset_store.py`](../../lib/storage/asset_store.py.md)
- [`src/lib/storage/data_store.py`](../../lib/storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../../lib/storage/storage_namespace.py.md)
- [`src/lib/threads/engine.py`](../../lib/threads/engine.py.md)
- [`src/lib/threads/thread_imports.py`](../../lib/threads/thread_imports.py.md)
- [`src/lib/threads/thread_owners.py`](../../lib/threads/thread_owners.py.md)
- [`src/lib/threads/workbench_chats.py`](../../lib/threads/workbench_chats.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatTarget`](#interface-ChatTarget) | class | ×0 | ×0 | Open the chat of `path` (an absolute file, LaTeX project folder or notebook, or a stored canvas key). | `src/backend/routes/workbench.py:378-388` |
| [`Chats`](#interface-Chats) | constant | ×0 | ×0 |  | `src/backend/routes/workbench.py:402` |
| [`DiagramInsertion`](#interface-DiagramInsertion) | class | ×0 | ×0 | The drawing `svg` of the diagram `name`, `width` by `height` CSS pixels, goes into the LaTeX file `path`. | `src/backend/routes/workbench.py:316-323` |
| [`FilePath`](#interface-FilePath) | class | ×0 | ×0 | A project document key (`project/&lt;slug>/document/&lt;name>`) or an absolute disk path. | `src/backend/routes/workbench.py:74-77` |
| [`NewDocument`](#interface-NewDocument) | class | ×0 | ×0 | The document `name` of project `slug`, a LaTeX presentation of the template set `template` when given. | `src/backend/routes/workbench.py:87-92` |
| [`PlotInsertion`](#interface-PlotInsertion) | class | ×0 | ×0 | The saved plot `plot` (a document key) goes into the workbench file `path`. | `src/backend/routes/workbench.py:284-288` |
| [`PreparedFile`](#interface-PreparedFile) | class | ×0 | ×0 | The file on disk and its kind. | `src/backend/routes/workbench.py:80-84` |
| [`PromotedFolder`](#interface-PromotedFolder) | class | ×0 | ×0 |  | `src/backend/routes/workbench.py:102-103` |
| [`Promotion`](#interface-Promotion) | class | ×0 | ×0 | The LaTeX file `path` of project `slug` becomes a project folder. | `src/backend/routes/workbench.py:95-99` |
| [`StoredImage`](#interface-StoredImage) | class | ×0 | ×0 | Where a pasted image went, its path relative to the folder it is stored under (the project folder for LaTeX) and the… | `src/backend/routes/workbench.py:106-113` |
| [`ThreadNotice`](#interface-ThreadNotice) | class | ×0 | ×0 | The thread `thread_id` of the absolute file `path` was told where the file is now. | `src/backend/routes/workbench.py:116-120` |
| [`get_chats`](#interface-get_chats) | function | ×0 | ×0 | The threads linked to the absolute file, LaTeX project folder or canvas key `path` (`SessionLinks.of`) that the user… | `src/backend/routes/workbench.py:424-428` |
| [`get_document_chats`](#interface-get_document_chats) | function | ×0 | ×0 |  | `src/backend/routes/workbench.py:391-399` |
| [`post_chat`](#interface-post_chat) | function | ×0 | ×0 | Open the chat of `path` and make its thread the file's active one (`ChatTarget`). | `src/backend/routes/workbench.py:406-420` |
| [`post_chat_informed`](#interface-post_chat_informed) | function | ×0 | ×0 | The thread `thread_id` knows where the file `path` is now, so its messages stop naming it. | `src/backend/routes/workbench.py:432-435` |
| [`post_create`](#interface-post_create) | function | ×0 | ×0 | Create the document `name` of project `slug` in its workbench folder and list it in the project's files. | `src/backend/routes/workbench.py:199-231` |
| [`post_diagram`](#interface-post_diagram) | function | ×0 | ×0 | Store a diagram the app has drawn as a PDF for a LaTeX file, like a plot, and say how to reference it. | `src/backend/routes/workbench.py:327-341` |
| [`post_image`](#interface-post_image) | function | ×0 | ×0 | Store the PNG `file` pasted into the workbench file `path` as `imgs/img-&lt;YYYYMMDD-HHMMSS>.png` and say how to reference… | `src/backend/routes/workbench.py:259-281` |
| [`post_plot`](#interface-post_plot) | function | ×0 | ×0 | Store a saved plot as a still image beside the file, like a pasted one, and say how to reference it. | `src/backend/routes/workbench.py:292-313` |
| [`post_prepare`](#interface-post_prepare) | function | ×0 | ×0 | The disk file to open for `path`: an absolute file resolved in place, a stored project document moved into its… | `src/backend/routes/workbench.py:151-195` |
| [`post_promote`](#interface-post_promote) | function | ×0 | ×0 | Replace the listed `.tex` directly inside `&lt;slug>/&lt;folder>/` of a project by that folder, where it was in the list.… | `src/backend/routes/workbench.py:235-255` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/workbench.py:61` |

<a id="interface-ChatTarget"></a>

**`ChatTarget`** · `src/backend/routes/workbench.py:378-388` · class · ×0 files · ×0 uses

```python
class ChatTarget(BaseModel)
```

Open the chat of `path` (an absolute file, LaTeX project folder or notebook, or a stored canvas key).

`thread_id` resumes that thread, `new` starts one, otherwise the active thread resumes (a new one without).
`model` applies to a new thread only (None: the role's defaults), a resumed one keeps its own

<a id="interface-Chats"></a>

**`Chats`** · `src/backend/routes/workbench.py:402` · constant · ×0 files · ×0 uses

```python
Chats
```

<a id="interface-DiagramInsertion"></a>

**`DiagramInsertion`** · `src/backend/routes/workbench.py:316-323` · class · ×0 files · ×0 uses

```python
class DiagramInsertion(BaseModel)
```

The drawing `svg` of the diagram `name`, `width` by `height` CSS pixels, goes into the LaTeX file `path`.

<a id="interface-FilePath"></a>

**`FilePath`** · `src/backend/routes/workbench.py:74-77` · class · ×0 files · ×0 uses

```python
class FilePath(BaseModel)
```

A project document key (`project/<slug>/document/<name>`) or an absolute disk path.

<a id="interface-NewDocument"></a>

**`NewDocument`** · `src/backend/routes/workbench.py:87-92` · class · ×0 files · ×0 uses

```python
class NewDocument(BaseModel)
```

The document `name` of project `slug`, a LaTeX presentation of the template set `template` when given.

<a id="interface-PlotInsertion"></a>

**`PlotInsertion`** · `src/backend/routes/workbench.py:284-288` · class · ×0 files · ×0 uses

```python
class PlotInsertion(BaseModel)
```

The saved plot `plot` (a document key) goes into the workbench file `path`.

<a id="interface-PreparedFile"></a>

**`PreparedFile`** · `src/backend/routes/workbench.py:80-84` · class · ×0 files · ×0 uses

```python
class PreparedFile(BaseModel)
```

The file on disk and its kind.

<a id="interface-PromotedFolder"></a>

**`PromotedFolder`** · `src/backend/routes/workbench.py:102-103` · class · ×0 files · ×0 uses

```python
class PromotedFolder(BaseModel)
```

<a id="interface-Promotion"></a>

**`Promotion`** · `src/backend/routes/workbench.py:95-99` · class · ×0 files · ×0 uses

```python
class Promotion(BaseModel)
```

The LaTeX file `path` of project `slug` becomes a project folder.

<a id="interface-StoredImage"></a>

**`StoredImage`** · `src/backend/routes/workbench.py:106-113` · class · ×0 files · ×0 uses

```python
class StoredImage(BaseModel)
```

Where a pasted image went, its path relative to the folder it is stored under (the project folder for LaTeX)
and the text that references it from the file it was pasted into.

<a id="interface-ThreadNotice"></a>

**`ThreadNotice`** · `src/backend/routes/workbench.py:116-120` · class · ×0 files · ×0 uses

```python
class ThreadNotice(BaseModel)
```

The thread `thread_id` of the absolute file `path` was told where the file is now.

<a id="interface-get_chats"></a>

**`get_chats`** · `src/backend/routes/workbench.py:424-428` · function · ×0 files · ×0 uses

```python
async def get_chats(path: str, chats: Chats) -> ChatList
```

The threads linked to the absolute file, LaTeX project folder or canvas key `path` (`SessionLinks.of`) that the
user owns and the engine still has, linked Pi sessions as their imported threads; archived ones are left out.

<a id="interface-get_document_chats"></a>

**`get_document_chats`** · `src/backend/routes/workbench.py:391-399` · function · ×0 files · ×0 uses

```python
def get_document_chats(
    docs: Annotated[DataStore, Depends(get_document_store)],
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    assets: Annotated[AssetStore, Depends(get_asset_store)],
    owners: Annotated[ThreadOwners, Depends(get_thread_owners)],
    imports: Annotated[ThreadImports, Depends(get_thread_imports)],
    configs: Configs,
) -> DocumentChats
```

<a id="interface-post_chat"></a>

**`post_chat`** · `src/backend/routes/workbench.py:406-420` · function · ×0 files · ×0 uses

```python
async def post_chat(body: ChatTarget, chats: Chats) -> OpenedChat
```

Open the chat of `path` and make its thread the file's active one (`ChatTarget`).

- Linked Pi session ids become their imported threads first, so no file loses its chats
- A named thread that began elsewhere (any chat the document is attached to) owes the file's path to its next message,
  wherever that is typed
- A new thread runs role `workbench-<kind>` in the chat's folder and is registered to the user before it is linked
- The active thread is unlinked and replaced by a new one when the user does not own it or the engine lost it;
  a named one answers 404 instead
- Engine down answers 503 before any link changes
- A PDF answers where its extracted text is, or that the extraction is pending (G3)
- Two tabs opening a file at once share one new thread

<a id="interface-post_chat_informed"></a>

**`post_chat_informed`** · `src/backend/routes/workbench.py:432-435` · function · ×0 files · ×0 uses

```python
def post_chat_informed(body: ThreadNotice, chats: Chats) -> LinkedSession
```

The thread `thread_id` knows where the file `path` is now, so its messages stop naming it.

<a id="interface-post_create"></a>

**`post_create`** · `src/backend/routes/workbench.py:199-231` · function · ×0 files · ×0 uses

```python
def post_create(body: NewDocument, store: ProjectStore = Depends(get_project_store)) -> FilePath
```

Create the document `name` of project `slug` in its workbench folder and list it in the project's files.

- With `template` the document is a LaTeX project folder, listed as such: `main.tex` from the set's skeleton,
  its theme `.sty` and `imgs/`
- A template for a Markdown document or one that is no template set answers 400
- A folder that exists already answers 409 even without a file of that name, a leftover is never adopted
- A failure to list it removes the new folder with everything written into it

<a id="interface-post_diagram"></a>

**`post_diagram`** · `src/backend/routes/workbench.py:327-341` · function · ×0 files · ×0 uses

```python
async def post_diagram(
    body: DiagramInsertion, roots: FileRoots = Depends(get_file_roots), files: DiskFiles = Depends(get_disk_files)
) -> StoredImage
```

Store a diagram the app has drawn as a PDF for a LaTeX file, like a plot, and say how to reference it.

A small diagram stays small and a tall one fits the page: its share of the line's width follows its size.

<a id="interface-post_image"></a>

**`post_image`** · `src/backend/routes/workbench.py:259-281` · function · ×0 files · ×0 uses

```python
def post_image(
    file: Annotated[UploadFile, File()],
    path: str = Query(...),
    roots: FileRoots = Depends(get_file_roots),
    files: DiskFiles = Depends(get_disk_files),
) -> StoredImage
```

Store the PNG `file` pasted into the workbench file `path` as `imgs/img-<YYYYMMDD-HHMMSS>.png` and say how to reference it.

- A LaTeX file stores into its project folder and is referenced by `\\includegraphics`, a Markdown file next to itself with `![]()`
- A LaTeX presentation of a template set is referenced by the set's image macro
- A LaTeX root that does not load `graphicx` gets it, so the reference builds. Beamer, so every presentation, loads it
- Anything but a PNG answers 400, more than 20 MB 413, a name already taken 409

<a id="interface-post_plot"></a>

**`post_plot`** · `src/backend/routes/workbench.py:292-313` · function · ×0 files · ×0 uses

```python
async def post_plot(
    body: PlotInsertion,
    roots: FileRoots = Depends(get_file_roots),
    files: DiskFiles = Depends(get_disk_files),
    docs: DataStore = Depends(get_document_store),
) -> StoredImage
```

Store a saved plot as a still image beside the file, like a pasted one, and say how to reference it.

- A LaTeX file gets a PDF, whose lines and texts stay sharp in print, a Markdown file a PNG
- The image does not follow later changes of the plot; inserting again stores another one
- A figure that cannot be drawn answers 422

<a id="interface-post_prepare"></a>

**`post_prepare`** · `src/backend/routes/workbench.py:151-195` · function · ×0 files · ×0 uses

```python
def post_prepare(
    body: FilePath,
    store: ProjectStore = Depends(get_project_store),
    docs: DataStore = Depends(get_document_store),
    roots: FileRoots = Depends(get_file_roots),
    relocate: Relocate = Depends(get_relocate),
    assets: AssetStore = Depends(get_asset_store),
) -> PreparedFile
```

The disk file to open for `path`: an absolute file resolved in place, a stored project document moved into its workbench folder.

- A stored PDF is never moved, its library copy on disk is read where it is, for a project PDF with that document's bytes
- A stored canvas stays stored and answers its key, its sessions see it through screenshots
- Notes stay stored and open in the document editor, so their keys answer 400
- A workbench folder the file roots cannot reach answers 403 and nothing moves

<a id="interface-post_promote"></a>

**`post_promote`** · `src/backend/routes/workbench.py:235-255` · function · ×0 files · ×0 uses

```python
def post_promote(body: Promotion, store: ProjectStore = Depends(get_project_store)) -> PromotedFolder
```

Replace the listed `.tex` directly inside `<slug>/<folder>/` of a project by that folder, where it was in the list.
There is no way back.

- A file the project does not list answers 404, any other path 400, a folder that is listed already 409
- A display name `X.tex` becomes `X`, other display names stay

<a id="interface-router"></a>

**`router`** · `src/backend/routes/workbench.py:61` · constant · ×0 files · ×0 uses

```python
router
```
