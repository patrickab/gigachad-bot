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
| [`ChatTarget`](#interface-ChatTarget) | class | ×0 | ×0 | The chat to open beside `path`, an absolute file, a LaTeX project folder or the key of a stored canvas. | `src/backend/routes/workbench.py:360-370` |
| [`Chats`](#interface-Chats) | constant | ×0 | ×0 |  | `src/backend/routes/workbench.py:384` |
| [`DiagramInsertion`](#interface-DiagramInsertion) | class | ×0 | ×0 | The drawing of the diagram `name`, its size in CSS pixels, to insert into the LaTeX file `path`. | `src/backend/routes/workbench.py:300-307` |
| [`FilePath`](#interface-FilePath) | class | ×0 | ×0 | A project document key (`project/&lt;slug>/document/&lt;name>`) or an absolute disk path. | `src/backend/routes/workbench.py:67-70` |
| [`NewDocument`](#interface-NewDocument) | class | ×0 | ×0 | A document of project `slug`, a LaTeX presentation when it names a template set in `template`. | `src/backend/routes/workbench.py:80-85` |
| [`PlotInsertion`](#interface-PlotInsertion) | class | ×0 | ×0 | The saved plot `plot` (a document key or a file on disk) to insert into the workbench file `path`. | `src/backend/routes/workbench.py:269-273` |
| [`PreparedFile`](#interface-PreparedFile) | class | ×0 | ×0 | The file to open, on disk or the key of a stored canvas. | `src/backend/routes/workbench.py:73-77` |
| [`PromotedFolder`](#interface-PromotedFolder) | class | ×0 | ×0 |  | `src/backend/routes/workbench.py:95-96` |
| [`Promotion`](#interface-Promotion) | class | ×0 | ×0 | The LaTeX file `path` of project `slug` to turn into a project folder. | `src/backend/routes/workbench.py:88-92` |
| [`StoredImage`](#interface-StoredImage) | class | ×0 | ×0 | The stored image, the text that shows it in the document, and the other files this changed. | `src/backend/routes/workbench.py:99-108` |
| [`ThreadNotice`](#interface-ThreadNotice) | class | ×0 | ×0 | The thread `thread_id` of the absolute file `path` was told where the file is now. | `src/backend/routes/workbench.py:111-115` |
| [`get_chats`](#interface-get_chats) | function | ×0 | ×0 | The chats of `path`, an absolute file, a LaTeX project folder or the key of a stored canvas. | `src/backend/routes/workbench.py:399-402` |
| [`get_document_chats`](#interface-get_document_chats) | function | ×0 | ×0 |  | `src/backend/routes/workbench.py:373-381` |
| [`post_chat`](#interface-post_chat) | function | ×0 | ×0 | Open the chat of a file and make its thread the file's active one. | `src/backend/routes/workbench.py:388-395` |
| [`post_chat_informed`](#interface-post_chat_informed) | function | ×0 | ×0 | Record that the thread knows where the file is now, so that its messages stop naming the path. | `src/backend/routes/workbench.py:406-409` |
| [`post_create`](#interface-post_create) | function | ×0 | ×0 | Create the document `name` of project `slug` and list it in the project's files. | `src/backend/routes/workbench.py:189-219` |
| [`post_diagram`](#interface-post_diagram) | function | ×0 | ×0 | Store a diagram the app has drawn as a PDF, like a pasted image, and say how to reference it. | `src/backend/routes/workbench.py:311-325` |
| [`post_image`](#interface-post_image) | function | ×0 | ×0 | Store the PNG `file` pasted into the workbench file `path` and say how to reference it. | `src/backend/routes/workbench.py:245-266` |
| [`post_plot`](#interface-post_plot) | function | ×0 | ×0 | Store a saved plot like a pasted image, a PDF for LaTeX and a PNG for Markdown, and say how to reference it. | `src/backend/routes/workbench.py:277-297` |
| [`post_prepare`](#interface-post_prepare) | function | ×0 | ×0 | The file to open for `path`. A stored Markdown or LaTeX document moves to its workbench folder on disk for good. | `src/backend/routes/workbench.py:143-185` |
| [`post_promote`](#interface-post_promote) | function | ×0 | ×0 | List the folder of a project's LaTeX document in place of the document. There is no way back. | `src/backend/routes/workbench.py:223-241` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/workbench.py:54` |

<a id="interface-ChatTarget"></a>

**`ChatTarget`** · `src/backend/routes/workbench.py:360-370` · class · ×0 files · ×0 uses

```python
class ChatTarget(BaseModel)
```

The chat to open beside `path`, an absolute file, a LaTeX project folder or the key of a stored canvas.

- `thread_id` resumes that thread, `new` starts one, otherwise the active thread resumes
- `model` applies to a new thread only

<a id="interface-Chats"></a>

**`Chats`** · `src/backend/routes/workbench.py:384` · constant · ×0 files · ×0 uses

```python
Chats
```

<a id="interface-DiagramInsertion"></a>

**`DiagramInsertion`** · `src/backend/routes/workbench.py:300-307` · class · ×0 files · ×0 uses

```python
class DiagramInsertion(BaseModel)
```

The drawing of the diagram `name`, its size in CSS pixels, to insert into the LaTeX file `path`.

<a id="interface-FilePath"></a>

**`FilePath`** · `src/backend/routes/workbench.py:67-70` · class · ×0 files · ×0 uses

```python
class FilePath(BaseModel)
```

A project document key (`project/<slug>/document/<name>`) or an absolute disk path.

<a id="interface-NewDocument"></a>

**`NewDocument`** · `src/backend/routes/workbench.py:80-85` · class · ×0 files · ×0 uses

```python
class NewDocument(BaseModel)
```

A document of project `slug`, a LaTeX presentation when it names a template set in `template`.

<a id="interface-PlotInsertion"></a>

**`PlotInsertion`** · `src/backend/routes/workbench.py:269-273` · class · ×0 files · ×0 uses

```python
class PlotInsertion(BaseModel)
```

The saved plot `plot` (a document key or a file on disk) to insert into the workbench file `path`.

<a id="interface-PreparedFile"></a>

**`PreparedFile`** · `src/backend/routes/workbench.py:73-77` · class · ×0 files · ×0 uses

```python
class PreparedFile(BaseModel)
```

The file to open, on disk or the key of a stored canvas.

<a id="interface-PromotedFolder"></a>

**`PromotedFolder`** · `src/backend/routes/workbench.py:95-96` · class · ×0 files · ×0 uses

```python
class PromotedFolder(BaseModel)
```

<a id="interface-Promotion"></a>

**`Promotion`** · `src/backend/routes/workbench.py:88-92` · class · ×0 files · ×0 uses

```python
class Promotion(BaseModel)
```

The LaTeX file `path` of project `slug` to turn into a project folder.

<a id="interface-StoredImage"></a>

**`StoredImage`** · `src/backend/routes/workbench.py:99-108` · class · ×0 files · ×0 uses

```python
class StoredImage(BaseModel)
```

The stored image, the text that shows it in the document, and the other files this changed.

`placeholder_path` is relative to the LaTeX project folder, or to the folder of the Markdown file.

<a id="interface-ThreadNotice"></a>

**`ThreadNotice`** · `src/backend/routes/workbench.py:111-115` · class · ×0 files · ×0 uses

```python
class ThreadNotice(BaseModel)
```

The thread `thread_id` of the absolute file `path` was told where the file is now.

<a id="interface-get_chats"></a>

**`get_chats`** · `src/backend/routes/workbench.py:399-402` · function · ×0 files · ×0 uses

```python
async def get_chats(path: str, chats: Chats) -> ChatList
```

The chats of `path`, an absolute file, a LaTeX project folder or the key of a stored canvas.

<a id="interface-get_document_chats"></a>

**`get_document_chats`** · `src/backend/routes/workbench.py:373-381` · function · ×0 files · ×0 uses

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

**`post_chat`** · `src/backend/routes/workbench.py:388-395` · function · ×0 files · ×0 uses

```python
async def post_chat(body: ChatTarget, chats: Chats) -> OpenedChat
```

Open the chat of a file and make its thread the file's active one.

- A lost active thread is replaced by a new one, a lost `thread_id` answers 404
- 503 while the engine is down, no link changes then

<a id="interface-post_chat_informed"></a>

**`post_chat_informed`** · `src/backend/routes/workbench.py:406-409` · function · ×0 files · ×0 uses

```python
def post_chat_informed(body: ThreadNotice, chats: Chats) -> LinkedSession
```

Record that the thread knows where the file is now, so that its messages stop naming the path.

<a id="interface-post_create"></a>

**`post_create`** · `src/backend/routes/workbench.py:189-219` · function · ×0 files · ×0 uses

```python
def post_create(body: NewDocument, store: ProjectStore = Depends(get_project_store)) -> FilePath
```

Create the document `name` of project `slug` and list it in the project's files.

- With `template` it is a LaTeX project folder, listed as such
- A folder left over from an earlier document of that name answers 409

<a id="interface-post_diagram"></a>

**`post_diagram`** · `src/backend/routes/workbench.py:311-325` · function · ×0 files · ×0 uses

```python
async def post_diagram(
    body: DiagramInsertion, roots: FileRoots = Depends(get_file_roots), files: DiskFiles = Depends(get_disk_files)
) -> StoredImage
```

Store a diagram the app has drawn as a PDF, like a pasted image, and say how to reference it.

A small diagram stays small and a tall one fits the page.

<a id="interface-post_image"></a>

**`post_image`** · `src/backend/routes/workbench.py:245-266` · function · ×0 files · ×0 uses

```python
def post_image(
    file: Annotated[UploadFile, File()],
    path: str = Query(...),
    roots: FileRoots = Depends(get_file_roots),
    files: DiskFiles = Depends(get_disk_files),
) -> StoredImage
```

Store the PNG `file` pasted into the workbench file `path` and say how to reference it.

- It goes into `imgs/` of the LaTeX project folder, or beside the Markdown file
- A LaTeX root file that does not load `graphicx` gets it
- Anything but a PNG answers 400, more than 20 MB 413, a name already taken 409

<a id="interface-post_plot"></a>

**`post_plot`** · `src/backend/routes/workbench.py:277-297` · function · ×0 files · ×0 uses

```python
async def post_plot(
    body: PlotInsertion,
    roots: FileRoots = Depends(get_file_roots),
    files: DiskFiles = Depends(get_disk_files),
    docs: DataStore = Depends(get_document_store),
) -> StoredImage
```

Store a saved plot like a pasted image, a PDF for LaTeX and a PNG for Markdown, and say how to reference it.

- The image does not follow later changes of the plot
- A figure that cannot be drawn answers 422

<a id="interface-post_prepare"></a>

**`post_prepare`** · `src/backend/routes/workbench.py:143-185` · function · ×0 files · ×0 uses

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

The file to open for `path`. A stored Markdown or LaTeX document moves to its workbench folder on disk for good.

- A stored PDF answers its library copy on disk, a stored canvas its key
- A note answers 400, a workbench folder outside the file roots 403

<a id="interface-post_promote"></a>

**`post_promote`** · `src/backend/routes/workbench.py:223-241` · function · ×0 files · ×0 uses

```python
def post_promote(body: Promotion, store: ProjectStore = Depends(get_project_store)) -> PromotedFolder
```

List the folder of a project's LaTeX document in place of the document. There is no way back.

A file the project does not list answers 404, one outside its workbench folders 400, a folder listed already 409.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/workbench.py:54` · constant · ×0 files · ×0 uses

```python
router
```
