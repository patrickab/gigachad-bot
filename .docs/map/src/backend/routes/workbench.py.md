# `src/backend/routes/workbench.py`

HTTP routes of the workbench: open LaTeX, Markdown and PDF files, create the first two, each with its own agent chats.

The workbench is where a user edits a document on disk beside an agent that works on the same file. These routes bring a stored project document onto the disk, create new ones, store pasted images and open or list the agent threads linked to a file.

Consumes:
- The document, project and asset stores, and the allowed file roots that bound the disk paths a request opens, chats about or pastes into
- The engine client, which creates, reads and moves the chat threads
- Agent roles named `workbench-<kind>`, which carry the prompt for each kind of file
- LaTeX template sets for presentations and letters, including the image macro a set may have
- PDF text extraction, whose markdown a PDF chat reads
- The record of imported threads, which maps an old session id to the thread imported from it

Provides:
- For any supported path or stored key, the file to open and its kind
- One active chat thread per file, plus the list of all its linked threads
- For a PDF chat the path of the extracted text, or that the extraction is pending or failed recently; for a LaTeX chat the template folder

Invariants:
- All routes need host access
- A new thread is registered to the user and gets its configuration record before it is linked to the file
- No chat is unlinked or made active before the engine answered, so an engine outage loses no chat; merging the links of a folder's LaTeX files and renaming old Pi session ids happen before
- A folder made for a create or a move is removed again when the operation fails; a create never adopts an existing folder (409), a move uses one that holds no file of that name

State:
- Thread links per file live in the document store
- A per-file lock in this process makes concurrent first opens share one new thread; it does not span workers

Facts:
- A project rename moves a LaTeX document's folder but not its threads: opening the chat moves a resumed thread whose folder is gone to the document's present folder; one in use stays until a later open, one whose folder exists is left there
- Opening a stored project document moves it to a folder on disk; stored PDFs and canvases stay stored, and notes are refused with 400
- A stored PDF is read from its library copy on disk, which is written again when missing; a PDF given by its disk path is read in place
- Preparing a project PDF first brings the library and its disk copy to that document's bytes, because the library holds one PDF per name
- Project PDFs of one name share the disk path of the library copy, so they also share the chat threads linked to it
- Turning a LaTeX file into a project folder cannot be undone
- Pasting an image into LaTeX can also edit the root file: `graphicx` is added when it is not loaded
- A linked thread the user does not own is treated as lost: the active one is replaced, one asked for by id answers 404
- Old links hold Pi session ids from before chats were threads; on open and list they are rewritten to the user's continuable imported thread, or stay when there is none, except an active one, which resuming the chat replaces by a new thread
- That import is found by one database read on the session id ending the original's file name (`_<id>.jsonl`), without looking for the file on disk: a deleted original still resolves, one named otherwise does not
- Inside the chat-opening handler a local `config` shadows the settings module of that name, so settings cannot be read there

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/config.py`](../../config.py.md)
- [`src/lib/asset_store.py`](../../lib/asset_store.py.md)
- [`src/lib/async_utils.py`](../../lib/async_utils.py.md)
- [`src/lib/attachment_materialize.py`](../../lib/attachment_materialize.py.md)
- [`src/lib/attachments.py`](../../lib/attachments.py.md)
- [`src/lib/data_store.py`](../../lib/data_store.py.md)
- [`src/lib/disk_files.py`](../../lib/disk_files.py.md)
- [`src/lib/document_service.py`](../../lib/document_service.py.md)
- [`src/lib/engine.py`](../../lib/engine.py.md)
- [`src/lib/extract_queue.py`](../../lib/extract_queue.py.md)
- [`src/lib/file_roots.py`](../../lib/file_roots.py.md)
- [`src/lib/latex.py`](../../lib/latex.py.md)
- [`src/lib/latex_templates.py`](../../lib/latex_templates.py.md)
- [`src/lib/pi_session_files.py`](../../lib/pi_session_files.py.md)
- [`src/lib/project_store.py`](../../lib/project_store.py.md)
- [`src/lib/references.py`](../../lib/references.py.md)
- [`src/lib/storage_namespace.py`](../../lib/storage_namespace.py.md)
- [`src/lib/thread_configs.py`](../../lib/thread_configs.py.md)
- [`src/lib/thread_imports.py`](../../lib/thread_imports.py.md)
- [`src/lib/thread_owners.py`](../../lib/thread_owners.py.md)
- [`src/lib/workbench/__init__.py`](../../lib/workbench/__init__.py.md)
- [`src/lib/workbench/links.py`](../../lib/workbench/links.py.md)
- [`src/lib/workbench/prompts.py`](../../lib/workbench/prompts.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Chat`](#interface-Chat) | class | ×0 | ×0 | Where a chat runs: the file (or canvas key) it is about, its kind and its folder. | `src/backend/routes/workbench.py:372-377` |
| [`ChatList`](#interface-ChatList) | class | ×0 | ×0 | The file's link and its linked threads the user owns and the engine still has, unarchived, in link order. | `src/backend/routes/workbench.py:365-369` |
| [`ChatTarget`](#interface-ChatTarget) | class | ×0 | ×0 | Open the chat of `path` (an absolute file, LaTeX project folder or notebook, or a stored canvas key). | `src/backend/routes/workbench.py:332-342` |
| [`FilePath`](#interface-FilePath) | class | ×0 | ×0 | A project document key (`project/&lt;slug>/document/&lt;name>`) or an absolute disk path. | `src/backend/routes/workbench.py:70-73` |
| [`LinkedSession`](#interface-LinkedSession) | class | ×0 | ×0 | The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path. | `src/backend/routes/workbench.py:112-117` |
| [`NewDocument`](#interface-NewDocument) | class | ×0 | ×0 | The document `name` of project `slug`, a LaTeX presentation of the template set `template` when given. | `src/backend/routes/workbench.py:83-88` |
| [`OpenedChat`](#interface-OpenedChat) | class | ×0 | ×0 | The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the absolute… | `src/backend/routes/workbench.py:353-362` |
| [`PdfText`](#interface-PdfText) | class | ×0 | ×0 | The PDF's extracted text: `ready` at the absolute `path`, `pending` while the extraction runs, or `failed` when it… | `src/backend/routes/workbench.py:345-350` |
| [`PreparedFile`](#interface-PreparedFile) | class | ×0 | ×0 | The file on disk and its kind. | `src/backend/routes/workbench.py:76-80` |
| [`PromotedFolder`](#interface-PromotedFolder) | class | ×0 | ×0 |  | `src/backend/routes/workbench.py:98-99` |
| [`Promotion`](#interface-Promotion) | class | ×0 | ×0 | The LaTeX file `path` of project `slug` becomes a project folder. | `src/backend/routes/workbench.py:91-95` |
| [`StoredImage`](#interface-StoredImage) | class | ×0 | ×0 | Where a pasted image went, its path relative to the folder it is stored under (the project folder for LaTeX) and the… | `src/backend/routes/workbench.py:102-109` |
| [`ThreadNotice`](#interface-ThreadNotice) | class | ×0 | ×0 | The thread `thread_id` of the absolute file `path` was told where the file is now. | `src/backend/routes/workbench.py:120-124` |
| [`get_chats`](#interface-get_chats) | function | ×0 | ×0 | The threads linked to the absolute file, LaTeX project folder or canvas key `path` (`SessionLinks.of`) that the user… | `src/backend/routes/workbench.py:533-548` |
| [`post_chat`](#interface-post_chat) | function | ×0 | ×0 | Open the chat of `path` and make its thread the file's active one (`ChatTarget`, `_chat`). | `src/backend/routes/workbench.py:485-529` |
| [`post_chat_informed`](#interface-post_chat_informed) | function | ×0 | ×0 | The thread `thread_id` knows where the file `path` is now, so its messages stop naming it. | `src/backend/routes/workbench.py:552-554` |
| [`post_create`](#interface-post_create) | function | ×0 | ×0 | Create the document `name` of project `slug` in its workbench folder and list it in the project's files. | `src/backend/routes/workbench.py:225-257` |
| [`post_image`](#interface-post_image) | function | ×0 | ×0 | Store the PNG `file` pasted into the workbench file `path` as `imgs/img-&lt;YYYYMMDD-HHMMSS>.png` and say how to reference… | `src/backend/routes/workbench.py:285-320` |
| [`post_prepare`](#interface-post_prepare) | function | ×0 | ×0 | The disk file to open for `path`: an absolute file resolved in place, a stored project document moved into its… | `src/backend/routes/workbench.py:177-221` |
| [`post_promote`](#interface-post_promote) | function | ×0 | ×0 | Replace the listed `.tex` directly inside `&lt;slug>/&lt;folder>/` of a project by that folder, where it was in the list.… | `src/backend/routes/workbench.py:261-281` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/workbench.py:59` |

<a id="interface-Chat"></a>

**`Chat`** · `src/backend/routes/workbench.py:372-377` · class · ×0 files · ×0 uses

```python
class Chat(BaseModel)
```

Where a chat runs: the file (or canvas key) it is about, its kind and its folder.

<a id="interface-ChatList"></a>

**`ChatList`** · `src/backend/routes/workbench.py:365-369` · class · ×0 files · ×0 uses

```python
class ChatList(BaseModel)
```

The file's link and its linked threads the user owns and the engine still has, unarchived, in link order.

<a id="interface-ChatTarget"></a>

**`ChatTarget`** · `src/backend/routes/workbench.py:332-342` · class · ×0 files · ×0 uses

```python
class ChatTarget(BaseModel)
```

Open the chat of `path` (an absolute file, LaTeX project folder or notebook, or a stored canvas key).

`thread_id` resumes that thread, `new` starts one, otherwise the active thread resumes (a new one without).
`model` applies to a new thread only (None: the role's defaults), a resumed one keeps its own

<a id="interface-FilePath"></a>

**`FilePath`** · `src/backend/routes/workbench.py:70-73` · class · ×0 files · ×0 uses

```python
class FilePath(BaseModel)
```

A project document key (`project/<slug>/document/<name>`) or an absolute disk path.

<a id="interface-LinkedSession"></a>

**`LinkedSession`** · `src/backend/routes/workbench.py:112-117` · class · ×0 files · ×0 uses

```python
class LinkedSession(BaseModel)
```

The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path.

<a id="interface-NewDocument"></a>

**`NewDocument`** · `src/backend/routes/workbench.py:83-88` · class · ×0 files · ×0 uses

```python
class NewDocument(BaseModel)
```

The document `name` of project `slug`, a LaTeX presentation of the template set `template` when given.

<a id="interface-OpenedChat"></a>

**`OpenedChat`** · `src/backend/routes/workbench.py:353-362` · class · ×0 files · ×0 uses

```python
class OpenedChat(BaseModel)
```

The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the
absolute folder of the template sets.

<a id="interface-PdfText"></a>

**`PdfText`** · `src/backend/routes/workbench.py:345-350` · class · ×0 files · ×0 uses

```python
class PdfText(BaseModel)
```

The PDF's extracted text: `ready` at the absolute `path`, `pending` while the extraction runs, or `failed`
when it failed recently.

<a id="interface-PreparedFile"></a>

**`PreparedFile`** · `src/backend/routes/workbench.py:76-80` · class · ×0 files · ×0 uses

```python
class PreparedFile(BaseModel)
```

The file on disk and its kind.

<a id="interface-PromotedFolder"></a>

**`PromotedFolder`** · `src/backend/routes/workbench.py:98-99` · class · ×0 files · ×0 uses

```python
class PromotedFolder(BaseModel)
```

<a id="interface-Promotion"></a>

**`Promotion`** · `src/backend/routes/workbench.py:91-95` · class · ×0 files · ×0 uses

```python
class Promotion(BaseModel)
```

The LaTeX file `path` of project `slug` becomes a project folder.

<a id="interface-StoredImage"></a>

**`StoredImage`** · `src/backend/routes/workbench.py:102-109` · class · ×0 files · ×0 uses

```python
class StoredImage(BaseModel)
```

Where a pasted image went, its path relative to the folder it is stored under (the project folder for LaTeX)
and the text that references it from the file it was pasted into.

<a id="interface-ThreadNotice"></a>

**`ThreadNotice`** · `src/backend/routes/workbench.py:120-124` · class · ×0 files · ×0 uses

```python
class ThreadNotice(BaseModel)
```

The thread `thread_id` of the absolute file `path` was told where the file is now.

<a id="interface-get_chats"></a>

**`get_chats`** · `src/backend/routes/workbench.py:533-548` · function · ×0 files · ×0 uses

```python
async def get_chats(
    path: str,
    docs: Annotated[DataStore, Depends(get_document_store)],
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    owners: Annotated[ThreadOwners, Depends(get_thread_owners)],
    imports: Annotated[ThreadImports, Depends(get_thread_imports)],
) -> ChatList
```

The threads linked to the absolute file, LaTeX project folder or canvas key `path` (`SessionLinks.of`) that the
user owns and the engine still has, linked Pi sessions as their imported threads; archived ones are left out.

<a id="interface-post_chat"></a>

**`post_chat`** · `src/backend/routes/workbench.py:485-529` · function · ×0 files · ×0 uses

```python
async def post_chat(
    body: ChatTarget,
    docs: Annotated[DataStore, Depends(get_document_store)],
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    assets: Annotated[AssetStore, Depends(get_asset_store)],
    owners: Annotated[ThreadOwners, Depends(get_thread_owners)],
    imports: Annotated[ThreadImports, Depends(get_thread_imports)],
    configs: Configs,
) -> OpenedChat
```

Open the chat of `path` and make its thread the file's active one (`ChatTarget`, `_chat`).

- Linked Pi session ids become their imported threads first (`_carried_over`), so no file loses its chats
- A new thread runs role `workbench-<kind>` in the chat's folder and is registered to the user before it is linked
- The active thread is unlinked and replaced by a new one when the user does not own it or the engine lost it;
  a named one answers 404 instead
- Engine down answers 503 before any link changes
- A PDF answers where its extracted text is, or that the extraction is pending (G3)
- Opens of one file in this process take turns (`_opening`): two tabs opening it at once share one new thread

<a id="interface-post_chat_informed"></a>

**`post_chat_informed`** · `src/backend/routes/workbench.py:552-554` · function · ×0 files · ×0 uses

```python
def post_chat_informed(body: ThreadNotice, docs: Annotated[DataStore, Depends(get_document_store)]) -> LinkedSession
```

The thread `thread_id` knows where the file `path` is now, so its messages stop naming it.

<a id="interface-post_create"></a>

**`post_create`** · `src/backend/routes/workbench.py:225-257` · function · ×0 files · ×0 uses

```python
def post_create(body: NewDocument, store: ProjectStore = Depends(get_project_store)) -> FilePath
```

Create the document `name` of project `slug` in its workbench folder and list it in the project's files.

- With `template` the document is a LaTeX project folder, listed as such: `main.tex` from the set's skeleton,
  its theme `.sty` and `imgs/`
- A template for a Markdown document or one that is no template set answers 400
- A folder that exists already answers 409 even without a file of that name, a leftover is never adopted
- A failure to list it removes the new folder with everything written into it

<a id="interface-post_image"></a>

**`post_image`** · `src/backend/routes/workbench.py:285-320` · function · ×0 files · ×0 uses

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

<a id="interface-post_prepare"></a>

**`post_prepare`** · `src/backend/routes/workbench.py:177-221` · function · ×0 files · ×0 uses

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

**`post_promote`** · `src/backend/routes/workbench.py:261-281` · function · ×0 files · ×0 uses

```python
def post_promote(body: Promotion, store: ProjectStore = Depends(get_project_store)) -> PromotedFolder
```

Replace the listed `.tex` directly inside `<slug>/<folder>/` of a project by that folder, where it was in the list.
There is no way back.

- A file the project does not list answers 404, any other path 400, a folder that is listed already 409
- A display name `X.tex` becomes `X`, other display names stay

<a id="interface-router"></a>

**`router`** · `src/backend/routes/workbench.py:59` · constant · ×0 files · ×0 uses

```python
router
```
