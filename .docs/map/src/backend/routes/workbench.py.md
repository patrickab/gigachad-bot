# `src/backend/routes/workbench.py`

Workbench files on disk (`lib.workbench`) and the chat sessions of each, for logins with host access.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/config.py`](../../config.py.md)
- [`src/lib/asset_store.py`](../../lib/asset_store.py.md)
- [`src/lib/async_utils.py`](../../lib/async_utils.py.md)
- [`src/lib/attachments.py`](../../lib/attachments.py.md)
- [`src/lib/data_store.py`](../../lib/data_store.py.md)
- [`src/lib/disk_files.py`](../../lib/disk_files.py.md)
- [`src/lib/document_service.py`](../../lib/document_service.py.md)
- [`src/lib/file_roots.py`](../../lib/file_roots.py.md)
- [`src/lib/latex.py`](../../lib/latex.py.md)
- [`src/lib/latex_templates.py`](../../lib/latex_templates.py.md)
- [`src/lib/pi_host.py`](../../lib/pi_host.py.md)
- [`src/lib/project_store.py`](../../lib/project_store.py.md)
- [`src/lib/storage_namespace.py`](../../lib/storage_namespace.py.md)
- [`src/lib/workbench/__init__.py`](../../lib/workbench/__init__.py.md)
- [`src/lib/workbench/links.py`](../../lib/workbench/links.py.md)
- [`src/lib/workbench/prompts.py`](../../lib/workbench/prompts.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Chat`](#interface-Chat) | class | ×0 | ×0 | Where a chat runs: the file (or canvas key) it is about, its kind and its folder. | `src/backend/routes/workbench.py:344-349` |
| [`ChatList`](#interface-ChatList) | class | ×0 | ×0 | The file's link and the linked Pi sessions pi-host still has, in link order. | `src/backend/routes/workbench.py:337-341` |
| [`ChatTarget`](#interface-ChatTarget) | class | ×0 | ×0 | Open the Pi chat of `path` (an absolute file, LaTeX project folder or notebook, or a stored canvas key). | `src/backend/routes/workbench.py:306-317` |
| [`FilePath`](#interface-FilePath) | class | ×0 | ×0 | A project document key (`project/&lt;slug>/document/&lt;name>`) or an absolute disk path. | `src/backend/routes/workbench.py:52-55` |
| [`LinkedSession`](#interface-LinkedSession) | class | ×0 | ×0 | The active session (None: a new one), every session the file had (first linked first) and those owed its new path. | `src/backend/routes/workbench.py:94-99` |
| [`NewDocument`](#interface-NewDocument) | class | ×0 | ×0 | The document `name` of project `slug`, a LaTeX presentation of the template set `template` when given. | `src/backend/routes/workbench.py:65-70` |
| [`OpenedChat`](#interface-OpenedChat) | class | ×0 | ×0 | The Pi session (Pi's camelCase shape), the file's link, the chat's kind and folder and, for a PDF, its text. | `src/backend/routes/workbench.py:327-334` |
| [`PdfText`](#interface-PdfText) | class | ×0 | ×0 | The PDF's extracted text: `ready` at the absolute `path`, or `pending` while the extraction runs. | `src/backend/routes/workbench.py:320-324` |
| [`PreparedFile`](#interface-PreparedFile) | class | ×0 | ×0 | The file on disk and its kind. | `src/backend/routes/workbench.py:58-62` |
| [`PromotedFolder`](#interface-PromotedFolder) | class | ×0 | ×0 |  | `src/backend/routes/workbench.py:80-81` |
| [`Promotion`](#interface-Promotion) | class | ×0 | ×0 | The LaTeX file `path` of project `slug` becomes a project folder. | `src/backend/routes/workbench.py:73-77` |
| [`SessionNotice`](#interface-SessionNotice) | class | ×0 | ×0 | The session `session_id` of the absolute file `path` was told where the file is now. | `src/backend/routes/workbench.py:102-106` |
| [`StoredImage`](#interface-StoredImage) | class | ×0 | ×0 | Where a pasted image went, its path relative to the folder it is stored under (the project folder for LaTeX) and the… | `src/backend/routes/workbench.py:84-91` |
| [`get_chats`](#interface-get_chats) | function | ×0 | ×0 | The Pi sessions linked to the absolute file, LaTeX project folder or canvas key `path` (`SessionLinks.of`). | `src/backend/routes/workbench.py:463-471` |
| [`post_chat`](#interface-post_chat) | function | ×0 | ×0 | Open the Pi `document` chat of `path` and make it the file's active one (`ChatTarget`, `_chat`). | `src/backend/routes/workbench.py:409-454` |
| [`post_chat_informed`](#interface-post_chat_informed) | function | ×0 | ×0 | The Pi session `session_id` knows where the file `path` is now, so its messages stop naming it. | `src/backend/routes/workbench.py:475-477` |
| [`post_create`](#interface-post_create) | function | ×0 | ×0 | Create the document `name` of project `slug` in its workbench folder and list it in the project's files. | `src/backend/routes/workbench.py:199-231` |
| [`post_image`](#interface-post_image) | function | ×0 | ×0 | Store the PNG `file` pasted into the workbench file `path` as `imgs/img-&lt;YYYYMMDD-HHMMSS>.png` and say how to reference… | `src/backend/routes/workbench.py:259-294` |
| [`post_prepare`](#interface-post_prepare) | function | ×0 | ×0 | The disk file to open for `path`: an absolute file resolved in place, a stored project document moved into its… | `src/backend/routes/workbench.py:151-195` |
| [`post_promote`](#interface-post_promote) | function | ×0 | ×0 | Replace the listed `.tex` directly inside `&lt;slug>/&lt;folder>/` of a project by that folder, where it was in the list.… | `src/backend/routes/workbench.py:235-255` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/workbench.py:42` |

<a id="interface-Chat"></a>

**`Chat`** · `src/backend/routes/workbench.py:344-349` · class · ×0 files · ×0 uses

```python
class Chat(BaseModel)
```

Where a chat runs: the file (or canvas key) it is about, its kind and its folder.

<a id="interface-ChatList"></a>

**`ChatList`** · `src/backend/routes/workbench.py:337-341` · class · ×0 files · ×0 uses

```python
class ChatList(BaseModel)
```

The file's link and the linked Pi sessions pi-host still has, in link order.

<a id="interface-ChatTarget"></a>

**`ChatTarget`** · `src/backend/routes/workbench.py:306-317` · class · ×0 files · ×0 uses

```python
class ChatTarget(BaseModel)
```

Open the Pi chat of `path` (an absolute file, LaTeX project folder or notebook, or a stored canvas key).

`session_id` resumes that session, `new` starts one, otherwise the active session resumes (a new one without).
`model` and `thinking` apply to a new session only, a resumed one keeps its own

<a id="interface-FilePath"></a>

**`FilePath`** · `src/backend/routes/workbench.py:52-55` · class · ×0 files · ×0 uses

```python
class FilePath(BaseModel)
```

A project document key (`project/<slug>/document/<name>`) or an absolute disk path.

<a id="interface-LinkedSession"></a>

**`LinkedSession`** · `src/backend/routes/workbench.py:94-99` · class · ×0 files · ×0 uses

```python
class LinkedSession(BaseModel)
```

The active session (None: a new one), every session the file had (first linked first) and those owed its new path.

<a id="interface-NewDocument"></a>

**`NewDocument`** · `src/backend/routes/workbench.py:65-70` · class · ×0 files · ×0 uses

```python
class NewDocument(BaseModel)
```

The document `name` of project `slug`, a LaTeX presentation of the template set `template` when given.

<a id="interface-OpenedChat"></a>

**`OpenedChat`** · `src/backend/routes/workbench.py:327-334` · class · ×0 files · ×0 uses

```python
class OpenedChat(BaseModel)
```

The Pi session (Pi's camelCase shape), the file's link, the chat's kind and folder and, for a PDF, its text.

<a id="interface-PdfText"></a>

**`PdfText`** · `src/backend/routes/workbench.py:320-324` · class · ×0 files · ×0 uses

```python
class PdfText(BaseModel)
```

The PDF's extracted text: `ready` at the absolute `path`, or `pending` while the extraction runs.

<a id="interface-PreparedFile"></a>

**`PreparedFile`** · `src/backend/routes/workbench.py:58-62` · class · ×0 files · ×0 uses

```python
class PreparedFile(BaseModel)
```

The file on disk and its kind.

<a id="interface-PromotedFolder"></a>

**`PromotedFolder`** · `src/backend/routes/workbench.py:80-81` · class · ×0 files · ×0 uses

```python
class PromotedFolder(BaseModel)
```

<a id="interface-Promotion"></a>

**`Promotion`** · `src/backend/routes/workbench.py:73-77` · class · ×0 files · ×0 uses

```python
class Promotion(BaseModel)
```

The LaTeX file `path` of project `slug` becomes a project folder.

<a id="interface-SessionNotice"></a>

**`SessionNotice`** · `src/backend/routes/workbench.py:102-106` · class · ×0 files · ×0 uses

```python
class SessionNotice(BaseModel)
```

The session `session_id` of the absolute file `path` was told where the file is now.

<a id="interface-StoredImage"></a>

**`StoredImage`** · `src/backend/routes/workbench.py:84-91` · class · ×0 files · ×0 uses

```python
class StoredImage(BaseModel)
```

Where a pasted image went, its path relative to the folder it is stored under (the project folder for LaTeX)
and the text that references it from the file it was pasted into.

<a id="interface-get_chats"></a>

**`get_chats`** · `src/backend/routes/workbench.py:463-471` · function · ×0 files · ×0 uses

```python
async def get_chats(
    path: str,
    docs: Annotated[DataStore, Depends(get_document_store)],
    roots: Annotated[FileRoots, Depends(get_file_roots)],
) -> ChatList
```

The Pi sessions linked to the absolute file, LaTeX project folder or canvas key `path` (`SessionLinks.of`).

<a id="interface-post_chat"></a>

**`post_chat`** · `src/backend/routes/workbench.py:409-454` · function · ×0 files · ×0 uses

```python
async def post_chat(
    body: ChatTarget,
    docs: Annotated[DataStore, Depends(get_document_store)],
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    assets: Annotated[AssetStore, Depends(get_asset_store)],
) -> OpenedChat
```

Open the Pi `document` chat of `path` and make it the file's active one (`ChatTarget`, `_chat`).

- The system prompt is rendered and sent on every open (G2), a new session runs in the chat's folder. pi-host
  resumes a session in the folder stored with it
- The active session is replaced by a new one when pi-host no longer knows it (404, it is unlinked) or cannot
  start it (502 `spawn_failed`, e.g. its stored folder moved away; it stays listed). A named one passes the error on
- A PDF answers where its extracted text is, or that the extraction is pending (G3)
- Opens of one file in this process take turns (`_opening`): two tabs opening it at once share one new session

<a id="interface-post_chat_informed"></a>

**`post_chat_informed`** · `src/backend/routes/workbench.py:475-477` · function · ×0 files · ×0 uses

```python
def post_chat_informed(body: SessionNotice, docs: Annotated[DataStore, Depends(get_document_store)]) -> LinkedSession
```

The Pi session `session_id` knows where the file `path` is now, so its messages stop naming it.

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

<a id="interface-post_image"></a>

**`post_image`** · `src/backend/routes/workbench.py:259-294` · function · ×0 files · ×0 uses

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

- A stored PDF is never moved, its library copy on disk is read where it is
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

**`router`** · `src/backend/routes/workbench.py:42` · constant · ×0 files · ×0 uses

```python
router
```
