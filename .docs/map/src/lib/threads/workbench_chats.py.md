# `src/lib/threads/workbench_chats.py`

Opens and lists the agent chats beside a workbench document, each an agent thread linked to its file.

The workbench shows a document next to an agent chat, and this decides which thread that chat is and which folder it runs in. It serves LaTeX projects, Markdown files, PDFs, notebooks and drawing canvases.

Consumes:
- The engine client, thread ownership and thread configurations to start, resume and list threads
- The record of which threads are linked to a file
- The user's file roots, which bound the paths a chat may be about
- PDF text extraction and the asset store

Provides:
- Opening a file's chat: resume its active or a named thread, or start one with the role `workbench-<kind>`
- The file's threads that are owned, exist and are not archived, and a record of which was told a new path
- For a PDF the path of its extracted text, or whether extraction is pending or failed
- Refusals as exceptions whose messages are fit for the user

Invariants:
- Opening runs under a lock per file, so two tabs, also in different workers, share one new thread
- The PDF's text copy is written under the extraction lock, so replacing the PDF cannot bring old text back

State:
- The thread links in the user's data store; folders per chat kind under the workbench folder, made on open

Facts:
- A lost active thread is silently replaced, a lost thread asked for by id raises `ChatThreadNotFound`
- A thread whose folder is gone, as after a project rename, is moved to the chat's folder unless it is in use
- A LaTeX chat runs in the project folder, a notebook chat where its kernel runs, the others in a folder per kind
- A folder counts as a LaTeX project only with a `.tex` file directly in it
- The PDF's asset and text copy are keyed by its file name, not its path
- A model choice applies to a new thread only

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/content/attachment_materialize.py`](../content/attachment_materialize.py.md)
- [`src/lib/content/attachments.py`](../content/attachments.py.md)
- [`src/lib/content/extract_queue.py`](../content/extract_queue.py.md)
- [`src/lib/content/workbench.py`](../content/workbench.py.md)
- [`src/lib/content/workbench_links.py`](../content/workbench_links.py.md)
- [`src/lib/foundation/file_lock.py`](../foundation/file_lock.py.md)
- [`src/lib/host_files/file_roots.py`](../host_files/file_roots.py.md)
- [`src/lib/host_files/latex.py`](../host_files/latex.py.md)
- [`src/lib/host_files/latex_templates.py`](../host_files/latex_templates.py.md)
- [`src/lib/storage/asset_store.py`](../storage/asset_store.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/thread_configs.py`](thread_configs.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)
- [`src/lib/threads/user_threads.py`](user_threads.py.md)

## Imported by

- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatFileNotFound`](#interface-ChatFileNotFound) | class | ×1 | ×1 | No file or stored canvas lives at the path. | `src/lib/threads/workbench_chats.py:39-40` |
| [`ChatList`](#interface-ChatList) | class | ×1 | ×1 | The file's link, and those of its threads that still exist and are not archived, in link order. | `src/lib/threads/workbench_chats.py:74-78` |
| [`ChatThreadNotFound`](#interface-ChatThreadNotFound) | class | ×1 | ×1 | The thread asked for by id is not the user's, or the engine lost it. | `src/lib/threads/workbench_chats.py:43-44` |
| [`DocumentChats`](#interface-DocumentChats) | class | ×1 | ×3 | The chats of one user's workbench files. | `src/lib/threads/workbench_chats.py:91-166` |
| [`LinkedSession`](#interface-LinkedSession) | class | ×1 | ×1 | The threads of a file: the active one (null: a new one starts), all in the order they were linked, and in `moved` those… | `src/lib/threads/workbench_chats.py:47-53` |
| [`OpenedChat`](#interface-OpenedChat) | class | ×1 | ×1 | The opened chat of a file. Only a PDF has `pdf_text`, only LaTeX has `templates`, the folder of the template sets. | `src/lib/threads/workbench_chats.py:63-71` |
| [`PathNotAllowed`](#interface-PathNotAllowed) | class | ×1 | ×1 | The path lies outside the user's file roots. | `src/lib/threads/workbench_chats.py:35-36` |
| [`canvas_key`](#interface-canvas_key) | function | ×1 | ×1 | *path* as the key of a stored canvas, None when it is none. | `src/lib/threads/workbench_chats.py:169-175` |
| [`Chat`](#interface-Chat) | class | ×0 | ×0 | Where a chat runs: the file (or canvas key) it is about, its kind and its folder. | `src/lib/threads/workbench_chats.py:82-87` |
| [`ChatKind`](#interface-ChatKind) | constant | ×0 | ×0 |  | `src/lib/threads/workbench_chats.py:30` |
| [`PdfText`](#interface-PdfText) | class | ×0 | ×0 | The PDF's extracted text: at the absolute `path` when `ready`, still being extracted when `pending`. | `src/lib/threads/workbench_chats.py:56-60` |

<a id="interface-ChatFileNotFound"></a>

**`ChatFileNotFound`** · `src/lib/threads/workbench_chats.py:39-40` · class · ×1 files · ×1 uses

```python
class ChatFileNotFound(Exception)
```

No file or stored canvas lives at the path.

<a id="interface-ChatList"></a>

**`ChatList`** · `src/lib/threads/workbench_chats.py:74-78` · class · ×1 files · ×1 uses

```python
class ChatList(BaseModel)
```

The file's link, and those of its threads that still exist and are not archived, in link order.

<a id="interface-ChatThreadNotFound"></a>

**`ChatThreadNotFound`** · `src/lib/threads/workbench_chats.py:43-44` · class · ×1 files · ×1 uses

```python
class ChatThreadNotFound(Exception)
```

The thread asked for by id is not the user's, or the engine lost it.

<a id="interface-DocumentChats"></a>

**`DocumentChats`** · `src/lib/threads/workbench_chats.py:91-166` · class · ×1 files · ×3 uses

```python
class DocumentChats
```

The chats of one user's workbench files.

<a id="interface-LinkedSession"></a>

**`LinkedSession`** · `src/lib/threads/workbench_chats.py:47-53` · class · ×1 files · ×1 uses

```python
class LinkedSession(BaseModel)
```

The threads of a file: the active one (null: a new one starts), all in the order they were linked, and in `moved` those
still to be told the file's new path.

<a id="interface-OpenedChat"></a>

**`OpenedChat`** · `src/lib/threads/workbench_chats.py:63-71` · class · ×1 files · ×1 uses

```python
class OpenedChat(BaseModel)
```

The opened chat of a file. Only a PDF has `pdf_text`, only LaTeX has `templates`, the folder of the template sets.

<a id="interface-PathNotAllowed"></a>

**`PathNotAllowed`** · `src/lib/threads/workbench_chats.py:35-36` · class · ×1 files · ×1 uses

```python
class PathNotAllowed(Exception)
```

The path lies outside the user's file roots.

<a id="interface-canvas_key"></a>

**`canvas_key`** · `src/lib/threads/workbench_chats.py:169-175` · function · ×1 files · ×1 uses

```python
def canvas_key(path: str) -> str | None
```

*path* as the key of a stored canvas, None when it is none.

<a id="interface-Chat"></a>

**`Chat`** · `src/lib/threads/workbench_chats.py:82-87` · class · ×0 files · ×0 uses

```python
class Chat
```

Where a chat runs: the file (or canvas key) it is about, its kind and its folder.

<a id="interface-ChatKind"></a>

**`ChatKind`** · `src/lib/threads/workbench_chats.py:30` · constant · ×0 files · ×0 uses

```python
ChatKind
```

<a id="interface-PdfText"></a>

**`PdfText`** · `src/lib/threads/workbench_chats.py:56-60` · class · ×0 files · ×0 uses

```python
class PdfText(BaseModel)
```

The PDF's extracted text: at the absolute `path` when `ready`, still being extracted when `pending`.
