# `src/lib/threads/workbench_chats.py`

The agent chats beside a workbench file: opens, resumes and lists them, each an agent thread linked to its file.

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
- [`src/lib/threads/thread_imports.py`](thread_imports.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)
- [`src/lib/threads/user_threads.py`](user_threads.py.md)

## Imported by

- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatFileNotFound`](#interface-ChatFileNotFound) | class | ×1 | ×1 | No file or stored canvas lives at the path. | `src/lib/threads/workbench_chats.py:40-41` |
| [`ChatList`](#interface-ChatList) | class | ×1 | ×1 | The file's link, and those of its threads that still exist and are not archived, in link order. | `src/lib/threads/workbench_chats.py:75-79` |
| [`ChatThreadNotFound`](#interface-ChatThreadNotFound) | class | ×1 | ×1 | The thread asked for by id is not the user's, or the engine lost it. | `src/lib/threads/workbench_chats.py:44-45` |
| [`DocumentChats`](#interface-DocumentChats) | class | ×1 | ×3 | The chats of one user's workbench files. | `src/lib/threads/workbench_chats.py:92-185` |
| [`LinkedSession`](#interface-LinkedSession) | class | ×1 | ×1 | The threads of a file: the active one (null: a new one starts), all in the order they were linked, and in `moved` those… | `src/lib/threads/workbench_chats.py:48-54` |
| [`OpenedChat`](#interface-OpenedChat) | class | ×1 | ×1 | The opened chat of a file. Only a PDF has `pdf_text`, only LaTeX has `templates`, the folder of the template sets. | `src/lib/threads/workbench_chats.py:64-72` |
| [`PathNotAllowed`](#interface-PathNotAllowed) | class | ×1 | ×1 | The path lies outside the user's file roots. | `src/lib/threads/workbench_chats.py:36-37` |
| [`canvas_key`](#interface-canvas_key) | function | ×1 | ×1 | *path* as the key of a stored canvas, None when it is none. | `src/lib/threads/workbench_chats.py:188-194` |
| [`Chat`](#interface-Chat) | class | ×0 | ×0 | Where a chat runs: the file (or canvas key) it is about, its kind and its folder. | `src/lib/threads/workbench_chats.py:83-88` |
| [`ChatKind`](#interface-ChatKind) | constant | ×0 | ×0 |  | `src/lib/threads/workbench_chats.py:31` |
| [`PdfText`](#interface-PdfText) | class | ×0 | ×0 | The PDF's extracted text: at the absolute `path` when `ready`, still being extracted when `pending`. | `src/lib/threads/workbench_chats.py:57-61` |

<a id="interface-ChatFileNotFound"></a>

**`ChatFileNotFound`** · `src/lib/threads/workbench_chats.py:40-41` · class · ×1 files · ×1 uses

```python
class ChatFileNotFound(Exception)
```

No file or stored canvas lives at the path.

<a id="interface-ChatList"></a>

**`ChatList`** · `src/lib/threads/workbench_chats.py:75-79` · class · ×1 files · ×1 uses

```python
class ChatList(BaseModel)
```

The file's link, and those of its threads that still exist and are not archived, in link order.

<a id="interface-ChatThreadNotFound"></a>

**`ChatThreadNotFound`** · `src/lib/threads/workbench_chats.py:44-45` · class · ×1 files · ×1 uses

```python
class ChatThreadNotFound(Exception)
```

The thread asked for by id is not the user's, or the engine lost it.

<a id="interface-DocumentChats"></a>

**`DocumentChats`** · `src/lib/threads/workbench_chats.py:92-185` · class · ×1 files · ×3 uses

```python
class DocumentChats
```

The chats of one user's workbench files.

<a id="interface-LinkedSession"></a>

**`LinkedSession`** · `src/lib/threads/workbench_chats.py:48-54` · class · ×1 files · ×1 uses

```python
class LinkedSession(BaseModel)
```

The threads of a file: the active one (null: a new one starts), all in the order they were linked, and in `moved` those
still to be told the file's new path.

<a id="interface-OpenedChat"></a>

**`OpenedChat`** · `src/lib/threads/workbench_chats.py:64-72` · class · ×1 files · ×1 uses

```python
class OpenedChat(BaseModel)
```

The opened chat of a file. Only a PDF has `pdf_text`, only LaTeX has `templates`, the folder of the template sets.

<a id="interface-PathNotAllowed"></a>

**`PathNotAllowed`** · `src/lib/threads/workbench_chats.py:36-37` · class · ×1 files · ×1 uses

```python
class PathNotAllowed(Exception)
```

The path lies outside the user's file roots.

<a id="interface-canvas_key"></a>

**`canvas_key`** · `src/lib/threads/workbench_chats.py:188-194` · function · ×1 files · ×1 uses

```python
def canvas_key(path: str) -> str | None
```

*path* as the key of a stored canvas, None when it is none.

<a id="interface-Chat"></a>

**`Chat`** · `src/lib/threads/workbench_chats.py:83-88` · class · ×0 files · ×0 uses

```python
class Chat
```

Where a chat runs: the file (or canvas key) it is about, its kind and its folder.

<a id="interface-ChatKind"></a>

**`ChatKind`** · `src/lib/threads/workbench_chats.py:31` · constant · ×0 files · ×0 uses

```python
ChatKind
```

<a id="interface-PdfText"></a>

**`PdfText`** · `src/lib/threads/workbench_chats.py:57-61` · class · ×0 files · ×0 uses

```python
class PdfText(BaseModel)
```

The PDF's extracted text: at the absolute `path` when `ready`, still being extracted when `pending`.
