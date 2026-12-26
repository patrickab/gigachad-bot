# `src/lib/threads/workbench_chats.py`

The agent chats of a workbench file: opening, resuming and listing them (contract workbench-chat).

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/content/attachments.py`](../content/attachments.py.md)
- [`src/lib/content/extract_queue.py`](../content/extract_queue.py.md)
- [`src/lib/content/workbench.py`](../content/workbench.py.md)
- [`src/lib/content/workbench_links.py`](../content/workbench_links.py.md)
- [`src/lib/foundation/async_utils.py`](../foundation/async_utils.py.md)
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
- [`src/lib/threads/workbench_prompts.py`](workbench_prompts.py.md)

## Imported by

- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatFileNotFound`](#interface-ChatFileNotFound) | class | ×1 | ×1 | No file or stored canvas lives at the path. | `src/lib/threads/workbench_chats.py:50-51` |
| [`ChatList`](#interface-ChatList) | class | ×1 | ×1 | The file's link and its linked threads the user owns and the engine still has, unarchived, in link order. | `src/lib/threads/workbench_chats.py:86-90` |
| [`ChatThreadNotFound`](#interface-ChatThreadNotFound) | class | ×1 | ×1 | The thread asked for by id is not the user's, or the engine lost it. | `src/lib/threads/workbench_chats.py:54-55` |
| [`DocumentChats`](#interface-DocumentChats) | class | ×1 | ×3 | The chats of one user's workbench files. | `src/lib/threads/workbench_chats.py:103-198` |
| [`LinkedSession`](#interface-LinkedSession) | class | ×1 | ×1 | The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path. | `src/lib/threads/workbench_chats.py:58-63` |
| [`OpenedChat`](#interface-OpenedChat) | class | ×1 | ×1 | The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the absolute… | `src/lib/threads/workbench_chats.py:74-83` |
| [`PathNotAllowed`](#interface-PathNotAllowed) | class | ×1 | ×1 | The path lies outside the user's file roots. | `src/lib/threads/workbench_chats.py:46-47` |
| [`canvas_key`](#interface-canvas_key) | function | ×1 | ×1 | *path* as a stored `.canvas` key, None for anything else. Its chat is linked by the key, which renames and moves… | `src/lib/threads/workbench_chats.py:201-207` |
| [`Chat`](#interface-Chat) | class | ×0 | ×0 | Where a chat runs: the file (or canvas key) it is about, its kind and its folder. | `src/lib/threads/workbench_chats.py:94-99` |
| [`PdfText`](#interface-PdfText) | class | ×0 | ×0 | The PDF's extracted text: `ready` at the absolute `path`, `pending` while the extraction runs, or `failed` when it… | `src/lib/threads/workbench_chats.py:66-71` |

<a id="interface-ChatFileNotFound"></a>

**`ChatFileNotFound`** · `src/lib/threads/workbench_chats.py:50-51` · class · ×1 files · ×1 uses

```python
class ChatFileNotFound(Exception)
```

No file or stored canvas lives at the path.

<a id="interface-ChatList"></a>

**`ChatList`** · `src/lib/threads/workbench_chats.py:86-90` · class · ×1 files · ×1 uses

```python
class ChatList(BaseModel)
```

The file's link and its linked threads the user owns and the engine still has, unarchived, in link order.

<a id="interface-ChatThreadNotFound"></a>

**`ChatThreadNotFound`** · `src/lib/threads/workbench_chats.py:54-55` · class · ×1 files · ×1 uses

```python
class ChatThreadNotFound(Exception)
```

The thread asked for by id is not the user's, or the engine lost it.

<a id="interface-DocumentChats"></a>

**`DocumentChats`** · `src/lib/threads/workbench_chats.py:103-198` · class · ×1 files · ×3 uses

```python
class DocumentChats
```

The chats of one user's workbench files.

<a id="interface-LinkedSession"></a>

**`LinkedSession`** · `src/lib/threads/workbench_chats.py:58-63` · class · ×1 files · ×1 uses

```python
class LinkedSession(BaseModel)
```

The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path.

<a id="interface-OpenedChat"></a>

**`OpenedChat`** · `src/lib/threads/workbench_chats.py:74-83` · class · ×1 files · ×1 uses

```python
class OpenedChat(BaseModel)
```

The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the
absolute folder of the template sets.

<a id="interface-PathNotAllowed"></a>

**`PathNotAllowed`** · `src/lib/threads/workbench_chats.py:46-47` · class · ×1 files · ×1 uses

```python
class PathNotAllowed(Exception)
```

The path lies outside the user's file roots.

<a id="interface-canvas_key"></a>

**`canvas_key`** · `src/lib/threads/workbench_chats.py:201-207` · function · ×1 files · ×1 uses

```python
def canvas_key(path: str) -> str | None
```

*path* as a stored `.canvas` key, None for anything else. Its chat is linked by the key, which renames and moves rewrite.

<a id="interface-Chat"></a>

**`Chat`** · `src/lib/threads/workbench_chats.py:94-99` · class · ×0 files · ×0 uses

```python
class Chat
```

Where a chat runs: the file (or canvas key) it is about, its kind and its folder.

<a id="interface-PdfText"></a>

**`PdfText`** · `src/lib/threads/workbench_chats.py:66-71` · class · ×0 files · ×0 uses

```python
class PdfText(BaseModel)
```

The PDF's extracted text: `ready` at the absolute `path`, `pending` while the extraction runs, or `failed`
when it failed recently.
