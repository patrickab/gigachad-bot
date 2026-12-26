# `src/lib/workbench/chats.py`

The agent chats of a workbench file: opening, resuming and listing them (contract workbench-chat).

## Directory

- [`src/lib/workbench/`](../workbench.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/asset_store.py`](../asset_store.py.md)
- [`src/lib/async_utils.py`](../async_utils.py.md)
- [`src/lib/attachments.py`](../attachments.py.md)
- [`src/lib/data_store.py`](../data_store.py.md)
- [`src/lib/engine.py`](../engine.py.md)
- [`src/lib/extract_queue.py`](../extract_queue.py.md)
- [`src/lib/file_roots.py`](../file_roots.py.md)
- [`src/lib/latex.py`](../latex.py.md)
- [`src/lib/latex_templates.py`](../latex_templates.py.md)
- [`src/lib/storage_namespace.py`](../storage_namespace.py.md)
- [`src/lib/thread_configs.py`](../thread_configs.py.md)
- [`src/lib/thread_imports.py`](../thread_imports.py.md)
- [`src/lib/thread_owners.py`](../thread_owners.py.md)
- [`src/lib/user_threads.py`](../user_threads.py.md)
- [`src/lib/workbench/__init__.py`](__init__.py.md)
- [`src/lib/workbench/links.py`](links.py.md)
- [`src/lib/workbench/prompts.py`](prompts.py.md)

## Imported by

- [`src/backend/routes/workbench.py`](../../backend/routes/workbench.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatFileNotFound`](#interface-ChatFileNotFound) | class | ×1 | ×1 | No file or stored canvas lives at the path. | `src/lib/workbench/chats.py:48-49` |
| [`ChatList`](#interface-ChatList) | class | ×1 | ×1 | The file's link and its linked threads the user owns and the engine still has, unarchived, in link order. | `src/lib/workbench/chats.py:84-88` |
| [`ChatThreadNotFound`](#interface-ChatThreadNotFound) | class | ×1 | ×1 | The thread asked for by id is not the user's, or the engine lost it. | `src/lib/workbench/chats.py:52-53` |
| [`DocumentChats`](#interface-DocumentChats) | class | ×1 | ×3 | The chats of one user's workbench files. | `src/lib/workbench/chats.py:101-196` |
| [`LinkedSession`](#interface-LinkedSession) | class | ×1 | ×1 | The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path. | `src/lib/workbench/chats.py:56-61` |
| [`OpenedChat`](#interface-OpenedChat) | class | ×1 | ×1 | The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the absolute… | `src/lib/workbench/chats.py:72-81` |
| [`PathNotAllowed`](#interface-PathNotAllowed) | class | ×1 | ×1 | The path lies outside the user's file roots. | `src/lib/workbench/chats.py:44-45` |
| [`canvas_key`](#interface-canvas_key) | function | ×1 | ×1 | *path* as a stored `.canvas` key, None for anything else. Its chat is linked by the key, which renames and moves… | `src/lib/workbench/chats.py:199-205` |
| [`Chat`](#interface-Chat) | class | ×0 | ×0 | Where a chat runs: the file (or canvas key) it is about, its kind and its folder. | `src/lib/workbench/chats.py:92-97` |
| [`PdfText`](#interface-PdfText) | class | ×0 | ×0 | The PDF's extracted text: `ready` at the absolute `path`, `pending` while the extraction runs, or `failed` when it… | `src/lib/workbench/chats.py:64-69` |

<a id="interface-ChatFileNotFound"></a>

**`ChatFileNotFound`** · `src/lib/workbench/chats.py:48-49` · class · ×1 files · ×1 uses

```python
class ChatFileNotFound(Exception)
```

No file or stored canvas lives at the path.

<a id="interface-ChatList"></a>

**`ChatList`** · `src/lib/workbench/chats.py:84-88` · class · ×1 files · ×1 uses

```python
class ChatList(BaseModel)
```

The file's link and its linked threads the user owns and the engine still has, unarchived, in link order.

<a id="interface-ChatThreadNotFound"></a>

**`ChatThreadNotFound`** · `src/lib/workbench/chats.py:52-53` · class · ×1 files · ×1 uses

```python
class ChatThreadNotFound(Exception)
```

The thread asked for by id is not the user's, or the engine lost it.

<a id="interface-DocumentChats"></a>

**`DocumentChats`** · `src/lib/workbench/chats.py:101-196` · class · ×1 files · ×3 uses

```python
class DocumentChats
```

The chats of one user's workbench files.

<a id="interface-LinkedSession"></a>

**`LinkedSession`** · `src/lib/workbench/chats.py:56-61` · class · ×1 files · ×1 uses

```python
class LinkedSession(BaseModel)
```

The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path.

<a id="interface-OpenedChat"></a>

**`OpenedChat`** · `src/lib/workbench/chats.py:72-81` · class · ×1 files · ×1 uses

```python
class OpenedChat(BaseModel)
```

The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the
absolute folder of the template sets.

<a id="interface-PathNotAllowed"></a>

**`PathNotAllowed`** · `src/lib/workbench/chats.py:44-45` · class · ×1 files · ×1 uses

```python
class PathNotAllowed(Exception)
```

The path lies outside the user's file roots.

<a id="interface-canvas_key"></a>

**`canvas_key`** · `src/lib/workbench/chats.py:199-205` · function · ×1 files · ×1 uses

```python
def canvas_key(path: str) -> str | None
```

*path* as a stored `.canvas` key, None for anything else. Its chat is linked by the key, which renames and moves rewrite.

<a id="interface-Chat"></a>

**`Chat`** · `src/lib/workbench/chats.py:92-97` · class · ×0 files · ×0 uses

```python
class Chat
```

Where a chat runs: the file (or canvas key) it is about, its kind and its folder.

<a id="interface-PdfText"></a>

**`PdfText`** · `src/lib/workbench/chats.py:64-69` · class · ×0 files · ×0 uses

```python
class PdfText(BaseModel)
```

The PDF's extracted text: `ready` at the absolute `path`, `pending` while the extraction runs, or `failed`
when it failed recently.
