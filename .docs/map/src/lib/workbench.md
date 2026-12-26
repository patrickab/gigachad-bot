# `src/lib/workbench`

Backend rules of the workbench: where its documents live on disk and which agent chats belong to each file.

The workbench is where a user edits a document (LaTeX, Markdown, PDF, canvas or notebook) beside a chat with an agent. The code here opens and resumes that chat, so that a reopened document brings it back, and keeps files and chats together when a document or its project moves. The backend's routes call it, and so do the project rename and the cleanup after a delete.

Markdown, PDF and canvas each have one folder in which their chats run, while a LaTeX chat runs in the folder of its LaTeX project and a notebook's chat where its kernel runs. A Markdown or LaTeX document stored in the workbench gets a folder of its own inside its project's folder; PDFs, canvases and files opened from elsewhere on disk stay where they are. Renaming a project moves its folders of all kinds together, or puts back those already moved when one fails, only logging a folder it cannot put back. Opening a chat (`chats.py`) resumes the thread linked to the file, or starts one through the engine and links it once the engine answered. The links from file to chats are stored per user in `workbench/chats.json`. When files are relocated, each linked chat is marked as still owed the new path, because an agent told the old path would go on editing there.

## Boundaries

- Knows nothing of HTTP: refusals are exceptions that the backend routes map to answers
- Holds no prompt text: each kind of chat has its role in `roles/workbench-<kind>.role.md` and its prompt in `templates/workbench/<kind>.md`

## Where to change

- Add a kind of workbench chat: `src/lib/workbench/chats.py`, `src/lib/workbench/prompts.py`
- Add a document kind or file suffix, or change the folder layout of documents: `src/lib/workbench/__init__.py`
- Change which chat opens with a file or where it runs: `src/lib/workbench/chats.py`
- Change what happens to chats when a file moves: `src/lib/workbench/links.py`

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`__init__.py`](workbench/__init__.py.md) | Decides where workbench documents (LaTeX, Markdown) live on disk and moves them with their project. |
| [`chats.py`](workbench/chats.py.md)       | The agent chats of a workbench file: opening, resuming and listing them (contract workbench-chat). |
| [`links.py`](workbench/links.py.md)       | Remembers which agent chats belong to each workbench file or LaTeX project folder, and which one is active. |
| [`prompts.py`](workbench/prompts.py.md)   | Names the kinds of workbench chat: LaTeX, Markdown, PDF, canvas and notebook. |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/`](../backend/routes.md)
- [`src/lib/`](../lib.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatFileNotFound`](workbench/chats.py.md#interface-ChatFileNotFound) | class | ×1 | ×1 | No file or stored canvas lives at the path. | `src/lib/workbench/chats.py:48-49` |
| [`ChatList`](workbench/chats.py.md#interface-ChatList) | class | ×1 | ×1 | The file's link and its linked threads the user owns and the engine still has, unarchived, in link order. | `src/lib/workbench/chats.py:84-88` |
| [`ChatThreadNotFound`](workbench/chats.py.md#interface-ChatThreadNotFound) | class | ×1 | ×1 | The thread asked for by id is not the user's, or the engine lost it. | `src/lib/workbench/chats.py:52-53` |
| [`DocumentChats`](workbench/chats.py.md#interface-DocumentChats) | class | ×1 | ×3 | The chats of one user's workbench files. | `src/lib/workbench/chats.py:101-196` |
| [`KINDS`](workbench/__init__.py.md#interface-KINDS) | constant | ×1 | ×1 |  | `src/lib/workbench/__init__.py:24` |
| [`Kind`](workbench/__init__.py.md#interface-Kind) | constant | ×1 | ×5 |  | `src/lib/workbench/__init__.py:23` |
| [`LinkedSession`](workbench/chats.py.md#interface-LinkedSession) | class | ×1 | ×1 | The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path. | `src/lib/workbench/chats.py:56-61` |
| [`OpenedChat`](workbench/chats.py.md#interface-OpenedChat) | class | ×1 | ×1 | The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the absolute… | `src/lib/workbench/chats.py:72-81` |
| [`PathNotAllowed`](workbench/chats.py.md#interface-PathNotAllowed) | class | ×1 | ×1 | The path lies outside the user's file roots. | `src/lib/workbench/chats.py:44-45` |
| [`SessionLinks`](workbench/links.py.md#interface-SessionLinks) | class | ×1 | ×1 | One user's thread links (`WORKBENCH_CHATS`). | `src/lib/workbench/links.py:65-167` |
| [`UnsupportedPath`](workbench/__init__.py.md#interface-UnsupportedPath) | class | ×1 | ×2 | The workbench does not work on what the path names, the message says why. | `src/lib/workbench/__init__.py:31-32` |
| [`canvas_key`](workbench/chats.py.md#interface-canvas_key) | function | ×1 | ×1 | *path* as a stored `.canvas` key, None for anything else. Its chat is linked by the key, which renames and moves… | `src/lib/workbench/chats.py:199-205` |
| [`document_folder`](workbench/__init__.py.md#interface-document_folder) | function | ×1 | ×3 | The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control… | `src/lib/workbench/__init__.py:58-60` |
| [`kind_of`](workbench/__init__.py.md#interface-kind_of) | function | ×1 | ×1 | The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit. | `src/lib/workbench/__init__.py:35-37` |
| [`new_folder`](workbench/__init__.py.md#interface-new_folder) | function | ×1 | ×2 | Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with… | `src/lib/workbench/__init__.py:64-74` |
| [`owe_new_paths`](workbench/links.py.md#interface-owe_new_paths) | function | ×1 | ×1 | The stored links *after* a relocation, every file whose path changed owing each of its sessions the new path (`moved`). | `src/lib/workbench/links.py:198-205` |
| [`require_kind`](workbench/__init__.py.md#interface-require_kind) | function | ×1 | ×1 | `kind_of` *path*, `UnsupportedPath` for a file the workbench does not edit. | `src/lib/workbench/__init__.py:40-45` |
| [`suffix_of`](workbench/__init__.py.md#interface-suffix_of) | function | ×1 | ×2 | The file suffix of a new document of *kind*. | `src/lib/workbench/__init__.py:48-50` |

**`ChatFileNotFound`** · `src/lib/workbench/chats.py:48-49` · class · ×1 files · ×1 uses

```python
class ChatFileNotFound(Exception)
```

No file or stored canvas lives at the path.

**`ChatList`** · `src/lib/workbench/chats.py:84-88` · class · ×1 files · ×1 uses

```python
class ChatList(BaseModel)
```

The file's link and its linked threads the user owns and the engine still has, unarchived, in link order.

**`ChatThreadNotFound`** · `src/lib/workbench/chats.py:52-53` · class · ×1 files · ×1 uses

```python
class ChatThreadNotFound(Exception)
```

The thread asked for by id is not the user's, or the engine lost it.

**`DocumentChats`** · `src/lib/workbench/chats.py:101-196` · class · ×1 files · ×3 uses

```python
class DocumentChats
```

The chats of one user's workbench files.

**`KINDS`** · `src/lib/workbench/__init__.py:24` · constant · ×1 files · ×1 uses

```python
KINDS: tuple[Kind, ...]
```

**`Kind`** · `src/lib/workbench/__init__.py:23` · constant · ×1 files · ×5 uses

```python
Kind
```

**`LinkedSession`** · `src/lib/workbench/chats.py:56-61` · class · ×1 files · ×1 uses

```python
class LinkedSession(BaseModel)
```

The active thread (None: a new one), every thread the file had (first linked first) and those owed its new path.

**`OpenedChat`** · `src/lib/workbench/chats.py:72-81` · class · ×1 files · ×1 uses

```python
class OpenedChat(BaseModel)
```

The thread (camelCase), the file's link, the chat's kind and folder, for a PDF its text and for LaTeX the
absolute folder of the template sets.

**`PathNotAllowed`** · `src/lib/workbench/chats.py:44-45` · class · ×1 files · ×1 uses

```python
class PathNotAllowed(Exception)
```

The path lies outside the user's file roots.

**`SessionLinks`** · `src/lib/workbench/links.py:65-167` · class · ×1 files · ×1 uses

```python
class SessionLinks
```

One user's thread links (`WORKBENCH_CHATS`).

Every change rereads the links and retries when another process wrote them meanwhile, raising
`StorageConflictError` only when they keep changing.

**`UnsupportedPath`** · `src/lib/workbench/__init__.py:31-32` · class · ×1 files · ×2 uses

```python
class UnsupportedPath(ValueError)
```

The workbench does not work on what the path names, the message says why.

**`canvas_key`** · `src/lib/workbench/chats.py:199-205` · function · ×1 files · ×1 uses

```python
def canvas_key(path: str) -> str | None
```

*path* as a stored `.canvas` key, None for anything else. Its chat is linked by the key, which renames and moves rewrite.

**`document_folder`** · `src/lib/workbench/__init__.py:58-60` · function · ×1 files · ×3 uses

```python
def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path
```

The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control character.

**`kind_of`** · `src/lib/workbench/__init__.py:35-37` · function · ×1 files · ×1 uses

```python
def kind_of(path: str | Path) -> Kind | None
```

The workbench kind of *path* by its suffix, case-insensitive, None for a file the workbench does not edit.

**`new_folder`** · `src/lib/workbench/__init__.py:64-74` · function · ×1 files · ×2 uses

```python
def new_folder(folder: Path) -> Iterator[Path]
```

Create *folder* with its missing parents. When the block raises, the topmost folder it created is removed with
everything inside, a folder that existed before never is.

**`owe_new_paths`** · `src/lib/workbench/links.py:198-205` · function · ×1 files · ×1 uses

```python
def owe_new_paths(before: object, after: object) -> object
```

The stored links *after* a relocation, every file whose path changed owing each of its sessions the new path (`moved`).

A session told its file's path earlier would edit the old one, so its next message names the file again

**`require_kind`** · `src/lib/workbench/__init__.py:40-45` · function · ×1 files · ×1 uses

```python
def require_kind(path: str | Path) -> Kind
```

`kind_of` *path*, `UnsupportedPath` for a file the workbench does not edit.

**`suffix_of`** · `src/lib/workbench/__init__.py:48-50` · function · ×1 files · ×2 uses

```python
def suffix_of(kind: Kind) -> str
```

The file suffix of a new document of *kind*.
