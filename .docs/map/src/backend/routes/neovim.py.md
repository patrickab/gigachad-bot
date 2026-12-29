# `src/backend/routes/neovim.py`

WebSocket that runs a real Neovim on the host as an editor in the browser, one process per connection.

The browser shows the terminal and passes keys through, while control messages keep both sides in step: saving, clipboard, theme, files changed elsewhere. Saves do not go to disk from here: the browser stores them through the document's own API, so every save keeps that API's checks and side effects.

Consumes:
- Neovim installed on the host, with the user's own configuration.
- The Neovim session library, which drives the process.
- File roots: which files a document path may name.
- The browser, for saves and clipboard reads.

Provides:
- Binary frames as terminal bytes, text frames as JSON control messages; the module header lists the messages.
- The `save` frame carries `base`, the stored text its `content` was made from, for the browser's write to merge or refuse a later change.
- A notebook can be edited as plain text under a virtual file name beside it, so language tools find its project.

Invariants:
- Only host-access logins from a trusted origin get a session.
- The first frame must be a valid `open` message, else the socket closes with 1003.
- Work caused by a control message runs beside the input loop: it can wait for a save whose answer arrives on that same socket.
- Theme changes are the exception and run in order, so the latest theme wins.
- File roots are asked in a worker thread, as they can run git per mounted clone.
- The input loop waits for the path check of an opened or renamed file, so later messages and keys reach Neovim after it.

State:
- Per connection: the Neovim process, the browser questions still unanswered and a queue of outgoing notices.

Facts:
- Disconnecting discards unsaved edits.
- Notices go through one queue because one task per frame could reorder them.
- Input already flows while the session connects, so a prompt from the user's config at startup can be answered.
- Control messages that fit no model are ignored silently.
- A save the browser does not answer within 60 s fails.
- The extension a notebook text path may carry must agree with the frontend's `notebookTextStore.ts`: `tests/support/notebook_text_cases.json` holds the cases, beside the cell marker rule of `notebookText.ts` and `neovim_setup.lua`

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/reverse_proxy.py`](../reverse_proxy.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/websocket_origin.py`](../websocket_origin.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_programs/neovim_session.py`](../../lib/host_programs/neovim_session.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BackgroundMessage`](#interface-BackgroundMessage) | class | ×0 | ×0 |  | `src/backend/routes/neovim.py:171-173` |
| [`EditContentMessage`](#interface-EditContentMessage) | class | ×0 | ×0 | An edit of *path* from `base`, its text with unsaved edits, to `content`: the buffer takes it as unsaved too. | `src/backend/routes/neovim.py:96-102` |
| [`InsertFrameMessage`](#interface-InsertFrameMessage) | class | ×0 | ×0 | Put the beamer frame `text` after the frame around the cursor, else below the cursor. | `src/backend/routes/neovim.py:156-160` |
| [`InsertImageMessage`](#interface-InsertImageMessage) | class | ×0 | ×0 | Put *path* in the cursor line's first `example-image` placeholder, else the lines of `reference` below the cursor. | `src/backend/routes/neovim.py:163-168` |
| [`InsertLinesMessage`](#interface-InsertLinesMessage) | class | ×0 | ×0 | Put the lines of `text` below the cursor, which moves to the first one. | `src/backend/routes/neovim.py:149-153` |
| [`OpenFileMessage`](#interface-OpenFileMessage) | class | ×0 | ×0 | Show the file *path*, with `line` the cursor goes there, at the 0-based byte `column`. Saves nothing. | `src/backend/routes/neovim.py:112-128` |
| [`OpenMessage`](#interface-OpenMessage) | class | ×0 | ×0 | The document to edit. | `src/backend/routes/neovim.py:46-63` |
| [`RenamedMessage`](#interface-RenamedMessage) | class | ×0 | ×0 | The file of buffer `from` is now *path*, its unsaved edits stay. The text of a notebook stays one, see `OpenMessage`. | `src/backend/routes/neovim.py:141-146` |
| [`ReplyMessage`](#interface-ReplyMessage) | class | ×0 | ×0 | The answer to question `id`: `saved` with `content` or `error`, `clipboard` with `text` or `error`. | `src/backend/routes/neovim.py:76-85` |
| [`ResizeMessage`](#interface-ResizeMessage) | class | ×0 | ×0 |  | `src/backend/routes/neovim.py:70-73` |
| [`SaveFailed`](#interface-SaveFailed) | class | ×0 | ×0 | The browser could not persist a `:w`. | `src/backend/routes/neovim.py:234-235` |
| [`SetContentMessage`](#interface-SetContentMessage) | class | ×0 | ×0 | The file *path* changed on disk: its buffer takes `content`, merged into unsaved edits, and keeps the cursor. | `src/backend/routes/neovim.py:88-93` |
| [`ShowErrorMessage`](#interface-ShowErrorMessage) | class | ×0 | ×0 | Neovim shows `text` as an error. | `src/backend/routes/neovim.py:176-180` |
| [`ShowPassageMessage`](#interface-ShowPassageMessage) | class | ×0 | ×0 | Show a text of *path* like a visual selection without moving the cursor; without `first` and `last` it ends. | `src/backend/routes/neovim.py:131-138` |
| [`WriteMessage`](#interface-WriteMessage) | class | ×0 | ×0 | Save the buffer of *path* like `:w` when it has unsaved edits, answered by `written`. | `src/backend/routes/neovim.py:105-109` |
| [`disk_file`](#interface-disk_file) | function | ×0 | ×0 | The readable file of the document *path*, None for a logical key and a path outside the file roots. | `src/backend/routes/neovim.py:215-222` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/routes/neovim.py:39` |
| [`neovim_session`](#interface-neovim_session) | function | ×0 | ×0 |  | `src/backend/routes/neovim.py:426-462` |
| [`notebook_buffer`](#interface-notebook_buffer) | function | ×0 | ×0 | The resolved name for the notebook text *path*, None unless a readable notebook lies beside it. | `src/backend/routes/neovim.py:225-231` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/neovim.py:41` |
| [`working_directory`](#interface-working_directory) | function | ×0 | ×0 | The mounted root that holds the document *path*, else the home directory. | `src/backend/routes/neovim.py:207-212` |

<a id="interface-BackgroundMessage"></a>

**`BackgroundMessage`** · `src/backend/routes/neovim.py:171-173` · class · ×0 files · ×0 uses

```python
class BackgroundMessage(_Control)
```

<a id="interface-EditContentMessage"></a>

**`EditContentMessage`** · `src/backend/routes/neovim.py:96-102` · class · ×0 files · ×0 uses

```python
class EditContentMessage(_Control)
```

An edit of *path* from `base`, its text with unsaved edits, to `content`: the buffer takes it as unsaved too.

<a id="interface-InsertFrameMessage"></a>

**`InsertFrameMessage`** · `src/backend/routes/neovim.py:156-160` · class · ×0 files · ×0 uses

```python
class InsertFrameMessage(_Control)
```

Put the beamer frame `text` after the frame around the cursor, else below the cursor.

<a id="interface-InsertImageMessage"></a>

**`InsertImageMessage`** · `src/backend/routes/neovim.py:163-168` · class · ×0 files · ×0 uses

```python
class InsertImageMessage(_Control)
```

Put *path* in the cursor line's first `example-image` placeholder, else the lines of `reference` below the cursor.

<a id="interface-InsertLinesMessage"></a>

**`InsertLinesMessage`** · `src/backend/routes/neovim.py:149-153` · class · ×0 files · ×0 uses

```python
class InsertLinesMessage(_Control)
```

Put the lines of `text` below the cursor, which moves to the first one.

<a id="interface-OpenFileMessage"></a>

**`OpenFileMessage`** · `src/backend/routes/neovim.py:112-128` · class · ×0 files · ×0 uses

```python
class OpenFileMessage(_Control)
```

Show the file *path*, with `line` the cursor goes there, at the 0-based byte `column`. Saves nothing.

<a id="interface-OpenMessage"></a>

**`OpenMessage`** · `src/backend/routes/neovim.py:46-63` · class · ×0 files · ×0 uses

```python
class OpenMessage(BaseModel)
```

The document to edit.

- `path`: absolute for a file, a logical key for a stored document
- `base_content`: shown read-only beside the document, as a diff
- `ask_keymap`: visual-mode `<leader>a` sends `selection`
- `notebook`: `content` is the text of the notebook `<notebook>.ipynb`, `path` that name with a further extension
  (`<notebook>.ipynb.py`), at which no file is read or written

<a id="interface-RenamedMessage"></a>

**`RenamedMessage`** · `src/backend/routes/neovim.py:141-146` · class · ×0 files · ×0 uses

```python
class RenamedMessage(_Control)
```

The file of buffer `from` is now *path*, its unsaved edits stay. The text of a notebook stays one, see `OpenMessage`.

<a id="interface-ReplyMessage"></a>

**`ReplyMessage`** · `src/backend/routes/neovim.py:76-85` · class · ×0 files · ×0 uses

```python
class ReplyMessage(_Control)
```

The answer to question `id`: `saved` with `content` or `error`, `clipboard` with `text` or `error`.

A text ending in a newline pastes linewise. After an `error` Neovim pastes its last copy.

<a id="interface-ResizeMessage"></a>

**`ResizeMessage`** · `src/backend/routes/neovim.py:70-73` · class · ×0 files · ×0 uses

```python
class ResizeMessage(_Control)
```

<a id="interface-SaveFailed"></a>

**`SaveFailed`** · `src/backend/routes/neovim.py:234-235` · class · ×0 files · ×0 uses

```python
class SaveFailed(RuntimeError)
```

The browser could not persist a `:w`.

<a id="interface-SetContentMessage"></a>

**`SetContentMessage`** · `src/backend/routes/neovim.py:88-93` · class · ×0 files · ×0 uses

```python
class SetContentMessage(_Control)
```

The file *path* changed on disk: its buffer takes `content`, merged into unsaved edits, and keeps the cursor.

<a id="interface-ShowErrorMessage"></a>

**`ShowErrorMessage`** · `src/backend/routes/neovim.py:176-180` · class · ×0 files · ×0 uses

```python
class ShowErrorMessage(_Control)
```

Neovim shows `text` as an error.

<a id="interface-ShowPassageMessage"></a>

**`ShowPassageMessage`** · `src/backend/routes/neovim.py:131-138` · class · ×0 files · ×0 uses

```python
class ShowPassageMessage(_Control)
```

Show a text of *path* like a visual selection without moving the cursor; without `first` and `last` it ends.

<a id="interface-WriteMessage"></a>

**`WriteMessage`** · `src/backend/routes/neovim.py:105-109` · class · ×0 files · ×0 uses

```python
class WriteMessage(_Control)
```

Save the buffer of *path* like `:w` when it has unsaved edits, answered by `written`.

<a id="interface-disk_file"></a>

**`disk_file`** · `src/backend/routes/neovim.py:215-222` · function · ×0 files · ×0 uses

```python
def disk_file(roots: FileRoots, path: str) -> Path | None
```

The readable file of the document *path*, None for a logical key and a path outside the file roots.

<a id="interface-log"></a>

**`log`** · `src/backend/routes/neovim.py:39` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-neovim_session"></a>

**`neovim_session`** · `src/backend/routes/neovim.py:426-462` · function · ×0 files · ×0 uses

```python
async def neovim_session(
    websocket: WebSocket,
    identity: RequestIdentity = Depends(get_request_identity),
    roots: FileRoots = Depends(get_file_roots),
) -> None
```

<a id="interface-notebook_buffer"></a>

**`notebook_buffer`** · `src/backend/routes/neovim.py:225-231` · function · ×0 files · ×0 uses

```python
def notebook_buffer(roots: FileRoots, path: str) -> Path | None
```

The resolved name for the notebook text *path*, None unless a readable notebook lies beside it.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/neovim.py:41` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-working_directory"></a>

**`working_directory`** · `src/backend/routes/neovim.py:207-212` · function · ×0 files · ×0 uses

```python
def working_directory(roots: FileRoots, path: str) -> Path
```

The mounted root that holds the document *path*, else the home directory.
