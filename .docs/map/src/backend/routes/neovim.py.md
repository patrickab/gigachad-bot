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
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/websocket_origin.py`](../websocket_origin.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_programs/neovim_session.py`](../../lib/host_programs/neovim_session.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BackgroundMessage`](#interface-BackgroundMessage) | class | ×0 | ×0 | The theme behind the terminal, Neovim's 'background' follows it. | `src/backend/routes/neovim.py:196-200` |
| [`EditContentMessage`](#interface-EditContentMessage) | class | ×0 | ×0 | An edit of *path* made from `base`, a text with unsaved edits: its buffer takes the change to `content` as unsaved too. | `src/backend/routes/neovim.py:118-124` |
| [`InsertFrameMessage`](#interface-InsertFrameMessage) | class | ×0 | ×0 | Put the beamer frame `text` after the frame enclosing the cursor, else below it, never after the end of the document. | `src/backend/routes/neovim.py:181-185` |
| [`InsertImageMessage`](#interface-InsertImageMessage) | class | ×0 | ×0 | Put *path* in the cursor line's first `example-image` placeholder, else the lines of `reference` below the cursor. | `src/backend/routes/neovim.py:188-193` |
| [`InsertLinesMessage`](#interface-InsertLinesMessage) | class | ×0 | ×0 | Put the lines of `text` below the cursor of the shown buffer, the cursor lands on the first one. | `src/backend/routes/neovim.py:174-178` |
| [`OpenFileMessage`](#interface-OpenFileMessage) | class | ×0 | ×0 | Show the file *path*, loaded into a private copy of its own when not open yet, nothing is saved. | `src/backend/routes/neovim.py:134-153` |
| [`OpenMessage`](#interface-OpenMessage) | class | ×0 | ×0 | The first frame, the document to edit. | `src/backend/routes/neovim.py:68-82` |
| [`RenamedMessage`](#interface-RenamedMessage) | class | ×0 | ×0 | The file of buffer `from` is now *path*, the buffer keeps its unsaved edits. A notebook's text needs a notebook text… | `src/backend/routes/neovim.py:166-171` |
| [`ReplyMessage`](#interface-ReplyMessage) | class | ×0 | ×0 | The answer to question `id`: `saved` with `content` or `error`, `clipboard` with `text` or `error`. | `src/backend/routes/neovim.py:97-107` |
| [`ResizeMessage`](#interface-ResizeMessage) | class | ×0 | ×0 |  | `src/backend/routes/neovim.py:91-94` |
| [`SaveFailed`](#interface-SaveFailed) | class | ×0 | ×0 | The browser could not persist a `:w`. | `src/backend/routes/neovim.py:262-263` |
| [`SetContentMessage`](#interface-SetContentMessage) | class | ×0 | ×0 | File *path* changed on disk: its buffer takes `content` keeping the cursor, merged into unsaved edits, after a running… | `src/backend/routes/neovim.py:110-115` |
| [`ShowErrorMessage`](#interface-ShowErrorMessage) | class | ×0 | ×0 | `message`: Neovim shows `text` as an error, for failures that have no request. | `src/backend/routes/neovim.py:203-207` |
| [`ShowPassageMessage`](#interface-ShowPassageMessage) | class | ×0 | ×0 | Show the text of *path* between two places like a visual selection, without moving the cursor; none given ends it. | `src/backend/routes/neovim.py:156-163` |
| [`WriteMessage`](#interface-WriteMessage) | class | ×0 | ×0 | Save the buffer of *path* like `:w` when it has unsaved edits, answered by `written`. | `src/backend/routes/neovim.py:127-131` |
| [`disk_file`](#interface-disk_file) | function | ×0 | ×0 | The readable file behind an absolute document *path*, None for logical keys and refused paths. | `src/backend/routes/neovim.py:243-250` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/routes/neovim.py:61` |
| [`neovim_session`](#interface-neovim_session) | function | ×0 | ×0 |  | `src/backend/routes/neovim.py:464-500` |
| [`notebook_buffer`](#interface-notebook_buffer) | function | ×0 | ×0 | The virtual buffer name of the notebook text *path* (`&lt;notebook>.ipynb&lt;ext>`) beside the validated notebook, None if… | `src/backend/routes/neovim.py:253-259` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/neovim.py:63` |
| [`working_directory`](#interface-working_directory) | function | ×0 | ×0 | The mounted root holding a file-root document, home for everything else. | `src/backend/routes/neovim.py:235-240` |

<a id="interface-BackgroundMessage"></a>

**`BackgroundMessage`** · `src/backend/routes/neovim.py:196-200` · class · ×0 files · ×0 uses

```python
class BackgroundMessage(_Control)
```

The theme behind the terminal, Neovim's 'background' follows it.

<a id="interface-EditContentMessage"></a>

**`EditContentMessage`** · `src/backend/routes/neovim.py:118-124` · class · ×0 files · ×0 uses

```python
class EditContentMessage(_Control)
```

An edit of *path* made from `base`, a text with unsaved edits: its buffer takes the change to `content` as unsaved too.

<a id="interface-InsertFrameMessage"></a>

**`InsertFrameMessage`** · `src/backend/routes/neovim.py:181-185` · class · ×0 files · ×0 uses

```python
class InsertFrameMessage(_Control)
```

Put the beamer frame `text` after the frame enclosing the cursor, else below it, never after the end of the document.

<a id="interface-InsertImageMessage"></a>

**`InsertImageMessage`** · `src/backend/routes/neovim.py:188-193` · class · ×0 files · ×0 uses

```python
class InsertImageMessage(_Control)
```

Put *path* in the cursor line's first `example-image` placeholder, else the lines of `reference` below the cursor.

<a id="interface-InsertLinesMessage"></a>

**`InsertLinesMessage`** · `src/backend/routes/neovim.py:174-178` · class · ×0 files · ×0 uses

```python
class InsertLinesMessage(_Control)
```

Put the lines of `text` below the cursor of the shown buffer, the cursor lands on the first one.

<a id="interface-OpenFileMessage"></a>

**`OpenFileMessage`** · `src/backend/routes/neovim.py:134-153` · class · ×0 files · ×0 uses

```python
class OpenFileMessage(_Control)
```

Show the file *path*, loaded into a private copy of its own when not open yet, nothing is saved.

A positive `line` then puts the cursor on that line at the 0-based byte `column` (both clamped), centred.

<a id="interface-OpenMessage"></a>

**`OpenMessage`** · `src/backend/routes/neovim.py:68-82` · class · ×0 files · ×0 uses

```python
class OpenMessage(BaseModel)
```

The first frame, the document to edit.

`path` is the document's app path: absolute for file-root files, a logical key otherwise, a notebook's text with `notebook`.
A string `base_content` opens a read-only left diff against it, `ask_keymap` maps visual-mode `<leader>a` to `selection`.

<a id="interface-RenamedMessage"></a>

**`RenamedMessage`** · `src/backend/routes/neovim.py:166-171` · class · ×0 files · ×0 uses

```python
class RenamedMessage(_Control)
```

The file of buffer `from` is now *path*, the buffer keeps its unsaved edits. A notebook's text needs a notebook text *path*.

<a id="interface-ReplyMessage"></a>

**`ReplyMessage`** · `src/backend/routes/neovim.py:97-107` · class · ×0 files · ×0 uses

```python
class ReplyMessage(_Control)
```

The answer to question `id`: `saved` with `content` or `error`, `clipboard` with `text` or `error`.

A clipboard text ending in a newline pastes linewise, an empty one pastes nothing, an `error` is shown in Neovim, which
pastes its last copy instead.

<a id="interface-ResizeMessage"></a>

**`ResizeMessage`** · `src/backend/routes/neovim.py:91-94` · class · ×0 files · ×0 uses

```python
class ResizeMessage(_Control)
```

<a id="interface-SaveFailed"></a>

**`SaveFailed`** · `src/backend/routes/neovim.py:262-263` · class · ×0 files · ×0 uses

```python
class SaveFailed(RuntimeError)
```

The browser could not persist a `:w`.

<a id="interface-SetContentMessage"></a>

**`SetContentMessage`** · `src/backend/routes/neovim.py:110-115` · class · ×0 files · ×0 uses

```python
class SetContentMessage(_Control)
```

File *path* changed on disk: its buffer takes `content` keeping the cursor, merged into unsaved edits, after a running `:w`.

<a id="interface-ShowErrorMessage"></a>

**`ShowErrorMessage`** · `src/backend/routes/neovim.py:203-207` · class · ×0 files · ×0 uses

```python
class ShowErrorMessage(_Control)
```

`message`: Neovim shows `text` as an error, for failures that have no request.

<a id="interface-ShowPassageMessage"></a>

**`ShowPassageMessage`** · `src/backend/routes/neovim.py:156-163` · class · ×0 files · ×0 uses

```python
class ShowPassageMessage(_Control)
```

Show the text of *path* between two places like a visual selection, without moving the cursor; none given ends it.

<a id="interface-WriteMessage"></a>

**`WriteMessage`** · `src/backend/routes/neovim.py:127-131` · class · ×0 files · ×0 uses

```python
class WriteMessage(_Control)
```

Save the buffer of *path* like `:w` when it has unsaved edits, answered by `written`.

<a id="interface-disk_file"></a>

**`disk_file`** · `src/backend/routes/neovim.py:243-250` · function · ×0 files · ×0 uses

```python
def disk_file(roots: FileRoots, path: str) -> Path | None
```

The readable file behind an absolute document *path*, None for logical keys and refused paths.

<a id="interface-log"></a>

**`log`** · `src/backend/routes/neovim.py:61` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-neovim_session"></a>

**`neovim_session`** · `src/backend/routes/neovim.py:464-500` · function · ×0 files · ×0 uses

```python
async def neovim_session(
    websocket: WebSocket,
    identity: RequestIdentity = Depends(get_request_identity),
    roots: FileRoots = Depends(get_file_roots),
) -> None
```

<a id="interface-notebook_buffer"></a>

**`notebook_buffer`** · `src/backend/routes/neovim.py:253-259` · function · ×0 files · ×0 uses

```python
def notebook_buffer(roots: FileRoots, path: str) -> Path | None
```

The virtual buffer name of the notebook text *path* (`<notebook>.ipynb<ext>`) beside the validated notebook, None if invalid.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/neovim.py:63` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-working_directory"></a>

**`working_directory`** · `src/backend/routes/neovim.py:235-240` · function · ×0 files · ×0 uses

```python
def working_directory(roots: FileRoots, path: str) -> Path
```

The mounted root holding a file-root document, home for everything else.
