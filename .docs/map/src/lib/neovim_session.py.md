# `src/lib/neovim_session.py`

Runs the Neovim behind the app's embedded editor: its terminal, open documents, saving and merging

Lets a user edit app documents in their own Neovim, shown in the browser as a terminal. The documents the app opens are private temporary copies (a notebook's text has only a virtual name), so their saves pass through the app and are merged with edits an agent or another program made meanwhile; a file the user opens with Neovim's own commands is the real one and is saved directly. One session is one Neovim process with any number of open documents, among them a notebook shown as percent text (cells separated by `# %%`).

Consumes:
- `nvim` on PATH and the user's own config directory; `is_neovim_installed` requires both
- The Lua setup script and its `_G.gigachad_*` functions, called by name over RPC
- The caller's `save(path, text, base)`, which must return the text actually stored: it becomes the new merge base and replaces the buffer when it differs
- Three-way text merging, where a conflict takes the other side's text, and LaTeX source helpers that compute where a frame or image goes

Provides:
- `:w` stores the buffer merged with the current disk text, or with the last agreed text when the document has no readable file on disk, and writes nothing when the disk text cannot be read as UTF-8 or the merge fails
- `save` gets as `base` that stored text the buffer was merged with, so the caller can merge or refuse a change that lands during the save
- `set_text` brings outside edits into a buffer, hidden ones too, keeping the cursor and the user's unsaved edits, except that the outside text wins where both changed the same lines
- Callbacks for yanks, selections, document switches, cell runs, leaving the editor and LaTeX forward search
- With a `read_clipboard` callback, pastes from Neovim's `+` and `*` registers in normal and visual mode read the caller's clipboard, falling back to the last copy on an error or after 15 s

Invariants:
- A document's `base` is always the text Neovim and the stored file last agreed on: a merge starts from it, except that `:w`, and a `set_text` that waited for a `:w`, start from the `base` captured before the wait
- A `save` that raises leaves the document's `base` unchanged
- `set_text`, `rename` and `:w` of one document never overlap: each holds that document's lock
- `connect` must run after `spawn`: document calls wait for the installed save hook and time out without it

State:
- Open documents by app path, in memory
- Private copies, baseline and RPC socket in a `gigachad-nvim-*` temporary directory, deleted on close

Facts:
- Closing a session discards unsaved edits
- `_save` captures `base` before waiting for the lock on purpose: the text grew from that base, and a running `set_text` may move it on
- The disk text is read with universal newlines, so the `base` handed to `save` has LF line endings also for a CRLF file
- Setup runs only after Neovim reports it finished starting, since the user's config and plugins would otherwise override it
- Edits computed from buffer lines are applied only when the buffer has not changed since: inserts try twice, `set_text` five times, then they raise
- A notebook's text starts on an empty placeholder file, because a user config would restore a session or show a start screen without one
- A notebook text renamed onto a virtual name where a file exists refuses a plain `:w` (E13), `:w!` still saves

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/neovim_rpc.py`](neovim_rpc.py.md)
- [`src/lib/process_owner.py`](process_owner.py.md)
- [`src/lib/pty_process.py`](pty_process.py.md)
- [`src/lib/tex_source.py`](tex_source.py.md)
- [`src/lib/text_merge.py`](text_merge.py.md)

## Imported by

- [`src/backend/routes/config.py`](../backend/routes/config.py.md)
- [`src/backend/routes/neovim.py`](../backend/routes/neovim.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`is_neovim_installed`](#interface-is_neovim_installed) | function | ×2 | ×2 | `nvim` on PATH and a config (under `XDG_CONFIG_HOME`) to load. | `src/lib/neovim_session.py:87-90` |
| [`ClipboardError`](#interface-ClipboardError) | class | ×1 | ×1 | The clipboard could not be read, Neovim shows the message. | `src/lib/neovim_session.py:122-123` |
| [`NeovimSession`](#interface-NeovimSession) | class | ×1 | ×5 | One `nvim` process in a PTY, editing temporary copies of documents. | `src/lib/neovim_session.py:196-535` |
| [`ForwardSearch`](#interface-ForwardSearch) | constant | ×0 | ×0 |  | `src/lib/neovim_session.py:68` |
| [`ReadClipboard`](#interface-ReadClipboard) | constant | ×0 | ×0 |  | `src/lib/neovim_session.py:66` |
| [`RunCell`](#interface-RunCell) | constant | ×0 | ×0 |  | `src/lib/neovim_session.py:67` |
| [`SaveDocument`](#interface-SaveDocument) | constant | ×0 | ×0 |  | `src/lib/neovim_session.py:61` |
| [`SelectLines`](#interface-SelectLines) | constant | ×0 | ×0 |  | `src/lib/neovim_session.py:64` |
| [`Selection`](#interface-Selection) | constant | ×0 | ×0 |  | `src/lib/neovim_session.py:63` |
| [`SwitchDocument`](#interface-SwitchDocument) | constant | ×0 | ×0 |  | `src/lib/neovim_session.py:65` |
| [`YankText`](#interface-YankText) | constant | ×0 | ×0 |  | `src/lib/neovim_session.py:62` |

<a id="interface-is_neovim_installed"></a>

**`is_neovim_installed`** · `src/lib/neovim_session.py:87-90` · function · ×2 files · ×2 uses

```python
def is_neovim_installed() -> bool
```

`nvim` on PATH and a config (under `XDG_CONFIG_HOME`) to load.

<a id="interface-ClipboardError"></a>

**`ClipboardError`** · `src/lib/neovim_session.py:122-123` · class · ×1 files · ×1 uses

```python
class ClipboardError(RuntimeError)
```

The clipboard could not be read, Neovim shows the message.

<a id="interface-NeovimSession"></a>

**`NeovimSession`** · `src/lib/neovim_session.py:196-535` · class · ×1 files · ×5 uses

```python
class NeovimSession
```

One `nvim` process in a PTY, editing temporary copies of documents.

Examples
--------
>>> session = NeovimSession.spawn("notes.md", "# Notes\\n", rows=40, cols=120)
>>> await session.connect(save, on_yank)  # `:w` calls `save(path, text, base)`, yanks call `on_yank(text)`
>>> await session.open_file("/notes/ideas.md", Path("/notes/ideas.md"))  # a second document, shown now
>>> while (output := await session.read_output()) is not None: ...
>>> await session.close()

<a id="interface-ForwardSearch"></a>

**`ForwardSearch`** · `src/lib/neovim_session.py:68` · constant · ×0 files · ×0 uses

```python
ForwardSearch
```

<a id="interface-ReadClipboard"></a>

**`ReadClipboard`** · `src/lib/neovim_session.py:66` · constant · ×0 files · ×0 uses

```python
ReadClipboard
```

<a id="interface-RunCell"></a>

**`RunCell`** · `src/lib/neovim_session.py:67` · constant · ×0 files · ×0 uses

```python
RunCell
```

<a id="interface-SaveDocument"></a>

**`SaveDocument`** · `src/lib/neovim_session.py:61` · constant · ×0 files · ×0 uses

```python
SaveDocument
```

<a id="interface-SelectLines"></a>

**`SelectLines`** · `src/lib/neovim_session.py:64` · constant · ×0 files · ×0 uses

```python
SelectLines
```

<a id="interface-Selection"></a>

**`Selection`** · `src/lib/neovim_session.py:63` · constant · ×0 files · ×0 uses

```python
Selection
```

<a id="interface-SwitchDocument"></a>

**`SwitchDocument`** · `src/lib/neovim_session.py:65` · constant · ×0 files · ×0 uses

```python
SwitchDocument
```

<a id="interface-YankText"></a>

**`YankText`** · `src/lib/neovim_session.py:62` · constant · ×0 files · ×0 uses

```python
YankText
```
