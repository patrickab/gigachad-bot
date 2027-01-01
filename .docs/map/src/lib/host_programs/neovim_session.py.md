# `src/lib/host_programs/neovim_session.py`

Runs one Neovim in a terminal on private copies of documents and keeps them in step with the app.

It gives users their own Neovim as an editor for app documents without letting it write the real files. Each save is handed to the caller, merged with changes made elsewhere in the meantime, and changes from elsewhere are merged into the open buffer.

Consumes:
- `nvim` with the user's config, driven over its RPC socket in a PTY
- The Lua setup chunk, which defines the editor-side functions it calls and sends the requests and events it answers
- Three-way text merging and LaTeX frame and image placeholder insertion

Provides:
- Opening, switching and renaming several documents in one Neovim, keeping cursor and unsaved edits
- `:w` stored through the caller's `save` callback, merged with the file on disk; a failed merge writes nothing
- Outside changes and edits merged into the buffer, where a line both changed takes the incoming one
- Callbacks for yank, selection, clipboard paste, notebook cell runs, forward search and unsaved Markdown text
- Insertion of lines, beamer frames and images, passage highlighting and light or dark background

Invariants:
- The private copy stands in for the real file: what is persisted is what the caller's `save` stores
- A save and a change from elsewhere of one document must not interleave: each holds the document's lock

State:
- Per document the `base` text that Neovim and the stored file last agreed on
- Private copies, the RPC socket and the baseline lie in a temp folder removed on close, which discards unsaved edits

Facts:
- Buffer updates are conditional on Neovim's change tick and retried, so keystrokes in between can make them fail with an error
- A notebook's text has a virtual file name only: nothing is read, written or deleted there
- Calls made before the Lua setup finished wait for it

## Directory

- [`src/lib/host_programs/`](../host_programs.md)

## Imports

- [`src/lib/foundation/process_owner.py`](../foundation/process_owner.py.md)
- [`src/lib/foundation/text_merge.py`](../foundation/text_merge.py.md)
- [`src/lib/host_files/tex_source.py`](../host_files/tex_source.py.md)
- [`src/lib/host_programs/neovim_rpc.py`](neovim_rpc.py.md)
- [`src/lib/host_programs/pty_process.py`](pty_process.py.md)

## Imported by

- [`src/backend/routes/config.py`](../../backend/routes/config.py.md)
- [`src/backend/routes/neovim.py`](../../backend/routes/neovim.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`is_neovim_installed`](#interface-is_neovim_installed) | function | ×2 | ×2 | Whether `nvim` is on PATH and the user has a config for it. | `src/lib/host_programs/neovim_session.py:46-49` |
| [`ClipboardError`](#interface-ClipboardError) | class | ×1 | ×1 | The clipboard could not be read, Neovim shows the message. | `src/lib/host_programs/neovim_session.py:78-79` |
| [`NeovimSession`](#interface-NeovimSession) | class | ×1 | ×6 | One `nvim` process editing temporary copies of documents, each identified by its app path. | `src/lib/host_programs/neovim_session.py:149-496` |
| [`ForwardSearch`](#interface-ForwardSearch) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:28` |
| [`ReadClipboard`](#interface-ReadClipboard) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:26` |
| [`RunCell`](#interface-RunCell) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:27` |
| [`SaveDocument`](#interface-SaveDocument) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:21` |
| [`SelectLines`](#interface-SelectLines) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:24` |
| [`Selection`](#interface-Selection) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:23` |
| [`SwitchDocument`](#interface-SwitchDocument) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:25` |
| [`UnsavedText`](#interface-UnsavedText) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:29` |
| [`YankText`](#interface-YankText) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:22` |

<a id="interface-is_neovim_installed"></a>

**`is_neovim_installed`** · `src/lib/host_programs/neovim_session.py:46-49` · function · ×2 files · ×2 uses

```python
def is_neovim_installed() -> bool
```

Whether `nvim` is on PATH and the user has a config for it.

<a id="interface-ClipboardError"></a>

**`ClipboardError`** · `src/lib/host_programs/neovim_session.py:78-79` · class · ×1 files · ×1 uses

```python
class ClipboardError(RuntimeError)
```

The clipboard could not be read, Neovim shows the message.

<a id="interface-NeovimSession"></a>

**`NeovimSession`** · `src/lib/host_programs/neovim_session.py:149-496` · class · ×1 files · ×6 uses

```python
class NeovimSession
```

One `nvim` process editing temporary copies of documents, each identified by its app path.

<a id="interface-ForwardSearch"></a>

**`ForwardSearch`** · `src/lib/host_programs/neovim_session.py:28` · constant · ×0 files · ×0 uses

```python
ForwardSearch
```

<a id="interface-ReadClipboard"></a>

**`ReadClipboard`** · `src/lib/host_programs/neovim_session.py:26` · constant · ×0 files · ×0 uses

```python
ReadClipboard
```

<a id="interface-RunCell"></a>

**`RunCell`** · `src/lib/host_programs/neovim_session.py:27` · constant · ×0 files · ×0 uses

```python
RunCell
```

<a id="interface-SaveDocument"></a>

**`SaveDocument`** · `src/lib/host_programs/neovim_session.py:21` · constant · ×0 files · ×0 uses

```python
SaveDocument
```

<a id="interface-SelectLines"></a>

**`SelectLines`** · `src/lib/host_programs/neovim_session.py:24` · constant · ×0 files · ×0 uses

```python
SelectLines
```

<a id="interface-Selection"></a>

**`Selection`** · `src/lib/host_programs/neovim_session.py:23` · constant · ×0 files · ×0 uses

```python
Selection
```

<a id="interface-SwitchDocument"></a>

**`SwitchDocument`** · `src/lib/host_programs/neovim_session.py:25` · constant · ×0 files · ×0 uses

```python
SwitchDocument
```

<a id="interface-UnsavedText"></a>

**`UnsavedText`** · `src/lib/host_programs/neovim_session.py:29` · constant · ×0 files · ×0 uses

```python
UnsavedText
```

<a id="interface-YankText"></a>

**`YankText`** · `src/lib/host_programs/neovim_session.py:22` · constant · ×0 files · ×0 uses

```python
YankText
```
