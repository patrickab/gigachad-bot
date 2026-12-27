# `src/lib/host_programs/neovim_session.py`

Runs one Neovim in a terminal on private copies of documents and keeps them in step with the app.

Consumes:
- `nvim` and the user's config, the Lua setup over msgpack-RPC, a PTY

Provides:
- Open, save, outside edits merged in, rename, insert, selection, clipboard and notebook cell runs

Invariants:
- `:w` never writes the private copy; the caller's `save` persists the text

Facts:
- A file already at a renamed notebook's virtual name makes Neovim refuse a plain `:w` (E13)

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
| [`is_neovim_installed`](#interface-is_neovim_installed) | function | ×2 | ×2 | `nvim` on PATH and a config (under `XDG_CONFIG_HOME`) to load. | `src/lib/host_programs/neovim_session.py:91-94` |
| [`ClipboardError`](#interface-ClipboardError) | class | ×1 | ×1 | The clipboard could not be read, Neovim shows the message. | `src/lib/host_programs/neovim_session.py:126-127` |
| [`NeovimSession`](#interface-NeovimSession) | class | ×1 | ×6 | One `nvim` process in a PTY, editing temporary copies of documents. | `src/lib/host_programs/neovim_session.py:200-586` |
| [`ForwardSearch`](#interface-ForwardSearch) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:71` |
| [`ReadClipboard`](#interface-ReadClipboard) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:69` |
| [`RunCell`](#interface-RunCell) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:70` |
| [`SaveDocument`](#interface-SaveDocument) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:64` |
| [`SelectLines`](#interface-SelectLines) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:67` |
| [`Selection`](#interface-Selection) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:66` |
| [`SwitchDocument`](#interface-SwitchDocument) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:68` |
| [`UnsavedText`](#interface-UnsavedText) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:72` |
| [`YankText`](#interface-YankText) | constant | ×0 | ×0 |  | `src/lib/host_programs/neovim_session.py:65` |

<a id="interface-is_neovim_installed"></a>

**`is_neovim_installed`** · `src/lib/host_programs/neovim_session.py:91-94` · function · ×2 files · ×2 uses

```python
def is_neovim_installed() -> bool
```

`nvim` on PATH and a config (under `XDG_CONFIG_HOME`) to load.

<a id="interface-ClipboardError"></a>

**`ClipboardError`** · `src/lib/host_programs/neovim_session.py:126-127` · class · ×1 files · ×1 uses

```python
class ClipboardError(RuntimeError)
```

The clipboard could not be read, Neovim shows the message.

<a id="interface-NeovimSession"></a>

**`NeovimSession`** · `src/lib/host_programs/neovim_session.py:200-586` · class · ×1 files · ×6 uses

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

**`ForwardSearch`** · `src/lib/host_programs/neovim_session.py:71` · constant · ×0 files · ×0 uses

```python
ForwardSearch
```

<a id="interface-ReadClipboard"></a>

**`ReadClipboard`** · `src/lib/host_programs/neovim_session.py:69` · constant · ×0 files · ×0 uses

```python
ReadClipboard
```

<a id="interface-RunCell"></a>

**`RunCell`** · `src/lib/host_programs/neovim_session.py:70` · constant · ×0 files · ×0 uses

```python
RunCell
```

<a id="interface-SaveDocument"></a>

**`SaveDocument`** · `src/lib/host_programs/neovim_session.py:64` · constant · ×0 files · ×0 uses

```python
SaveDocument
```

<a id="interface-SelectLines"></a>

**`SelectLines`** · `src/lib/host_programs/neovim_session.py:67` · constant · ×0 files · ×0 uses

```python
SelectLines
```

<a id="interface-Selection"></a>

**`Selection`** · `src/lib/host_programs/neovim_session.py:66` · constant · ×0 files · ×0 uses

```python
Selection
```

<a id="interface-SwitchDocument"></a>

**`SwitchDocument`** · `src/lib/host_programs/neovim_session.py:68` · constant · ×0 files · ×0 uses

```python
SwitchDocument
```

<a id="interface-UnsavedText"></a>

**`UnsavedText`** · `src/lib/host_programs/neovim_session.py:72` · constant · ×0 files · ×0 uses

```python
UnsavedText
```

<a id="interface-YankText"></a>

**`YankText`** · `src/lib/host_programs/neovim_session.py:65` · constant · ×0 files · ×0 uses

```python
YankText
```
