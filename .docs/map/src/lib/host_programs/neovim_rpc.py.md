# `src/lib/host_programs/neovim_rpc.py`

Minimal client for talking to a running Neovim over its RPC socket, in both directions

The embedded Neovim editor needs a channel beside its terminal: the backend sends it commands, and Neovim asks the backend to save, reload or paste. This file is that channel, a small msgpack-RPC client. It also loads the Lua setup script that the editor session runs inside Neovim.

Consumes:
- An already open stream pair to Neovim's `--listen` socket; connecting is the caller's job
- `neovim_setup.lua` beside this file, read once at import: a missing file fails the import, and an edit needs a backend restart

Provides:
- Requests to Neovim that resolve with its result or raise `NeovimRpcError` with Neovim's message
- Requests coming from Neovim are answered in tasks of their own, so a slow one (a paste waiting for the browser) blocks no other message
- An exception in the caller's request handler becomes the error answer Neovim sees

Invariants:
- The caller's notification handler must be quick and must not raise: it runs inside the read loop, and an exception there ends the loop and fails every pending request

State:
- Pending requests by message id and running answers, in memory per connection

Facts:
- `request` has no timeout of its own, and one sent after the connection closed never resolves because only the ending read loop fails pending futures: callers wrap it in a timeout
- Text that is not valid UTF-8 is decoded with replacement characters

## Directory

- [`src/lib/host_programs/`](../host_programs.md)

## Imported by

- [`src/lib/host_programs/neovim_session.py`](neovim_session.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NeovimRpc`](#interface-NeovimRpc) | class | ×1 | ×2 | Msgpack-RPC client over Neovim's `--listen` socket that also serves Neovim's requests and notifications. | `src/lib/host_programs/neovim_rpc.py:24-98` |
| [`NeovimRpcError`](#interface-NeovimRpcError) | class | ×1 | ×1 | Neovim answered a request with an error. | `src/lib/host_programs/neovim_rpc.py:20-21` |
| [`SETUP_LUA`](#interface-SETUP_LUA) | constant | ×1 | ×1 |  | `src/lib/host_programs/neovim_rpc.py:17` |

<a id="interface-NeovimRpc"></a>

**`NeovimRpc`** · `src/lib/host_programs/neovim_rpc.py:24-98` · class · ×1 files · ×2 uses

```python
class NeovimRpc
```

Msgpack-RPC client over Neovim's `--listen` socket that also serves Neovim's requests and notifications.

<a id="interface-NeovimRpcError"></a>

**`NeovimRpcError`** · `src/lib/host_programs/neovim_rpc.py:20-21` · class · ×1 files · ×1 uses

```python
class NeovimRpcError(RuntimeError)
```

Neovim answered a request with an error.

<a id="interface-SETUP_LUA"></a>

**`SETUP_LUA`** · `src/lib/host_programs/neovim_rpc.py:17` · constant · ×1 files · ×1 uses

```python
SETUP_LUA
```
