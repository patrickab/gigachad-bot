# `src/lib/neovim_rpc.py`

Msgpack-RPC with a running Neovim, plus the Lua that bridges its `:w`, yanks and selections back to the caller.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/lib/neovim_session.py`](neovim_session.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NeovimRpc`](#interface-NeovimRpc) | class | ×1 | ×2 | Minimal msgpack-RPC client over Neovim's `--listen` socket. | `src/lib/neovim_rpc.py:64-139` |
| [`NeovimRpcError`](#interface-NeovimRpcError) | class | ×1 | ×1 | Neovim answered a request with an error. | `src/lib/neovim_rpc.py:60-61` |
| [`SETUP_LUA`](#interface-SETUP_LUA) | constant | ×1 | ×1 |  | `src/lib/neovim_rpc.py:57` |

<a id="interface-NeovimRpc"></a>

**`NeovimRpc`** · `src/lib/neovim_rpc.py:64-139` · class · ×1 files · ×2 uses

```python
class NeovimRpc
```

Minimal msgpack-RPC client over Neovim's `--listen` socket.

<a id="interface-NeovimRpcError"></a>

**`NeovimRpcError`** · `src/lib/neovim_rpc.py:60-61` · class · ×1 files · ×1 uses

```python
class NeovimRpcError(RuntimeError)
```

Neovim answered a request with an error.

<a id="interface-SETUP_LUA"></a>

**`SETUP_LUA`** · `src/lib/neovim_rpc.py:57` · constant · ×1 files · ×1 uses

```python
SETUP_LUA
```
