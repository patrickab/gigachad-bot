# `src/lib/host_programs`

Runs the host programs the browser works with: terminal processes, Neovim, Jupyter and project plugins.

The app's terminal, editor, notebooks and plugins are real processes on the user's machine. Jupyter and plugins each have a service process of their own that owns the running servers, and the backend's workers reach it over a Unix socket.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                        | Description |
| ----------------------------------------------------------- | --- |
| [`__init__.py`](host_programs/__init__.py.md)               | Empty marker that makes this folder the Python package of the host programs the app works with. |
| [`jupyter.py`](host_programs/jupyter.py.md)                 | Runs a private Jupyter Server with one kernel per notebook and limits what the browser may reach on it. |
| [`jupyter_service.py`](host_programs/jupyter_service.py.md) | Lets every backend worker use the one shared Jupyter service over its Unix socket. |
| [`neovim_rpc.py`](host_programs/neovim_rpc.py.md)           | Minimal client for talking to a running Neovim over its RPC socket, in both directions |
| [`neovim_session.py`](host_programs/neovim_session.py.md)   | Runs one Neovim in a terminal on private copies of documents and keeps them in step with the app. |
| [`neovim_setup.lua`](host_programs/neovim_setup.lua.md)     | Wires the embedded Neovim's saves, yanks, clipboard and keys to the app over an RPC channel. |
| [`plugin_runner.py`](host_programs/plugin_runner.py.md)     | Runs one plugin's server code in its project's Python, and checks a plugin folder from the command line. |
| [`plugin_service.py`](host_programs/plugin_service.py.md)   | Gives each backend worker access to the plugin host all workers share, over the plugin service's Unix socket. |
| [`plugins.py`](host_programs/plugins.py.md)                 | Finds project plugins and runs each plugin's server as a process while it is in use. |
| [`pty_process.py`](host_programs/pty_process.py.md)         | Runs a child process on a pseudo-terminal for the app's terminals and embedded Neovim. |
| [`pyproject.toml`](host_programs/pyproject.toml.md)         | Manifest of the host-programs package: declares the libraries its modules need in the Python workspace. |

## Entry points

- [`src/lib/host_programs/plugin_runner.py`](host_programs/plugin_runner.py.md) — Command line for checking a gigachad plugin folder and calling its actions

## Imports from

- [`src/lib/foundation/`](foundation.md)
- [`src/lib/host_files/`](host_files.md)

## Imported by

- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PluginNotFound`](host_programs/plugins.py.md#interface-PluginNotFound) | class | ×3 | ×4 | No such plugin, or it has no page. | `src/lib/host_programs/plugins.py:48-49` |
| [`KernelRef`](host_programs/jupyter.py.md#interface-KernelRef) | class | ×2 | ×4 |  | `src/lib/host_programs/jupyter.py:127-129` |
| [`KernelSpecList`](host_programs/jupyter.py.md#interface-KernelSpecList) | class | ×2 | ×4 |  | `src/lib/host_programs/jupyter.py:122-124` |
| [`Plugin`](host_programs/plugins.py.md#interface-Plugin) | class | ×2 | ×4 |  | `src/lib/host_programs/plugins.py:57-64` |
| [`PluginFailed`](host_programs/plugins.py.md#interface-PluginFailed) | class | ×2 | ×3 | The plugin's own code or page failed. | `src/lib/host_programs/plugins.py:52-53` |
| [`is_neovim_installed`](host_programs/neovim_session.py.md#interface-is_neovim_installed) | function | ×2 | ×2 | Whether `nvim` is on PATH and the user has a config for it. | `src/lib/host_programs/neovim_session.py:46-49` |
| [`ClipboardError`](host_programs/neovim_session.py.md#interface-ClipboardError) | class | ×1 | ×1 | The clipboard could not be read, Neovim shows the message. | `src/lib/host_programs/neovim_session.py:78-79` |
| [`JupyterHost`](host_programs/jupyter.py.md#interface-JupyterHost) | class | ×1 | ×1 | The Jupyter Server and the kernels of the notebooks, safe to call from any thread. | `src/lib/host_programs/jupyter.py:261-616` |
| [`NeovimSession`](host_programs/neovim_session.py.md#interface-NeovimSession) | class | ×1 | ×6 | One `nvim` process editing temporary copies of documents, each identified by its app path. | `src/lib/host_programs/neovim_session.py:149-496` |
| [`PluginHost`](host_programs/plugins.py.md#interface-PluginHost) | class | ×1 | ×1 | Runs the servers of the plugins in use. Lives on the event loop. | `src/lib/host_programs/plugins.py:312-446` |
| [`PluginPage`](host_programs/plugins.py.md#interface-PluginPage) | class | ×1 | ×2 |  | `src/lib/host_programs/plugins.py:68-71` |
| [`PtyProcess`](host_programs/pty_process.py.md#interface-PtyProcess) | class | ×1 | ×3 | One process in its own session on a PTY; a program whose output is not read gets blocked. | `src/lib/host_programs/pty_process.py:50-197` |
| [`RemoteJupyterHost`](host_programs/jupyter_service.py.md#interface-RemoteJupyterHost) | class | ×1 | ×1 | `JupyterHost` in the Jupyter service, safe to call from any thread. | `src/lib/host_programs/jupyter_service.py:56-157` |
| [`RemotePluginHost`](host_programs/plugin_service.py.md#interface-RemotePluginHost) | class | ×1 | ×1 | `PluginHost` in the plugin service; `UpstreamUnavailable` when it does not answer. Lives on the event loop. | `src/lib/host_programs/plugin_service.py:29-85` |

**`PluginNotFound`** · `src/lib/host_programs/plugins.py:48-49` · class · ×3 files · ×4 uses

```python
class PluginNotFound(LookupError)
```

No such plugin, or it has no page.

**`KernelRef`** · `src/lib/host_programs/jupyter.py:127-129` · class · ×2 files · ×4 uses

```python
class KernelRef(BaseModel)
```

**`KernelSpecList`** · `src/lib/host_programs/jupyter.py:122-124` · class · ×2 files · ×4 uses

```python
class KernelSpecList(BaseModel)
```

**`Plugin`** · `src/lib/host_programs/plugins.py:57-64` · class · ×2 files · ×4 uses

```python
class Plugin
```

**`PluginFailed`** · `src/lib/host_programs/plugins.py:52-53` · class · ×2 files · ×3 uses

```python
class PluginFailed(Exception)
```

The plugin's own code or page failed.

**`is_neovim_installed`** · `src/lib/host_programs/neovim_session.py:46-49` · function · ×2 files · ×2 uses

```python
def is_neovim_installed() -> bool
```

Whether `nvim` is on PATH and the user has a config for it.

**`ClipboardError`** · `src/lib/host_programs/neovim_session.py:78-79` · class · ×1 files · ×1 uses

```python
class ClipboardError(RuntimeError)
```

The clipboard could not be read, Neovim shows the message.

**`JupyterHost`** · `src/lib/host_programs/jupyter.py:261-616` · class · ×1 files · ×1 uses

```python
class JupyterHost
```

The Jupyter Server and the kernels of the notebooks, safe to call from any thread.

**`NeovimSession`** · `src/lib/host_programs/neovim_session.py:149-496` · class · ×1 files · ×6 uses

```python
class NeovimSession
```

One `nvim` process editing temporary copies of documents, each identified by its app path.

**`PluginHost`** · `src/lib/host_programs/plugins.py:312-446` · class · ×1 files · ×1 uses

```python
class PluginHost
```

Runs the servers of the plugins in use. Lives on the event loop.

A server starts on demand, restarts once a `.py` of its plugin changed and stops `IDLE_SECONDS` after its last use.

**`PluginPage`** · `src/lib/host_programs/plugins.py:68-71` · class · ×1 files · ×2 uses

```python
class PluginPage
```

**`PtyProcess`** · `src/lib/host_programs/pty_process.py:50-197` · class · ×1 files · ×3 uses

```python
class PtyProcess
```

One process in its own session on a PTY; a program whose output is not read gets blocked.

**`RemoteJupyterHost`** · `src/lib/host_programs/jupyter_service.py:56-157` · class · ×1 files · ×1 uses

```python
class RemoteJupyterHost
```

`JupyterHost` in the Jupyter service, safe to call from any thread.

`move_kernel` and `shutdown_kernels_under` only log a warning when the service does not answer.

**`RemotePluginHost`** · `src/lib/host_programs/plugin_service.py:29-85` · class · ×1 files · ×1 uses

```python
class RemotePluginHost
```

`PluginHost` in the plugin service; `UpstreamUnavailable` when it does not answer. Lives on the event loop.
