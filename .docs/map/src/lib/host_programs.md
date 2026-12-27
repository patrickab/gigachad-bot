# `src/lib/host_programs`

Runs the host programs the browser works with: terminal processes, Neovim, Jupyter and project plugins.

The app's terminal, editor, notebooks and plugins are real processes on the user's machine. Jupyter and plugins each have a service process of their own that owns the running servers, and the backend's workers reach it over a Unix socket.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                        | Description |
| ----------------------------------------------------------- | --- |
| [`__init__.py`](host_programs/__init__.py.md)               | ? |
| [`jupyter.py`](host_programs/jupyter.py.md)                 | Runs a private Jupyter Server with one kernel per notebook and limits what the browser may reach. |
| [`jupyter_service.py`](host_programs/jupyter_service.py.md) | Lets every backend worker use the one Jupyter service over its Unix socket. |
| [`neovim_rpc.py`](host_programs/neovim_rpc.py.md)           | Minimal client for talking to a running Neovim over its RPC socket, in both directions |
| [`neovim_session.py`](host_programs/neovim_session.py.md)   | Runs one Neovim in a terminal on private copies of documents and keeps them in step with the app. |
| [`neovim_setup.lua`](host_programs/neovim_setup.lua.md)     | Runs inside the embedded Neovim and ties its saves, yanks, clipboard and keys to the app, over the RPC channel of… |
| [`plugin_runner.py`](host_programs/plugin_runner.py.md)     | Runs one plugin's `server.py` in its project's Python, and checks a plugin folder from the command line. |
| [`plugin_service.py`](host_programs/plugin_service.py.md)   | The backend workers' way to the one `lib.host_programs.plugins.PluginHost`, which `backend.plugin_service` runs. |
| [`plugins.py`](host_programs/plugins.py.md)                 | Finds project plugins and runs each plugin's server as a process while it is in use. |
| [`pty_process.py`](host_programs/pty_process.py.md)         | A child process on a pseudo-terminal: bytes in and out, resizes, and a hangup on close. |
| [`pyproject.toml`](host_programs/pyproject.toml.md)         | ? |

## Imports from

- [`src/lib/foundation/`](foundation.md)
- [`src/lib/host_files/`](host_files.md)

## Imported by

- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PluginNotFound`](host_programs/plugins.py.md#interface-PluginNotFound) | class | ×3 | ×4 | No such plugin, or it has no page. | `src/lib/host_programs/plugins.py:56-57` |
| [`KernelRef`](host_programs/jupyter.py.md#interface-KernelRef) | class | ×2 | ×4 |  | `src/lib/host_programs/jupyter.py:150-152` |
| [`KernelSpecList`](host_programs/jupyter.py.md#interface-KernelSpecList) | class | ×2 | ×4 |  | `src/lib/host_programs/jupyter.py:145-147` |
| [`Plugin`](host_programs/plugins.py.md#interface-Plugin) | class | ×2 | ×4 |  | `src/lib/host_programs/plugins.py:65-72` |
| [`PluginFailed`](host_programs/plugins.py.md#interface-PluginFailed) | class | ×2 | ×3 | The plugin's own failure: its server does not start or ended, its page does not compile, its action raised. | `src/lib/host_programs/plugins.py:60-61` |
| [`is_neovim_installed`](host_programs/neovim_session.py.md#interface-is_neovim_installed) | function | ×2 | ×2 | `nvim` on PATH and a config (under `XDG_CONFIG_HOME`) to load. | `src/lib/host_programs/neovim_session.py:91-94` |
| [`ClipboardError`](host_programs/neovim_session.py.md#interface-ClipboardError) | class | ×1 | ×1 | The clipboard could not be read, Neovim shows the message. | `src/lib/host_programs/neovim_session.py:126-127` |
| [`NeovimSession`](host_programs/neovim_session.py.md#interface-NeovimSession) | class | ×1 | ×6 | One `nvim` process in a PTY, editing temporary copies of documents. | `src/lib/host_programs/neovim_session.py:200-586` |
| [`PluginHost`](host_programs/plugins.py.md#interface-PluginHost) | class | ×1 | ×1 | Starts, watches and stops the servers of the plugins in use. Lives on the event loop. | `src/lib/host_programs/plugins.py:326-454` |
| [`PtyProcess`](host_programs/pty_process.py.md#interface-PtyProcess) | class | ×1 | ×3 | One process in its own session on a PTY. | `src/lib/host_programs/pty_process.py:58-201` |
| [`RemoteJupyterHost`](host_programs/jupyter_service.py.md#interface-RemoteJupyterHost) | class | ×1 | ×6 | `JupyterHost` in the Jupyter service, safe to call from any thread. | `src/lib/host_programs/jupyter_service.py:63-162` |
| [`RemotePluginHost`](host_programs/plugin_service.py.md#interface-RemotePluginHost) | class | ×1 | ×1 | `PluginHost` in the plugin service. Lives on the event loop. | `src/lib/host_programs/plugin_service.py:37-93` |

**`PluginNotFound`** · `src/lib/host_programs/plugins.py:56-57` · class · ×3 files · ×4 uses

```python
class PluginNotFound(LookupError)
```

No such plugin, or it has no page.

**`KernelRef`** · `src/lib/host_programs/jupyter.py:150-152` · class · ×2 files · ×4 uses

```python
class KernelRef(BaseModel)
```

**`KernelSpecList`** · `src/lib/host_programs/jupyter.py:145-147` · class · ×2 files · ×4 uses

```python
class KernelSpecList(BaseModel)
```

**`Plugin`** · `src/lib/host_programs/plugins.py:65-72` · class · ×2 files · ×4 uses

```python
class Plugin
```

**`PluginFailed`** · `src/lib/host_programs/plugins.py:60-61` · class · ×2 files · ×3 uses

```python
class PluginFailed(Exception)
```

The plugin's own failure: its server does not start or ended, its page does not compile, its action raised.

**`is_neovim_installed`** · `src/lib/host_programs/neovim_session.py:91-94` · function · ×2 files · ×2 uses

```python
def is_neovim_installed() -> bool
```

`nvim` on PATH and a config (under `XDG_CONFIG_HOME`) to load.

**`ClipboardError`** · `src/lib/host_programs/neovim_session.py:126-127` · class · ×1 files · ×1 uses

```python
class ClipboardError(RuntimeError)
```

The clipboard could not be read, Neovim shows the message.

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

**`PluginHost`** · `src/lib/host_programs/plugins.py:326-454` · class · ×1 files · ×1 uses

```python
class PluginHost
```

Starts, watches and stops the servers of the plugins in use. Lives on the event loop.

**`PtyProcess`** · `src/lib/host_programs/pty_process.py:58-201` · class · ×1 files · ×3 uses

```python
class PtyProcess
```

One process in its own session on a PTY.

Examples
--------
>>> shell = PtyProcess.spawn(["bash", "-l"], cwd=Path.home(), rows=40, cols=120)
>>> shell.write_input(b"ls\\r")
>>> while (output := await shell.read_output()) is not None: ...
>>> await shell.close()

**`RemoteJupyterHost`** · `src/lib/host_programs/jupyter_service.py:63-162` · class · ×1 files · ×6 uses

```python
class RemoteJupyterHost
```

`JupyterHost` in the Jupyter service, safe to call from any thread.

**`RemotePluginHost`** · `src/lib/host_programs/plugin_service.py:37-93` · class · ×1 files · ×1 uses

```python
class RemotePluginHost
```

`PluginHost` in the plugin service. Lives on the event loop.
