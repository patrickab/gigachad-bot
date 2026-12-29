# `src/lib/host_programs/plugins.py`

Finds project plugins and runs each plugin's server as a process while it is in use.

Consumes:
- Plugin folders under `GIGACHAD_PLUGINS_DIR` and plugin_runner

Provides:
- Listing, page compilation, action calls and change or reload notices to open pages
- An entered page subscription already watches the plugin's files

Facts:
- An exception from one page listener is logged and the other pages still hear the notice

## Directory

- [`src/lib/host_programs/`](../host_programs.md)

## Imports

- [`src/lib/foundation/process_owner.py`](../foundation/process_owner.py.md)
- [`src/lib/host_files/file_watch.py`](../host_files/file_watch.py.md)
- [`src/lib/host_files/project_folder.py`](../host_files/project_folder.py.md)
- [`src/lib/host_programs/plugin_runner.py`](plugin_runner.py.md)

## Imported by

- [`src/backend/plugin_service.py`](../../backend/plugin_service.py.md)
- [`src/backend/routes/plugins.py`](../../backend/routes/plugins.py.md)
- [`src/backend/routes/projects.py`](../../backend/routes/projects.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/host_programs/plugin_service.py`](plugin_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PluginNotFound`](#interface-PluginNotFound) | class | ×4 | ×5 | No such plugin, or it has no page. | `src/lib/host_programs/plugins.py:48-49` |
| [`Plugin`](#interface-Plugin) | class | ×3 | ×9 |  | `src/lib/host_programs/plugins.py:57-64` |
| [`PluginFailed`](#interface-PluginFailed) | class | ×3 | ×4 | The plugin's own code or page failed. | `src/lib/host_programs/plugins.py:52-53` |
| [`PluginHost`](#interface-PluginHost) | class | ×2 | ×2 | Runs the servers of the plugins in use. Lives on the event loop. | `src/lib/host_programs/plugins.py:312-446` |
| [`Listener`](#interface-Listener) | unknown | ×1 | ×1 |  | `src/lib/host_programs/plugins.py` |
| [`PluginPage`](#interface-PluginPage) | class | ×1 | ×2 |  | `src/lib/host_programs/plugins.py:68-71` |
| [`HTML_PAGE_FILE`](#interface-HTML_PAGE_FILE) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:42` |
| [`IDLE_SECONDS`](#interface-IDLE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:36` |
| [`MAX_LINE_BYTES`](#interface-MAX_LINE_BYTES) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:40` |
| [`START_TIMEOUT_SECONDS`](#interface-START_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:37` |
| [`STDERR_LINES`](#interface-STDERR_LINES) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:41` |
| [`STOP_TIMEOUT_SECONDS`](#interface-STOP_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:38` |
| [`all_plugins`](#interface-all_plugins) | function | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:104-107` |
| [`get_plugin`](#interface-get_plugin) | function | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:110-114` |
| [`glob_matches`](#interface-glob_matches) | function | ×0 | ×0 | Whether the relative *path* matches *pattern*, where `**` stands for any number of folders. | `src/lib/host_programs/plugins.py:141-151` |
| [`host`](#interface-host) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:455` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:34` |
| [`move_project`](#interface-move_project) | function | ×0 | ×0 | Move a renamed project's plugins, unless the new name already has a plugins folder. | `src/lib/host_programs/plugins.py:130-138` |
| [`plugins_root`](#interface-plugins_root) | function | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:74-76` |
| [`project_plugins`](#interface-project_plugins) | function | ×0 | ×0 | The plugins of *project*, sorted by title. Runs no plugin code. | `src/lib/host_programs/plugins.py:95-101` |
| [`projects_of_folder`](#interface-projects_of_folder) | function | ×0 | ×0 | Slugs of the projects among `(slug, project state)` that belong to *folder*. | `src/lib/host_programs/plugins.py:449-452` |
| [`read_page`](#interface-read_page) | function | ×0 | ×0 | The plugin's page, a React one compiled. Blocks on the compiler. | `src/lib/host_programs/plugins.py:117-127` |

<a id="interface-PluginNotFound"></a>

**`PluginNotFound`** · `src/lib/host_programs/plugins.py:48-49` · class · ×4 files · ×5 uses

```python
class PluginNotFound(LookupError)
```

No such plugin, or it has no page.

<a id="interface-Plugin"></a>

**`Plugin`** · `src/lib/host_programs/plugins.py:57-64` · class · ×3 files · ×9 uses

```python
class Plugin
```

<a id="interface-PluginFailed"></a>

**`PluginFailed`** · `src/lib/host_programs/plugins.py:52-53` · class · ×3 files · ×4 uses

```python
class PluginFailed(Exception)
```

The plugin's own code or page failed.

<a id="interface-PluginHost"></a>

**`PluginHost`** · `src/lib/host_programs/plugins.py:312-446` · class · ×2 files · ×2 uses

```python
class PluginHost
```

Runs the servers of the plugins in use. Lives on the event loop.

A server starts on demand, restarts once a `.py` of its plugin changed and stops `IDLE_SECONDS` after its last use.

<a id="interface-Listener"></a>

**`Listener`** · `src/lib/host_programs/plugins.py` · unknown · ×1 files · ×1 uses

<a id="interface-PluginPage"></a>

**`PluginPage`** · `src/lib/host_programs/plugins.py:68-71` · class · ×1 files · ×2 uses

```python
class PluginPage
```

<a id="interface-HTML_PAGE_FILE"></a>

**`HTML_PAGE_FILE`** · `src/lib/host_programs/plugins.py:42` · constant · ×0 files · ×0 uses

```python
HTML_PAGE_FILE
```

<a id="interface-IDLE_SECONDS"></a>

**`IDLE_SECONDS`** · `src/lib/host_programs/plugins.py:36` · constant · ×0 files · ×0 uses

```python
IDLE_SECONDS
```

<a id="interface-MAX_LINE_BYTES"></a>

**`MAX_LINE_BYTES`** · `src/lib/host_programs/plugins.py:40` · constant · ×0 files · ×0 uses

```python
MAX_LINE_BYTES
```

<a id="interface-START_TIMEOUT_SECONDS"></a>

**`START_TIMEOUT_SECONDS`** · `src/lib/host_programs/plugins.py:37` · constant · ×0 files · ×0 uses

```python
START_TIMEOUT_SECONDS
```

<a id="interface-STDERR_LINES"></a>

**`STDERR_LINES`** · `src/lib/host_programs/plugins.py:41` · constant · ×0 files · ×0 uses

```python
STDERR_LINES
```

<a id="interface-STOP_TIMEOUT_SECONDS"></a>

**`STOP_TIMEOUT_SECONDS`** · `src/lib/host_programs/plugins.py:38` · constant · ×0 files · ×0 uses

```python
STOP_TIMEOUT_SECONDS
```

<a id="interface-all_plugins"></a>

**`all_plugins`** · `src/lib/host_programs/plugins.py:104-107` · function · ×0 files · ×0 uses

```python
def all_plugins() -> dict[str, list[Plugin]]
```

<a id="interface-get_plugin"></a>

**`get_plugin`** · `src/lib/host_programs/plugins.py:110-114` · function · ×0 files · ×0 uses

```python
def get_plugin(project: str, name: str) -> Plugin
```

<a id="interface-glob_matches"></a>

**`glob_matches`** · `src/lib/host_programs/plugins.py:141-151` · function · ×0 files · ×0 uses

```python
def glob_matches(path: Path, pattern: str) -> bool
```

Whether the relative *path* matches *pattern*, where `**` stands for any number of folders.

<a id="interface-host"></a>

**`host`** · `src/lib/host_programs/plugins.py:455` · constant · ×0 files · ×0 uses

```python
host
```

<a id="interface-log"></a>

**`log`** · `src/lib/host_programs/plugins.py:34` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-move_project"></a>

**`move_project`** · `src/lib/host_programs/plugins.py:130-138` · function · ×0 files · ×0 uses

```python
def move_project(old: str, new: str) -> None
```

Move a renamed project's plugins, unless the new name already has a plugins folder.

<a id="interface-plugins_root"></a>

**`plugins_root`** · `src/lib/host_programs/plugins.py:74-76` · function · ×0 files · ×0 uses

```python
def plugins_root() -> Path
```

<a id="interface-project_plugins"></a>

**`project_plugins`** · `src/lib/host_programs/plugins.py:95-101` · function · ×0 files · ×0 uses

```python
def project_plugins(project: str) -> list[Plugin]
```

The plugins of *project*, sorted by title. Runs no plugin code.

<a id="interface-projects_of_folder"></a>

**`projects_of_folder`** · `src/lib/host_programs/plugins.py:449-452` · function · ×0 files · ×0 uses

```python
def projects_of_folder(states: Iterable[tuple[str, dict[str, Any]]], folder: Path) -> list[str]
```

Slugs of the projects among `(slug, project state)` that belong to *folder*.

<a id="interface-read_page"></a>

**`read_page`** · `src/lib/host_programs/plugins.py:117-127` · function · ×0 files · ×0 uses

```python
def read_page(plugin: Plugin) -> PluginPage
```

The plugin's page, a React one compiled. Blocks on the compiler.
