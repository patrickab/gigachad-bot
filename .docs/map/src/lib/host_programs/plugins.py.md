# `src/lib/host_programs/plugins.py`

Finds project plugins and runs each plugin's server as a process while it is in use.

Consumes:
- Plugin folders under `GIGACHAD_PLUGINS_DIR` and plugin_runner

Provides:
- Listing, page compilation, action calls and change or reload notices to open pages

Facts:
- Any exception from a page listener is swallowed so one closed page does not silence the others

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
| [`PluginNotFound`](#interface-PluginNotFound) | class | ×4 | ×5 | No such plugin, or it has no page. | `src/lib/host_programs/plugins.py:56-57` |
| [`Plugin`](#interface-Plugin) | class | ×3 | ×9 |  | `src/lib/host_programs/plugins.py:65-72` |
| [`PluginFailed`](#interface-PluginFailed) | class | ×3 | ×4 | The plugin's own failure: its server does not start or ended, its page does not compile, its action raised. | `src/lib/host_programs/plugins.py:60-61` |
| [`PluginHost`](#interface-PluginHost) | class | ×2 | ×2 | Starts, watches and stops the servers of the plugins in use. Lives on the event loop. | `src/lib/host_programs/plugins.py:326-454` |
| [`Listener`](#interface-Listener) | unknown | ×1 | ×1 |  | `src/lib/host_programs/plugins.py` |
| [`HTML_PAGE_FILE`](#interface-HTML_PAGE_FILE) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:50` |
| [`IDLE_SECONDS`](#interface-IDLE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:44` |
| [`MAX_LINE_BYTES`](#interface-MAX_LINE_BYTES) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:48` |
| [`Page`](#interface-Page) | class | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:76-79` |
| [`START_TIMEOUT_SECONDS`](#interface-START_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:45` |
| [`STDERR_LINES`](#interface-STDERR_LINES) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:49` |
| [`STOP_TIMEOUT_SECONDS`](#interface-STOP_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:46` |
| [`all_plugins`](#interface-all_plugins) | function | ×0 | ×0 | The plugins of every project that has one, by project slug. | `src/lib/host_programs/plugins.py:112-116` |
| [`get_plugin`](#interface-get_plugin) | function | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:119-123` |
| [`glob_matches`](#interface-glob_matches) | function | ×0 | ×0 | Whether the relative *path* matches *pattern*, where `**` stands for any number of folders. | `src/lib/host_programs/plugins.py:150-160` |
| [`host`](#interface-host) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:464` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:42` |
| [`move_project`](#interface-move_project) | function | ×0 | ×0 | Take a renamed project's plugins along, unless the new name already has some. | `src/lib/host_programs/plugins.py:139-147` |
| [`plugins_root`](#interface-plugins_root) | function | ×0 | ×0 |  | `src/lib/host_programs/plugins.py:82-84` |
| [`project_plugins`](#interface-project_plugins) | function | ×0 | ×0 | The plugins of *project*, by title: its folders that hold a `plugin.json`. | `src/lib/host_programs/plugins.py:103-109` |
| [`projects_of_folder`](#interface-projects_of_folder) | function | ×0 | ×0 | Slugs of the projects among `(slug, project state)` that belong to *folder*… | `src/lib/host_programs/plugins.py:457-460` |
| [`read_page`](#interface-read_page) | function | ×0 | ×0 | The plugin's page, compiled when it is React. Blocks on the compiler. | `src/lib/host_programs/plugins.py:126-136` |

<a id="interface-PluginNotFound"></a>

**`PluginNotFound`** · `src/lib/host_programs/plugins.py:56-57` · class · ×4 files · ×5 uses

```python
class PluginNotFound(LookupError)
```

No such plugin, or it has no page.

<a id="interface-Plugin"></a>

**`Plugin`** · `src/lib/host_programs/plugins.py:65-72` · class · ×3 files · ×9 uses

```python
class Plugin
```

<a id="interface-PluginFailed"></a>

**`PluginFailed`** · `src/lib/host_programs/plugins.py:60-61` · class · ×3 files · ×4 uses

```python
class PluginFailed(Exception)
```

The plugin's own failure: its server does not start or ended, its page does not compile, its action raised.

<a id="interface-PluginHost"></a>

**`PluginHost`** · `src/lib/host_programs/plugins.py:326-454` · class · ×2 files · ×2 uses

```python
class PluginHost
```

Starts, watches and stops the servers of the plugins in use. Lives on the event loop.

<a id="interface-Listener"></a>

**`Listener`** · `src/lib/host_programs/plugins.py` · unknown · ×1 files · ×1 uses

<a id="interface-HTML_PAGE_FILE"></a>

**`HTML_PAGE_FILE`** · `src/lib/host_programs/plugins.py:50` · constant · ×0 files · ×0 uses

```python
HTML_PAGE_FILE
```

<a id="interface-IDLE_SECONDS"></a>

**`IDLE_SECONDS`** · `src/lib/host_programs/plugins.py:44` · constant · ×0 files · ×0 uses

```python
IDLE_SECONDS
```

<a id="interface-MAX_LINE_BYTES"></a>

**`MAX_LINE_BYTES`** · `src/lib/host_programs/plugins.py:48` · constant · ×0 files · ×0 uses

```python
MAX_LINE_BYTES
```

<a id="interface-Page"></a>

**`Page`** · `src/lib/host_programs/plugins.py:76-79` · class · ×0 files · ×0 uses

```python
class Page
```

<a id="interface-START_TIMEOUT_SECONDS"></a>

**`START_TIMEOUT_SECONDS`** · `src/lib/host_programs/plugins.py:45` · constant · ×0 files · ×0 uses

```python
START_TIMEOUT_SECONDS
```

<a id="interface-STDERR_LINES"></a>

**`STDERR_LINES`** · `src/lib/host_programs/plugins.py:49` · constant · ×0 files · ×0 uses

```python
STDERR_LINES
```

<a id="interface-STOP_TIMEOUT_SECONDS"></a>

**`STOP_TIMEOUT_SECONDS`** · `src/lib/host_programs/plugins.py:46` · constant · ×0 files · ×0 uses

```python
STOP_TIMEOUT_SECONDS
```

<a id="interface-all_plugins"></a>

**`all_plugins`** · `src/lib/host_programs/plugins.py:112-116` · function · ×0 files · ×0 uses

```python
def all_plugins() -> dict[str, list[Plugin]]
```

The plugins of every project that has one, by project slug.

<a id="interface-get_plugin"></a>

**`get_plugin`** · `src/lib/host_programs/plugins.py:119-123` · function · ×0 files · ×0 uses

```python
def get_plugin(project: str, name: str) -> Plugin
```

<a id="interface-glob_matches"></a>

**`glob_matches`** · `src/lib/host_programs/plugins.py:150-160` · function · ×0 files · ×0 uses

```python
def glob_matches(path: Path, pattern: str) -> bool
```

Whether the relative *path* matches *pattern*, where `**` stands for any number of folders.

<a id="interface-host"></a>

**`host`** · `src/lib/host_programs/plugins.py:464` · constant · ×0 files · ×0 uses

```python
host
```

<a id="interface-log"></a>

**`log`** · `src/lib/host_programs/plugins.py:42` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-move_project"></a>

**`move_project`** · `src/lib/host_programs/plugins.py:139-147` · function · ×0 files · ×0 uses

```python
def move_project(old: str, new: str) -> None
```

Take a renamed project's plugins along, unless the new name already has some.

<a id="interface-plugins_root"></a>

**`plugins_root`** · `src/lib/host_programs/plugins.py:82-84` · function · ×0 files · ×0 uses

```python
def plugins_root() -> Path
```

<a id="interface-project_plugins"></a>

**`project_plugins`** · `src/lib/host_programs/plugins.py:103-109` · function · ×0 files · ×0 uses

```python
def project_plugins(project: str) -> list[Plugin]
```

The plugins of *project*, by title: its folders that hold a `plugin.json`.

<a id="interface-projects_of_folder"></a>

**`projects_of_folder`** · `src/lib/host_programs/plugins.py:457-460` · function · ×0 files · ×0 uses

```python
def projects_of_folder(states: Iterable[tuple[str, dict[str, Any]]], folder: Path) -> list[str]
```

Slugs of the projects among `(slug, project state)` that belong to *folder* (`lib.host_files.project_folder.belongs_to`).

<a id="interface-read_page"></a>

**`read_page`** · `src/lib/host_programs/plugins.py:126-136` · function · ×0 files · ×0 uses

```python
def read_page(plugin: Plugin) -> Page
```

The plugin's page, compiled when it is React. Blocks on the compiler.
