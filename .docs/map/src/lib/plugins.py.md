# `src/lib/plugins.py`

Finds the plugins of each project and starts, watches and stops the processes behind them

A plugin is a folder in the user's configuration that adds a page, callable actions or both to one project. This file lists them, prepares their pages and keeps each plugin's server process alive while a page is open or an agent calls it. Open pages are told when to read their data again or to reload.

Consumes:
- Plugin folders at `~/.config/gigachad/plugins/<project>/<plugin>/`, or under `GIGACHAD_PLUGINS_DIR`
- The runner script, started with the project's `.venv` Python or else the backend's own, and its JSON-lines protocol
- File watching for the plugin folder and the project folders its actions name
- The user program environment of `lib.process_owner`, which keeps the backend's database access out of plugin processes

Provides:
- Listing that reads only `plugin.json`: no plugin code runs before a page opens, an action is called or an agent asks for the plugins' actions
- A server that starts on demand, restarts when its code or project folder changed, and stops 10 minutes after the last use
- `changed` and `reload` events to open pages

Invariants:
- A plugin process has the rights of the backend's user: every route to it needs host access or genai-host's token
- One host must serve all backend workers, else a plugin gets several processes and events miss pages
- The host lives on one event loop

State:
- Plugins in use, their processes, listeners and watchers, in memory of the hosting process

Facts:
- `PYTHONPATH` and `PYTHONHOME` are stripped here, `VIRTUAL_ENV` by the user program environment, else the backend's packages would leak into the project's Python
- The file watcher reports the plugin's folder by its own path when its watch starts: that report is ignored, no file changed
- A `changed` the server sends while it loads is dropped: whoever starts the server reads its data afterwards
- An answer is one line of at most 64 MB: a longer one ends the reader, fails all open calls and makes the next use restart the server
- A code change restarts the server only when it moves the newest modification time of the `.py` files directly in the plugin folder, not in subfolders
- A caller that gives up on a call does not stop the action inside the plugin process
- A plugin with a broken `plugin.json` is still listed, with the error, so the mistake is visible
- Renaming a project moves its plugins only when the new name has no plugins folder yet; the project route also requires host access and that no project still has the old name
- Changes in the plugin's `data/` folder never reload the page

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/file_watch.py`](file_watch.py.md)
- [`src/lib/plugin_runner.py`](plugin_runner.py.md)
- [`src/lib/process_owner.py`](process_owner.py.md)
- [`src/lib/project_folder.py`](project_folder.py.md)

## Imported by

- [`src/backend/plugin_service.py`](../backend/plugin_service.py.md)
- [`src/backend/routes/plugins.py`](../backend/routes/plugins.py.md)
- [`src/backend/routes/projects.py`](../backend/routes/projects.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/lib/plugin_service.py`](plugin_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PluginNotFound`](#interface-PluginNotFound) | class | ×4 | ×5 | No such plugin, or it has no page. | `src/lib/plugins.py:56-57` |
| [`Plugin`](#interface-Plugin) | class | ×3 | ×9 |  | `src/lib/plugins.py:65-72` |
| [`PluginFailed`](#interface-PluginFailed) | class | ×3 | ×4 | The plugin's own failure: its server does not start or ended, its page does not compile, its action raised. | `src/lib/plugins.py:60-61` |
| [`PluginHost`](#interface-PluginHost) | class | ×2 | ×2 | Starts, watches and stops the servers of the plugins in use. Lives on the event loop. | `src/lib/plugins.py:326-454` |
| [`Listener`](#interface-Listener) | unknown | ×1 | ×1 |  | `src/lib/plugins.py` |
| [`HTML_PAGE_FILE`](#interface-HTML_PAGE_FILE) | constant | ×0 | ×0 |  | `src/lib/plugins.py:50` |
| [`IDLE_SECONDS`](#interface-IDLE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/plugins.py:44` |
| [`MAX_LINE_BYTES`](#interface-MAX_LINE_BYTES) | constant | ×0 | ×0 |  | `src/lib/plugins.py:48` |
| [`Page`](#interface-Page) | class | ×0 | ×0 |  | `src/lib/plugins.py:76-79` |
| [`START_TIMEOUT_SECONDS`](#interface-START_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/plugins.py:45` |
| [`STDERR_LINES`](#interface-STDERR_LINES) | constant | ×0 | ×0 |  | `src/lib/plugins.py:49` |
| [`STOP_TIMEOUT_SECONDS`](#interface-STOP_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/plugins.py:46` |
| [`all_plugins`](#interface-all_plugins) | function | ×0 | ×0 | The plugins of every project that has one, by project slug. | `src/lib/plugins.py:112-116` |
| [`get_plugin`](#interface-get_plugin) | function | ×0 | ×0 |  | `src/lib/plugins.py:119-123` |
| [`glob_matches`](#interface-glob_matches) | function | ×0 | ×0 | Whether the relative *path* matches *pattern*, where `**` stands for any number of folders. | `src/lib/plugins.py:150-160` |
| [`host`](#interface-host) | constant | ×0 | ×0 |  | `src/lib/plugins.py:464` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/plugins.py:42` |
| [`move_project`](#interface-move_project) | function | ×0 | ×0 | Take a renamed project's plugins along, unless the new name already has some. | `src/lib/plugins.py:139-147` |
| [`plugins_root`](#interface-plugins_root) | function | ×0 | ×0 |  | `src/lib/plugins.py:82-84` |
| [`project_plugins`](#interface-project_plugins) | function | ×0 | ×0 | The plugins of *project*, by title: its folders that hold a `plugin.json`. | `src/lib/plugins.py:103-109` |
| [`projects_of_folder`](#interface-projects_of_folder) | function | ×0 | ×0 | Slugs of the projects among `(slug, project state)` that belong to *folder* (`lib.project_folder.belongs_to`). | `src/lib/plugins.py:457-460` |
| [`read_page`](#interface-read_page) | function | ×0 | ×0 | The plugin's page, compiled when it is React. Blocks on the compiler. | `src/lib/plugins.py:126-136` |

<a id="interface-PluginNotFound"></a>

**`PluginNotFound`** · `src/lib/plugins.py:56-57` · class · ×4 files · ×5 uses

```python
class PluginNotFound(LookupError)
```

No such plugin, or it has no page.

<a id="interface-Plugin"></a>

**`Plugin`** · `src/lib/plugins.py:65-72` · class · ×3 files · ×9 uses

```python
class Plugin
```

<a id="interface-PluginFailed"></a>

**`PluginFailed`** · `src/lib/plugins.py:60-61` · class · ×3 files · ×4 uses

```python
class PluginFailed(Exception)
```

The plugin's own failure: its server does not start or ended, its page does not compile, its action raised.

<a id="interface-PluginHost"></a>

**`PluginHost`** · `src/lib/plugins.py:326-454` · class · ×2 files · ×2 uses

```python
class PluginHost
```

Starts, watches and stops the servers of the plugins in use. Lives on the event loop.

<a id="interface-Listener"></a>

**`Listener`** · `src/lib/plugins.py` · unknown · ×1 files · ×1 uses

<a id="interface-HTML_PAGE_FILE"></a>

**`HTML_PAGE_FILE`** · `src/lib/plugins.py:50` · constant · ×0 files · ×0 uses

```python
HTML_PAGE_FILE
```

<a id="interface-IDLE_SECONDS"></a>

**`IDLE_SECONDS`** · `src/lib/plugins.py:44` · constant · ×0 files · ×0 uses

```python
IDLE_SECONDS
```

<a id="interface-MAX_LINE_BYTES"></a>

**`MAX_LINE_BYTES`** · `src/lib/plugins.py:48` · constant · ×0 files · ×0 uses

```python
MAX_LINE_BYTES
```

<a id="interface-Page"></a>

**`Page`** · `src/lib/plugins.py:76-79` · class · ×0 files · ×0 uses

```python
class Page
```

<a id="interface-START_TIMEOUT_SECONDS"></a>

**`START_TIMEOUT_SECONDS`** · `src/lib/plugins.py:45` · constant · ×0 files · ×0 uses

```python
START_TIMEOUT_SECONDS
```

<a id="interface-STDERR_LINES"></a>

**`STDERR_LINES`** · `src/lib/plugins.py:49` · constant · ×0 files · ×0 uses

```python
STDERR_LINES
```

<a id="interface-STOP_TIMEOUT_SECONDS"></a>

**`STOP_TIMEOUT_SECONDS`** · `src/lib/plugins.py:46` · constant · ×0 files · ×0 uses

```python
STOP_TIMEOUT_SECONDS
```

<a id="interface-all_plugins"></a>

**`all_plugins`** · `src/lib/plugins.py:112-116` · function · ×0 files · ×0 uses

```python
def all_plugins() -> dict[str, list[Plugin]]
```

The plugins of every project that has one, by project slug.

<a id="interface-get_plugin"></a>

**`get_plugin`** · `src/lib/plugins.py:119-123` · function · ×0 files · ×0 uses

```python
def get_plugin(project: str, name: str) -> Plugin
```

<a id="interface-glob_matches"></a>

**`glob_matches`** · `src/lib/plugins.py:150-160` · function · ×0 files · ×0 uses

```python
def glob_matches(path: Path, pattern: str) -> bool
```

Whether the relative *path* matches *pattern*, where `**` stands for any number of folders.

<a id="interface-host"></a>

**`host`** · `src/lib/plugins.py:464` · constant · ×0 files · ×0 uses

```python
host
```

<a id="interface-log"></a>

**`log`** · `src/lib/plugins.py:42` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-move_project"></a>

**`move_project`** · `src/lib/plugins.py:139-147` · function · ×0 files · ×0 uses

```python
def move_project(old: str, new: str) -> None
```

Take a renamed project's plugins along, unless the new name already has some.

<a id="interface-plugins_root"></a>

**`plugins_root`** · `src/lib/plugins.py:82-84` · function · ×0 files · ×0 uses

```python
def plugins_root() -> Path
```

<a id="interface-project_plugins"></a>

**`project_plugins`** · `src/lib/plugins.py:103-109` · function · ×0 files · ×0 uses

```python
def project_plugins(project: str) -> list[Plugin]
```

The plugins of *project*, by title: its folders that hold a `plugin.json`.

<a id="interface-projects_of_folder"></a>

**`projects_of_folder`** · `src/lib/plugins.py:457-460` · function · ×0 files · ×0 uses

```python
def projects_of_folder(states: Iterable[tuple[str, dict[str, Any]]], folder: Path) -> list[str]
```

Slugs of the projects among `(slug, project state)` that belong to *folder* (`lib.project_folder.belongs_to`).

<a id="interface-read_page"></a>

**`read_page`** · `src/lib/plugins.py:126-136` · function · ×0 files · ×0 uses

```python
def read_page(plugin: Plugin) -> Page
```

The plugin's page, compiled when it is React. Blocks on the compiler.
