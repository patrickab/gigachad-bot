# `src/backend/routes/plugins.py`

HTTP and WebSocket API that lists projects' plugins, serves their pages and runs their actions.

A plugin is a small page with its own server code that belongs to a project. The browser loads the page and calls the plugin's actions here; agents reach the same actions by another route, through genai-host.

Consumes:
- Plugin files: `plugin.json`, the page source and `server.py`.
- The plugin service, which runs a plugin's server.
- The project's folder by the shared rule of `lib.host_files.project_folder`, handed to the plugin as its project folder.

Provides:
- Listing plugins runs no plugin code; an unusable `plugin.json` shows up as an entry with its error.
- A live socket that keeps the plugin's server running and reports changed data or changed plugin files.

Invariants:
- Every route needs host access, because a plugin's server runs with the user's rights. Actions and the live socket also need a trusted origin; a read without an origin is refused only when the browser marks it as coming from another site.

Facts:
- A project without a folder on disk still runs its plugins, with no project folder.
- A linked folder is handed over also while it is not mounted.
- When the plugin service is unavailable the live socket closes with 1012 and the page connects again.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/plugin_service.py`](../plugin_service.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/websocket_origin.py`](../websocket_origin.py.md)
- [`src/lib/content/project_store.py`](../../lib/content/project_store.py.md)
- [`src/lib/foundation/upstream.py`](../../lib/foundation/upstream.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_files/project_folder.py`](../../lib/host_files/project_folder.py.md)
- [`src/lib/host_programs/plugin_service.py`](../../lib/host_programs/plugin_service.py.md)
- [`src/lib/host_programs/plugins.py`](../../lib/host_programs/plugins.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ActionCall`](#interface-ActionCall) | class | ×0 | ×0 |  | `src/backend/routes/plugins.py:54-55` |
| [`ActionResult`](#interface-ActionResult) | class | ×0 | ×0 |  | `src/backend/routes/plugins.py:58-59` |
| [`PluginEntry`](#interface-PluginEntry) | class | ×0 | ×0 |  | `src/backend/routes/plugins.py:36-41` |
| [`PluginList`](#interface-PluginList) | class | ×0 | ×0 |  | `src/backend/routes/plugins.py:44-46` |
| [`PluginPage`](#interface-PluginPage) | class | ×0 | ×0 |  | `src/backend/routes/plugins.py:49-51` |
| [`ProjectDirectory`](#interface-ProjectDirectory) | constant | ×0 | ×0 |  | `src/backend/routes/plugins.py:72` |
| [`call_action`](#interface-call_action) | function | ×0 | ×0 |  | `src/backend/routes/plugins.py:93-96` |
| [`get_page`](#interface-get_page) | function | ×0 | ×0 |  | `src/backend/routes/plugins.py:86-89` |
| [`list_plugins`](#interface-list_plugins) | function | ×0 | ×0 |  | `src/backend/routes/plugins.py:76-82` |
| [`live`](#interface-live) | function | ×0 | ×0 |  | `src/backend/routes/plugins.py:100-119` |
| [`project_directory`](#interface-project_directory) | function | ×0 | ×0 | The project's folder on disk (`project_folder`), None when it has none. | `src/backend/routes/plugins.py:62-69` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/plugins.py:32` |

<a id="interface-ActionCall"></a>

**`ActionCall`** · `src/backend/routes/plugins.py:54-55` · class · ×0 files · ×0 uses

```python
class ActionCall(BaseModel)
```

<a id="interface-ActionResult"></a>

**`ActionResult`** · `src/backend/routes/plugins.py:58-59` · class · ×0 files · ×0 uses

```python
class ActionResult(BaseModel)
```

<a id="interface-PluginEntry"></a>

**`PluginEntry`** · `src/backend/routes/plugins.py:36-41` · class · ×0 files · ×0 uses

```python
class PluginEntry(BaseModel)
```

<a id="interface-PluginList"></a>

**`PluginList`** · `src/backend/routes/plugins.py:44-46` · class · ×0 files · ×0 uses

```python
class PluginList(BaseModel)
```

<a id="interface-PluginPage"></a>

**`PluginPage`** · `src/backend/routes/plugins.py:49-51` · class · ×0 files · ×0 uses

```python
class PluginPage(BaseModel)
```

<a id="interface-ProjectDirectory"></a>

**`ProjectDirectory`** · `src/backend/routes/plugins.py:72` · constant · ×0 files · ×0 uses

```python
ProjectDirectory
```

<a id="interface-call_action"></a>

**`call_action`** · `src/backend/routes/plugins.py:93-96` · function · ×0 files · ×0 uses

```python
async def call_action(slug: str, name: str, action: str, body: ActionCall, directory: ProjectDirectory) -> ActionResult
```

<a id="interface-get_page"></a>

**`get_page`** · `src/backend/routes/plugins.py:86-89` · function · ×0 files · ×0 uses

```python
def get_page(slug: str, name: str) -> PluginPage
```

<a id="interface-list_plugins"></a>

**`list_plugins`** · `src/backend/routes/plugins.py:76-82` · function · ×0 files · ×0 uses

```python
def list_plugins() -> PluginList
```

<a id="interface-live"></a>

**`live`** · `src/backend/routes/plugins.py:100-119` · function · ×0 files · ×0 uses

```python
async def live(
    websocket: WebSocket,
    slug: str,
    name: str,
    directory: ProjectDirectory,
    identity: RequestIdentity = Depends(get_request_identity),
) -> None
```

<a id="interface-project_directory"></a>

**`project_directory`** · `src/backend/routes/plugins.py:62-69` · function · ×0 files · ×0 uses

```python
def project_directory(
    slug: str, store: ProjectStore = Depends(get_project_store), roots: FileRoots = Depends(get_file_roots)
) -> Path | None
```

The project's folder on disk (`project_folder`), None when it has none.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/plugins.py:32` · constant · ×0 files · ×0 uses

```python
router
```
