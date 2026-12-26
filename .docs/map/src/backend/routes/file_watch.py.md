# `src/backend/routes/file_watch.py`

WebSocket that tells the browser when files or folders it has open change on disk.

Consumes:
- File roots: which paths this login may watch.
- The file watcher library, which observes the disk.
- The client's `watch` frames listing absolute files and folders.

Provides:
- A `changed` frame for a created, modified, moved-in or deleted file.
- A `changed` frame for each path that is new in the set, changed or not, a folder by its own path.
- A `refused` frame with a reason per path that may not be watched; the rest of the set is watched anyway.

Invariants:
- Each `watch` frame replaces the socket's whole watch set; it does not add to it.
- The watch lives exactly as long as the socket.

Facts:
- A deleted file is reported as `changed`: the client reads it again and handles the 404.
- Folder watches leave out LaTeX build output, `.git` and `node_modules`.
- Checking paths can run git to list worktrees, so it happens off the event loop.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/websocket_origin.py`](../websocket_origin.py.md)
- [`src/lib/host_files/checkout_watch.py`](../../lib/host_files/checkout_watch.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_files/file_watch.py`](../../lib/host_files/file_watch.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WatchMessage`](#interface-WatchMessage) | class | ×0 | ×0 |  | `src/backend/routes/file_watch.py:41-45` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/routes/file_watch.py:36` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/file_watch.py:38` |
| [`watch_files`](#interface-watch_files) | function | ×0 | ×0 | Refuse untrusted origins like `/api/neovim/session`, the login is the one `get_file_roots` requires. | `src/backend/routes/file_watch.py:97-116` |

<a id="interface-WatchMessage"></a>

**`WatchMessage`** · `src/backend/routes/file_watch.py:41-45` · class · ×0 files · ×0 uses

```python
class WatchMessage(BaseModel)
```

<a id="interface-log"></a>

**`log`** · `src/backend/routes/file_watch.py:36` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/file_watch.py:38` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-watch_files"></a>

**`watch_files`** · `src/backend/routes/file_watch.py:97-116` · function · ×0 files · ×0 uses

```python
async def watch_files(websocket: WebSocket, roots: FileRoots = Depends(get_file_roots)) -> None
```

Refuse untrusted origins like `/api/neovim/session`, the login is the one `get_file_roots` requires.
