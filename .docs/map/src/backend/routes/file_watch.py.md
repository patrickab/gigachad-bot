# `src/backend/routes/file_watch.py`

WebSocket that tells the browser when files, folders or git checkouts it shows change on disk.

Views that show disk content send the whole set of paths they follow over one socket per page, so they need not poll. A checkout is a folder of a git repository.

Consumes:
- File roots: which paths this login may watch
- The file watcher, which observes files and folders on disk
- The checkout watcher, which tells of changed git state, further saves and checkouts it does not watch
- The client's `watch` frames listing absolute files, folders and checkouts

Provides:
- A `changed` frame for a created, modified, moved-in or deleted file
- A `changed` frame for each path that is new in the set, changed or not, a folder by its own path
- A `checkout_changed` frame when a watched checkout's git state changes, and once when its watch runs
- A `checkout_saved` frame when a file that counts as changed is saved again and the git state is the same
- A `checkout_unwatched` frame, once, for a checkout with too many folders
- A `refused` frame with a reason per path that may not be watched; the rest of the set is watched anyway
- A regular `ping` frame as heartbeat

Invariants:
- Each `watch` frame replaces the socket's whole watch set; it does not add to it
- The watch lives exactly as long as the socket

State:
- One file watcher and one checkout watcher per socket

Facts:
- A deleted file is reported as `changed`: the client reads it again and handles the 404
- Folder watches leave out LaTeX build output, `.git` and `node_modules`
- A checkout outside a git repository is never reported
- Checking paths can run git to list worktrees, so it happens off the event loop

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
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
| [`WatchMessage`](#interface-WatchMessage) | class | ×0 | ×0 | Absolute paths to watch from now on. *checkouts* are folders in git repositories. | `src/backend/routes/file_watch.py:35-41` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/routes/file_watch.py:30` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/file_watch.py:32` |
| [`watch_files`](#interface-watch_files) | function | ×0 | ×0 |  | `src/backend/routes/file_watch.py:93-112` |

<a id="interface-WatchMessage"></a>

**`WatchMessage`** · `src/backend/routes/file_watch.py:35-41` · class · ×0 files · ×0 uses

```python
class WatchMessage(BaseModel)
```

Absolute paths to watch from now on. *checkouts* are folders in git repositories.

<a id="interface-log"></a>

**`log`** · `src/backend/routes/file_watch.py:30` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/file_watch.py:32` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-watch_files"></a>

**`watch_files`** · `src/backend/routes/file_watch.py:93-112` · function · ×0 files · ×0 uses

```python
async def watch_files(websocket: WebSocket, roots: FileRoots = Depends(get_file_roots)) -> None
```
