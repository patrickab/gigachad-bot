# `src/backend/routes/thread_workspace.py`

HTTP routes for an agent thread's own git worktree: its state, live preview, diff, rename, review and merge.

An agent thread can work in a workspace: a worktree and branch opened by the agent factory. These routes let the user look at that work, try it in a running preview and have it reviewed or merged into the target branch (landed). Nothing is pushed, so one of the routes reads many threads' workspaces at once and answers only those that differ from what the browser holds.

Consumes:
- The thread workspace library, which reconciles the stored workspace with the factory's on every read
- The thread ownership store, by which the batch read checks each named thread
- The preview service, which starts and reports a workspace's running copy of the app
- The factory route file's mapping of factory refusals to HTTP answers

Provides:
- The workspace with its preview's status for one thread, and after every action on it
- A batch read over many threads that answers changed states with their versions, failure texts, and the threads that were too slow to wait for
- The worktree's diff, uncommitted changes included, against where its branch left the target or against the commit the workspace started on, in the shape of a factory task's diff

Invariants:
- Every route needs host access; a single-thread route answers 404 for an unknown or foreign user's thread, the batch read lists it as failed with "Thread not found"
- In a preview instance of the app, review, land, retry and rename answer 409 for a thread that preview did not create, and the preview routes change nothing for it
- The batch read is a POST that only reads, so it does not go through the route dependency that refuses foreign threads in a preview
- A landed workspace has no preview; a released one shows a stopped preview when the repository's factory.yaml offers one

Facts:
- The batch read runs at most 6 threads at a time and waits 1.5 s for them together; unfinished reads go on after the answer and their threads are listed as late
- A state's version is a hash of its whole serialized content, so any change of it, preview included, sends it again
- A failure of the batch read is logged only when it is none of the known thread, factory or upstream errors
- Reading a state reconciles with the factory, reads the preview's status and, through the library, asks git for uncommitted and unmerged work
- Of the routes only preview select starts a preview; keep counts a running one as used and stop ends it, except while an agent's browser has a ready one open
- Selecting the preview of a released workspace first gives the session a worktree on its branch again, and answers 409 when a running turn leaves it without one
- The review route only asks the thread's own agent, which starts the factory's review; land merges without review and gates, retry merges with the gates
- Review answers 409 while a reading turn runs; an idle reading session is moved back into its worktree first
- A pending follow-up, such as a merge that hit a conflict and starts again after the agent fixed it, blocks review, land and retry with 409
- Selecting a preview answers 503 with the reason when the preview cannot be set up

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/factory.py`](factory.py.md)
- [`src/backend/routes/upstream.py`](upstream.py.md)
- [`src/lib/factory_client/factory_cli.py`](../../lib/factory_client/factory_cli.py.md)
- [`src/lib/factory_client/factory_task_code.py`](../../lib/factory_client/factory_task_code.py.md)
- [`src/lib/foundation/git.py`](../../lib/foundation/git.py.md)
- [`src/lib/previews/preview_runtime.py`](../../lib/previews/preview_runtime.py.md)
- [`src/lib/previews/workspace_preview.py`](../../lib/previews/workspace_preview.py.md)
- [`src/lib/threads/own_threads.py`](../../lib/threads/own_threads.py.md)
- [`src/lib/threads/spare_threads.py`](../../lib/threads/spare_threads.py.md)
- [`src/lib/threads/thread_owners.py`](../../lib/threads/thread_owners.py.md)
- [`src/lib/threads/thread_workspaces.py`](../../lib/threads/thread_workspaces.py.md)
- [`src/lib/threads/workspace_follow_up_store.py`](../../lib/threads/workspace_follow_up_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HeldWorkspaces`](#interface-HeldWorkspaces) | class | ×0 | ×0 | The version of the state the caller holds of each thread it asks about, None where it knows none. | `src/backend/routes/thread_workspace.py:63-66` |
| [`KNOWN_READ_FAILURES`](#interface-KNOWN_READ_FAILURES) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:43` |
| [`MAX_CONCURRENT_READS`](#interface-MAX_CONCURRENT_READS) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:39` |
| [`NO_WORKSPACE`](#interface-NO_WORKSPACE) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:38` |
| [`OwnedThread`](#interface-OwnedThread) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:45` |
| [`Owners`](#interface-Owners) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:46` |
| [`Pool`](#interface-Pool) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:47` |
| [`READ_TOGETHER_SECONDS`](#interface-READ_TOGETHER_SECONDS) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:41` |
| [`RenameWorkspace`](#interface-RenameWorkspace) | class | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:52-53` |
| [`ThreadWorkspaceState`](#interface-ThreadWorkspaceState) | class | ×0 | ×0 | A thread's workspace, None without one, and its preview, None when the workspace landed or offers none. | `src/backend/routes/thread_workspace.py:56-60` |
| [`VersionedWorkspaceState`](#interface-VersionedWorkspaceState) | class | ×0 | ×0 | A state and the version that stands for its whole content. | `src/backend/routes/thread_workspace.py:69-73` |
| [`WorkspaceChanges`](#interface-WorkspaceChanges) | class | ×0 | ×0 | What differs from the held states; a thread named nowhere is unchanged. | `src/backend/routes/thread_workspace.py:76-85` |
| [`get_workspace`](#interface-get_workspace) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:145-146` |
| [`get_workspace_diff`](#interface-get_workspace_diff) | function | ×0 | ×0 | The workspace's code, uncommitted work included, against its target or the commit it started on. | `src/backend/routes/thread_workspace.py:228-240` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:36` |
| [`post_keep_preview`](#interface-post_keep_preview) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:204-205` |
| [`post_land`](#interface-post_land) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:157-160` |
| [`post_read_workspaces`](#interface-post_read_workspaces) | function | ×0 | ×0 | Read the workspaces of many threads and answer the states that differ from the held ones; changes nothing itself. | `src/backend/routes/thread_workspace.py:118-141` |
| [`post_rename`](#interface-post_rename) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:172-175` |
| [`post_retry`](#interface-post_retry) | function | ×0 | ×0 | Merge as `land` does, but with the gates: for a merge that failed. | `src/backend/routes/thread_workspace.py:164-168` |
| [`post_review`](#interface-post_review) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:150-153` |
| [`post_select_preview`](#interface-post_select_preview) | function | ×0 | ×0 | Start the preview; a session whose workspace was released first gets a worktree on its branch again. | `src/backend/routes/thread_workspace.py:179-186` |
| [`post_stop_preview`](#interface-post_stop_preview) | function | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:209-210` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/thread_workspace.py:49` |

<a id="interface-HeldWorkspaces"></a>

**`HeldWorkspaces`** · `src/backend/routes/thread_workspace.py:63-66` · class · ×0 files · ×0 uses

```python
class HeldWorkspaces(BaseModel)
```

The version of the state the caller holds of each thread it asks about, None where it knows none.

<a id="interface-KNOWN_READ_FAILURES"></a>

**`KNOWN_READ_FAILURES`** · `src/backend/routes/thread_workspace.py:43` · constant · ×0 files · ×0 uses

```python
KNOWN_READ_FAILURES
```

<a id="interface-MAX_CONCURRENT_READS"></a>

**`MAX_CONCURRENT_READS`** · `src/backend/routes/thread_workspace.py:39` · constant · ×0 files · ×0 uses

```python
MAX_CONCURRENT_READS
```

<a id="interface-NO_WORKSPACE"></a>

**`NO_WORKSPACE`** · `src/backend/routes/thread_workspace.py:38` · constant · ×0 files · ×0 uses

```python
NO_WORKSPACE
```

<a id="interface-OwnedThread"></a>

**`OwnedThread`** · `src/backend/routes/thread_workspace.py:45` · constant · ×0 files · ×0 uses

```python
OwnedThread
```

<a id="interface-Owners"></a>

**`Owners`** · `src/backend/routes/thread_workspace.py:46` · constant · ×0 files · ×0 uses

```python
Owners
```

<a id="interface-Pool"></a>

**`Pool`** · `src/backend/routes/thread_workspace.py:47` · constant · ×0 files · ×0 uses

```python
Pool
```

<a id="interface-READ_TOGETHER_SECONDS"></a>

**`READ_TOGETHER_SECONDS`** · `src/backend/routes/thread_workspace.py:41` · constant · ×0 files · ×0 uses

```python
READ_TOGETHER_SECONDS
```

<a id="interface-RenameWorkspace"></a>

**`RenameWorkspace`** · `src/backend/routes/thread_workspace.py:52-53` · class · ×0 files · ×0 uses

```python
class RenameWorkspace(BaseModel)
```

<a id="interface-ThreadWorkspaceState"></a>

**`ThreadWorkspaceState`** · `src/backend/routes/thread_workspace.py:56-60` · class · ×0 files · ×0 uses

```python
class ThreadWorkspaceState(BaseModel)
```

A thread's workspace, None without one, and its preview, None when the workspace landed or offers none.

<a id="interface-VersionedWorkspaceState"></a>

**`VersionedWorkspaceState`** · `src/backend/routes/thread_workspace.py:69-73` · class · ×0 files · ×0 uses

```python
class VersionedWorkspaceState(BaseModel)
```

A state and the version that stands for its whole content.

<a id="interface-WorkspaceChanges"></a>

**`WorkspaceChanges`** · `src/backend/routes/thread_workspace.py:76-85` · class · ×0 files · ×0 uses

```python
class WorkspaceChanges(BaseModel)
```

What differs from the held states; a thread named nowhere is unchanged.

- `failed`: why a thread could not be read
- `late`: threads whose read took too long to wait for, to be read one by one

<a id="interface-get_workspace"></a>

**`get_workspace`** · `src/backend/routes/thread_workspace.py:145-146` · function · ×0 files · ×0 uses

```python
async def get_workspace(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-get_workspace_diff"></a>

**`get_workspace_diff`** · `src/backend/routes/thread_workspace.py:228-240` · function · ×0 files · ×0 uses

```python
async def get_workspace_diff(thread_id: OwnedThread, pool: Pool, since: DiffStart = "target") -> TaskDiff
```

The workspace's code, uncommitted work included, against its target or the commit it started on.

<a id="interface-logger"></a>

**`logger`** · `src/backend/routes/thread_workspace.py:36` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-post_keep_preview"></a>

**`post_keep_preview`** · `src/backend/routes/thread_workspace.py:204-205` · function · ×0 files · ×0 uses

```python
async def post_keep_preview(thread_id: ThreadOpenToPreviews, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-post_land"></a>

**`post_land`** · `src/backend/routes/thread_workspace.py:157-160` · function · ×0 files · ×0 uses

```python
async def post_land(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-post_read_workspaces"></a>

**`post_read_workspaces`** · `src/backend/routes/thread_workspace.py:118-141` · function · ×0 files · ×0 uses

```python
async def post_read_workspaces(body: HeldWorkspaces, pool: Pool, owners: Owners) -> WorkspaceChanges
```

Read the workspaces of many threads and answer the states that differ from the held ones; changes nothing itself.

<a id="interface-post_rename"></a>

**`post_rename`** · `src/backend/routes/thread_workspace.py:172-175` · function · ×0 files · ×0 uses

```python
async def post_rename(thread_id: OwnedThread, pool: Pool, body: RenameWorkspace) -> ThreadWorkspaceState
```

<a id="interface-post_retry"></a>

**`post_retry`** · `src/backend/routes/thread_workspace.py:164-168` · function · ×0 files · ×0 uses

```python
async def post_retry(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

Merge as `land` does, but with the gates: for a merge that failed.

<a id="interface-post_review"></a>

**`post_review`** · `src/backend/routes/thread_workspace.py:150-153` · function · ×0 files · ×0 uses

```python
async def post_review(thread_id: OwnedThread, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-post_select_preview"></a>

**`post_select_preview`** · `src/backend/routes/thread_workspace.py:179-186` · function · ×0 files · ×0 uses

```python
async def post_select_preview(thread_id: ThreadOpenToPreviews, pool: Pool) -> ThreadWorkspaceState
```

Start the preview; a session whose workspace was released first gets a worktree on its branch again.

<a id="interface-post_stop_preview"></a>

**`post_stop_preview`** · `src/backend/routes/thread_workspace.py:209-210` · function · ×0 files · ×0 uses

```python
async def post_stop_preview(thread_id: ThreadOpenToPreviews, pool: Pool) -> ThreadWorkspaceState
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/thread_workspace.py:49` · constant · ×0 files · ×0 uses

```python
router
```
