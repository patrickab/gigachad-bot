# `src/backend/routes/factory.py`

HTTP access to the agent factory, which runs coding agents in the background: actions, task diffs, images, changes.

The factory's board and panel in the browser drive the factory through this file. The factory core, run through its command line, owns all repositories, tasks and settings; the backend only relays actions and adds the few steps the core does not do itself, such as reverting a deleted task's merged code.

Consumes:
- The factory CLI: actions, their JSON results and its refusal codes
- Git refs and worktrees of the task's repository, from which the task diff is computed here
- The base of an unmerged task's diff, from the core's `tasks.diff` answer
- The factory's state on disk, watched for changes

Provides:
- One generic call route for every core action, and the list of actions with their parameter schemas
- A GET route for the shared list reads, so that an unchanged answer can be a 304
- Core refusals as a `{code, message, detail?}` body with a fitting status; other route files reuse this mapping
- Lookup of a task's repository, branch, target and merged commit by id or unique prefix, also used by the preview routes
- A WebSocket that says that something changed, at most once per 500 ms, with sorted `topics` naming what; without the key everything may have changed
- Image upload answering an absolute path, because the core takes text only
- A thread for a question about a task's changes, in the task's folder

Invariants:
- Every route needs host access: factory actions run code on the host
- These routes keep no copy of the factory's records; elsewhere the backend does store factory data, such as overrules of its decisions and the state of previews
- A done task with a merged commit that belongs to a wave is never deleted here, also with `force`: its code stays, since other tasks of the wave may use it
- Deleting a merged task without a wave checks first that its revert can run on the task's target; another checked-out branch, an open git operation, a conflict or uncommitted changes in the way refuse the delete before anything is removed
- The revert runs last: it rewrites the checkout, which reloads a dev server and would cut the request

State:
- One process-wide watch of the factory's state, shared by all sockets

Facts:
- An older factory release answers `tasks.diff` without a base; the diff then starts at the merge base with the target
- The diff route checks the task's branch and target before it asks the core for the base, so a missing one keeps the backend's own 409 text
- The core's task view names no worktree folder: where the code is checked out comes from git
- A task's target branch is its `settings.branch`; `settings` is null until the task started, and its diff is then refused with 409
- Starting a task without a tag tags it with the login, because the core would fall back to the host user all logins share
- Characters the core refuses in a tag are replaced in the login; otherwise every start by such a login without a tag of its own would fail
- Deleting a task stops its preview only after the removal succeeded, so a refused removal keeps it
- The change socket accepts before it refuses an untrusted origin: a close before the handshake reaches the browser as 1006 in every case
- A 409 `failed` after a removal means the task is gone but its merged code stayed

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/websocket_origin.py`](../websocket_origin.py.md)
- [`src/lib/factory_client/factory_changes.py`](../../lib/factory_client/factory_changes.py.md)
- [`src/lib/factory_client/factory_cli.py`](../../lib/factory_client/factory_cli.py.md)
- [`src/lib/factory_client/factory_images.py`](../../lib/factory_client/factory_images.py.md)
- [`src/lib/factory_client/factory_revert.py`](../../lib/factory_client/factory_revert.py.md)
- [`src/lib/factory_client/factory_task_code.py`](../../lib/factory_client/factory_task_code.py.md)
- [`src/lib/foundation/git.py`](../../lib/foundation/git.py.md)
- [`src/lib/previews/preview_runtime.py`](../../lib/previews/preview_runtime.py.md)
- [`src/lib/threads/engine.py`](../../lib/threads/engine.py.md)
- [`src/lib/threads/thread_owners.py`](../../lib/threads/thread_owners.py.md)

## Imported by

- [`src/backend/routes/decisions.py`](decisions.py.md)
- [`src/backend/routes/factory_preview.py`](factory_preview.py.md)
- [`src/backend/routes/thread_workspace.py`](thread_workspace.py.md)
- [`src/backend/routes/threads.py`](threads.py.md)
- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factory_result`](#interface-factory_result) | function | ×3 | ×16 | Await a factory call, its refusals as `{"detail": {"code", "message", "detail"?}}`, other failures escape to… | `src/backend/routes/factory.py:117-125` |
| [`factory_task_ref`](#interface-factory_task_ref) | function | ×1 | ×2 | Where the code of the task *task_id* (id or unique prefix) is, from one core call. | `src/backend/routes/factory.py:267-273` |
| [`FACTORY_ERROR_STATUS`](#interface-FACTORY_ERROR_STATUS) | constant | ×0 | ×0 |  | `src/backend/routes/factory.py:71-77` |
| [`FactoryActionSpec`](#interface-FactoryActionSpec) | class | ×0 | ×0 | One core action; the core's other keys (`help`, `repair`, ...) pass through unchanged. | `src/backend/routes/factory.py:90-97` |
| [`FactoryActions`](#interface-FactoryActions) | class | ×0 | ×0 |  | `src/backend/routes/factory.py:100-101` |
| [`FactoryCall`](#interface-FactoryCall) | class | ×0 | ×0 |  | `src/backend/routes/factory.py:82-87` |
| [`FactoryImage`](#interface-FactoryImage) | class | ×0 | ×0 | The stored image's absolute path. | `src/backend/routes/factory.py:104-107` |
| [`TaskId`](#interface-TaskId) | constant | ×0 | ×0 |  | `src/backend/routes/factory.py:79` |
| [`factory_changes_socket`](#interface-factory_changes_socket) | function | ×0 | ×0 | Send `factory_changed` with its topics per notice of *changes* until the client leaves. | `src/backend/routes/factory.py:232-258` |
| [`get_actions`](#interface-get_actions) | function | ×0 | ×0 | The core's actions: name -> `{summary, params (JSON schema), mutates}`. | `src/backend/routes/factory.py:205-207` |
| [`get_factory_changes`](#interface-get_factory_changes) | function | ×0 | ×0 | The process's one watch of the factory's state. | `src/backend/routes/factory.py:226-228` |
| [`get_read`](#interface-get_read) | function | ×0 | ×0 | The answer of one of the lists views read again on every factory change, *params* as JSON. | `src/backend/routes/factory.py:188-201` |
| [`get_task_diff`](#interface-get_task_diff) | function | ×0 | ×0 | The task's own code: a merged task's commit, else its branch or worktree against the core's base for *since*. | `src/backend/routes/factory.py:285-291` |
| [`login_tag`](#interface-login_tag) | function | ×0 | ×0 | *login* as a one-segment tag: each character the core refuses in a tag replaced by `-`. | `src/backend/routes/factory.py:169-171` |
| [`post_call`](#interface-post_call) | function | ×0 | ×0 | Run the core action *action* with *params* as the Pi session *origin*, if given; the answer is its result. | `src/backend/routes/factory.py:175-184` |
| [`post_image`](#interface-post_image) | function | ×0 | ×0 | Store an image attached to a task's request or message, answer its absolute path. | `src/backend/routes/factory.py:211-220` |
| [`post_task_question`](#interface-post_task_question) | function | ×0 | ×0 | A thread for one question about the task's changes: it can read the task's folder but not change it. | `src/backend/routes/factory.py:295-309` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/factory.py:69` |

<a id="interface-factory_result"></a>

**`factory_result`** · `src/backend/routes/factory.py:117-125` · function · ×3 files · ×16 uses

```python
async def factory_result[Result](request: Awaitable[Result]) -> Result
```

Await a factory call, its refusals as `{"detail": {"code", "message", "detail"?}}`, other failures escape to
`UPSTREAM_ERRORS`.

<a id="interface-factory_task_ref"></a>

**`factory_task_ref`** · `src/backend/routes/factory.py:267-273` · function · ×1 files · ×2 uses

```python
async def factory_task_ref(task_id: str) -> FactoryTaskRef
```

Where the code of the task *task_id* (id or unique prefix) is, from one core call.

<a id="interface-FACTORY_ERROR_STATUS"></a>

**`FACTORY_ERROR_STATUS`** · `src/backend/routes/factory.py:71-77` · constant · ×0 files · ×0 uses

```python
FACTORY_ERROR_STATUS: dict[factory_cli.FactoryErrorCode, int]
```

<a id="interface-FactoryActionSpec"></a>

**`FactoryActionSpec`** · `src/backend/routes/factory.py:90-97` · class · ×0 files · ×0 uses

```python
class FactoryActionSpec(BaseModel)
```

One core action; the core's other keys (`help`, `repair`, ...) pass through unchanged.

<a id="interface-FactoryActions"></a>

**`FactoryActions`** · `src/backend/routes/factory.py:100-101` · class · ×0 files · ×0 uses

```python
class FactoryActions(BaseModel)
```

<a id="interface-FactoryCall"></a>

**`FactoryCall`** · `src/backend/routes/factory.py:82-87` · class · ×0 files · ×0 uses

```python
class FactoryCall(BaseModel)
```

<a id="interface-FactoryImage"></a>

**`FactoryImage`** · `src/backend/routes/factory.py:104-107` · class · ×0 files · ×0 uses

```python
class FactoryImage(BaseModel)
```

The stored image's absolute path.

<a id="interface-TaskId"></a>

**`TaskId`** · `src/backend/routes/factory.py:79` · constant · ×0 files · ×0 uses

```python
TaskId
```

<a id="interface-factory_changes_socket"></a>

**`factory_changes_socket`** · `src/backend/routes/factory.py:232-258` · function · ×0 files · ×0 uses

```python
async def factory_changes_socket(
    websocket: WebSocket, changes: Annotated[FactoryChanges, Depends(get_factory_changes)],
) -> None
```

Send `factory_changed` with its topics per notice of *changes* until the client leaves.

<a id="interface-get_actions"></a>

**`get_actions`** · `src/backend/routes/factory.py:205-207` · function · ×0 files · ×0 uses

```python
async def get_actions() -> dict[str, Any]
```

The core's actions: name -> `{summary, params (JSON schema), mutates}`.

<a id="interface-get_factory_changes"></a>

**`get_factory_changes`** · `src/backend/routes/factory.py:226-228` · function · ×0 files · ×0 uses

```python
def get_factory_changes() -> FactoryChanges
```

The process's one watch of the factory's state.

<a id="interface-get_read"></a>

**`get_read`** · `src/backend/routes/factory.py:188-201` · function · ×0 files · ×0 uses

```python
async def get_read(action: str, params: str = "{}") -> Response
```

The answer of one of the lists views read again on every factory change, *params* as JSON.

A GET, unlike `/call`, so an unchanged answer is a 304 without its megabytes.

<a id="interface-get_task_diff"></a>

**`get_task_diff`** · `src/backend/routes/factory.py:285-291` · function · ×0 files · ×0 uses

```python
async def get_task_diff(task_id: TaskId, since: DiffStart = "target") -> TaskDiff
```

The task's own code: a merged task's commit, else its branch or worktree against the core's base for *since*.

<a id="interface-login_tag"></a>

**`login_tag`** · `src/backend/routes/factory.py:169-171` · function · ×0 files · ×0 uses

```python
def login_tag(login: str) -> str
```

*login* as a one-segment tag: each character the core refuses in a tag replaced by `-`.

<a id="interface-post_call"></a>

**`post_call`** · `src/backend/routes/factory.py:175-184` · function · ×0 files · ×0 uses

```python
async def post_call(body: FactoryCall, identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Any
```

Run the core action *action* with *params* as the Pi session *origin*, if given; the answer is its result.

<a id="interface-post_image"></a>

**`post_image`** · `src/backend/routes/factory.py:211-220` · function · ×0 files · ×0 uses

```python
async def post_image(file: Annotated[UploadFile, File()]) -> dict[str, str]
```

Store an image attached to a task's request or message, answer its absolute path.

<a id="interface-post_task_question"></a>

**`post_task_question`** · `src/backend/routes/factory.py:295-309` · function · ×0 files · ×0 uses

```python
async def post_task_question(
    task_id: TaskId, owners: Annotated[ThreadOwners, Depends(get_thread_owners)]
) -> engine.ThreadSummary
```

A thread for one question about the task's changes: it can read the task's folder but not change it.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/factory.py:69` · constant · ×0 files · ×0 uses

```python
router
```
