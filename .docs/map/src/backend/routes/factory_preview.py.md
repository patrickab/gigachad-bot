# `src/backend/routes/factory_preview.py`

Starts, reads and stops a running preview of a factory task's code, so its changes can be tried before merging.

Consumes:
- The preview library: runs the `preview` processes from the repository's `factory.yaml` and keeps their state on disk.
- The factory core's record of the task, for where its code is and for the full id behind a prefix.

Provides:
- Start answers `starting` once the code is exported, the setup commands of `factory.yaml` have run and the processes are launched, without waiting until they serve; the browser polls until the preview is `ready`.
- Null when no preview was started for the task.
- 409 without a `preview` section in `factory.yaml`, 502 when a start or stop fails.

Invariants:
- Every route needs host access: a preview runs code on the host.
- Previews are keyed by the full task id, although routes also accept a unique prefix.
- Reading and stopping by full id start no factory process, because an open preview pane polls the read.

Facts:
- A full id the core does not know reads as null and stops as `stopped`, unless a preview is still recorded under it; only a prefix or a start answers 404 for an unknown task.
- The preview runs in an export of the task's code, never in its worktree folder.
- Starting a preview that already starts or runs returns that one.
- Stopping also removes the preview's database and data, and succeeds when none runs.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/factory.py`](factory.py.md)
- [`src/lib/previews/factory_preview.py`](../../lib/previews/factory_preview.py.md)
- [`src/lib/previews/preview_runtime.py`](../../lib/previews/preview_runtime.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FULL_TASK_ID_LENGTH`](#interface-FULL_TASK_ID_LENGTH) | constant | ×0 | ×0 |  | `src/backend/routes/factory_preview.py:34` |
| [`TaskId`](#interface-TaskId) | constant | ×0 | ×0 |  | `src/backend/routes/factory_preview.py:32` |
| [`get_task_preview`](#interface-get_task_preview) | function | ×0 | ×0 |  | `src/backend/routes/factory_preview.py:50-53` |
| [`post_preview_start`](#interface-post_preview_start) | function | ×0 | ×0 | Start the task's preview in an export of its code. One that already starts or serves is answered as it is. | `src/backend/routes/factory_preview.py:57-61` |
| [`post_preview_stop`](#interface-post_preview_stop) | function | ×0 | ×0 | Stop the task's preview with its database and data. Fine when none runs. | `src/backend/routes/factory_preview.py:65-70` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/factory_preview.py:29` |

<a id="interface-FULL_TASK_ID_LENGTH"></a>

**`FULL_TASK_ID_LENGTH`** · `src/backend/routes/factory_preview.py:34` · constant · ×0 files · ×0 uses

```python
FULL_TASK_ID_LENGTH
```

<a id="interface-TaskId"></a>

**`TaskId`** · `src/backend/routes/factory_preview.py:32` · constant · ×0 files · ×0 uses

```python
TaskId
```

<a id="interface-get_task_preview"></a>

**`get_task_preview`** · `src/backend/routes/factory_preview.py:50-53` · function · ×0 files · ×0 uses

```python
async def get_task_preview(task_id: TaskId) -> Preview | None
```

<a id="interface-post_preview_start"></a>

**`post_preview_start`** · `src/backend/routes/factory_preview.py:57-61` · function · ×0 files · ×0 uses

```python
async def post_preview_start(task_id: TaskId) -> Preview
```

Start the task's preview in an export of its code. One that already starts or serves is answered as it is.

<a id="interface-post_preview_stop"></a>

**`post_preview_stop`** · `src/backend/routes/factory_preview.py:65-70` · function · ×0 files · ×0 uses

```python
async def post_preview_stop(task_id: TaskId) -> Preview
```

Stop the task's preview with its database and data. Fine when none runs.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/factory_preview.py:29` · constant · ×0 files · ×0 uses

```python
router
```
