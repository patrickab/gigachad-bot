# `src/backend/routes/scheduled_tasks.py`

HTTP API to list, create, change, delete and run the user's scheduled agent tasks.

Consumes:
- `lib.threads.scheduled_tasks` for the user's stored tasks and `task_scheduler` to start a run

Provides:
- Routes under `/api/scheduled-tasks`, including a task's runs and running one now beside its schedule
- An unknown task answers 404, a refused definition 422 and a running task 409

Invariants:
- Every route needs host access and works on the requesting user's tasks only

Facts:
- Running now answers 409 when the task's thread is foreign to this instance, as in a preview

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/foundation/upstream.py`](../../lib/foundation/upstream.py.md)
- [`src/lib/threads/scheduled_tasks.py`](../../lib/threads/scheduled_tasks.py.md)
- [`src/lib/threads/task_scheduler.py`](../../lib/threads/task_scheduler.py.md)

## Imported by

- [`src/backend/routes/tool_server.py`](tool_server.py.md)
- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REFUSALS`](#interface-REFUSALS) | constant | ×1 | ×3 |  | `src/backend/routes/scheduled_tasks.py:18` |
| [`EnabledBody`](#interface-EnabledBody) | class | ×0 | ×0 |  | `src/backend/routes/scheduled_tasks.py:28-29` |
| [`Tasks`](#interface-Tasks) | constant | ×0 | ×0 |  | `src/backend/routes/scheduled_tasks.py:25` |
| [`delete_task`](#interface-delete_task) | function | ×0 | ×0 |  | `src/backend/routes/scheduled_tasks.py:57-59` |
| [`get_runs`](#interface-get_runs) | function | ×0 | ×0 |  | `src/backend/routes/scheduled_tasks.py:63-65` |
| [`get_scheduled_tasks`](#interface-get_scheduled_tasks) | function | ×0 | ×0 |  | `src/backend/routes/scheduled_tasks.py:21-22` |
| [`get_tasks`](#interface-get_tasks) | function | ×0 | ×0 |  | `src/backend/routes/scheduled_tasks.py:33-34` |
| [`post_run`](#interface-post_run) | function | ×0 | ×0 | Run the task now, beside its schedule. | `src/backend/routes/scheduled_tasks.py:69-76` |
| [`post_task`](#interface-post_task) | function | ×0 | ×0 |  | `src/backend/routes/scheduled_tasks.py:38-40` |
| [`put_enabled`](#interface-put_enabled) | function | ×0 | ×0 |  | `src/backend/routes/scheduled_tasks.py:51-53` |
| [`put_task`](#interface-put_task) | function | ×0 | ×0 | Replace what the task does. A paused task stays paused; a single run that is over starts anew with a new time. | `src/backend/routes/scheduled_tasks.py:44-47` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/scheduled_tasks.py:16` |

<a id="interface-REFUSALS"></a>

**`REFUSALS`** · `src/backend/routes/scheduled_tasks.py:18` · constant · ×1 files · ×3 uses

```python
REFUSALS
```

<a id="interface-EnabledBody"></a>

**`EnabledBody`** · `src/backend/routes/scheduled_tasks.py:28-29` · class · ×0 files · ×0 uses

```python
class EnabledBody(ContractModel)
```

<a id="interface-Tasks"></a>

**`Tasks`** · `src/backend/routes/scheduled_tasks.py:25` · constant · ×0 files · ×0 uses

```python
Tasks
```

<a id="interface-delete_task"></a>

**`delete_task`** · `src/backend/routes/scheduled_tasks.py:57-59` · function · ×0 files · ×0 uses

```python
def delete_task(task_id: UUID, tasks: Tasks) -> None
```

<a id="interface-get_runs"></a>

**`get_runs`** · `src/backend/routes/scheduled_tasks.py:63-65` · function · ×0 files · ×0 uses

```python
def get_runs(task_id: UUID, tasks: Tasks) -> list[TaskRun]
```

<a id="interface-get_scheduled_tasks"></a>

**`get_scheduled_tasks`** · `src/backend/routes/scheduled_tasks.py:21-22` · function · ×0 files · ×0 uses

```python
def get_scheduled_tasks(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> ScheduledTasks
```

<a id="interface-get_tasks"></a>

**`get_tasks`** · `src/backend/routes/scheduled_tasks.py:33-34` · function · ×0 files · ×0 uses

```python
def get_tasks(tasks: Tasks) -> list[ScheduledTask]
```

<a id="interface-post_run"></a>

**`post_run`** · `src/backend/routes/scheduled_tasks.py:69-76` · function · ×0 files · ×0 uses

```python
async def post_run(task_id: UUID, tasks: Tasks) -> ScheduledTask
```

Run the task now, beside its schedule.

<a id="interface-post_task"></a>

**`post_task`** · `src/backend/routes/scheduled_tasks.py:38-40` · function · ×0 files · ×0 uses

```python
def post_task(body: TaskDefinition, tasks: Tasks) -> ScheduledTask
```

<a id="interface-put_enabled"></a>

**`put_enabled`** · `src/backend/routes/scheduled_tasks.py:51-53` · function · ×0 files · ×0 uses

```python
def put_enabled(task_id: UUID, body: EnabledBody, tasks: Tasks) -> ScheduledTask
```

<a id="interface-put_task"></a>

**`put_task`** · `src/backend/routes/scheduled_tasks.py:44-47` · function · ×0 files · ×0 uses

```python
def put_task(task_id: UUID, body: TaskDefinition, tasks: Tasks) -> ScheduledTask
```

Replace what the task does. A paused task stays paused; a single run that is over starts anew with a new time.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/scheduled_tasks.py:16` · constant · ×0 files · ×0 uses

```python
router
```
