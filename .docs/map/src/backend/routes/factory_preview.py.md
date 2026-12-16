# `src/backend/routes/factory_preview.py`

`/api/factory/tasks/{id}/preview*`: start, read and stop the preview of a factory task, for logins with host access.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/factory.py`](factory.py.md)
- [`src/lib/factory_preview.py`](../../lib/factory_preview.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TaskId`](#interface-TaskId) | constant | ×0 | ×0 |  | `src/backend/routes/factory_preview.py:29` |
| [`get_task_preview`](#interface-get_task_preview) | function | ×0 | ×0 |  | `src/backend/routes/factory_preview.py:38-41` |
| [`post_preview_start`](#interface-post_preview_start) | function | ×0 | ×0 | Start the task's preview in an export of its code. One that already starts or serves is answered as it is. | `src/backend/routes/factory_preview.py:45-49` |
| [`post_preview_stop`](#interface-post_preview_stop) | function | ×0 | ×0 | Stop the task's preview with its database and data. Fine when none runs. | `src/backend/routes/factory_preview.py:53-58` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/factory_preview.py:26` |

<a id="interface-TaskId"></a>

**`TaskId`** · `src/backend/routes/factory_preview.py:29` · constant · ×0 files · ×0 uses

```python
TaskId
```

<a id="interface-get_task_preview"></a>

**`get_task_preview`** · `src/backend/routes/factory_preview.py:38-41` · function · ×0 files · ×0 uses

```python
async def get_task_preview(task_id: TaskId) -> Preview | None
```

<a id="interface-post_preview_start"></a>

**`post_preview_start`** · `src/backend/routes/factory_preview.py:45-49` · function · ×0 files · ×0 uses

```python
async def post_preview_start(task_id: TaskId) -> Preview
```

Start the task's preview in an export of its code. One that already starts or serves is answered as it is.

<a id="interface-post_preview_stop"></a>

**`post_preview_stop`** · `src/backend/routes/factory_preview.py:53-58` · function · ×0 files · ×0 uses

```python
async def post_preview_stop(task_id: TaskId) -> Preview
```

Stop the task's preview with its database and data. Fine when none runs.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/factory_preview.py:26` · constant · ×0 files · ×0 uses

```python
router
```
