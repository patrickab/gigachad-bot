# `src/backend/routes/factory.py`

`/api/factory/*`: the factory core's actions for logins with host access (`backend.identity.HOST_CAPABILITY`).

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/lib/factory_images.py`](../../lib/factory_images.py.md)
- [`src/lib/factory_preview.py`](../../lib/factory_preview.py.md)
- [`src/lib/factory_revert.py`](../../lib/factory_revert.py.md)
- [`src/lib/factory_task_code.py`](../../lib/factory_task_code.py.md)
- [`src/lib/git.py`](../../lib/git.py.md)
- [`src/lib/pi_host.py`](../../lib/pi_host.py.md)

## Imported by

- [`src/backend/routes/decisions.py`](decisions.py.md)
- [`src/backend/routes/factory_preview.py`](factory_preview.py.md)
- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factory_result`](#interface-factory_result) | function | ×1 | ×2 | Await a factory call, its refusals as `{"detail": {"code", "message", "detail"?}}`, pi-host's failures escape to… | `src/backend/routes/factory.py:69-77` |
| [`factory_task_ref`](#interface-factory_task_ref) | function | ×1 | ×3 | The task *task_id* (id or unique prefix) as the core and its timeline know it. | `src/backend/routes/factory.py:153-162` |
| [`FACTORY_ERROR_STATUS`](#interface-FACTORY_ERROR_STATUS) | constant | ×0 | ×0 |  | `src/backend/routes/factory.py:43-49` |
| [`FactoryCall`](#interface-FactoryCall) | class | ×0 | ×0 |  | `src/backend/routes/factory.py:54-59` |
| [`TaskId`](#interface-TaskId) | constant | ×0 | ×0 |  | `src/backend/routes/factory.py:51` |
| [`get_actions`](#interface-get_actions) | function | ×0 | ×0 | The core's actions: name -> `{summary, params (JSON schema), mutates}`. | `src/backend/routes/factory.py:135-137` |
| [`get_task_diff`](#interface-get_task_diff) | function | ×0 | ×0 | The task's code against where it branched off its target. | `src/backend/routes/factory.py:166-170` |
| [`login_tag`](#interface-login_tag) | function | ×0 | ×0 | *login* as a one-segment tag: each character the core refuses in a tag replaced by `-`. | `src/backend/routes/factory.py:116-118` |
| [`post_call`](#interface-post_call) | function | ×0 | ×0 | Run the core action *action* with *params* as the Pi session *origin*, if given; the answer is its result. | `src/backend/routes/factory.py:122-131` |
| [`post_image`](#interface-post_image) | function | ×0 | ×0 | Store an image attached to a task's request or message, answer its absolute path. | `src/backend/routes/factory.py:141-150` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/factory.py:41` |

<a id="interface-factory_result"></a>

**`factory_result`** · `src/backend/routes/factory.py:69-77` · function · ×1 files · ×2 uses

```python
async def factory_result[Result](request: Awaitable[Result]) -> Result
```

Await a factory call, its refusals as `{"detail": {"code", "message", "detail"?}}`, pi-host's failures escape to
`UPSTREAM_ERRORS`.

<a id="interface-factory_task_ref"></a>

**`factory_task_ref`** · `src/backend/routes/factory.py:153-162` · function · ×1 files · ×3 uses

```python
async def factory_task_ref(task_id: str) -> FactoryTaskRef
```

The task *task_id* (id or unique prefix) as the core and its timeline know it.

<a id="interface-FACTORY_ERROR_STATUS"></a>

**`FACTORY_ERROR_STATUS`** · `src/backend/routes/factory.py:43-49` · constant · ×0 files · ×0 uses

```python
FACTORY_ERROR_STATUS: dict[pi_host.FactoryErrorCode, int]
```

<a id="interface-FactoryCall"></a>

**`FactoryCall`** · `src/backend/routes/factory.py:54-59` · class · ×0 files · ×0 uses

```python
class FactoryCall(BaseModel)
```

<a id="interface-TaskId"></a>

**`TaskId`** · `src/backend/routes/factory.py:51` · constant · ×0 files · ×0 uses

```python
TaskId
```

<a id="interface-get_actions"></a>

**`get_actions`** · `src/backend/routes/factory.py:135-137` · function · ×0 files · ×0 uses

```python
async def get_actions() -> dict[str, Any]
```

The core's actions: name -> `{summary, params (JSON schema), mutates}`.

<a id="interface-get_task_diff"></a>

**`get_task_diff`** · `src/backend/routes/factory.py:166-170` · function · ×0 files · ×0 uses

```python
async def get_task_diff(task_id: TaskId) -> TaskDiff
```

The task's code against where it branched off its target.

<a id="interface-login_tag"></a>

**`login_tag`** · `src/backend/routes/factory.py:116-118` · function · ×0 files · ×0 uses

```python
def login_tag(login: str) -> str
```

*login* as a one-segment tag: each character the core refuses in a tag replaced by `-`.

<a id="interface-post_call"></a>

**`post_call`** · `src/backend/routes/factory.py:122-131` · function · ×0 files · ×0 uses

```python
async def post_call(body: FactoryCall, identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Any
```

Run the core action *action* with *params* as the Pi session *origin*, if given; the answer is its result.

<a id="interface-post_image"></a>

**`post_image`** · `src/backend/routes/factory.py:141-150` · function · ×0 files · ×0 uses

```python
async def post_image(file: Annotated[UploadFile, File()]) -> dict[str, str]
```

Store an image attached to a task's request or message, answer its absolute path.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/factory.py:41` · constant · ×0 files · ×0 uses

```python
router
```
