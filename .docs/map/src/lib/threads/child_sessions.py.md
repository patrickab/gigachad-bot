# `src/lib/threads/child_sessions.py`

Sessions an agent session starts to work for it, each an ordinary thread of the user in its own worktree.

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/foundation/git.py`](../foundation/git.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/limit_resumes.py`](limit_resumes.py.md)
- [`src/lib/threads/own_threads.py`](own_threads.py.md)
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/thread_imports.py`](thread_imports.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)
- [`src/lib/threads/thread_secrets.py`](thread_secrets.py.md)
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)
- [`src/lib/threads/user_threads.py`](user_threads.py.md)
- [`src/lib/threads/workspace_follow_up_store.py`](workspace_follow_up_store.py.md)

## Imported by

- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChildRefused`](#interface-ChildRefused) | class | ×1 | ×1 | The session cannot start or message this child. | `src/lib/threads/child_sessions.py:61-62` |
| [`ChildSession`](#interface-ChildSession) | class | ×1 | ×1 |  | `src/lib/threads/child_sessions.py:65-70` |
| [`FAILURE_SETTLES_AFTER`](#interface-FAILURE_SETTLES_AFTER) | constant | ×0 | ×0 |  | `src/lib/threads/child_sessions.py:53` |
| [`MAX_ANSWER_CHARS`](#interface-MAX_ANSWER_CHARS) | constant | ×0 | ×0 |  | `src/lib/threads/child_sessions.py:51` |
| [`MAX_WORKING_CHILDREN`](#interface-MAX_WORKING_CHILDREN) | constant | ×0 | ×0 |  | `src/lib/threads/child_sessions.py:49` |
| [`POLL_SECONDS`](#interface-POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/child_sessions.py:50` |
| [`START_WAIT_SECONDS`](#interface-START_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/child_sessions.py:55` |
| [`listed`](#interface-listed) | function | ×0 | ×0 |  | `src/lib/threads/child_sessions.py:135-146` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/child_sessions.py:47` |
| [`message`](#interface-message) | function | ×0 | ×0 | Send *text* to the child, after its running turn, and wait for its next result. | `src/lib/threads/child_sessions.py:119-132` |
| [`run_forever`](#interface-run_forever) | function | ×0 | ×0 |  | `src/lib/threads/child_sessions.py:350-351` |
| [`start`](#interface-start) | function | ×0 | ×0 | Start a child on *task* and return its thread id; without a *model* it takes the parent's. | `src/lib/threads/child_sessions.py:89-116` |
| [`tick`](#interface-tick) | function | ×0 | ×0 | Wake every parent whose awaited children stopped or were deleted. | `src/lib/threads/child_sessions.py:196-217` |

<a id="interface-ChildRefused"></a>

**`ChildRefused`** · `src/lib/threads/child_sessions.py:61-62` · class · ×1 files · ×1 uses

```python
class ChildRefused(Exception)
```

The session cannot start or message this child.

<a id="interface-ChildSession"></a>

**`ChildSession`** · `src/lib/threads/child_sessions.py:65-70` · class · ×1 files · ×1 uses

```python
class ChildSession(ContractModel)
```

<a id="interface-FAILURE_SETTLES_AFTER"></a>

**`FAILURE_SETTLES_AFTER`** · `src/lib/threads/child_sessions.py:53` · constant · ×0 files · ×0 uses

```python
FAILURE_SETTLES_AFTER
```

<a id="interface-MAX_ANSWER_CHARS"></a>

**`MAX_ANSWER_CHARS`** · `src/lib/threads/child_sessions.py:51` · constant · ×0 files · ×0 uses

```python
MAX_ANSWER_CHARS
```

<a id="interface-MAX_WORKING_CHILDREN"></a>

**`MAX_WORKING_CHILDREN`** · `src/lib/threads/child_sessions.py:49` · constant · ×0 files · ×0 uses

```python
MAX_WORKING_CHILDREN
```

<a id="interface-POLL_SECONDS"></a>

**`POLL_SECONDS`** · `src/lib/threads/child_sessions.py:50` · constant · ×0 files · ×0 uses

```python
POLL_SECONDS
```

<a id="interface-START_WAIT_SECONDS"></a>

**`START_WAIT_SECONDS`** · `src/lib/threads/child_sessions.py:55` · constant · ×0 files · ×0 uses

```python
START_WAIT_SECONDS
```

<a id="interface-listed"></a>

**`listed`** · `src/lib/threads/child_sessions.py:135-146` · function · ×0 files · ×0 uses

```python
async def listed(pool: ConnectionPool, parent_thread_id: str) -> list[ChildSession]
```

<a id="interface-log"></a>

**`log`** · `src/lib/threads/child_sessions.py:47` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-message"></a>

**`message`** · `src/lib/threads/child_sessions.py:119-132` · function · ×0 files · ×0 uses

```python
async def message(pool: ConnectionPool, parent_thread_id: str, thread_id: str, text: str) -> None
```

Send *text* to the child, after its running turn, and wait for its next result.

<a id="interface-run_forever"></a>

**`run_forever`** · `src/lib/threads/child_sessions.py:350-351` · function · ×0 files · ×0 uses

```python
async def run_forever(pool: ConnectionPool) -> None
```

<a id="interface-start"></a>

**`start`** · `src/lib/threads/child_sessions.py:89-116` · function · ×0 files · ×0 uses

```python
async def start(pool: ConnectionPool, parent_thread_id: str, title: str, task: str, model: str | None) -> str
```

Start a child on *task* and return its thread id; without a *model* it takes the parent's.

<a id="interface-tick"></a>

**`tick`** · `src/lib/threads/child_sessions.py:196-217` · function · ×0 files · ×0 uses

```python
async def tick(pool: ConnectionPool) -> None
```

Wake every parent whose awaited children stopped or were deleted.
