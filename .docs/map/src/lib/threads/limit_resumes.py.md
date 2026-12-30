# `src/lib/threads/limit_resumes.py`

Lets the user's threads go on by themselves after a usage limit stopped them.

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/model_access/provider_usage.py`](../model_access/provider_usage.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/own_threads.py`](own_threads.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)
- [`src/lib/threads/thread_tool_status.py`](thread_tool_status.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)

## Imported by

- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/threads/child_sessions.py`](child_sessions.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CONTINUE_MESSAGE`](#interface-CONTINUE_MESSAGE) | constant | ×0 | ×0 |  | `src/lib/threads/limit_resumes.py:31` |
| [`LimitResumes`](#interface-LimitResumes) | class | ×0 | ×0 | Finds the threads a usage limit stopped and sends them on. | `src/lib/threads/limit_resumes.py:53-158` |
| [`LimitWait`](#interface-LimitWait) | class | ×0 | ×0 |  | `src/lib/threads/limit_resumes.py:47-50` |
| [`MAX_FAILURE_AGE`](#interface-MAX_FAILURE_AGE) | constant | ×0 | ×0 |  | `src/lib/threads/limit_resumes.py:36` |
| [`MAX_RESUMES_PER_PASS`](#interface-MAX_RESUMES_PER_PASS) | constant | ×0 | ×0 |  | `src/lib/threads/limit_resumes.py:34` |
| [`POLL_SECONDS`](#interface-POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/limit_resumes.py:32` |
| [`QUOTA_SETTLES_AFTER`](#interface-QUOTA_SETTLES_AFTER) | constant | ×0 | ×0 |  | `src/lib/threads/limit_resumes.py:38` |
| [`STATUS_KEY`](#interface-STATUS_KEY) | constant | ×0 | ×0 |  | `src/lib/threads/limit_resumes.py:41` |
| [`STATUS_SERVER`](#interface-STATUS_SERVER) | constant | ×0 | ×0 |  | `src/lib/threads/limit_resumes.py:40` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/threads/limit_resumes.py:29` |
| [`run_forever`](#interface-run_forever) | function | ×0 | ×0 |  | `src/lib/threads/limit_resumes.py:187-189` |
| [`waiting_thread_ids`](#interface-waiting_thread_ids) | function | ×0 | ×0 | The threads that go on by themselves once there is quota. | `src/lib/threads/limit_resumes.py:161-164` |

<a id="interface-CONTINUE_MESSAGE"></a>

**`CONTINUE_MESSAGE`** · `src/lib/threads/limit_resumes.py:31` · constant · ×0 files · ×0 uses

```python
CONTINUE_MESSAGE
```

<a id="interface-LimitResumes"></a>

**`LimitResumes`** · `src/lib/threads/limit_resumes.py:53-158` · class · ×0 files · ×0 uses

```python
class LimitResumes
```

Finds the threads a usage limit stopped and sends them on.

<a id="interface-LimitWait"></a>

**`LimitWait`** · `src/lib/threads/limit_resumes.py:47-50` · class · ×0 files · ×0 uses

```python
class LimitWait
```

<a id="interface-MAX_FAILURE_AGE"></a>

**`MAX_FAILURE_AGE`** · `src/lib/threads/limit_resumes.py:36` · constant · ×0 files · ×0 uses

```python
MAX_FAILURE_AGE
```

<a id="interface-MAX_RESUMES_PER_PASS"></a>

**`MAX_RESUMES_PER_PASS`** · `src/lib/threads/limit_resumes.py:34` · constant · ×0 files · ×0 uses

```python
MAX_RESUMES_PER_PASS
```

<a id="interface-POLL_SECONDS"></a>

**`POLL_SECONDS`** · `src/lib/threads/limit_resumes.py:32` · constant · ×0 files · ×0 uses

```python
POLL_SECONDS
```

<a id="interface-QUOTA_SETTLES_AFTER"></a>

**`QUOTA_SETTLES_AFTER`** · `src/lib/threads/limit_resumes.py:38` · constant · ×0 files · ×0 uses

```python
QUOTA_SETTLES_AFTER
```

<a id="interface-STATUS_KEY"></a>

**`STATUS_KEY`** · `src/lib/threads/limit_resumes.py:41` · constant · ×0 files · ×0 uses

```python
STATUS_KEY
```

<a id="interface-STATUS_SERVER"></a>

**`STATUS_SERVER`** · `src/lib/threads/limit_resumes.py:40` · constant · ×0 files · ×0 uses

```python
STATUS_SERVER
```

<a id="interface-log"></a>

**`log`** · `src/lib/threads/limit_resumes.py:29` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-run_forever"></a>

**`run_forever`** · `src/lib/threads/limit_resumes.py:187-189` · function · ×0 files · ×0 uses

```python
async def run_forever(pool: ConnectionPool) -> None
```

<a id="interface-waiting_thread_ids"></a>

**`waiting_thread_ids`** · `src/lib/threads/limit_resumes.py:161-164` · function · ×0 files · ×0 uses

```python
def waiting_thread_ids(pool: ConnectionPool) -> set[str]
```

The threads that go on by themselves once there is quota.
