# `src/lib/async_utils.py`

Helpers for async code: iterate a blocking source without blocking, and take a lock per key.

Provides:
- Async iteration over a blocking iterable, each item pulled in a worker thread
- One asyncio lock per key that frees itself once nobody holds or waits for it

Facts:
- Locks are weakly referenced: the caller must keep the returned lock while using it, or the key gets a new one
- Consecutive items may be pulled on different threads, so the iterable must not depend on thread identity

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/http_plumbing.py`](../backend/http_plumbing.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/latex.py`](latex.py.md)
- [`src/lib/sandbox_service.py`](sandbox_service.py.md)
- [`src/lib/toolcalling.py`](toolcalling.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KeyedLocks`](#interface-KeyedLocks) | class | ×3 | ×6 | One `asyncio.Lock` per key, forgotten once nobody holds or waits for it. | `src/lib/async_utils.py:22-32` |
| [`aiter_in_thread`](#interface-aiter_in_thread) | function | ×2 | ×2 | Iterate a blocking iterable, pulling each item in a worker thread. | `src/lib/async_utils.py:15-19` |

<a id="interface-KeyedLocks"></a>

**`KeyedLocks`** · `src/lib/async_utils.py:22-32` · class · ×3 files · ×6 uses

```python
class KeyedLocks[K]
```

One `asyncio.Lock` per key, forgotten once nobody holds or waits for it.

<a id="interface-aiter_in_thread"></a>

**`aiter_in_thread`** · `src/lib/async_utils.py:15-19` · function · ×2 files · ×2 uses

```python
async def aiter_in_thread[T](iterable: Iterable[T]) -> AsyncIterator[T]
```

Iterate a blocking iterable, pulling each item in a worker thread.
