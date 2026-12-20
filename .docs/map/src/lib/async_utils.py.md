# `src/lib/async_utils.py`

Bridges from blocking code to asyncio.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/http_plumbing.py`](../backend/http_plumbing.py.md)
- [`src/backend/routes/workbench.py`](../backend/routes/workbench.py.md)
- [`src/lib/latex.py`](latex.py.md)
- [`src/lib/sandbox_service.py`](sandbox_service.py.md)
- [`src/lib/thread_imports.py`](thread_imports.py.md)
- [`src/lib/toolcalling.py`](toolcalling.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KeyedLocks`](#interface-KeyedLocks) | class | ×4 | ×8 | One `asyncio.Lock` per key, forgotten once nobody holds or waits for it. | `src/lib/async_utils.py:22-32` |
| [`aiter_in_thread`](#interface-aiter_in_thread) | function | ×2 | ×2 | Iterate a blocking iterable, pulling each item in a worker thread. | `src/lib/async_utils.py:15-19` |

<a id="interface-KeyedLocks"></a>

**`KeyedLocks`** · `src/lib/async_utils.py:22-32` · class · ×4 files · ×8 uses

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
