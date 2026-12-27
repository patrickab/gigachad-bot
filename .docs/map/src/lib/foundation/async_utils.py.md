# `src/lib/foundation/async_utils.py`

Helper for async code: take a lock per key, so work on the same thing runs one after another.

Provides:
- One asyncio lock per key that frees itself once nobody holds or waits for it

Facts:
- Locks are weakly referenced: the caller must keep the returned lock while using it, or the key gets a new one

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`src/lib/threads/workbench_chats.py`](../threads/workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`KeyedLocks`](#interface-KeyedLocks) | class | ×1 | ×2 | One `asyncio.Lock` per key, forgotten once nobody holds or waits for it. | `src/lib/foundation/async_utils.py:9-19` |

<a id="interface-KeyedLocks"></a>

**`KeyedLocks`** · `src/lib/foundation/async_utils.py:9-19` · class · ×1 files · ×2 uses

```python
class KeyedLocks[K]
```

One `asyncio.Lock` per key, forgotten once nobody holds or waits for it.
