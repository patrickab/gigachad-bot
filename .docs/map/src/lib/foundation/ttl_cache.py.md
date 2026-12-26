# `src/lib/foundation/ttl_cache.py`

A small in-memory cache that keeps one computed value for a fixed number of seconds.

Provides:
- The last value while it is fresh, else a newly computed one; a caller can force a refresh

Invariants:
- A computation that raises stores nothing, so the earlier entry stays as it was

State:
- One value with the time it was stored, per instance and process

Facts:
- It holds no lock: concurrent misses compute in parallel and the last one stored wins, so a caller that must compute once needs its own lock
- A stale value is never served as a fallback: when the computation fails, the error reaches the caller

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`src/lib/model_access/pi_models.py`](../model_access/pi_models.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TtlCache`](#interface-TtlCache) | class | ×2 | ×4 | Holds the last computed value until it is *seconds* old. A raising compute stores nothing. | `src/lib/foundation/ttl_cache.py:12-33` |

<a id="interface-TtlCache"></a>

**`TtlCache`** · `src/lib/foundation/ttl_cache.py:12-33` · class · ×2 files · ×4 uses

```python
class TtlCache[T]
```

Holds the last computed value until it is *seconds* old. A raising compute stores nothing.

Holds no lock: concurrent misses compute in parallel and the last one stored wins. Callers that
must serialize the computation wrap it in their own lock.
