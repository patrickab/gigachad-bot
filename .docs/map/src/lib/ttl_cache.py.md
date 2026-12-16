# `src/lib/ttl_cache.py`

A single value cached for a fixed number of seconds.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/lib/pi_models.py`](pi_models.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TtlCache`](#interface-TtlCache) | class | ×1 | ×2 | Holds the last computed value until it is *seconds* old. A raising compute stores nothing. | `src/lib/ttl_cache.py:12-33` |

<a id="interface-TtlCache"></a>

**`TtlCache`** · `src/lib/ttl_cache.py:12-33` · class · ×1 files · ×2 uses

```python
class TtlCache[T]
```

Holds the last computed value until it is *seconds* old. A raising compute stores nothing.

Holds no lock: concurrent misses compute in parallel and the last one stored wins. Callers that
must serialize the computation wrap it in their own lock.
