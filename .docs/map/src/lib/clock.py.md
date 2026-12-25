# `src/lib/clock.py`

Gives the current UTC time as an ISO 8601 text.

Provides:
- One timestamp format with an explicit `+00:00` offset

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/lib/project_rename.py`](project_rename.py.md)
- [`src/lib/project_store.py`](project_store.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`utc_now_iso`](#interface-utc_now_iso) | function | ×2 | ×3 | Current UTC time as an ISO 8601 string. | `src/lib/clock.py:6-8` |

<a id="interface-utc_now_iso"></a>

**`utc_now_iso`** · `src/lib/clock.py:6-8` · function · ×2 files · ×3 uses

```python
def utc_now_iso() -> str
```

Current UTC time as an ISO 8601 string.
