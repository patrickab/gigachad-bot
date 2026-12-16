# `src/lib/provider_usage.py`

Subscription rate-limit usage of Pi's login, read from pi-host's `/usage`.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/pi_host.py`](pi_host.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/models.py`](../backend/routes/models.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UsageUnavailable`](#interface-UsageUnavailable) | class | ×1 | ×1 | pi-host or the provider's usage endpoint did not answer, or answered something unreadable. | `src/lib/provider_usage.py:30-31` |
| [`provider_usage`](#interface-provider_usage) | function | ×1 | ×1 | Usage per account, the shape the route returns as is. | `src/lib/provider_usage.py:115-131` |
| [`parse_usage`](#interface-parse_usage) | function | ×0 | ×0 | One report for the login: its worst limit per window (several 7d limits exist, one per model family). | `src/lib/provider_usage.py:72-94` |

<a id="interface-UsageUnavailable"></a>

**`UsageUnavailable`** · `src/lib/provider_usage.py:30-31` · class · ×1 files · ×1 uses

```python
class UsageUnavailable(RuntimeError)
```

pi-host or the provider's usage endpoint did not answer, or answered something unreadable.

<a id="interface-provider_usage"></a>

**`provider_usage`** · `src/lib/provider_usage.py:115-131` · function · ×1 files · ×1 uses

```python
def provider_usage(refresh: bool = False) -> dict[str, Any]
```

Usage per account, the shape the route returns as is.

`{"generated_at", "reports": [{"provider", "account", "no_limits", "windows": [window]}]}`,
a window being `{"id", "percent", "resets_in_minutes"}`.

<a id="interface-parse_usage"></a>

**`parse_usage`** · `src/lib/provider_usage.py:72-94` · function · ×0 files · ×0 uses

```python
def parse_usage(payload: object, now: float) -> dict[str, Any]
```

One report for the login: its worst limit per window (several 7d limits exist, one per model family).
