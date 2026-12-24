# `src/lib/provider_usage.py`

Subscription quota usage of Pi's logins, read from genai-host's `/usage`.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/genai_host.py`](genai_host.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/models.py`](../backend/routes/models.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UsageUnavailable`](#interface-UsageUnavailable) | class | ×1 | ×1 | genai-host did not answer, or answered something unreadable, and no provider has a recent report. | `src/lib/provider_usage.py:34-35` |
| [`provider_usage`](#interface-provider_usage) | function | ×1 | ×1 | Usage per provider, the shape the route returns as is. | `src/lib/provider_usage.py:123-161` |
| [`parse_usage`](#interface-parse_usage) | function | ×0 | ×0 | One report per configured provider: its worst limit per window, `unavailable` when its endpoint refused. | `src/lib/provider_usage.py:93-108` |

<a id="interface-UsageUnavailable"></a>

**`UsageUnavailable`** · `src/lib/provider_usage.py:34-35` · class · ×1 files · ×1 uses

```python
class UsageUnavailable(RuntimeError)
```

genai-host did not answer, or answered something unreadable, and no provider has a recent report.

<a id="interface-provider_usage"></a>

**`provider_usage`** · `src/lib/provider_usage.py:123-161` · function · ×1 files · ×1 uses

```python
def provider_usage(refresh: bool = False) -> dict[str, Any]
```

Usage per provider, the shape the route returns as is.

`{"generated_at", "reports": [{"provider", "account", "no_limits", "windows": [window]}]}`,
a window being `{"id", "percent", "resets_in_minutes"}`; a provider whose quota could not be read
carries `"unavailable": true` instead, after its last good report has stood in for an hour.

<a id="interface-parse_usage"></a>

**`parse_usage`** · `src/lib/provider_usage.py:93-108` · function · ×0 files · ×0 uses

```python
def parse_usage(payload: object, now: float) -> dict[str, Any]
```

One report per configured provider: its worst limit per window, `unavailable` when its endpoint refused.
