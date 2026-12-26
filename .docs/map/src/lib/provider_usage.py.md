# `src/lib/provider_usage.py`

Reads how much of each model provider's subscription quota is used, for the app's usage display.

The numbers come from genai-host, the service that asks the providers with Pi's logins. Providers' usage endpoints often refuse for a while, so the last good report stands in for up to an hour.

Consumes:
- genai-host's GET /usage, authorized with its token; it caches answers for 60 s unless asked to refresh

Provides:
- One report per provider with the most used limit per time window and the minutes until it resets
- An unavailable report when a provider's usage endpoint refused and no good report from the last hour is remembered
- An error only when genai-host fails and no provider has a recent report

Invariants:
- The lock covers both the fetch and the update of last good reports, so answers are applied in fetch order

State:
- Last good report per provider, in process memory

Facts:
- Concurrent callers wait for each other's request, which may take up to its 30 s timeout
- A window name missing from the fixed window order is dropped silently, so a provider's new window must be added there
- A provider that genai-host no longer lists loses its remembered report, since its login is gone
- Reports that stand in have their reset countdown reduced by their age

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
| [`forget_report`](#interface-forget_report) | function | ×1 | ×1 | Drop the last good report of *provider*: it belongs to another account now. | `src/lib/provider_usage.py:126-129` |
| [`provider_usage`](#interface-provider_usage) | function | ×1 | ×1 | Usage per provider, the shape the route returns as is. | `src/lib/provider_usage.py:132-171` |
| [`parse_usage`](#interface-parse_usage) | function | ×0 | ×0 | One report per configured provider: its worst limit per window, `unavailable` when its endpoint refused. | `src/lib/provider_usage.py:93-111` |

<a id="interface-UsageUnavailable"></a>

**`UsageUnavailable`** · `src/lib/provider_usage.py:34-35` · class · ×1 files · ×1 uses

```python
class UsageUnavailable(RuntimeError)
```

genai-host did not answer, or answered something unreadable, and no provider has a recent report.

<a id="interface-forget_report"></a>

**`forget_report`** · `src/lib/provider_usage.py:126-129` · function · ×1 files · ×1 uses

```python
def forget_report(provider: str) -> None
```

Drop the last good report of *provider*: it belongs to another account now.

<a id="interface-provider_usage"></a>

**`provider_usage`** · `src/lib/provider_usage.py:132-171` · function · ×1 files · ×1 uses

```python
def provider_usage(refresh: bool = False) -> dict[str, Any]
```

Usage per provider, the shape the route returns as is.

`{"generated_at", "reports": [{"provider", "account", "no_limits", "windows": [window]}]}`,
a window being `{"id", "percent", "resets_in_minutes"}`; a provider whose quota could not be read
additionally carries `"unavailable": true`, with `no_limits` false and no windows, after its last good report
has stood in for an hour.

<a id="interface-parse_usage"></a>

**`parse_usage`** · `src/lib/provider_usage.py:93-111` · function · ×0 files · ×0 uses

```python
def parse_usage(payload: object, now: float) -> dict[str, Any]
```

One report per configured provider: its worst limit per window, `unavailable` when its endpoint refused.
