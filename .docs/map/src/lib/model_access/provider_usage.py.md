# `src/lib/model_access/provider_usage.py`

Answers how much of each model subscription's quota is used, from genai-host.

Consumes:
- genai-host's `/usage`

Provides:
- The worst limit per window and provider, with the last good report standing in for an hour

State:
- Last good reports live in one backend worker's memory

Facts:
- Forgetting a report after an account switch clears it only in the worker that served the switch

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/model_access/genai_host.py`](genai_host.py.md)

## Imported by

- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../machine_sync/claude_accounts.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UsageUnavailable`](#interface-UsageUnavailable) | class | ×1 | ×2 | genai-host did not answer, or answered something unreadable, and no provider has a recent report. | `src/lib/model_access/provider_usage.py:41-42` |
| [`forget_report`](#interface-forget_report) | function | ×1 | ×2 | Drop the last good report of *provider*: it belongs to another account now. | `src/lib/model_access/provider_usage.py:187-190` |
| [`provider_usage`](#interface-provider_usage) | function | ×1 | ×1 | Usage per provider, the shape the route returns as is. | `src/lib/model_access/provider_usage.py:193-232` |
| [`redeem_reset`](#interface-redeem_reset) | function | ×1 | ×1 | Spend one banked reset of the Claude login Pi uses; returns Anthropic's result (`reset`, `cooldown`, ...). | `src/lib/model_access/provider_usage.py:96-116` |
| [`parse_usage`](#interface-parse_usage) | function | ×0 | ×0 | One report per configured provider: its worst limit per window, `unavailable` when its endpoint refused. | `src/lib/model_access/provider_usage.py:153-172` |
| [`used_up_until`](#interface-used_up_until) | function | ×0 | ×0 | When *provider*'s login can be used again, None while it can. | `src/lib/model_access/provider_usage.py:74-93` |

<a id="interface-UsageUnavailable"></a>

**`UsageUnavailable`** · `src/lib/model_access/provider_usage.py:41-42` · class · ×1 files · ×2 uses

```python
class UsageUnavailable(RuntimeError)
```

genai-host did not answer, or answered something unreadable, and no provider has a recent report.

<a id="interface-forget_report"></a>

**`forget_report`** · `src/lib/model_access/provider_usage.py:187-190` · function · ×1 files · ×2 uses

```python
def forget_report(provider: str) -> None
```

Drop the last good report of *provider*: it belongs to another account now.

<a id="interface-provider_usage"></a>

**`provider_usage`** · `src/lib/model_access/provider_usage.py:193-232` · function · ×1 files · ×1 uses

```python
def provider_usage(refresh: bool = False) -> dict[str, Any]
```

Usage per provider, the shape the route returns as is.

`{"generated_at", "reports": [{"provider", "account", "no_limits", "windows": [window]}]}`,
a window being `{"id", "percent", "resets_in_minutes"}`; a provider whose quota could not be read
additionally carries `"unavailable": true`, with `no_limits` false and no windows, after its last good report
has stood in for an hour.

<a id="interface-redeem_reset"></a>

**`redeem_reset`** · `src/lib/model_access/provider_usage.py:96-116` · function · ×1 files · ×1 uses

```python
def redeem_reset(grant_id: str, request_id: str) -> str
```

Spend one banked reset of the Claude login Pi uses; returns Anthropic's result (`reset`, `cooldown`, ...).

Raises `UsageUnavailable`. A repeated *request_id* redeems once.

<a id="interface-parse_usage"></a>

**`parse_usage`** · `src/lib/model_access/provider_usage.py:153-172` · function · ×0 files · ×0 uses

```python
def parse_usage(payload: object, now: float) -> dict[str, Any]
```

One report per configured provider: its worst limit per window, `unavailable` when its endpoint refused.

<a id="interface-used_up_until"></a>

**`used_up_until`** · `src/lib/model_access/provider_usage.py:74-93` · function · ×0 files · ×0 uses

```python
def used_up_until(provider: str, refresh: bool = False) -> datetime | None
```

When *provider*'s login can be used again, None while it can.

Only limits of the whole account count, not those of a single model. Raises `UsageUnavailable`, also when the provider
refused to tell its quota.
