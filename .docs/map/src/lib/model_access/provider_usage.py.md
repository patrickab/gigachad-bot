# `src/lib/model_access/provider_usage.py`

Answers how much of each model subscription's quota is used, from genai-host.

Consumes:
- genai-host's `/usage`, of which the fields read are modelled here under the names of `packages/completion-bridge/src/contract.ts`, and `/usage/reset`
- Pi's `auth.json`, to notice that a login changed

Provides:
- The worst limit per window and provider, with the last good report of the same login standing in for an hour
- When a provider's login can be used again, and the redeeming of a banked limit reset

State:
- Last good reports, each with a digest of its login, live in one backend worker's memory

Facts:
- A `/usage` answer that does not fit these models, such as one with an unknown window or reset kind, raises `UsageUnavailable` as a whole
- A change of `auth.json` makes the next fetch bypass genai-host's cache, and a fetch during which it changed is repeated
- A renewed token counts as a new login, so its earlier report no longer stands in
- Forgetting a report after a reset redemption clears it only in the worker that served it

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/model_access/genai_host.py`](genai_host.py.md)

## Imported by

- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../machine_sync/claude_accounts.py.md)
- [`src/lib/threads/limit_resumes.py`](../threads/limit_resumes.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UsageReset`](#interface-UsageReset) | class | ×1 | ×1 |  | `src/lib/model_access/provider_usage.py:39-43` |
| [`UsageUnavailable`](#interface-UsageUnavailable) | class | ×1 | ×2 | The quota could not be read. | `src/lib/model_access/provider_usage.py:86-87` |
| [`forget_report`](#interface-forget_report) | function | ×1 | ×1 | Stop answering the last good report of *provider*, whose quota has changed since. | `src/lib/model_access/provider_usage.py:233-236` |
| [`provider_usage`](#interface-provider_usage) | function | ×1 | ×1 | Usage per provider with a login; *refresh* reads it anew instead of up to a minute old. | `src/lib/model_access/provider_usage.py:239-279` |
| [`redeem_reset`](#interface-redeem_reset) | function | ×1 | ×1 | Spend one banked reset of the Claude login Pi uses; returns Anthropic's result (`reset`, `cooldown`, ...). | `src/lib/model_access/provider_usage.py:178-198` |
| [`UsageBody`](#interface-UsageBody) | class | ×0 | ×0 |  | `src/lib/model_access/provider_usage.py:53-54` |
| [`UsageLimit`](#interface-UsageLimit) | class | ×0 | ×0 |  | `src/lib/model_access/provider_usage.py:32-36` |
| [`UsageReport`](#interface-UsageReport) | class | ×0 | ×0 |  | `src/lib/model_access/provider_usage.py:46-50` |
| [`UsageWindow`](#interface-UsageWindow) | constant | ×0 | ×0 |  | `src/lib/model_access/provider_usage.py:28` |
| [`has_window`](#interface-has_window) | function | ×0 | ×0 | Whether *provider*'s login has a limit over *window*, as last reported. Raises `UsageUnavailable` as `used_up_until`… | `src/lib/model_access/provider_usage.py:170-175` |
| [`provider_reports`](#interface-provider_reports) | function | ×0 | ×0 | One report per configured provider: its worst limit per window, `unavailable` when its endpoint refused. | `src/lib/model_access/provider_usage.py:217-230` |
| [`used_up_until`](#interface-used_up_until) | function | ×0 | ×0 | When *provider*'s login can be used again, None while it can. Limits of a single model do not count. | `src/lib/model_access/provider_usage.py:152-167` |

<a id="interface-UsageReset"></a>

**`UsageReset`** · `src/lib/model_access/provider_usage.py:39-43` · class · ×1 files · ×1 uses

```python
class UsageReset(AnswerModel)
```

<a id="interface-UsageUnavailable"></a>

**`UsageUnavailable`** · `src/lib/model_access/provider_usage.py:86-87` · class · ×1 files · ×2 uses

```python
class UsageUnavailable(RuntimeError)
```

The quota could not be read.

<a id="interface-forget_report"></a>

**`forget_report`** · `src/lib/model_access/provider_usage.py:233-236` · function · ×1 files · ×1 uses

```python
def forget_report(provider: str) -> None
```

Stop answering the last good report of *provider*, whose quota has changed since.

<a id="interface-provider_usage"></a>

**`provider_usage`** · `src/lib/model_access/provider_usage.py:239-279` · function · ×1 files · ×1 uses

```python
def provider_usage(refresh: bool = False) -> dict[str, Any]
```

Usage per provider with a login; *refresh* reads it anew instead of up to a minute old.

While a quota cannot be read, the last good report of the same login stands in for an hour, then the provider is
`unavailable`. A renewed token counts as a new login.

<a id="interface-redeem_reset"></a>

**`redeem_reset`** · `src/lib/model_access/provider_usage.py:178-198` · function · ×1 files · ×1 uses

```python
def redeem_reset(grant_id: str, request_id: str) -> str
```

Spend one banked reset of the Claude login Pi uses; returns Anthropic's result (`reset`, `cooldown`, ...).

A repeated *request_id* redeems once.

<a id="interface-UsageBody"></a>

**`UsageBody`** · `src/lib/model_access/provider_usage.py:53-54` · class · ×0 files · ×0 uses

```python
class UsageBody(ContractModel)
```

<a id="interface-UsageLimit"></a>

**`UsageLimit`** · `src/lib/model_access/provider_usage.py:32-36` · class · ×0 files · ×0 uses

```python
class UsageLimit(ContractModel)
```

<a id="interface-UsageReport"></a>

**`UsageReport`** · `src/lib/model_access/provider_usage.py:46-50` · class · ×0 files · ×0 uses

```python
class UsageReport(ContractModel)
```

<a id="interface-UsageWindow"></a>

**`UsageWindow`** · `src/lib/model_access/provider_usage.py:28` · constant · ×0 files · ×0 uses

```python
UsageWindow
```

<a id="interface-has_window"></a>

**`has_window`** · `src/lib/model_access/provider_usage.py:170-175` · function · ×0 files · ×0 uses

```python
def has_window(provider: str, window: UsageWindow) -> bool
```

Whether *provider*'s login has a limit over *window*, as last reported. Raises `UsageUnavailable` as `used_up_until` does.

<a id="interface-provider_reports"></a>

**`provider_reports`** · `src/lib/model_access/provider_usage.py:217-230` · function · ×0 files · ×0 uses

```python
def provider_reports(usage: UsageBody, now: float) -> list[dict[str, Any]]
```

One report per configured provider: its worst limit per window, `unavailable` when its endpoint refused.

<a id="interface-used_up_until"></a>

**`used_up_until`** · `src/lib/model_access/provider_usage.py:152-167` · function · ×0 files · ×0 uses

```python
def used_up_until(provider: str, refresh: bool = False) -> datetime | None
```

When *provider*'s login can be used again, None while it can. Limits of a single model do not count.

Raises `UsageUnavailable`, also when the provider refused to tell its quota.
