# `src/lib/machine_sync/claude_api_keys.py`

Keeps the API keys of the user's Claude accounts, whose credits pay once every subscription is used up.

It stores one key per account with its monthly credit, estimates what is left from the calls recorded here, and exchanges keys, spending and the latest limit finding between the user's hosts. It also carries the finding of the one host allowed to switch accounts: until when all accounts are used up.

Consumes:
- Database tables for keys, daily spending and the limit finding, and this host's id from `usage_feed`
- The other hosts' addresses and their `/api/machines/claude-api-keys` and `/api/machines/claude-limit` endpoints

Provides:
- Saving, removing and listing keys with estimated spend, renewal date and exhaustion
- A key with credit left, preferring a given account, or none
- Recording spend and refusals, and publishing or asking for the all-used-up finding
- Both sides of the host exchange and the loop that runs it every 30 s

Invariants:
- Keys travel only in answers to a host that asked, never unsolicited, since that could reach a machine that merely looks like a host
- A removed key stays as a row with no key, so the removal spreads instead of the key returning
- A key change is dated after the previous one even when another host's clock is ahead

Facts:
- The spend estimate counts only calls made through gigachad
- A refusal also lapses at the calendar month's start, because a Console spend limit ends then
- Merging takes the newer key and, per account, host and day, the larger spend, so repeated exchanges count nothing twice
- Spend rows are merged in a fixed order, else two concurrent exchanges could deadlock
- Failures are logged by error type only, since the text could quote an answer

## Directory

- [`src/lib/machine_sync/`](../machine_sync.md)

## Imports

- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/machine_sync/machines.py`](machines.py.md)

## Imported by

- [`src/backend/routes/machines.py`](../../backend/routes/machines.py.md)
- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](claude_accounts.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ApiCredit`](#interface-ApiCredit) | class | ×0 | ×0 | An account's key as the owner sees it. `spent_usd` counts only calls made through gigachad. | `src/lib/machine_sync/claude_api_keys.py:36-45` |
| [`DaySpend`](#interface-DaySpend) | class | ×0 | ×0 |  | `src/lib/machine_sync/claude_api_keys.py:78-82` |
| [`Exchange`](#interface-Exchange) | class | ×0 | ×0 | The answer to a host that asked. | `src/lib/machine_sync/claude_api_keys.py:92-99` |
| [`Finding`](#interface-Finding) | class | ×0 | ×0 | Until when all accounts are used up, None while one has room. | `src/lib/machine_sync/claude_api_keys.py:85-89` |
| [`HeldKey`](#interface-HeldKey) | class | ×0 | ×0 | What a host tells of a key when it asks another one. | `src/lib/machine_sync/claude_api_keys.py:71-75` |
| [`KeyUnknown`](#interface-KeyUnknown) | class | ×0 | ×0 |  | `src/lib/machine_sync/claude_api_keys.py:105-106` |
| [`OTHER_HOST_SECONDS`](#interface-OTHER_HOST_SECONDS) | constant | ×0 | ×0 |  | `src/lib/machine_sync/claude_api_keys.py:32` |
| [`SpendableKey`](#interface-SpendableKey) | class | ×0 | ×0 |  | `src/lib/machine_sync/claude_api_keys.py:48-51` |
| [`StoredKey`](#interface-StoredKey) | class | ×0 | ×0 | A key on its way to another host; `api_key` is None once removed. | `src/lib/machine_sync/claude_api_keys.py:54-68` |
| [`all_used_up_until`](#interface-all_used_up_until) | function | ×0 | ×0 | Until when all accounts are used up, as the host that may switch them last found; None while one may have room. | `src/lib/machine_sync/claude_api_keys.py:240-246` |
| [`ask_other_hosts`](#interface-ask_other_hosts) | function | ×0 | ×0 | Have the host that may switch accounts look now and take over its finding; whether it answered. | `src/lib/machine_sync/claude_api_keys.py:336-364` |
| [`credit_cycle`](#interface-credit_cycle) | function | ×0 | ×0 | Start and end of the credit month *now* lies in. A day the month lacks is its last one. | `src/lib/machine_sync/claude_api_keys.py:113-120` |
| [`credits_of`](#interface-credits_of) | function | ×0 | ×0 |  | `src/lib/machine_sync/claude_api_keys.py:123-126` |
| [`finding`](#interface-finding) | function | ×0 | ×0 |  | `src/lib/machine_sync/claude_api_keys.py:235-237` |
| [`held`](#interface-held) | function | ×0 | ×0 | The keys this host holds by account, removed ones too, without the keys themselves. | `src/lib/machine_sync/claude_api_keys.py:249-255` |
| [`key_to_spend`](#interface-key_to_spend) | function | ×0 | ×0 | A key with credit left, *first_account*'s if it has one; None when no credit is left anywhere. | `src/lib/machine_sync/claude_api_keys.py:185-197` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/machine_sync/claude_api_keys.py:25` |
| [`mark_exhausted`](#interface-mark_exhausted) | function | ×0 | ×0 | Leave the key saved at *saved_at* alone until it may have credit again. One that replaced it stays usable. | `src/lib/machine_sync/claude_api_keys.py:210-215` |
| [`newer_than`](#interface-newer_than) | function | ×0 | ×0 | The keys this host has newer than *theirs*, and all spending a credit month can still count. | `src/lib/machine_sync/claude_api_keys.py:264-275` |
| [`note_finding`](#interface-note_finding) | function | ×0 | ×0 | Tell every host what the one that may switch accounts found. | `src/lib/machine_sync/claude_api_keys.py:218-225` |
| [`record_spend`](#interface-record_spend) | function | ×0 | ×0 |  | `src/lib/machine_sync/claude_api_keys.py:200-207` |
| [`remove_key`](#interface-remove_key) | function | ×0 | ×0 | Forget the account's key, on every host. | `src/lib/machine_sync/claude_api_keys.py:173-182` |
| [`save_key`](#interface-save_key) | function | ×0 | ×0 | Give *account* this key, replacing the one it had. | `src/lib/machine_sync/claude_api_keys.py:160-170` |
| [`sync_forever`](#interface-sync_forever) | function | ×0 | ×0 | Keep the keys and what they paid for the same on every host. | `src/lib/machine_sync/claude_api_keys.py:367-377` |
| [`take_over`](#interface-take_over) | function | ×0 | ×0 | Keep what is newer in *incoming*. | `src/lib/machine_sync/claude_api_keys.py:278-306` |

<a id="interface-ApiCredit"></a>

**`ApiCredit`** · `src/lib/machine_sync/claude_api_keys.py:36-45` · class · ×0 files · ×0 uses

```python
class ApiCredit(BaseModel)
```

An account's key as the owner sees it. `spent_usd` counts only calls made through gigachad.

<a id="interface-DaySpend"></a>

**`DaySpend`** · `src/lib/machine_sync/claude_api_keys.py:78-82` · class · ×0 files · ×0 uses

```python
class DaySpend(BaseModel)
```

<a id="interface-Exchange"></a>

**`Exchange`** · `src/lib/machine_sync/claude_api_keys.py:92-99` · class · ×0 files · ×0 uses

```python
class Exchange(BaseModel)
```

The answer to a host that asked.

<a id="interface-Finding"></a>

**`Finding`** · `src/lib/machine_sync/claude_api_keys.py:85-89` · class · ×0 files · ×0 uses

```python
class Finding(BaseModel)
```

Until when all accounts are used up, None while one has room.

<a id="interface-HeldKey"></a>

**`HeldKey`** · `src/lib/machine_sync/claude_api_keys.py:71-75` · class · ×0 files · ×0 uses

```python
class HeldKey(BaseModel)
```

What a host tells of a key when it asks another one.

<a id="interface-KeyUnknown"></a>

**`KeyUnknown`** · `src/lib/machine_sync/claude_api_keys.py:105-106` · class · ×0 files · ×0 uses

```python
class KeyUnknown(Exception)
```

<a id="interface-OTHER_HOST_SECONDS"></a>

**`OTHER_HOST_SECONDS`** · `src/lib/machine_sync/claude_api_keys.py:32` · constant · ×0 files · ×0 uses

```python
OTHER_HOST_SECONDS
```

<a id="interface-SpendableKey"></a>

**`SpendableKey`** · `src/lib/machine_sync/claude_api_keys.py:48-51` · class · ×0 files · ×0 uses

```python
class SpendableKey(BaseModel)
```

<a id="interface-StoredKey"></a>

**`StoredKey`** · `src/lib/machine_sync/claude_api_keys.py:54-68` · class · ×0 files · ×0 uses

```python
class StoredKey(BaseModel)
```

A key on its way to another host; `api_key` is None once removed.

<a id="interface-all_used_up_until"></a>

**`all_used_up_until`** · `src/lib/machine_sync/claude_api_keys.py:240-246` · function · ×0 files · ×0 uses

```python
def all_used_up_until(pool: ConnectionPool) -> datetime | None
```

Until when all accounts are used up, as the host that may switch them last found; None while one may have room.

<a id="interface-ask_other_hosts"></a>

**`ask_other_hosts`** · `src/lib/machine_sync/claude_api_keys.py:336-364` · function · ×0 files · ×0 uses

```python
async def ask_other_hosts(pool: ConnectionPool) -> bool
```

Have the host that may switch accounts look now and take over its finding; whether it answered.

<a id="interface-credit_cycle"></a>

**`credit_cycle`** · `src/lib/machine_sync/claude_api_keys.py:113-120` · function · ×0 files · ×0 uses

```python
def credit_cycle(renewal_day: int, now: datetime) -> tuple[datetime, datetime]
```

Start and end of the credit month *now* lies in. A day the month lacks is its last one.

<a id="interface-credits_of"></a>

**`credits_of`** · `src/lib/machine_sync/claude_api_keys.py:123-126` · function · ×0 files · ×0 uses

```python
def credits_of(pool: ConnectionPool, now: datetime | None = None) -> list[ApiCredit]
```

<a id="interface-finding"></a>

**`finding`** · `src/lib/machine_sync/claude_api_keys.py:235-237` · function · ×0 files · ×0 uses

```python
def finding(pool: ConnectionPool) -> Finding | None
```

<a id="interface-held"></a>

**`held`** · `src/lib/machine_sync/claude_api_keys.py:249-255` · function · ×0 files · ×0 uses

```python
def held(pool: ConnectionPool) -> dict[str, HeldKey]
```

The keys this host holds by account, removed ones too, without the keys themselves.

<a id="interface-key_to_spend"></a>

**`key_to_spend`** · `src/lib/machine_sync/claude_api_keys.py:185-197` · function · ×0 files · ×0 uses

```python
def key_to_spend(pool: ConnectionPool, first_account: str | None = None) -> SpendableKey | None
```

A key with credit left, *first_account*'s if it has one; None when no credit is left anywhere.

<a id="interface-log"></a>

**`log`** · `src/lib/machine_sync/claude_api_keys.py:25` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-mark_exhausted"></a>

**`mark_exhausted`** · `src/lib/machine_sync/claude_api_keys.py:210-215` · function · ×0 files · ×0 uses

```python
def mark_exhausted(pool: ConnectionPool, account: str, saved_at: datetime) -> None
```

Leave the key saved at *saved_at* alone until it may have credit again. One that replaced it stays usable.

<a id="interface-newer_than"></a>

**`newer_than`** · `src/lib/machine_sync/claude_api_keys.py:264-275` · function · ×0 files · ×0 uses

```python
def newer_than(pool: ConnectionPool, theirs: dict[str, HeldKey]) -> Exchange
```

The keys this host has newer than *theirs*, and all spending a credit month can still count.

<a id="interface-note_finding"></a>

**`note_finding`** · `src/lib/machine_sync/claude_api_keys.py:218-225` · function · ×0 files · ×0 uses

```python
def note_finding(pool: ConnectionPool, used_up_until: datetime | None) -> None
```

Tell every host what the one that may switch accounts found.

<a id="interface-record_spend"></a>

**`record_spend`** · `src/lib/machine_sync/claude_api_keys.py:200-207` · function · ×0 files · ×0 uses

```python
def record_spend(pool: ConnectionPool, account: str, usd: float) -> None
```

<a id="interface-remove_key"></a>

**`remove_key`** · `src/lib/machine_sync/claude_api_keys.py:173-182` · function · ×0 files · ×0 uses

```python
def remove_key(pool: ConnectionPool, account: str) -> None
```

Forget the account's key, on every host.

<a id="interface-save_key"></a>

**`save_key`** · `src/lib/machine_sync/claude_api_keys.py:160-170` · function · ×0 files · ×0 uses

```python
def save_key(pool: ConnectionPool, account: str, key: SecretStr, monthly_usd: float, renewal_day: int) -> None
```

Give *account* this key, replacing the one it had.

<a id="interface-sync_forever"></a>

**`sync_forever`** · `src/lib/machine_sync/claude_api_keys.py:367-377` · function · ×0 files · ×0 uses

```python
async def sync_forever(pool: ConnectionPool) -> None
```

Keep the keys and what they paid for the same on every host.

<a id="interface-take_over"></a>

**`take_over`** · `src/lib/machine_sync/claude_api_keys.py:278-306` · function · ×0 files · ×0 uses

```python
def take_over(pool: ConnectionPool, incoming: Exchange) -> None
```

Keep what is newer in *incoming*.
