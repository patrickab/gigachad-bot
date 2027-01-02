# `src/lib/machine_sync/claude_accounts.py`

Switches, adds and removes the owner's Claude subscriptions, of which Pi uses one at a time.

The unused logins are parked beside the active one. Once the account in use reaches its limit, Pi is moved to another one, and only when none has room does a call get an API key.

Consumes:
- Pi's `auth.json` and Claude account names through login_sync, and genai-host's login renewal
- Quota reports from provider_usage and API keys from claude_api_keys

Provides:
- Account list, switch with rollback when the renewal is refused, add and remove
- The automatic switch away from a used-up account, and the answer to a call that reached the limit
- A switch after a refused call also while the quota cannot be read

State:
- Table `claude_account_limits`: per account until when it rests and whether it has a 5 h window
- Table `claude_limit_look`: when a look was asked and answered, and what it found
- In the watching process: the owner's choice held for 15 min, and the guessed rests

Facts:
- Account names are asked for before Pi's `auth.json` lock is taken (`edited_logins_after`), because a starting Pi waits only 200 ms for that lock
- With the quota unreadable and no earlier finding still valid, a refused call moves Pi to the next candidate, unless the account in use was chosen under 1 min ago or the owner's choice is held
- The account left that way rests 5 min in memory only: a guess never counts towards all accounts being used up, so it lends no API key
- A new login whose account Anthropic does not tell is parked under an `Unnamed sign-in` name; listing the accounts moves it to its account until it expires
- A login that only got its name does not count as the owner's choice of account
- The functions that are not async block and must run in a worker thread of the event loop

## Directory

- [`src/lib/machine_sync/`](../machine_sync.md)

## Imports

- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/foundation/file_lock.py`](../foundation/file_lock.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/machine_sync/claude_api_keys.py`](claude_api_keys.py.md)
- [`src/lib/machine_sync/login_sync.py`](login_sync.py.md)
- [`src/lib/model_access/genai_host.py`](../model_access/genai_host.py.md)
- [`src/lib/model_access/provider_usage.py`](../model_access/provider_usage.py.md)

## Imported by

- [`src/backend/routes/machines.py`](../../backend/routes/machines.py.md)
- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AccountRefused`](#interface-AccountRefused) | class | ×2 | ×2 | The change is not possible with the logins as they are; the text says why. | `src/lib/machine_sync/claude_accounts.py:102-103` |
| [`AccountUnknown`](#interface-AccountUnknown) | class | ×1 | ×1 | No parked login has this name. | `src/lib/machine_sync/claude_accounts.py:98-99` |
| [`ClaudeAccounts`](#interface-ClaudeAccounts) | class | ×1 | ×1 |  | `src/lib/machine_sync/claude_accounts.py:79-81` |
| [`ProfileUnavailable`](login_sync.py.md#interface-ProfileUnavailable) | re-export | ×1 | ×1 | from src/lib/machine_sync/login_sync.py | `src/lib/machine_sync/claude_accounts.py:34` |
| [`LimitWatch`](#interface-LimitWatch) | class | ×0 | ×0 | Moves Pi to another account when the one it uses has reached its limit. | `src/lib/machine_sync/claude_accounts.py:299-472` |
| [`Relief`](#interface-Relief) | class | ×0 | ×0 | What a call that reached the limit does next: repeat with `key` until `until`, or without one on Pi's login. | `src/lib/machine_sync/claude_accounts.py:84-95` |
| [`accounts`](#interface-accounts) | function | ×0 | ×0 |  | `src/lib/machine_sync/claude_accounts.py:126-131` |
| [`add_login`](#interface-add_login) | function | ×0 | ×0 | Park a newly signed in login, or have Pi use it when it has none or an older one of the same account. | `src/lib/machine_sync/claude_accounts.py:176-201` |
| [`can_lend`](#interface-can_lend) | function | ×0 | ×0 | Whether a refused call would get an API key now: all accounts are used up and a key has credit left. | `src/lib/machine_sync/claude_accounts.py:601-605` |
| [`leave_used_up_forever`](#interface-leave_used_up_forever) | function | ×0 | ×0 | Keep Pi off used-up accounts while it is this host's *turn*, in one backend process at a time. | `src/lib/machine_sync/claude_accounts.py:475-486` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/machine_sync/claude_accounts.py:56` |
| [`look_and_answer`](#interface-look_and_answer) | function | ×0 | ×0 | Have *watch* look and note the outcome for the calls that wait for it. | `src/lib/machine_sync/claude_accounts.py:489-507` |
| [`look_for_other_host`](#interface-look_for_other_host) | function | ×0 | ×0 | What this host finds now that a call was refused on another one; None unless it may switch accounts. | `src/lib/machine_sync/claude_accounts.py:608-614` |
| [`relieve`](#interface-relieve) | function | ×0 | ×0 | Find a call that Anthropic refused for its limit another way: another account, else an API key with credit left. | `src/lib/machine_sync/claude_accounts.py:529-549` |
| [`remove`](#interface-remove) | function | ×0 | ×0 | Forget the parked login *name*, on every host. | `src/lib/machine_sync/claude_accounts.py:252-259` |
| [`switch`](#interface-switch) | function | ×0 | ×0 | Have Pi use the parked login *name* and park the one it used. | `src/lib/machine_sync/claude_accounts.py:143-173` |
| [`while_active`](#interface-while_active) | function | ×0 | ×0 | Hold off a switch during the block; raises `AccountRefused` when Pi uses another account than *name*. | `src/lib/machine_sync/claude_accounts.py:135-140` |

<a id="interface-AccountRefused"></a>

**`AccountRefused`** · `src/lib/machine_sync/claude_accounts.py:102-103` · class · ×2 files · ×2 uses

```python
class AccountRefused(Exception)
```

The change is not possible with the logins as they are; the text says why.

<a id="interface-AccountUnknown"></a>

**`AccountUnknown`** · `src/lib/machine_sync/claude_accounts.py:98-99` · class · ×1 files · ×1 uses

```python
class AccountUnknown(Exception)
```

No parked login has this name.

<a id="interface-ClaudeAccounts"></a>

**`ClaudeAccounts`** · `src/lib/machine_sync/claude_accounts.py:79-81` · class · ×1 files · ×1 uses

```python
class ClaudeAccounts(BaseModel)
```

<a id="interface-ProfileUnavailable"></a>

**`ProfileUnavailable`** · `src/lib/machine_sync/claude_accounts.py:34` · re-export · ×1 files · ×1 uses

Defined in [`src/lib/machine_sync/login_sync.py`](login_sync.py.md#interface-ProfileUnavailable)

<a id="interface-LimitWatch"></a>

**`LimitWatch`** · `src/lib/machine_sync/claude_accounts.py:299-472` · class · ×0 files · ×0 uses

```python
class LimitWatch
```

Moves Pi to another account when the one it uses has reached its limit.

Accounts with a 5 h window come first, since what is left of a window is lost at its reset; those with a weekly limit
alone fill the gaps, and Pi leaves them again once a 5 h window has reset.

<a id="interface-Relief"></a>

**`Relief`** · `src/lib/machine_sync/claude_accounts.py:84-95` · class · ×0 files · ×0 uses

```python
class Relief(BaseModel)
```

What a call that reached the limit does next: repeat with `key` until `until`, or without one on Pi's login.

<a id="interface-accounts"></a>

**`accounts`** · `src/lib/machine_sync/claude_accounts.py:126-131` · function · ×0 files · ×0 uses

```python
def accounts(pool: ConnectionPool) -> ClaudeAccounts
```

<a id="interface-add_login"></a>

**`add_login`** · `src/lib/machine_sync/claude_accounts.py:176-201` · function · ×0 files · ×0 uses

```python
def add_login(pool: ConnectionPool, raw_login: object) -> None
```

Park a newly signed in login, or have Pi use it when it has none or an older one of the same account.

While Anthropic does not say whose login it is, it is kept without a name, which `accounts` finds until it expires.

<a id="interface-can_lend"></a>

**`can_lend`** · `src/lib/machine_sync/claude_accounts.py:601-605` · function · ×0 files · ×0 uses

```python
def can_lend(pool: ConnectionPool) -> bool
```

Whether a refused call would get an API key now: all accounts are used up and a key has credit left.

<a id="interface-leave_used_up_forever"></a>

**`leave_used_up_forever`** · `src/lib/machine_sync/claude_accounts.py:475-486` · function · ×0 files · ×0 uses

```python
async def leave_used_up_forever(pool: ConnectionPool, turn: RenewalTurn) -> None
```

Keep Pi off used-up accounts while it is this host's *turn*, in one backend process at a time.

<a id="interface-log"></a>

**`log`** · `src/lib/machine_sync/claude_accounts.py:56` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-look_and_answer"></a>

**`look_and_answer`** · `src/lib/machine_sync/claude_accounts.py:489-507` · function · ×0 files · ×0 uses

```python
def look_and_answer(pool: ConnectionPool, watch: LimitWatch) -> None
```

Have *watch* look and note the outcome for the calls that wait for it.

<a id="interface-look_for_other_host"></a>

**`look_for_other_host`** · `src/lib/machine_sync/claude_accounts.py:608-614` · function · ×0 files · ×0 uses

```python
async def look_for_other_host(pool: ConnectionPool) -> claude_api_keys.Finding | None
```

What this host finds now that a call was refused on another one; None unless it may switch accounts.

<a id="interface-relieve"></a>

**`relieve`** · `src/lib/machine_sync/claude_accounts.py:529-549` · function · ×0 files · ×0 uses

```python
async def relieve(pool: ConnectionPool) -> Relief
```

Find a call that Anthropic refused for its limit another way: another account, else an API key with credit left.

<a id="interface-remove"></a>

**`remove`** · `src/lib/machine_sync/claude_accounts.py:252-259` · function · ×0 files · ×0 uses

```python
def remove(pool: ConnectionPool, name: str) -> None
```

Forget the parked login *name*, on every host.

<a id="interface-switch"></a>

**`switch`** · `src/lib/machine_sync/claude_accounts.py:143-173` · function · ×0 files · ×0 uses

```python
def switch(pool: ConnectionPool, name: str) -> None
```

Have Pi use the parked login *name* and park the one it used.

When *name* cannot be renewed, everything stays as it was and `AccountRefused` is raised.

<a id="interface-while_active"></a>

**`while_active`** · `src/lib/machine_sync/claude_accounts.py:135-140` · function · ×0 files · ×0 uses

```python
def while_active(pool: ConnectionPool, name: str) -> Iterator[None]
```

Hold off a switch during the block; raises `AccountRefused` when Pi uses another account than *name*.
