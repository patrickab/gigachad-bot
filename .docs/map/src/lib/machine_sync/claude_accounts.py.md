# `src/lib/machine_sync/claude_accounts.py`

Switches, adds and removes the owner's Claude subscriptions, of which Pi uses one at a time.

Consumes:
- Pi's `auth.json` through login_sync, and genai-host's login renewal

Provides:
- Account list, switch with rollback when the renewal is refused, add and remove

Facts:
- A new login is named by asking Anthropic up to three times; if all fail, the sign-in is lost

## Directory

- [`src/lib/machine_sync/`](../machine_sync.md)

## Imports

- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/foundation/file_lock.py`](../foundation/file_lock.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/machine_sync/login_sync.py`](login_sync.py.md)
- [`src/lib/model_access/genai_host.py`](../model_access/genai_host.py.md)
- [`src/lib/model_access/provider_usage.py`](../model_access/provider_usage.py.md)

## Imported by

- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AccountRefused`](#interface-AccountRefused) | class | ×2 | ×2 | The change is not possible with the logins as they are; the text says why. | `src/lib/machine_sync/claude_accounts.py:73-74` |
| [`ProfileUnavailable`](login_sync.py.md#interface-ProfileUnavailable) | re-export | ×2 | ×2 | from src/lib/machine_sync/login_sync.py | `src/lib/machine_sync/claude_accounts.py:33` |
| [`AccountUnknown`](#interface-AccountUnknown) | class | ×1 | ×1 | No parked login has this name. | `src/lib/machine_sync/claude_accounts.py:69-70` |
| [`ClaudeAccounts`](#interface-ClaudeAccounts) | class | ×1 | ×1 |  | `src/lib/machine_sync/claude_accounts.py:64-66` |
| [`LimitWatch`](#interface-LimitWatch) | class | ×0 | ×0 | Moves Pi to another account when the one it uses has reached its limit. | `src/lib/machine_sync/claude_accounts.py:192-248` |
| [`accounts`](#interface-accounts) | function | ×0 | ×0 |  | `src/lib/machine_sync/claude_accounts.py:92-96` |
| [`add_login`](#interface-add_login) | function | ×0 | ×0 | Park a newly signed in login, or have Pi use it when it has none or an older one of the same account. | `src/lib/machine_sync/claude_accounts.py:139-156` |
| [`leave_used_up_forever`](#interface-leave_used_up_forever) | function | ×0 | ×0 | Keep Pi off used-up accounts while it is this host's *turn*, in one backend process at a time. | `src/lib/machine_sync/claude_accounts.py:251-262` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/machine_sync/claude_accounts.py:52` |
| [`remove`](#interface-remove) | function | ×0 | ×0 | Forget the parked login *name*, on every host. | `src/lib/machine_sync/claude_accounts.py:168-175` |
| [`switch`](#interface-switch) | function | ×0 | ×0 | Have Pi use the parked login *name* and park the one it used. | `src/lib/machine_sync/claude_accounts.py:108-136` |
| [`while_active`](#interface-while_active) | function | ×0 | ×0 | Hold off a switch during the block, which acts for *name*: refused when Pi uses another account. | `src/lib/machine_sync/claude_accounts.py:100-105` |

<a id="interface-AccountRefused"></a>

**`AccountRefused`** · `src/lib/machine_sync/claude_accounts.py:73-74` · class · ×2 files · ×2 uses

```python
class AccountRefused(Exception)
```

The change is not possible with the logins as they are; the text says why.

<a id="interface-ProfileUnavailable"></a>

**`ProfileUnavailable`** · `src/lib/machine_sync/claude_accounts.py:33` · re-export · ×2 files · ×2 uses

Defined in [`src/lib/machine_sync/login_sync.py`](login_sync.py.md#interface-ProfileUnavailable)

<a id="interface-AccountUnknown"></a>

**`AccountUnknown`** · `src/lib/machine_sync/claude_accounts.py:69-70` · class · ×1 files · ×1 uses

```python
class AccountUnknown(Exception)
```

No parked login has this name.

<a id="interface-ClaudeAccounts"></a>

**`ClaudeAccounts`** · `src/lib/machine_sync/claude_accounts.py:64-66` · class · ×1 files · ×1 uses

```python
class ClaudeAccounts(BaseModel)
```

<a id="interface-LimitWatch"></a>

**`LimitWatch`** · `src/lib/machine_sync/claude_accounts.py:192-248` · class · ×0 files · ×0 uses

```python
class LimitWatch
```

Moves Pi to another account when the one it uses has reached its limit.

<a id="interface-accounts"></a>

**`accounts`** · `src/lib/machine_sync/claude_accounts.py:92-96` · function · ×0 files · ×0 uses

```python
def accounts(pool: ConnectionPool) -> ClaudeAccounts
```

<a id="interface-add_login"></a>

**`add_login`** · `src/lib/machine_sync/claude_accounts.py:139-156` · function · ×0 files · ×0 uses

```python
def add_login(pool: ConnectionPool, raw_login: object) -> None
```

Park a newly signed in login, or have Pi use it when it has none or an older one of the same account.

<a id="interface-leave_used_up_forever"></a>

**`leave_used_up_forever`** · `src/lib/machine_sync/claude_accounts.py:251-262` · function · ×0 files · ×0 uses

```python
async def leave_used_up_forever(pool: ConnectionPool, turn: RenewalTurn) -> None
```

Keep Pi off used-up accounts while it is this host's *turn*, in one backend process at a time.

<a id="interface-log"></a>

**`log`** · `src/lib/machine_sync/claude_accounts.py:52` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-remove"></a>

**`remove`** · `src/lib/machine_sync/claude_accounts.py:168-175` · function · ×0 files · ×0 uses

```python
def remove(pool: ConnectionPool, name: str) -> None
```

Forget the parked login *name*, on every host.

<a id="interface-switch"></a>

**`switch`** · `src/lib/machine_sync/claude_accounts.py:108-136` · function · ×0 files · ×0 uses

```python
def switch(pool: ConnectionPool, name: str) -> None
```

Have Pi use the parked login *name* and park the one it used.

<a id="interface-while_active"></a>

**`while_active`** · `src/lib/machine_sync/claude_accounts.py:100-105` · function · ×0 files · ×0 uses

```python
def while_active(pool: ConnectionPool, name: str) -> Iterator[None]
```

Hold off a switch during the block, which acts for *name*: refused when Pi uses another account.
