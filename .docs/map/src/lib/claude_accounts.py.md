# `src/lib/claude_accounts.py`

The owner's Claude subscriptions, of which Pi uses one at a time.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/genai_host.py`](genai_host.py.md)
- [`src/lib/login_sync.py`](login_sync.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/models.py`](../backend/routes/models.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AccountRefused`](#interface-AccountRefused) | class | ×1 | ×1 | The change is not possible with the logins as they are; the text says why. | `src/lib/claude_accounts.py:57-58` |
| [`AccountUnknown`](#interface-AccountUnknown) | class | ×1 | ×1 | No parked login has this name. | `src/lib/claude_accounts.py:53-54` |
| [`ClaudeAccounts`](#interface-ClaudeAccounts) | class | ×1 | ×1 |  | `src/lib/claude_accounts.py:48-50` |
| [`ProfileUnavailable`](login_sync.py.md#interface-ProfileUnavailable) | re-export | ×1 | ×1 | from src/lib/login_sync.py | `src/lib/claude_accounts.py:26` |
| [`accounts`](#interface-accounts) | function | ×0 | ×0 |  | `src/lib/claude_accounts.py:76-80` |
| [`finish_sign_in`](#interface-finish_sign_in) | function | ×0 | ×0 | Park the login for *code*, or have Pi use it when it has none or an older one of the same account. | `src/lib/claude_accounts.py:119-136` |
| [`remove`](#interface-remove) | function | ×0 | ×0 | Forget the parked login *name*, on every host. | `src/lib/claude_accounts.py:148-155` |
| [`start_sign_in`](#interface-start_sign_in) | function | ×0 | ×0 | The page on which the user signs in to an account to add. | `src/lib/claude_accounts.py:114-116` |
| [`switch`](#interface-switch) | function | ×0 | ×0 | Have Pi use the parked login *name* and park the one it used. | `src/lib/claude_accounts.py:83-111` |

<a id="interface-AccountRefused"></a>

**`AccountRefused`** · `src/lib/claude_accounts.py:57-58` · class · ×1 files · ×1 uses

```python
class AccountRefused(Exception)
```

The change is not possible with the logins as they are; the text says why.

<a id="interface-AccountUnknown"></a>

**`AccountUnknown`** · `src/lib/claude_accounts.py:53-54` · class · ×1 files · ×1 uses

```python
class AccountUnknown(Exception)
```

No parked login has this name.

<a id="interface-ClaudeAccounts"></a>

**`ClaudeAccounts`** · `src/lib/claude_accounts.py:48-50` · class · ×1 files · ×1 uses

```python
class ClaudeAccounts(BaseModel)
```

<a id="interface-ProfileUnavailable"></a>

**`ProfileUnavailable`** · `src/lib/claude_accounts.py:26` · re-export · ×1 files · ×1 uses

Defined in [`src/lib/login_sync.py`](login_sync.py.md#interface-ProfileUnavailable)

<a id="interface-accounts"></a>

**`accounts`** · `src/lib/claude_accounts.py:76-80` · function · ×0 files · ×0 uses

```python
def accounts(pool: ConnectionPool) -> ClaudeAccounts
```

<a id="interface-finish_sign_in"></a>

**`finish_sign_in`** · `src/lib/claude_accounts.py:119-136` · function · ×0 files · ×0 uses

```python
def finish_sign_in(pool: ConnectionPool, code: str) -> None
```

Park the login for *code*, or have Pi use it when it has none or an older one of the same account.

<a id="interface-remove"></a>

**`remove`** · `src/lib/claude_accounts.py:148-155` · function · ×0 files · ×0 uses

```python
def remove(pool: ConnectionPool, name: str) -> None
```

Forget the parked login *name*, on every host.

<a id="interface-start_sign_in"></a>

**`start_sign_in`** · `src/lib/claude_accounts.py:114-116` · function · ×0 files · ×0 uses

```python
def start_sign_in() -> str
```

The page on which the user signs in to an account to add.

<a id="interface-switch"></a>

**`switch`** · `src/lib/claude_accounts.py:83-111` · function · ×0 files · ×0 uses

```python
def switch(pool: ConnectionPool, name: str) -> None
```

Have Pi use the parked login *name* and park the one it used.
