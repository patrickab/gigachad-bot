# `src/lib/machine_sync/login_sync.py`

Pi's logins, the same on every host of the network: the newest login of a provider wins.

## Directory

- [`src/lib/machine_sync/`](../machine_sync.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/atomic_write.py`](../foundation/atomic_write.py.md)
- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/machine_sync/machines.py`](machines.py.md)
- [`src/lib/model_access/genai_host.py`](../model_access/genai_host.py.md)

## Imported by

- [`src/backend/routes/logins.py`](../../backend/routes/logins.py.md)
- [`src/backend/routes/machines.py`](../../backend/routes/machines.py.md)
- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](claude_accounts.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LoginsUnreadable`](#interface-LoginsUnreadable) | class | ×3 | ×5 | `auth.json` holds no JSON object right now. | `src/lib/machine_sync/login_sync.py:134-135` |
| [`ProfileUnavailable`](#interface-ProfileUnavailable) | class | ×3 | ×8 | Anthropic did not say whose login this is. | `src/lib/machine_sync/login_sync.py:138-139` |
| [`CLAUDE`](#interface-CLAUDE) | constant | ×1 | ×17 |  | `src/lib/machine_sync/login_sync.py:62` |
| [`LOOK_SECONDS`](#interface-LOOK_SECONDS) | constant | ×1 | ×1 |  | `src/lib/machine_sync/login_sync.py:69` |
| [`OAuthLogin`](#interface-OAuthLogin) | class | ×1 | ×5 |  | `src/lib/machine_sync/login_sync.py:93-97` |
| [`PARKED_PREFIX`](#interface-PARKED_PREFIX) | constant | ×1 | ×12 |  | `src/lib/machine_sync/login_sync.py:63` |
| [`RenewalTurn`](#interface-RenewalTurn) | class | ×1 | ×2 | Whether this host is the one of the network that may renew logins now; `sync_forever` keeps it current. | `src/lib/machine_sync/login_sync.py:619-630` |
| [`account_name`](#interface-account_name) | function | ×1 | ×2 | Whose Claude login this is: the email, with the organization where that is not the personal one. | `src/lib/machine_sync/login_sync.py:146-164` |
| [`date_changes`](#interface-date_changes) | function | ×1 | ×1 | Date what this host changed right away, within `unchanging_logins`. | `src/lib/machine_sync/login_sync.py:284-286` |
| [`edited_logins`](#interface-edited_logins) | function | ×1 | ×4 | Every login in `auth.json` to change in place, written back when the block ends without an error. | `src/lib/machine_sync/login_sync.py:228-235` |
| [`mark_chosen`](#interface-mark_chosen) | function | ×1 | ×1 | Date the login of *account*, which Pi uses now, as the owner's choice; False when Pi has none any more. | `src/lib/machine_sync/login_sync.py:289-300` |
| [`read_logins`](#interface-read_logins) | function | ×1 | ×7 | Every login in `auth.json`; empty without the file. | `src/lib/machine_sync/login_sync.py:171-181` |
| [`recorded_account`](#interface-recorded_account) | function | ×1 | ×1 | Whose login Pi's is, also once it ended; asks Anthropic when that was never recorded. | `src/lib/machine_sync/login_sync.py:276-281` |
| [`shared_login`](#interface-shared_login) | function | ×1 | ×4 | The login when it can be shared, None when it belongs to this machine alone. | `src/lib/machine_sync/login_sync.py:184-189` |
| [`unchanging_logins`](#interface-unchanging_logins) | function | ×1 | ×4 | Neither ask nor answer the other hosts during the block, so they get only what it ends with. | `src/lib/machine_sync/login_sync.py:239-243` |
| [`HeldLogin`](#interface-HeldLogin) | class | ×0 | ×0 | What a host holds of one provider: the digest of its login, None once removed, and when that changed. | `src/lib/machine_sync/login_sync.py:108-117` |
| [`KeyLogin`](#interface-KeyLogin) | class | ×0 | ×0 |  | `src/lib/machine_sync/login_sync.py:100-102` |
| [`Login`](#interface-Login) | constant | ×0 | ×0 |  | `src/lib/machine_sync/login_sync.py:105` |
| [`NewerLogin`](#interface-NewerLogin) | class | ×0 | ×0 |  | `src/lib/machine_sync/login_sync.py:120-126` |
| [`PROVIDERS`](#interface-PROVIDERS) | constant | ×0 | ×0 |  | `src/lib/machine_sync/login_sync.py:60` |
| [`UNNAMED`](#interface-UNNAMED) | constant | ×0 | ×0 |  | `src/lib/machine_sync/login_sync.py:65` |
| [`holdings`](#interface-holdings) | function | ×0 | ×0 | What this host tells the others it holds, by digest. | `src/lib/machine_sync/login_sync.py:377-385` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/machine_sync/login_sync.py:58` |
| [`newer_than`](#interface-newer_than) | function | ×0 | ×0 | The logins this host has newer than the asking one, and all of Claude's when one of them differs. | `src/lib/machine_sync/login_sync.py:410-428` |
| [`signing_out`](#interface-signing_out) | function | ×0 | ×0 | Record the removal of *provider*'s login by the block as the owner's sign-out, not as part of a lost file. | `src/lib/machine_sync/login_sync.py:247-264` |
| [`sync_forever`](#interface-sync_forever) | function | ×0 | ×0 | Keep the logins in step with the other hosts, and *turn* current. Production only: they are its peers. | `src/lib/machine_sync/login_sync.py:692-695` |
| [`take_over`](#interface-take_over) | function | ×0 | ×0 | Store another host's logins where they are newer than this host's. | `src/lib/machine_sync/login_sync.py:435-448` |

<a id="interface-LoginsUnreadable"></a>

**`LoginsUnreadable`** · `src/lib/machine_sync/login_sync.py:134-135` · class · ×3 files · ×5 uses

```python
class LoginsUnreadable(Exception)
```

`auth.json` holds no JSON object right now.

<a id="interface-ProfileUnavailable"></a>

**`ProfileUnavailable`** · `src/lib/machine_sync/login_sync.py:138-139` · class · ×3 files · ×8 uses

```python
class ProfileUnavailable(Exception)
```

Anthropic did not say whose login this is.

<a id="interface-CLAUDE"></a>

**`CLAUDE`** · `src/lib/machine_sync/login_sync.py:62` · constant · ×1 files · ×17 uses

```python
CLAUDE
```

<a id="interface-LOOK_SECONDS"></a>

**`LOOK_SECONDS`** · `src/lib/machine_sync/login_sync.py:69` · constant · ×1 files · ×1 uses

```python
LOOK_SECONDS
```

<a id="interface-OAuthLogin"></a>

**`OAuthLogin`** · `src/lib/machine_sync/login_sync.py:93-97` · class · ×1 files · ×5 uses

```python
class OAuthLogin(_Login)
```

<a id="interface-PARKED_PREFIX"></a>

**`PARKED_PREFIX`** · `src/lib/machine_sync/login_sync.py:63` · constant · ×1 files · ×12 uses

```python
PARKED_PREFIX
```

<a id="interface-RenewalTurn"></a>

**`RenewalTurn`** · `src/lib/machine_sync/login_sync.py:619-630` · class · ×1 files · ×2 uses

```python
class RenewalTurn
```

Whether this host is the one of the network that may renew logins now; `sync_forever` keeps it current.

<a id="interface-account_name"></a>

**`account_name`** · `src/lib/machine_sync/login_sync.py:146-164` · function · ×1 files · ×2 uses

```python
def account_name(login: OAuthLogin) -> str
```

Whose Claude login this is: the email, with the organization where that is not the personal one.

<a id="interface-date_changes"></a>

**`date_changes`** · `src/lib/machine_sync/login_sync.py:284-286` · function · ×1 files · ×1 uses

```python
def date_changes(connection: Connection) -> None
```

Date what this host changed right away, within `unchanging_logins`.

<a id="interface-edited_logins"></a>

**`edited_logins`** · `src/lib/machine_sync/login_sync.py:228-235` · function · ×1 files · ×4 uses

```python
def edited_logins() -> Iterator[dict[str, Any]]
```

Every login in `auth.json` to change in place, written back when the block ends without an error.

<a id="interface-mark_chosen"></a>

**`mark_chosen`** · `src/lib/machine_sync/login_sync.py:289-300` · function · ×1 files · ×1 uses

```python
def mark_chosen(connection: Connection, account: str) -> bool
```

Date the login of *account*, which Pi uses now, as the owner's choice; False when Pi has none any more.

Within `unchanging_logins`.

<a id="interface-read_logins"></a>

**`read_logins`** · `src/lib/machine_sync/login_sync.py:171-181` · function · ×1 files · ×7 uses

```python
def read_logins() -> dict[str, Any]
```

Every login in `auth.json`; empty without the file.

<a id="interface-recorded_account"></a>

**`recorded_account`** · `src/lib/machine_sync/login_sync.py:276-281` · function · ×1 files · ×1 uses

```python
def recorded_account(connection: Connection, login: OAuthLogin) -> str
```

Whose login Pi's is, also once it ended; asks Anthropic when that was never recorded.

<a id="interface-shared_login"></a>

**`shared_login`** · `src/lib/machine_sync/login_sync.py:184-189` · function · ×1 files · ×4 uses

```python
def shared_login(raw: object) -> OAuthLogin | KeyLogin | None
```

The login when it can be shared, None when it belongs to this machine alone.

<a id="interface-unchanging_logins"></a>

**`unchanging_logins`** · `src/lib/machine_sync/login_sync.py:239-243` · function · ×1 files · ×4 uses

```python
def unchanging_logins(pool: ConnectionPool) -> Iterator[Connection]
```

Neither ask nor answer the other hosts during the block, so they get only what it ends with.

<a id="interface-HeldLogin"></a>

**`HeldLogin`** · `src/lib/machine_sync/login_sync.py:108-117` · class · ×0 files · ×0 uses

```python
class HeldLogin(BaseModel)
```

What a host holds of one provider: the digest of its login, None once removed, and when that changed.

<a id="interface-KeyLogin"></a>

**`KeyLogin`** · `src/lib/machine_sync/login_sync.py:100-102` · class · ×0 files · ×0 uses

```python
class KeyLogin(_Login)
```

<a id="interface-Login"></a>

**`Login`** · `src/lib/machine_sync/login_sync.py:105` · constant · ×0 files · ×0 uses

```python
Login
```

<a id="interface-NewerLogin"></a>

**`NewerLogin`** · `src/lib/machine_sync/login_sync.py:120-126` · class · ×0 files · ×0 uses

```python
class NewerLogin(BaseModel)
```

<a id="interface-PROVIDERS"></a>

**`PROVIDERS`** · `src/lib/machine_sync/login_sync.py:60` · constant · ×0 files · ×0 uses

```python
PROVIDERS
```

<a id="interface-UNNAMED"></a>

**`UNNAMED`** · `src/lib/machine_sync/login_sync.py:65` · constant · ×0 files · ×0 uses

```python
UNNAMED
```

<a id="interface-holdings"></a>

**`holdings`** · `src/lib/machine_sync/login_sync.py:377-385` · function · ×0 files · ×0 uses

```python
def holdings(pool: ConnectionPool) -> dict[str, HeldLogin]
```

What this host tells the others it holds, by digest.

<a id="interface-log"></a>

**`log`** · `src/lib/machine_sync/login_sync.py:58` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-newer_than"></a>

**`newer_than`** · `src/lib/machine_sync/login_sync.py:410-428` · function · ×0 files · ×0 uses

```python
def newer_than(pool: ConnectionPool, theirs: dict[str, HeldLogin]) -> dict[str, NewerLogin]
```

The logins this host has newer than the asking one, and all of Claude's when one of them differs.

<a id="interface-signing_out"></a>

**`signing_out`** · `src/lib/machine_sync/login_sync.py:247-264` · function · ×0 files · ×0 uses

```python
def signing_out(pool: ConnectionPool, provider: str) -> Iterator[None]
```

Record the removal of *provider*'s login by the block as the owner's sign-out, not as part of a lost file.

<a id="interface-sync_forever"></a>

**`sync_forever`** · `src/lib/machine_sync/login_sync.py:692-695` · function · ×0 files · ×0 uses

```python
async def sync_forever(pool: ConnectionPool, turn: RenewalTurn) -> None
```

Keep the logins in step with the other hosts, and *turn* current. Production only: they are its peers.

<a id="interface-take_over"></a>

**`take_over`** · `src/lib/machine_sync/login_sync.py:435-448` · function · ×0 files · ×0 uses

```python
def take_over(pool: ConnectionPool, incoming: dict[str, NewerLogin]) -> None
```

Store another host's logins where they are newer than this host's.
