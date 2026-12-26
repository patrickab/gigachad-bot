# `src/lib/login_sync.py`

Pi's logins, the same on every host of the network: the newest login of a provider wins.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/atomic_write.py`](atomic_write.py.md)
- [`src/lib/genai_host.py`](genai_host.py.md)
- [`src/lib/machines.py`](machines.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/machines.py`](../backend/routes/machines.py.md)
- [`src/backend/routes/models.py`](../backend/routes/models.py.md)
- [`src/backend/server.py`](../backend/server.py.md)
- [`src/lib/claude_accounts.py`](claude_accounts.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ProfileUnavailable`](#interface-ProfileUnavailable) | class | ×2 | ×4 | Anthropic did not say whose login this is. | `src/lib/login_sync.py:132-133` |
| [`CLAUDE`](#interface-CLAUDE) | constant | ×1 | ×11 |  | `src/lib/login_sync.py:56` |
| [`LoginsUnreadable`](#interface-LoginsUnreadable) | class | ×1 | ×1 | `auth.json` holds no JSON object right now. | `src/lib/login_sync.py:128-129` |
| [`OAuthLogin`](#interface-OAuthLogin) | class | ×1 | ×5 |  | `src/lib/login_sync.py:87-91` |
| [`PARKED_PREFIX`](#interface-PARKED_PREFIX) | constant | ×1 | ×9 |  | `src/lib/login_sync.py:57` |
| [`account_name`](#interface-account_name) | function | ×1 | ×2 | Whose Claude login this is: the email, with the organization where that is not the personal one. | `src/lib/login_sync.py:140-158` |
| [`date_changes`](#interface-date_changes) | function | ×1 | ×1 | Date what this host changed right away, within `unchanging_logins`. | `src/lib/login_sync.py:248-250` |
| [`edited_logins`](#interface-edited_logins) | function | ×1 | ×4 | Every login in `auth.json` to change in place, written back when the block ends without an error. | `src/lib/login_sync.py:222-229` |
| [`mark_chosen`](#interface-mark_chosen) | function | ×1 | ×1 | Date the login of *account*, which Pi uses now, as the owner's choice; False when Pi has none any more. | `src/lib/login_sync.py:253-264` |
| [`read_logins`](#interface-read_logins) | function | ×1 | ×3 | Every login in `auth.json`; empty without the file. | `src/lib/login_sync.py:165-175` |
| [`recorded_account`](#interface-recorded_account) | function | ×1 | ×1 | Whose login Pi's is, also once it ended; asks Anthropic when that was never recorded. | `src/lib/login_sync.py:240-245` |
| [`shared_login`](#interface-shared_login) | function | ×1 | ×4 | The login when it can be shared, None when it belongs to this machine alone. | `src/lib/login_sync.py:178-183` |
| [`unchanging_logins`](#interface-unchanging_logins) | function | ×1 | ×3 | Neither ask nor answer the other hosts during the block, so they get only what it ends with. | `src/lib/login_sync.py:233-237` |
| [`HeldLogin`](#interface-HeldLogin) | class | ×0 | ×0 | What a host holds of one provider: the digest of its login, None once removed, and when that changed. | `src/lib/login_sync.py:102-111` |
| [`KeyLogin`](#interface-KeyLogin) | class | ×0 | ×0 |  | `src/lib/login_sync.py:94-96` |
| [`LOOK_SECONDS`](#interface-LOOK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/login_sync.py:63` |
| [`Login`](#interface-Login) | constant | ×0 | ×0 |  | `src/lib/login_sync.py:99` |
| [`NewerLogin`](#interface-NewerLogin) | class | ×0 | ×0 |  | `src/lib/login_sync.py:114-120` |
| [`PROVIDERS`](#interface-PROVIDERS) | constant | ×0 | ×0 |  | `src/lib/login_sync.py:54` |
| [`UNNAMED`](#interface-UNNAMED) | constant | ×0 | ×0 |  | `src/lib/login_sync.py:59` |
| [`holdings`](#interface-holdings) | function | ×0 | ×0 | What this host tells the others it holds, by digest. | `src/lib/login_sync.py:341-349` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/login_sync.py:52` |
| [`newer_than`](#interface-newer_than) | function | ×0 | ×0 | The logins this host has newer than the asking one, and all of Claude's when one of them differs. | `src/lib/login_sync.py:374-392` |
| [`start`](#interface-start) | function | ×0 | ×0 | Keep the logins in step with the other hosts for the backend's lifetime. Production only: they are its peers. | `src/lib/login_sync.py:622-624` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/login_sync.py:627-631` |
| [`take_over`](#interface-take_over) | function | ×0 | ×0 | Store another host's logins where they are newer than this host's. | `src/lib/login_sync.py:399-412` |

<a id="interface-ProfileUnavailable"></a>

**`ProfileUnavailable`** · `src/lib/login_sync.py:132-133` · class · ×2 files · ×4 uses

```python
class ProfileUnavailable(Exception)
```

Anthropic did not say whose login this is.

<a id="interface-CLAUDE"></a>

**`CLAUDE`** · `src/lib/login_sync.py:56` · constant · ×1 files · ×11 uses

```python
CLAUDE
```

<a id="interface-LoginsUnreadable"></a>

**`LoginsUnreadable`** · `src/lib/login_sync.py:128-129` · class · ×1 files · ×1 uses

```python
class LoginsUnreadable(Exception)
```

`auth.json` holds no JSON object right now.

<a id="interface-OAuthLogin"></a>

**`OAuthLogin`** · `src/lib/login_sync.py:87-91` · class · ×1 files · ×5 uses

```python
class OAuthLogin(_Login)
```

<a id="interface-PARKED_PREFIX"></a>

**`PARKED_PREFIX`** · `src/lib/login_sync.py:57` · constant · ×1 files · ×9 uses

```python
PARKED_PREFIX
```

<a id="interface-account_name"></a>

**`account_name`** · `src/lib/login_sync.py:140-158` · function · ×1 files · ×2 uses

```python
def account_name(login: OAuthLogin) -> str
```

Whose Claude login this is: the email, with the organization where that is not the personal one.

<a id="interface-date_changes"></a>

**`date_changes`** · `src/lib/login_sync.py:248-250` · function · ×1 files · ×1 uses

```python
def date_changes(connection: Connection) -> None
```

Date what this host changed right away, within `unchanging_logins`.

<a id="interface-edited_logins"></a>

**`edited_logins`** · `src/lib/login_sync.py:222-229` · function · ×1 files · ×4 uses

```python
def edited_logins() -> Iterator[dict[str, Any]]
```

Every login in `auth.json` to change in place, written back when the block ends without an error.

<a id="interface-mark_chosen"></a>

**`mark_chosen`** · `src/lib/login_sync.py:253-264` · function · ×1 files · ×1 uses

```python
def mark_chosen(connection: Connection, account: str) -> bool
```

Date the login of *account*, which Pi uses now, as the owner's choice; False when Pi has none any more.

Within `unchanging_logins`.

<a id="interface-read_logins"></a>

**`read_logins`** · `src/lib/login_sync.py:165-175` · function · ×1 files · ×3 uses

```python
def read_logins() -> dict[str, Any]
```

Every login in `auth.json`; empty without the file.

<a id="interface-recorded_account"></a>

**`recorded_account`** · `src/lib/login_sync.py:240-245` · function · ×1 files · ×1 uses

```python
def recorded_account(connection: Connection, login: OAuthLogin) -> str
```

Whose login Pi's is, also once it ended; asks Anthropic when that was never recorded.

<a id="interface-shared_login"></a>

**`shared_login`** · `src/lib/login_sync.py:178-183` · function · ×1 files · ×4 uses

```python
def shared_login(raw: object) -> OAuthLogin | KeyLogin | None
```

The login when it can be shared, None when it belongs to this machine alone.

<a id="interface-unchanging_logins"></a>

**`unchanging_logins`** · `src/lib/login_sync.py:233-237` · function · ×1 files · ×3 uses

```python
def unchanging_logins(pool: ConnectionPool) -> Iterator[Connection]
```

Neither ask nor answer the other hosts during the block, so they get only what it ends with.

<a id="interface-HeldLogin"></a>

**`HeldLogin`** · `src/lib/login_sync.py:102-111` · class · ×0 files · ×0 uses

```python
class HeldLogin(BaseModel)
```

What a host holds of one provider: the digest of its login, None once removed, and when that changed.

<a id="interface-KeyLogin"></a>

**`KeyLogin`** · `src/lib/login_sync.py:94-96` · class · ×0 files · ×0 uses

```python
class KeyLogin(_Login)
```

<a id="interface-LOOK_SECONDS"></a>

**`LOOK_SECONDS`** · `src/lib/login_sync.py:63` · constant · ×0 files · ×0 uses

```python
LOOK_SECONDS
```

<a id="interface-Login"></a>

**`Login`** · `src/lib/login_sync.py:99` · constant · ×0 files · ×0 uses

```python
Login
```

<a id="interface-NewerLogin"></a>

**`NewerLogin`** · `src/lib/login_sync.py:114-120` · class · ×0 files · ×0 uses

```python
class NewerLogin(BaseModel)
```

<a id="interface-PROVIDERS"></a>

**`PROVIDERS`** · `src/lib/login_sync.py:54` · constant · ×0 files · ×0 uses

```python
PROVIDERS
```

<a id="interface-UNNAMED"></a>

**`UNNAMED`** · `src/lib/login_sync.py:59` · constant · ×0 files · ×0 uses

```python
UNNAMED
```

<a id="interface-holdings"></a>

**`holdings`** · `src/lib/login_sync.py:341-349` · function · ×0 files · ×0 uses

```python
def holdings(pool: ConnectionPool) -> dict[str, HeldLogin]
```

What this host tells the others it holds, by digest.

<a id="interface-log"></a>

**`log`** · `src/lib/login_sync.py:52` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-newer_than"></a>

**`newer_than`** · `src/lib/login_sync.py:374-392` · function · ×0 files · ×0 uses

```python
def newer_than(pool: ConnectionPool, theirs: dict[str, HeldLogin]) -> dict[str, NewerLogin]
```

The logins this host has newer than the asking one, and all of Claude's when one of them differs.

<a id="interface-start"></a>

**`start`** · `src/lib/login_sync.py:622-624` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool) -> None
```

Keep the logins in step with the other hosts for the backend's lifetime. Production only: they are its peers.

<a id="interface-stop"></a>

**`stop`** · `src/lib/login_sync.py:627-631` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-take_over"></a>

**`take_over`** · `src/lib/login_sync.py:399-412` · function · ×0 files · ×0 uses

```python
def take_over(pool: ConnectionPool, incoming: dict[str, NewerLogin]) -> None
```

Store another host's logins where they are newer than this host's.
