# `src/lib/machine_sync/login_sync.py`

Keeps Pi's sign-ins the same on all the user's machines and has a single machine renew them before they end.

Without it each host would have to be signed in separately, and two hosts renewing one login could end it. It edits Pi's `auth.json`, dates what changed, exchanges logins with the other hosts and tracks which Claude account is in use, keeping the other accounts' logins parked for a switch.

Consumes:
- Pi's `auth.json` and Pi's own lock folder beside it
- The database table `login_changes` and an advisory lock over it
- Other hosts' `/api/machines/logins` endpoint (asked through machines), genai-host's login renewal and Anthropic's OAuth profile

Provides:
- Locked, atomic editing of `auth.json`, also with an answer worked out from the logins before the lock is taken
- Both sides of the login exchange for the `anthropic`, `mistral` and `openrouter` logins and parked Claude accounts
- Recording of the user's sign-outs and account choices, and the name of a Claude account
- The 5 s sync loop and whether this host may renew logins now

Invariants:
- Errors and logs must not quote a login
- A host asks with digests only; logins travel in the answers
- A look or exchange happens under the `login_changes` lock, so hosts get only finished changes
- A login with a key of the machine's own kind (`!`, `$`) is neither shared nor overwritten

State:
- Per login its digest, change date, choice date and account in `login_changes`; a removal is an empty digest
- In memory: account names by token digest and waiting times after Anthropic failed to name one

Facts:
- What asks Anthropic for an edit goes into `edited_logins_after`, which runs it before Pi's lock and again while the logins change meanwhile: a starting Pi waits only 200 ms for the lock
- The later choice date wins before the later change date, so 'newest wins' applies only between equal choices
- If `auth.json` holds no shared login at all it counts as lost and the others' logins come back: a removal of the last one has to be recorded as a sign-out
- Logins found at the first look are dated by their expiry from 2000, so any real change beats them
- Claude logins are merged as a whole and deferred while an account cannot be named, since a partial switch could drop one
- Renewal belongs to the answering host with the lowest address, after silent hosts stayed silent for 12 looks; a host that slept confirms again
- The sync loop is documented as production only; this file does not enforce that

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
| [`LoginsUnreadable`](#interface-LoginsUnreadable) | class | ×3 | ×5 | `auth.json` holds no JSON object right now. | `src/lib/machine_sync/login_sync.py:115-116` |
| [`ProfileUnavailable`](#interface-ProfileUnavailable) | class | ×2 | ×8 | Anthropic did not say whose login this is. | `src/lib/machine_sync/login_sync.py:119-120` |
| [`CLAUDE`](#interface-CLAUDE) | constant | ×1 | ×18 |  | `src/lib/machine_sync/login_sync.py:43` |
| [`CLAUDE_RETRY_SECONDS`](#interface-CLAUDE_RETRY_SECONDS) | constant | ×1 | ×1 |  | `src/lib/machine_sync/login_sync.py:61` |
| [`LOOK_SECONDS`](#interface-LOOK_SECONDS) | constant | ×1 | ×1 |  | `src/lib/machine_sync/login_sync.py:50` |
| [`OAuthLogin`](#interface-OAuthLogin) | class | ×1 | ×7 |  | `src/lib/machine_sync/login_sync.py:74-78` |
| [`PARKED_PREFIX`](#interface-PARKED_PREFIX) | constant | ×1 | ×14 |  | `src/lib/machine_sync/login_sync.py:44` |
| [`RenewalTurn`](#interface-RenewalTurn) | class | ×1 | ×2 | Whether this host is the one of the network that may renew logins now. | `src/lib/machine_sync/login_sync.py:606-617` |
| [`UNNAMED`](#interface-UNNAMED) | constant | ×1 | ×4 |  | `src/lib/machine_sync/login_sync.py:46` |
| [`account_name`](#interface-account_name) | function | ×1 | ×2 | Whose Claude login this is: the email, with the organization where that is not the personal one. | `src/lib/machine_sync/login_sync.py:136-156` |
| [`active_chosen_at`](#interface-active_chosen_at) | function | ×1 | ×2 | When the Claude account Pi uses was chosen, None if never. A renewal or a name found later leaves it as it is. | `src/lib/machine_sync/login_sync.py:296-300` |
| [`date_changes`](#interface-date_changes) | function | ×1 | ×2 | Date what this host changed now instead of at the next look. | `src/lib/machine_sync/login_sync.py:291-293` |
| [`edited_logins`](#interface-edited_logins) | function | ×1 | ×2 | Every login in `auth.json` to change in place, written back when the block ends without an error. | `src/lib/machine_sync/login_sync.py:220-227` |
| [`edited_logins_after`](#interface-edited_logins_after) | function | ×1 | ×3 | `edited_logins` with what *ask* answers about them, asked again while they change meanwhile. | `src/lib/machine_sync/login_sync.py:231-242` |
| [`mark_chosen`](#interface-mark_chosen) | function | ×1 | ×2 | Date the login of *account*, which Pi uses now, as the owner's choice; False when Pi has none any more. | `src/lib/machine_sync/login_sync.py:303-312` |
| [`read_logins`](#interface-read_logins) | function | ×1 | ×8 | Every login in `auth.json`; empty without the file. Raises `LoginsUnreadable`. | `src/lib/machine_sync/login_sync.py:163-173` |
| [`recorded_account`](#interface-recorded_account) | function | ×1 | ×1 | Whose login Pi's is, also once it ended; asks Anthropic when that was never recorded. | `src/lib/machine_sync/login_sync.py:283-288` |
| [`shared_login`](#interface-shared_login) | function | ×1 | ×7 | The login when it can be shared, None when it belongs to this machine alone. | `src/lib/machine_sync/login_sync.py:176-181` |
| [`unchanging_logins`](#interface-unchanging_logins) | function | ×1 | ×5 | Neither ask nor answer the other hosts during the block, so they get only what it ends with. | `src/lib/machine_sync/login_sync.py:246-250` |
| [`unnamed_account`](#interface-unnamed_account) | function | ×1 | ×1 | A name for the unknown account of *login* that no other login has. | `src/lib/machine_sync/login_sync.py:131-133` |
| [`HeldLogin`](#interface-HeldLogin) | class | ×0 | ×0 | What a host holds of one provider: the digest of its login, None once removed, and when that changed. | `src/lib/machine_sync/login_sync.py:89-98` |
| [`KeyLogin`](#interface-KeyLogin) | class | ×0 | ×0 |  | `src/lib/machine_sync/login_sync.py:81-83` |
| [`Login`](#interface-Login) | constant | ×0 | ×0 |  | `src/lib/machine_sync/login_sync.py:86` |
| [`NewerLogin`](#interface-NewerLogin) | class | ×0 | ×0 |  | `src/lib/machine_sync/login_sync.py:101-107` |
| [`PROVIDERS`](#interface-PROVIDERS) | constant | ×0 | ×0 |  | `src/lib/machine_sync/login_sync.py:41` |
| [`holdings`](#interface-holdings) | function | ×0 | ×0 | What this host tells the others it holds, by digest. | `src/lib/machine_sync/login_sync.py:385-392` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/machine_sync/login_sync.py:39` |
| [`newer_than`](#interface-newer_than) | function | ×0 | ×0 | The logins this host has newer than the asking one, and all of Claude's when one of them differs. | `src/lib/machine_sync/login_sync.py:417-434` |
| [`signing_out`](#interface-signing_out) | function | ×0 | ×0 | Record the removal of *provider*'s login by the block as the owner's sign-out, not as part of a lost file. | `src/lib/machine_sync/login_sync.py:254-271` |
| [`sync_forever`](#interface-sync_forever) | function | ×0 | ×0 | Keep the logins in step with the other hosts, and *turn* current. Production only: the other hosts are its peers. | `src/lib/machine_sync/login_sync.py:679-682` |
| [`take_over`](#interface-take_over) | function | ×0 | ×0 | Store another host's logins where they are newer than this host's. | `src/lib/machine_sync/login_sync.py:441-454` |

<a id="interface-LoginsUnreadable"></a>

**`LoginsUnreadable`** · `src/lib/machine_sync/login_sync.py:115-116` · class · ×3 files · ×5 uses

```python
class LoginsUnreadable(Exception)
```

`auth.json` holds no JSON object right now.

<a id="interface-ProfileUnavailable"></a>

**`ProfileUnavailable`** · `src/lib/machine_sync/login_sync.py:119-120` · class · ×2 files · ×8 uses

```python
class ProfileUnavailable(Exception)
```

Anthropic did not say whose login this is.

<a id="interface-CLAUDE"></a>

**`CLAUDE`** · `src/lib/machine_sync/login_sync.py:43` · constant · ×1 files · ×18 uses

```python
CLAUDE
```

<a id="interface-CLAUDE_RETRY_SECONDS"></a>

**`CLAUDE_RETRY_SECONDS`** · `src/lib/machine_sync/login_sync.py:61` · constant · ×1 files · ×1 uses

```python
CLAUDE_RETRY_SECONDS
```

<a id="interface-LOOK_SECONDS"></a>

**`LOOK_SECONDS`** · `src/lib/machine_sync/login_sync.py:50` · constant · ×1 files · ×1 uses

```python
LOOK_SECONDS
```

<a id="interface-OAuthLogin"></a>

**`OAuthLogin`** · `src/lib/machine_sync/login_sync.py:74-78` · class · ×1 files · ×7 uses

```python
class OAuthLogin(_Login)
```

<a id="interface-PARKED_PREFIX"></a>

**`PARKED_PREFIX`** · `src/lib/machine_sync/login_sync.py:44` · constant · ×1 files · ×14 uses

```python
PARKED_PREFIX
```

<a id="interface-RenewalTurn"></a>

**`RenewalTurn`** · `src/lib/machine_sync/login_sync.py:606-617` · class · ×1 files · ×2 uses

```python
class RenewalTurn
```

Whether this host is the one of the network that may renew logins now.

<a id="interface-UNNAMED"></a>

**`UNNAMED`** · `src/lib/machine_sync/login_sync.py:46` · constant · ×1 files · ×4 uses

```python
UNNAMED
```

<a id="interface-account_name"></a>

**`account_name`** · `src/lib/machine_sync/login_sync.py:136-156` · function · ×1 files · ×2 uses

```python
def account_name(login: OAuthLogin) -> str
```

Whose Claude login this is: the email, with the organization where that is not the personal one.

`unnamed_account` when Anthropic refuses the login, `ProfileUnavailable` when it does not answer.

<a id="interface-active_chosen_at"></a>

**`active_chosen_at`** · `src/lib/machine_sync/login_sync.py:296-300` · function · ×1 files · ×2 uses

```python
def active_chosen_at(pool: ConnectionPool) -> datetime | None
```

When the Claude account Pi uses was chosen, None if never. A renewal or a name found later leaves it as it is.

<a id="interface-date_changes"></a>

**`date_changes`** · `src/lib/machine_sync/login_sync.py:291-293` · function · ×1 files · ×2 uses

```python
def date_changes(connection: LockedConnection) -> None
```

Date what this host changed now instead of at the next look.

<a id="interface-edited_logins"></a>

**`edited_logins`** · `src/lib/machine_sync/login_sync.py:220-227` · function · ×1 files · ×2 uses

```python
def edited_logins() -> Iterator[dict[str, Any]]
```

Every login in `auth.json` to change in place, written back when the block ends without an error.

<a id="interface-edited_logins_after"></a>

**`edited_logins_after`** · `src/lib/machine_sync/login_sync.py:231-242` · function · ×1 files · ×3 uses

```python
def edited_logins_after[Answer](ask: Callable[[dict[str, Any]], Answer]) -> Iterator[tuple[dict[str, Any], Answer]]
```

`edited_logins` with what *ask* answers about them, asked again while they change meanwhile.

What asks Anthropic belongs into *ask*: it runs before the lock, for which a starting Pi waits only 200 ms.

<a id="interface-mark_chosen"></a>

**`mark_chosen`** · `src/lib/machine_sync/login_sync.py:303-312` · function · ×1 files · ×2 uses

```python
def mark_chosen(connection: LockedConnection, account: str) -> bool
```

Date the login of *account*, which Pi uses now, as the owner's choice; False when Pi has none any more.

<a id="interface-read_logins"></a>

**`read_logins`** · `src/lib/machine_sync/login_sync.py:163-173` · function · ×1 files · ×8 uses

```python
def read_logins() -> dict[str, Any]
```

Every login in `auth.json`; empty without the file. Raises `LoginsUnreadable`.

<a id="interface-recorded_account"></a>

**`recorded_account`** · `src/lib/machine_sync/login_sync.py:283-288` · function · ×1 files · ×1 uses

```python
def recorded_account(connection: Connection, login: OAuthLogin) -> str
```

Whose login Pi's is, also once it ended; asks Anthropic when that was never recorded.

<a id="interface-shared_login"></a>

**`shared_login`** · `src/lib/machine_sync/login_sync.py:176-181` · function · ×1 files · ×7 uses

```python
def shared_login(raw: object) -> OAuthLogin | KeyLogin | None
```

The login when it can be shared, None when it belongs to this machine alone.

<a id="interface-unchanging_logins"></a>

**`unchanging_logins`** · `src/lib/machine_sync/login_sync.py:246-250` · function · ×1 files · ×5 uses

```python
def unchanging_logins(pool: ConnectionPool) -> Iterator[LockedConnection]
```

Neither ask nor answer the other hosts during the block, so they get only what it ends with.

<a id="interface-unnamed_account"></a>

**`unnamed_account`** · `src/lib/machine_sync/login_sync.py:131-133` · function · ×1 files · ×1 uses

```python
def unnamed_account(login: OAuthLogin) -> str
```

A name for the unknown account of *login* that no other login has.

<a id="interface-HeldLogin"></a>

**`HeldLogin`** · `src/lib/machine_sync/login_sync.py:89-98` · class · ×0 files · ×0 uses

```python
class HeldLogin(BaseModel)
```

What a host holds of one provider: the digest of its login, None once removed, and when that changed.

<a id="interface-KeyLogin"></a>

**`KeyLogin`** · `src/lib/machine_sync/login_sync.py:81-83` · class · ×0 files · ×0 uses

```python
class KeyLogin(_Login)
```

<a id="interface-Login"></a>

**`Login`** · `src/lib/machine_sync/login_sync.py:86` · constant · ×0 files · ×0 uses

```python
Login
```

<a id="interface-NewerLogin"></a>

**`NewerLogin`** · `src/lib/machine_sync/login_sync.py:101-107` · class · ×0 files · ×0 uses

```python
class NewerLogin(BaseModel)
```

<a id="interface-PROVIDERS"></a>

**`PROVIDERS`** · `src/lib/machine_sync/login_sync.py:41` · constant · ×0 files · ×0 uses

```python
PROVIDERS
```

<a id="interface-holdings"></a>

**`holdings`** · `src/lib/machine_sync/login_sync.py:385-392` · function · ×0 files · ×0 uses

```python
def holdings(pool: ConnectionPool) -> dict[str, HeldLogin]
```

What this host tells the others it holds, by digest.

<a id="interface-log"></a>

**`log`** · `src/lib/machine_sync/login_sync.py:39` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-newer_than"></a>

**`newer_than`** · `src/lib/machine_sync/login_sync.py:417-434` · function · ×0 files · ×0 uses

```python
def newer_than(pool: ConnectionPool, theirs: dict[str, HeldLogin]) -> dict[str, NewerLogin]
```

The logins this host has newer than the asking one, and all of Claude's when one of them differs.

<a id="interface-signing_out"></a>

**`signing_out`** · `src/lib/machine_sync/login_sync.py:254-271` · function · ×0 files · ×0 uses

```python
def signing_out(pool: ConnectionPool, provider: str) -> Iterator[None]
```

Record the removal of *provider*'s login by the block as the owner's sign-out, not as part of a lost file.

<a id="interface-sync_forever"></a>

**`sync_forever`** · `src/lib/machine_sync/login_sync.py:679-682` · function · ×0 files · ×0 uses

```python
async def sync_forever(pool: ConnectionPool, turn: RenewalTurn) -> None
```

Keep the logins in step with the other hosts, and *turn* current. Production only: the other hosts are its peers.

<a id="interface-take_over"></a>

**`take_over`** · `src/lib/machine_sync/login_sync.py:441-454` · function · ×0 files · ×0 uses

```python
def take_over(pool: ConnectionPool, incoming: dict[str, NewerLogin]) -> None
```

Store another host's logins where they are newer than this host's.
