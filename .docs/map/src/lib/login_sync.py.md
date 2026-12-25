# `src/lib/login_sync.py`

Pi's logins, the same on every host of the network: the newest login of a provider wins.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/atomic_write.py`](atomic_write.py.md)
- [`src/lib/genai_host.py`](genai_host.py.md)
- [`src/lib/machines.py`](machines.py.md)

## Imported by

- [`src/backend/routes/machines.py`](../backend/routes/machines.py.md)
- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HeldLogin`](#interface-HeldLogin) | class | ×0 | ×0 | What a host holds of one provider: the digest of its login, None once removed, and when that changed. | `src/lib/login_sync.py:87-93` |
| [`KeyLogin`](#interface-KeyLogin) | class | ×0 | ×0 |  | `src/lib/login_sync.py:79-81` |
| [`LOOK_SECONDS`](#interface-LOOK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/login_sync.py:50` |
| [`Login`](#interface-Login) | constant | ×0 | ×0 |  | `src/lib/login_sync.py:84` |
| [`LoginsUnreadable`](#interface-LoginsUnreadable) | class | ×0 | ×0 | `auth.json` holds no JSON object right now. | `src/lib/login_sync.py:108-109` |
| [`NewerLogin`](#interface-NewerLogin) | class | ×0 | ×0 |  | `src/lib/login_sync.py:96-100` |
| [`OAuthLogin`](#interface-OAuthLogin) | class | ×0 | ×0 |  | `src/lib/login_sync.py:72-76` |
| [`PROVIDERS`](#interface-PROVIDERS) | constant | ×0 | ×0 |  | `src/lib/login_sync.py:47` |
| [`holdings`](#interface-holdings) | function | ×0 | ×0 | What this host tells the others it holds, by digest. | `src/lib/login_sync.py:221-228` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/login_sync.py:45` |
| [`newer_than`](#interface-newer_than) | function | ×0 | ×0 | The logins this host has newer than the asking one. | `src/lib/login_sync.py:231-241` |
| [`start`](#interface-start) | function | ×0 | ×0 | Keep the logins in step with the other hosts for the backend's lifetime. Production only: they are its peers. | `src/lib/login_sync.py:366-368` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/login_sync.py:371-375` |
| [`take_over`](#interface-take_over) | function | ×0 | ×0 | Store another host's logins where they are newer than this host's. | `src/lib/login_sync.py:244-266` |

<a id="interface-HeldLogin"></a>

**`HeldLogin`** · `src/lib/login_sync.py:87-93` · class · ×0 files · ×0 uses

```python
class HeldLogin(BaseModel)
```

What a host holds of one provider: the digest of its login, None once removed, and when that changed.

<a id="interface-KeyLogin"></a>

**`KeyLogin`** · `src/lib/login_sync.py:79-81` · class · ×0 files · ×0 uses

```python
class KeyLogin(_Login)
```

<a id="interface-LOOK_SECONDS"></a>

**`LOOK_SECONDS`** · `src/lib/login_sync.py:50` · constant · ×0 files · ×0 uses

```python
LOOK_SECONDS
```

<a id="interface-Login"></a>

**`Login`** · `src/lib/login_sync.py:84` · constant · ×0 files · ×0 uses

```python
Login
```

<a id="interface-LoginsUnreadable"></a>

**`LoginsUnreadable`** · `src/lib/login_sync.py:108-109` · class · ×0 files · ×0 uses

```python
class LoginsUnreadable(Exception)
```

`auth.json` holds no JSON object right now.

<a id="interface-NewerLogin"></a>

**`NewerLogin`** · `src/lib/login_sync.py:96-100` · class · ×0 files · ×0 uses

```python
class NewerLogin(BaseModel)
```

<a id="interface-OAuthLogin"></a>

**`OAuthLogin`** · `src/lib/login_sync.py:72-76` · class · ×0 files · ×0 uses

```python
class OAuthLogin(_Login)
```

<a id="interface-PROVIDERS"></a>

**`PROVIDERS`** · `src/lib/login_sync.py:47` · constant · ×0 files · ×0 uses

```python
PROVIDERS
```

<a id="interface-holdings"></a>

**`holdings`** · `src/lib/login_sync.py:221-228` · function · ×0 files · ×0 uses

```python
def holdings(pool: ConnectionPool) -> dict[str, HeldLogin]
```

What this host tells the others it holds, by digest.

<a id="interface-log"></a>

**`log`** · `src/lib/login_sync.py:45` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-newer_than"></a>

**`newer_than`** · `src/lib/login_sync.py:231-241` · function · ×0 files · ×0 uses

```python
def newer_than(pool: ConnectionPool, theirs: dict[str, HeldLogin]) -> dict[str, NewerLogin]
```

The logins this host has newer than the asking one.

<a id="interface-start"></a>

**`start`** · `src/lib/login_sync.py:366-368` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool) -> None
```

Keep the logins in step with the other hosts for the backend's lifetime. Production only: they are its peers.

<a id="interface-stop"></a>

**`stop`** · `src/lib/login_sync.py:371-375` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-take_over"></a>

**`take_over`** · `src/lib/login_sync.py:244-266` · function · ×0 files · ×0 uses

```python
def take_over(pool: ConnectionPool, incoming: dict[str, NewerLogin]) -> None
```

Store another host's logins where they are newer than this host's.
