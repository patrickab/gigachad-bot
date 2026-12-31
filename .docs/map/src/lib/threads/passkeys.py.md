# `src/lib/threads/passkeys.py`

Passkeys of agents in Bitwarden and 1Password: each lies as JSON in the field `passkey` of an item of its own.

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/threads/thread_secrets.py`](thread_secrets.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FIELD`](#interface-FIELD) | constant | ×0 | ×0 |  | `src/lib/threads/passkeys.py:18` |
| [`ONE_PASSWORD_VAULT`](#interface-ONE_PASSWORD_VAULT) | constant | ×0 | ×0 |  | `src/lib/threads/passkeys.py:19` |
| [`Passkey`](#interface-Passkey) | class | ×0 | ×0 | A credential as Chrome's virtual authenticator takes and gives it; all but the site is base64. | `src/lib/threads/passkeys.py:25-37` |
| [`Vault`](#interface-Vault) | constant | ×0 | ×0 |  | `src/lib/threads/passkeys.py:16` |
| [`fetch`](#interface-fetch) | function | ×0 | ×0 |  | `src/lib/threads/passkeys.py:71-83` |
| [`require_usable`](#interface-require_usable) | function | ×0 | ×0 | Raise `SecretUnresolvable` unless *vault* takes a new item now: a passkey the site knows must not get lost. | `src/lib/threads/passkeys.py:86-96` |
| [`store`](#interface-store) | function | ×0 | ×0 | Create an item for *passkey* and return the reference to it. | `src/lib/threads/passkeys.py:40-60` |

<a id="interface-FIELD"></a>

**`FIELD`** · `src/lib/threads/passkeys.py:18` · constant · ×0 files · ×0 uses

```python
FIELD
```

<a id="interface-ONE_PASSWORD_VAULT"></a>

**`ONE_PASSWORD_VAULT`** · `src/lib/threads/passkeys.py:19` · constant · ×0 files · ×0 uses

```python
ONE_PASSWORD_VAULT
```

<a id="interface-Passkey"></a>

**`Passkey`** · `src/lib/threads/passkeys.py:25-37` · class · ×0 files · ×0 uses

```python
class Passkey(ContractModel)
```

A credential as Chrome's virtual authenticator takes and gives it; all but the site is base64.

<a id="interface-Vault"></a>

**`Vault`** · `src/lib/threads/passkeys.py:16` · constant · ×0 files · ×0 uses

```python
Vault
```

<a id="interface-fetch"></a>

**`fetch`** · `src/lib/threads/passkeys.py:71-83` · function · ×0 files · ×0 uses

```python
def fetch(reference: str) -> Passkey
```

<a id="interface-require_usable"></a>

**`require_usable`** · `src/lib/threads/passkeys.py:86-96` · function · ×0 files · ×0 uses

```python
def require_usable(vault: Vault) -> None
```

Raise `SecretUnresolvable` unless *vault* takes a new item now: a passkey the site knows must not get lost.

<a id="interface-store"></a>

**`store`** · `src/lib/threads/passkeys.py:40-60` · function · ×0 files · ×0 uses

```python
def store(vault: Vault, passkey: Passkey) -> str
```

Create an item for *passkey* and return the reference to it.
