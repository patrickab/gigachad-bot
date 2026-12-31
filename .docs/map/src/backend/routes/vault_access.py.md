# `src/backend/routes/vault_access.py`

`/api/vault-access`: which secrets and passkeys of the owner's password managers agents may use. Host access only.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/lib/foundation/upstream.py`](../../lib/foundation/upstream.py.md)
- [`src/lib/machine_sync/vault_access.py`](../../lib/machine_sync/vault_access.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)
- [`src/lib/threads/secret_allow_list.py`](../../lib/threads/secret_allow_list.py.md)
- [`src/lib/threads/thread_secrets.py`](../../lib/threads/thread_secrets.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AllowedSecret`](#interface-AllowedSecret) | class | ×0 | ×0 |  | `src/backend/routes/vault_access.py:33-35` |
| [`PasskeyAccess`](#interface-PasskeyAccess) | class | ×0 | ×0 |  | `src/backend/routes/vault_access.py:38-40` |
| [`VaultAccessEntry`](#interface-VaultAccessEntry) | class | ×0 | ×0 |  | `src/backend/routes/vault_access.py:26-30` |
| [`VaultEntryKey`](#interface-VaultEntryKey) | class | ×0 | ×0 |  | `src/backend/routes/vault_access.py:43-45` |
| [`get_vault_access`](#interface-get_vault_access) | function | ×0 | ×0 |  | `src/backend/routes/vault_access.py:49-50` |
| [`put_allowed_secret`](#interface-put_allowed_secret) | function | ×0 | ×0 | Let agents use a secret by name without asking, on every host. | `src/backend/routes/vault_access.py:54-57` |
| [`put_passkey_access`](#interface-put_passkey_access) | function | ×0 | ×0 | Choose whether agents ask before each use of a site's passkey. | `src/backend/routes/vault_access.py:61-64` |
| [`remove_vault_access`](#interface-remove_vault_access) | function | ×0 | ×0 | Take an entry from agents on every host; the password manager keeps its item. | `src/backend/routes/vault_access.py:68-71` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/vault_access.py:16-21` |

<a id="interface-AllowedSecret"></a>

**`AllowedSecret`** · `src/backend/routes/vault_access.py:33-35` · class · ×0 files · ×0 uses

```python
class AllowedSecret(ContractModel)
```

<a id="interface-PasskeyAccess"></a>

**`PasskeyAccess`** · `src/backend/routes/vault_access.py:38-40` · class · ×0 files · ×0 uses

```python
class PasskeyAccess(ContractModel)
```

<a id="interface-VaultAccessEntry"></a>

**`VaultAccessEntry`** · `src/backend/routes/vault_access.py:26-30` · class · ×0 files · ×0 uses

```python
class VaultAccessEntry(ContractModel)
```

<a id="interface-VaultEntryKey"></a>

**`VaultEntryKey`** · `src/backend/routes/vault_access.py:43-45` · class · ×0 files · ×0 uses

```python
class VaultEntryKey(ContractModel)
```

<a id="interface-get_vault_access"></a>

**`get_vault_access`** · `src/backend/routes/vault_access.py:49-50` · function · ×0 files · ×0 uses

```python
def get_vault_access() -> list[VaultAccessEntry]
```

<a id="interface-put_allowed_secret"></a>

**`put_allowed_secret`** · `src/backend/routes/vault_access.py:54-57` · function · ×0 files · ×0 uses

```python
def put_allowed_secret(body: AllowedSecret) -> None
```

Let agents use a secret by name without asking, on every host.

<a id="interface-put_passkey_access"></a>

**`put_passkey_access`** · `src/backend/routes/vault_access.py:61-64` · function · ×0 files · ×0 uses

```python
def put_passkey_access(body: PasskeyAccess) -> None
```

Choose whether agents ask before each use of a site's passkey.

<a id="interface-remove_vault_access"></a>

**`remove_vault_access`** · `src/backend/routes/vault_access.py:68-71` · function · ×0 files · ×0 uses

```python
def remove_vault_access(body: VaultEntryKey) -> None
```

Take an entry from agents on every host; the password manager keeps its item.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/vault_access.py:16-21` · constant · ×0 files · ×0 uses

```python
router
```
