# `src/backend/routes/config.py`

Tells the browser its model defaults and allowed host features, and reads, changes and syncs the user's settings.

Consumes:
- Model provider store for the default models
- The request identity, which says whether the login has host access
- The user's settings store and the settings sync between the user's hosts

Provides:
- `host_access` and `neovim_available`, from which the browser learns which host-only features this login has
- Settings that contain only what the user set: unset ones are left out of the answer
- An exchange of newer settings with another host of the user, called by that host and not by the browser

Invariants:
- `neovim_available` is true only when Neovim is installed with a configuration folder and the login has host access

Facts:
- A settings patch changes only the fields it names; sending null resets a field
- The empty model defaults in the response model exist only for stub stores in tests

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/host_programs/neovim_session.py`](../../lib/host_programs/neovim_session.py.md)
- [`src/lib/machine_sync/settings_sync.py`](../../lib/machine_sync/settings_sync.py.md)
- [`src/lib/model_access/model_provider_store.py`](../../lib/model_access/model_provider_store.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)
- [`src/lib/storage/user_settings.py`](../../lib/storage/user_settings.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BackendConfig`](#interface-BackendConfig) | class | ×0 | ×0 | The stored model defaults and what this login may use. | `src/backend/routes/config.py:24-36` |
| [`get_config`](#interface-get_config) | function | ×0 | ×0 |  | `src/backend/routes/config.py:41-49` |
| [`get_settings`](#interface-get_settings) | function | ×0 | ×0 |  | `src/backend/routes/config.py:53-54` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/config.py:21` |
| [`sync_settings`](#interface-sync_settings) | function | ×0 | ×0 | Take over what another host of the user has newer and answer what this one has newer. | `src/backend/routes/config.py:63-67` |
| [`update_settings`](#interface-update_settings) | function | ×0 | ×0 |  | `src/backend/routes/config.py:58-59` |

<a id="interface-BackendConfig"></a>

**`BackendConfig`** · `src/backend/routes/config.py:24-36` · class · ×0 files · ×0 uses

```python
class BackendConfig(BaseModel)
```

The stored model defaults and what this login may use.

The store always holds every model default; the empty defaults only serve stub stores in tests,
so the schema still lists the model defaults as required.

<a id="interface-get_config"></a>

**`get_config`** · `src/backend/routes/config.py:41-49` · function · ×0 files · ×0 uses

```python
def get_config(
    store: ModelProviderStore = Depends(get_model_provider_store),
    identity: RequestIdentity = Depends(get_request_identity),
) -> dict
```

<a id="interface-get_settings"></a>

**`get_settings`** · `src/backend/routes/config.py:53-54` · function · ×0 files · ×0 uses

```python
def get_settings(store: UserSettingsStore = Depends(get_user_settings)) -> UserSettings
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/config.py:21` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-sync_settings"></a>

**`sync_settings`** · `src/backend/routes/config.py:63-67` · function · ×0 files · ×0 uses

```python
def sync_settings(
    changes: dict[str, SettingChange], identity: RequestIdentity = Depends(get_request_identity)
) -> dict[str, SettingChange]
```

Take over what another host of the user has newer and answer what this one has newer.

<a id="interface-update_settings"></a>

**`update_settings`** · `src/backend/routes/config.py:58-59` · function · ×0 files · ×0 uses

```python
def update_settings(changes: UserSettings, store: UserSettingsStore = Depends(get_user_settings)) -> UserSettings
```
