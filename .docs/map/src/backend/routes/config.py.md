# `src/backend/routes/config.py`

`/api/config`: the login's model defaults and host-only capabilities. `/api/settings`: the user's settings.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/learnharness.py`](../../lib/learnharness.py.md)
- [`src/lib/model_provider_store.py`](../../lib/model_provider_store.py.md)
- [`src/lib/neovim_session.py`](../../lib/neovim_session.py.md)
- [`src/lib/user_settings.py`](../../lib/user_settings.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BackendConfig`](#interface-BackendConfig) | class | ×0 | ×0 | The stored model defaults and what this login may use. | `src/backend/routes/config.py:21-36` |
| [`get_config`](#interface-get_config) | function | ×0 | ×0 |  | `src/backend/routes/config.py:41-50` |
| [`get_settings`](#interface-get_settings) | function | ×0 | ×0 |  | `src/backend/routes/config.py:54-55` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/config.py:18` |
| [`update_settings`](#interface-update_settings) | function | ×0 | ×0 |  | `src/backend/routes/config.py:59-60` |

<a id="interface-BackendConfig"></a>

**`BackendConfig`** · `src/backend/routes/config.py:21-36` · class · ×0 files · ×0 uses

```python
class BackendConfig(BaseModel)
```

The stored model defaults and what this login may use.

The store always holds every model default; the empty defaults only serve stub stores in tests,
so the schema still lists the model defaults as required.

<a id="interface-get_config"></a>

**`get_config`** · `src/backend/routes/config.py:41-50` · function · ×0 files · ×0 uses

```python
def get_config(
    store: ModelProviderStore = Depends(get_model_provider_store),
    identity: RequestIdentity = Depends(get_request_identity),
) -> dict
```

<a id="interface-get_settings"></a>

**`get_settings`** · `src/backend/routes/config.py:54-55` · function · ×0 files · ×0 uses

```python
def get_settings(store: UserSettingsStore = Depends(get_user_settings)) -> UserSettings
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/config.py:18` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-update_settings"></a>

**`update_settings`** · `src/backend/routes/config.py:59-60` · function · ×0 files · ×0 uses

```python
def update_settings(changes: UserSettings, store: UserSettingsStore = Depends(get_user_settings)) -> UserSettings
```
