# `src/backend/routes/config.py`

`/api/config`: the login's model defaults, preferences and host-only capabilities, plus the animated-background toggle.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/learnharness.py`](../../lib/learnharness.py.md)
- [`src/lib/model_provider_store.py`](../../lib/model_provider_store.py.md)
- [`src/lib/neovim_session.py`](../../lib/neovim_session.py.md)
- [`src/lib/user_preferences.py`](../../lib/user_preferences.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AnimatedBackgroundRequest`](#interface-AnimatedBackgroundRequest) | class | ×0 | ×0 |  | `src/backend/routes/config.py:55-56` |
| [`BackendConfig`](#interface-BackendConfig) | class | ×0 | ×0 | The stored model defaults and what this login may use. | `src/backend/routes/config.py:20-36` |
| [`get_config`](#interface-get_config) | function | ×0 | ×0 |  | `src/backend/routes/config.py:41-52` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/config.py:17` |
| [`set_animated_background`](#interface-set_animated_background) | function | ×0 | ×0 |  | `src/backend/routes/config.py:60-61` |

<a id="interface-AnimatedBackgroundRequest"></a>

**`AnimatedBackgroundRequest`** · `src/backend/routes/config.py:55-56` · class · ×0 files · ×0 uses

```python
class AnimatedBackgroundRequest(BaseModel)
```

<a id="interface-BackendConfig"></a>

**`BackendConfig`** · `src/backend/routes/config.py:20-36` · class · ×0 files · ×0 uses

```python
class BackendConfig(BaseModel)
```

The stored model defaults and what this login may use.

The store always holds every model default; the empty defaults only serve stub stores in tests,
so the schema still lists the model defaults as required.

<a id="interface-get_config"></a>

**`get_config`** · `src/backend/routes/config.py:41-52` · function · ×0 files · ×0 uses

```python
def get_config(
    store: ModelProviderStore = Depends(get_model_provider_store),
    identity: RequestIdentity = Depends(get_request_identity),
    preferences: UserPreferences = Depends(get_user_preferences),
) -> dict
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/config.py:17` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-set_animated_background"></a>

**`set_animated_background`** · `src/backend/routes/config.py:60-61` · function · ×0 files · ×0 uses

```python
def set_animated_background(body: AnimatedBackgroundRequest, preferences: UserPreferences = Depends(get_user_preferences)) -> None
```
