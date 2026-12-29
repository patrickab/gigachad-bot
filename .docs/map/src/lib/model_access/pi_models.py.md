# `src/lib/model_access/pi_models.py`

Lists the models Pi serves through genai-host and translates stored model ids to theirs.

Consumes:
- genai-host's `/v1/models`, of each row the fields of `CompletionModel` in `packages/completion-bridge/src/contract.ts`

Provides:
- The gateway id of a stored selector, the gateway catalog, image support and effort levels
- A catalog that answers `online: false` instead of failing while the models cannot be read; the reason is only logged

Invariants:
- The id translation and the source of Pi's provider row are written again in `src/frontend/lib/models.ts`; `src/frontend/lib/__tests__/piModelCases.json` holds them for the tests of both languages
- The `litellm_proxy` prefix is kept because stored selectors carry it

Facts:
- The model list is validated as a whole: one row lacking a read field makes it unreadable (`GatewayUnavailable`)
- The row's label `Pi` is written again for a new row in `features/settings/ModelSettingsPanel.tsx` of the frontend

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/lib/foundation/ttl_cache.py`](../foundation/ttl_cache.py.md)
- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/model_access/genai_host.py`](genai_host.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../../backend/routes/chat.py.md)
- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)
- [`src/lib/model_access/completions.py`](completions.py.md)
- [`src/lib/model_access/model_provider_store.py`](model_provider_store.py.md)
- [`src/lib/model_access/reasoning_levels.py`](reasoning_levels.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GatewayUnavailable`](#interface-GatewayUnavailable) | class | ×1 | ×1 | genai-host's gateway does not answer, has no token yet, or sent an unreadable model list. | `src/lib/model_access/pi_models.py:57-58` |
| [`gateway_model_id`](#interface-gateway_model_id) | function | ×1 | ×1 | The gateway's `&lt;provider>/&lt;id>` of a stored selector: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`. | `src/lib/model_access/pi_models.py:32-39` |
| [`CompletionModel`](#interface-CompletionModel) | class | ×0 | ×0 | The fields read of a `/v1/models` row, `CompletionModel` in `packages/completion-bridge/src/contract.ts`. | `src/lib/model_access/pi_models.py:61-69` |
| [`LITELLM_ID`](#interface-LITELLM_ID) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_models.py:27` |
| [`PROVIDER_LABEL`](#interface-PROVIDER_LABEL) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_models.py:43` |
| [`SOURCE`](#interface-SOURCE) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_models.py:44` |
| [`catalog`](#interface-catalog) | function | ×0 | ×0 | Pi's providers and their models, `online: false` instead of a failure while they cannot be read. | `src/lib/model_access/pi_models.py:134-136` |
| [`group_by_provider`](#interface-group_by_provider) | function | ×0 | ×0 | Fold the flat gateway model list into its providers. | `src/lib/model_access/pi_models.py:96-104` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_models.py:23` |
| [`provider_label`](#interface-provider_label) | function | ×0 | ×0 |  | `src/lib/model_access/pi_models.py:76-78` |
| [`reset_cache`](#interface-reset_cache) | function | ×0 | ×0 |  | `src/lib/model_access/pi_models.py:155-158` |
| [`sees_images`](#interface-sees_images) | function | ×0 | ×0 | Whether `&lt;provider>/&lt;model>` takes images; False for a model the gateway does not serve now. | `src/lib/model_access/pi_models.py:139-148` |
| [`served_ladders`](#interface-served_ladders) | function | ×0 | ×0 | Every model the gateway serves -> its effort ladder, cached, None when the gateway is unreachable. | `src/lib/model_access/pi_models.py:166-171` |
| [`served_models`](#interface-served_models) | function | ×0 | ×0 | The models the gateway serves, uncached. Raises `GatewayUnavailable`. | `src/lib/model_access/pi_models.py:81-93` |
| [`thinking_levels`](#interface-thinking_levels) | function | ×0 | ×0 | Effort levels the gateway accepts for `&lt;provider>/&lt;model>`, None when it is unreachable or lacks the model. | `src/lib/model_access/pi_models.py:174-177` |
| [`thinking_registry`](#interface-thinking_registry) | function | ×0 | ×0 | `&lt;provider>/&lt;model>` -> its effort ladder, empty for non-reasoning models, uncached. Raises `GatewayUnavailable`. | `src/lib/model_access/pi_models.py:161-163` |

<a id="interface-GatewayUnavailable"></a>

**`GatewayUnavailable`** · `src/lib/model_access/pi_models.py:57-58` · class · ×1 files · ×1 uses

```python
class GatewayUnavailable(RuntimeError)
```

genai-host's gateway does not answer, has no token yet, or sent an unreadable model list.

<a id="interface-gateway_model_id"></a>

**`gateway_model_id`** · `src/lib/model_access/pi_models.py:32-39` · function · ×1 files · ×1 uses

```python
def gateway_model_id(selector: str) -> str
```

The gateway's `<provider>/<id>` of a stored selector: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`.

<a id="interface-CompletionModel"></a>

**`CompletionModel`** · `src/lib/model_access/pi_models.py:61-69` · class · ×0 files · ×0 uses

```python
class CompletionModel(ContractModel)
```

The fields read of a `/v1/models` row, `CompletionModel` in `packages/completion-bridge/src/contract.ts`.

<a id="interface-LITELLM_ID"></a>

**`LITELLM_ID`** · `src/lib/model_access/pi_models.py:27` · constant · ×0 files · ×0 uses

```python
LITELLM_ID
```

<a id="interface-PROVIDER_LABEL"></a>

**`PROVIDER_LABEL`** · `src/lib/model_access/pi_models.py:43` · constant · ×0 files · ×0 uses

```python
PROVIDER_LABEL
```

<a id="interface-SOURCE"></a>

**`SOURCE`** · `src/lib/model_access/pi_models.py:44` · constant · ×0 files · ×0 uses

```python
SOURCE
```

<a id="interface-catalog"></a>

**`catalog`** · `src/lib/model_access/pi_models.py:134-136` · function · ×0 files · ×0 uses

```python
def catalog(*, refresh: bool = False) -> dict[str, Any]
```

Pi's providers and their models, `online: false` instead of a failure while they cannot be read.

<a id="interface-group_by_provider"></a>

**`group_by_provider`** · `src/lib/model_access/pi_models.py:96-104` · function · ×0 files · ×0 uses

```python
def group_by_provider(served: list[CompletionModel]) -> list[dict[str, Any]]
```

Fold the flat gateway model list into its providers.

<a id="interface-log"></a>

**`log`** · `src/lib/model_access/pi_models.py:23` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-provider_label"></a>

**`provider_label`** · `src/lib/model_access/pi_models.py:76-78` · function · ×0 files · ×0 uses

```python
def provider_label(provider_id: str) -> str
```

<a id="interface-reset_cache"></a>

**`reset_cache`** · `src/lib/model_access/pi_models.py:155-158` · function · ×0 files · ×0 uses

```python
def reset_cache() -> None
```

<a id="interface-sees_images"></a>

**`sees_images`** · `src/lib/model_access/pi_models.py:139-148` · function · ×0 files · ×0 uses

```python
def sees_images(model_id: str) -> bool
```

Whether `<provider>/<model>` takes images; False for a model the gateway does not serve now.

True when the gateway's list cannot be read: Pi leaves images out for a model that takes none, while a wrong False
would keep them from one that does.

<a id="interface-served_ladders"></a>

**`served_ladders`** · `src/lib/model_access/pi_models.py:166-171` · function · ×0 files · ×0 uses

```python
def served_ladders() -> dict[str, list[str]] | None
```

Every model the gateway serves -> its effort ladder, cached, None when the gateway is unreachable.

<a id="interface-served_models"></a>

**`served_models`** · `src/lib/model_access/pi_models.py:81-93` · function · ×0 files · ×0 uses

```python
def served_models() -> list[CompletionModel]
```

The models the gateway serves, uncached. Raises `GatewayUnavailable`.

<a id="interface-thinking_levels"></a>

**`thinking_levels`** · `src/lib/model_access/pi_models.py:174-177` · function · ×0 files · ×0 uses

```python
def thinking_levels(model_id: str) -> list[str] | None
```

Effort levels the gateway accepts for `<provider>/<model>`, None when it is unreachable or lacks the model.

<a id="interface-thinking_registry"></a>

**`thinking_registry`** · `src/lib/model_access/pi_models.py:161-163` · function · ×0 files · ×0 uses

```python
def thinking_registry() -> dict[str, list[str]]
```

`<provider>/<model>` -> its effort ladder, empty for non-reasoning models, uncached. Raises `GatewayUnavailable`.
