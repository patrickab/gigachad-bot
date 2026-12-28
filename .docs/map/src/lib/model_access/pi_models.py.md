# `src/lib/model_access/pi_models.py`

Lists the models Pi serves through genai-host and translates stored model ids to theirs.

Consumes:
- genai-host's `/v1/models`

Provides:
- The gateway id of a stored selector, the gateway catalog, image support and effort levels

Invariants:
- The id translation and the source of Pi's provider row are written again in `src/frontend/lib/models.ts`; `src/frontend/lib/__tests__/piModelCases.json` holds them for the tests of both languages
- The `litellm_proxy` prefix is kept because stored selectors carry it

Facts:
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
| [`GatewayUnavailable`](#interface-GatewayUnavailable) | class | ×1 | ×1 | genai-host's gateway does not answer, has no token yet, or sent an unreadable model list. | `src/lib/model_access/pi_models.py:54-55` |
| [`gateway_model_id`](#interface-gateway_model_id) | function | ×1 | ×2 | The gateway's `&lt;provider>/&lt;id>` of a stored selector: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`. | `src/lib/model_access/pi_models.py:29-36` |
| [`LITELLM_ID`](#interface-LITELLM_ID) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_models.py:24` |
| [`PROVIDER_LABEL`](#interface-PROVIDER_LABEL) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_models.py:40` |
| [`SOURCE`](#interface-SOURCE) | constant | ×0 | ×0 |  | `src/lib/model_access/pi_models.py:41` |
| [`catalog`](#interface-catalog) | function | ×0 | ×0 | Pi's providers and their models, or why they are missing (`online: false` plus a reason, never a failure). | `src/lib/model_access/pi_models.py:141-143` |
| [`catalog_entries`](#interface-catalog_entries) | function | ×0 | ×0 | The gateway's raw `/v1/models` rows, uncached. Raises `GatewayUnavailable`. | `src/lib/model_access/pi_models.py:63-79` |
| [`entry_thinking_levels`](#interface-entry_thinking_levels) | function | ×0 | ×0 | Pi's thinking ladder of a `/v1/models` row: `off` only when thinking can be off, empty when the model cannot reason. | `src/lib/model_access/pi_models.py:82-85` |
| [`group_by_provider`](#interface-group_by_provider) | function | ×0 | ×0 | Fold the flat gateway model list into its providers. | `src/lib/model_access/pi_models.py:88-109` |
| [`provider_label`](#interface-provider_label) | function | ×0 | ×0 |  | `src/lib/model_access/pi_models.py:58-60` |
| [`reset_cache`](#interface-reset_cache) | function | ×0 | ×0 |  | `src/lib/model_access/pi_models.py:162-165` |
| [`sees_images`](#interface-sees_images) | function | ×0 | ×0 | Whether `&lt;provider>/&lt;model>` takes images; False for a model the gateway does not serve now. | `src/lib/model_access/pi_models.py:146-155` |
| [`served_ladders`](#interface-served_ladders) | function | ×0 | ×0 | Every model the gateway serves -> its effort ladder, cached, None when the gateway is unreachable. | `src/lib/model_access/pi_models.py:173-178` |
| [`thinking_levels`](#interface-thinking_levels) | function | ×0 | ×0 | Effort levels the gateway accepts for `&lt;provider>/&lt;model>`, None when it is unreachable or lacks the model. | `src/lib/model_access/pi_models.py:181-184` |
| [`thinking_registry`](#interface-thinking_registry) | function | ×0 | ×0 | `&lt;provider>/&lt;model>` -> its effort ladder, empty for non-reasoning models, uncached. Raises `GatewayUnavailable`. | `src/lib/model_access/pi_models.py:168-170` |

<a id="interface-GatewayUnavailable"></a>

**`GatewayUnavailable`** · `src/lib/model_access/pi_models.py:54-55` · class · ×1 files · ×1 uses

```python
class GatewayUnavailable(RuntimeError)
```

genai-host's gateway does not answer, has no token yet, or sent an unreadable model list.

<a id="interface-gateway_model_id"></a>

**`gateway_model_id`** · `src/lib/model_access/pi_models.py:29-36` · function · ×1 files · ×2 uses

```python
def gateway_model_id(selector: str) -> str
```

The gateway's `<provider>/<id>` of a stored selector: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`.

<a id="interface-LITELLM_ID"></a>

**`LITELLM_ID`** · `src/lib/model_access/pi_models.py:24` · constant · ×0 files · ×0 uses

```python
LITELLM_ID
```

<a id="interface-PROVIDER_LABEL"></a>

**`PROVIDER_LABEL`** · `src/lib/model_access/pi_models.py:40` · constant · ×0 files · ×0 uses

```python
PROVIDER_LABEL
```

<a id="interface-SOURCE"></a>

**`SOURCE`** · `src/lib/model_access/pi_models.py:41` · constant · ×0 files · ×0 uses

```python
SOURCE
```

<a id="interface-catalog"></a>

**`catalog`** · `src/lib/model_access/pi_models.py:141-143` · function · ×0 files · ×0 uses

```python
def catalog(*, refresh: bool = False) -> dict[str, Any]
```

Pi's providers and their models, or why they are missing (`online: false` plus a reason, never a failure).

<a id="interface-catalog_entries"></a>

**`catalog_entries`** · `src/lib/model_access/pi_models.py:63-79` · function · ×0 files · ×0 uses

```python
def catalog_entries() -> list[dict[str, Any]]
```

The gateway's raw `/v1/models` rows, uncached. Raises `GatewayUnavailable`.

<a id="interface-entry_thinking_levels"></a>

**`entry_thinking_levels`** · `src/lib/model_access/pi_models.py:82-85` · function · ×0 files · ×0 uses

```python
def entry_thinking_levels(entry: dict[str, Any]) -> list[str]
```

Pi's thinking ladder of a `/v1/models` row: `off` only when thinking can be off, empty when the model cannot reason.

<a id="interface-group_by_provider"></a>

**`group_by_provider`** · `src/lib/model_access/pi_models.py:88-109` · function · ×0 files · ×0 uses

```python
def group_by_provider(entries: list[dict[str, Any]]) -> list[dict[str, Any]]
```

Fold the flat gateway model list into its providers.

<a id="interface-provider_label"></a>

**`provider_label`** · `src/lib/model_access/pi_models.py:58-60` · function · ×0 files · ×0 uses

```python
def provider_label(provider_id: str) -> str
```

<a id="interface-reset_cache"></a>

**`reset_cache`** · `src/lib/model_access/pi_models.py:162-165` · function · ×0 files · ×0 uses

```python
def reset_cache() -> None
```

<a id="interface-sees_images"></a>

**`sees_images`** · `src/lib/model_access/pi_models.py:146-155` · function · ×0 files · ×0 uses

```python
def sees_images(model_id: str) -> bool
```

Whether `<provider>/<model>` takes images; False for a model the gateway does not serve now.

True when the gateway's list cannot be read: Pi leaves images out for a model that takes none, while a wrong False
would keep them from one that does.

<a id="interface-served_ladders"></a>

**`served_ladders`** · `src/lib/model_access/pi_models.py:173-178` · function · ×0 files · ×0 uses

```python
def served_ladders() -> dict[str, list[str]] | None
```

Every model the gateway serves -> its effort ladder, cached, None when the gateway is unreachable.

<a id="interface-thinking_levels"></a>

**`thinking_levels`** · `src/lib/model_access/pi_models.py:181-184` · function · ×0 files · ×0 uses

```python
def thinking_levels(model_id: str) -> list[str] | None
```

Effort levels the gateway accepts for `<provider>/<model>`, None when it is unreachable or lacks the model.

<a id="interface-thinking_registry"></a>

**`thinking_registry`** · `src/lib/model_access/pi_models.py:168-170` · function · ×0 files · ×0 uses

```python
def thinking_registry() -> dict[str, list[str]]
```

`<provider>/<model>` -> its effort ladder, empty for non-reasoning models, uncached. Raises `GatewayUnavailable`.
