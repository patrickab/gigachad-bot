# `src/lib/pi_models.py`

Lists the models Pi can serve and translates the app's stored model names into the gateway's names

Backend chats run through the completion gateway of genai-host, the app's Bun service, on the user's Pi logins (Pi is the coding agent the app builds on), Anthropic models through the program OMP instead when it is installed. This file reads that gateway's model list for the settings panel and for each model's reasoning effort levels, and maps a stored model selector to the id the gateway expects.

Consumes:
- The gateway's `/v1/models` list, with genai-host's bearer token

Provides:
- A model catalogue that never fails: when the gateway is unreachable it says so with a reason
- Effort levels per model, None when the gateway is unreachable or lacks the model, empty when the model cannot reason
- Translation of a stored selector to a gateway id

Invariants:
- `litellm_proxy` stays the selector prefix of Pi models: stored selectors carry it
- The selector translation is mirrored by the frontend's `gatewayModelId` in `src/frontend/lib/models.ts`: change both together

State:
- Catalogue and effort levels cached in process memory for 60 s

Facts:
- The catalogue caches failures as well, so a gateway that just started shows as offline for up to 60 s unless refreshed; effort levels cache only successful reads
- The provider `gemini` in stored selectors is called `google` by the gateway
- genai-host counts as installed once its token exists, which it writes on its first start

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/genai_host.py`](genai_host.py.md)
- [`src/lib/ttl_cache.py`](ttl_cache.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/models.py`](../backend/routes/models.py.md)
- [`src/lib/completions.py`](completions.py.md)
- [`src/lib/model_provider_store.py`](model_provider_store.py.md)
- [`src/lib/reasoning_levels.py`](reasoning_levels.py.md)
- [`src/lib/research.py`](research.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GatewayUnavailable`](#interface-GatewayUnavailable) | class | ×1 | ×1 | genai-host's gateway does not answer, has no token yet, or sent an unreadable model list. | `src/lib/pi_models.py:56-57` |
| [`gateway_model_id`](#interface-gateway_model_id) | function | ×1 | ×2 | The gateway's `&lt;provider>/&lt;id>` of a stored selector: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`. | `src/lib/pi_models.py:29-39` |
| [`LITELLM_ID`](#interface-LITELLM_ID) | constant | ×0 | ×0 |  | `src/lib/pi_models.py:24` |
| [`PROVIDER_LABEL`](#interface-PROVIDER_LABEL) | constant | ×0 | ×0 |  | `src/lib/pi_models.py:43` |
| [`SOURCE`](#interface-SOURCE) | constant | ×0 | ×0 |  | `src/lib/pi_models.py:44` |
| [`catalog`](#interface-catalog) | function | ×0 | ×0 | Pi's providers and their models, or why they are missing (`online: false` plus a reason, never a failure). | `src/lib/pi_models.py:143-145` |
| [`catalog_entries`](#interface-catalog_entries) | function | ×0 | ×0 | The gateway's raw `/v1/models` rows, uncached. Raises `GatewayUnavailable`. | `src/lib/pi_models.py:65-81` |
| [`entry_thinking_levels`](#interface-entry_thinking_levels) | function | ×0 | ×0 | Pi's thinking ladder of a `/v1/models` row: `off` only when thinking can be off, empty when the model cannot reason. | `src/lib/pi_models.py:84-87` |
| [`group_by_provider`](#interface-group_by_provider) | function | ×0 | ×0 | Fold the flat gateway model list into its providers. | `src/lib/pi_models.py:90-111` |
| [`provider_label`](#interface-provider_label) | function | ×0 | ×0 |  | `src/lib/pi_models.py:60-62` |
| [`reset_cache`](#interface-reset_cache) | function | ×0 | ×0 |  | `src/lib/pi_models.py:148-150` |
| [`served_ladders`](#interface-served_ladders) | function | ×0 | ×0 | Every model the gateway serves -> its effort ladder, cached, None when the gateway is unreachable. | `src/lib/pi_models.py:158-163` |
| [`thinking_levels`](#interface-thinking_levels) | function | ×0 | ×0 | Effort levels the gateway accepts for `&lt;provider>/&lt;model>`, None when it is unreachable or lacks the model. | `src/lib/pi_models.py:166-169` |
| [`thinking_registry`](#interface-thinking_registry) | function | ×0 | ×0 | `&lt;provider>/&lt;model>` -> its effort ladder, empty for non-reasoning models, uncached. Raises `GatewayUnavailable`. | `src/lib/pi_models.py:153-155` |

<a id="interface-GatewayUnavailable"></a>

**`GatewayUnavailable`** · `src/lib/pi_models.py:56-57` · class · ×1 files · ×1 uses

```python
class GatewayUnavailable(RuntimeError)
```

genai-host's gateway does not answer, has no token yet, or sent an unreadable model list.

<a id="interface-gateway_model_id"></a>

**`gateway_model_id`** · `src/lib/pi_models.py:29-39` · function · ×1 files · ×2 uses

```python
def gateway_model_id(selector: str) -> str
```

The gateway's `<provider>/<id>` of a stored selector: `litellm_proxy/x` -> `x`, `gemini/m` -> `google/m`.

Mirrored by the frontend's `gatewayModelId` (`src/frontend/lib/models.ts`), keep both in step.

<a id="interface-LITELLM_ID"></a>

**`LITELLM_ID`** · `src/lib/pi_models.py:24` · constant · ×0 files · ×0 uses

```python
LITELLM_ID
```

<a id="interface-PROVIDER_LABEL"></a>

**`PROVIDER_LABEL`** · `src/lib/pi_models.py:43` · constant · ×0 files · ×0 uses

```python
PROVIDER_LABEL
```

<a id="interface-SOURCE"></a>

**`SOURCE`** · `src/lib/pi_models.py:44` · constant · ×0 files · ×0 uses

```python
SOURCE
```

<a id="interface-catalog"></a>

**`catalog`** · `src/lib/pi_models.py:143-145` · function · ×0 files · ×0 uses

```python
def catalog(*, refresh: bool = False) -> dict[str, Any]
```

Pi's providers and their models, or why they are missing (`online: false` plus a reason, never a failure).

<a id="interface-catalog_entries"></a>

**`catalog_entries`** · `src/lib/pi_models.py:65-81` · function · ×0 files · ×0 uses

```python
def catalog_entries() -> list[dict[str, Any]]
```

The gateway's raw `/v1/models` rows, uncached. Raises `GatewayUnavailable`.

<a id="interface-entry_thinking_levels"></a>

**`entry_thinking_levels`** · `src/lib/pi_models.py:84-87` · function · ×0 files · ×0 uses

```python
def entry_thinking_levels(entry: dict[str, Any]) -> list[str]
```

Pi's thinking ladder of a `/v1/models` row: `off` only when thinking can be off, empty when the model cannot reason.

<a id="interface-group_by_provider"></a>

**`group_by_provider`** · `src/lib/pi_models.py:90-111` · function · ×0 files · ×0 uses

```python
def group_by_provider(entries: list[dict[str, Any]]) -> list[dict[str, Any]]
```

Fold the flat gateway model list into its providers.

<a id="interface-provider_label"></a>

**`provider_label`** · `src/lib/pi_models.py:60-62` · function · ×0 files · ×0 uses

```python
def provider_label(provider_id: str) -> str
```

<a id="interface-reset_cache"></a>

**`reset_cache`** · `src/lib/pi_models.py:148-150` · function · ×0 files · ×0 uses

```python
def reset_cache() -> None
```

<a id="interface-served_ladders"></a>

**`served_ladders`** · `src/lib/pi_models.py:158-163` · function · ×0 files · ×0 uses

```python
def served_ladders() -> dict[str, list[str]] | None
```

Every model the gateway serves -> its effort ladder, cached, None when the gateway is unreachable.

<a id="interface-thinking_levels"></a>

**`thinking_levels`** · `src/lib/pi_models.py:166-169` · function · ×0 files · ×0 uses

```python
def thinking_levels(model_id: str) -> list[str] | None
```

Effort levels the gateway accepts for `<provider>/<model>`, None when it is unreachable or lacks the model.

<a id="interface-thinking_registry"></a>

**`thinking_registry`** · `src/lib/pi_models.py:153-155` · function · ×0 files · ×0 uses

```python
def thinking_registry() -> dict[str, list[str]]
```

`<provider>/<model>` -> its effort ladder, empty for non-reasoning models, uncached. Raises `GatewayUnavailable`.
