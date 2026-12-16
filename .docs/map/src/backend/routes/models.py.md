# `src/backend/routes/models.py`

?

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/model_provider_store.py`](../../lib/model_provider_store.py.md)
- [`src/lib/ollama_models.py`](../../lib/ollama_models.py.md)
- [`src/lib/pi_models.py`](../../lib/pi_models.py.md)
- [`src/lib/prompt_store.py`](../../lib/prompt_store.py.md)
- [`src/lib/provider_usage.py`](../../lib/provider_usage.py.md)
- [`src/lib/reasoning_levels.py`](../../lib/reasoning_levels.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelDefaults`](#interface-ModelDefaults) | class | ×0 | ×0 |  | `src/backend/routes/models.py:98-102` |
| [`Models`](#interface-Models) | constant | ×0 | ×0 |  | `src/backend/routes/models.py:17` |
| [`OrderBody`](#interface-OrderBody) | class | ×0 | ×0 |  | `src/backend/routes/models.py:64-65` |
| [`PromptSave`](#interface-PromptSave) | class | ×0 | ×0 |  | `src/backend/routes/models.py:167-168` |
| [`Prompts`](#interface-Prompts) | constant | ×0 | ×0 |  | `src/backend/routes/models.py:18` |
| [`ProviderCatalog`](#interface-ProviderCatalog) | class | ×0 | ×0 |  | `src/backend/routes/models.py:94-95` |
| [`ProviderDefinition`](#interface-ProviderDefinition) | class | ×0 | ×0 |  | `src/backend/routes/models.py:86-91` |
| [`Slug`](#interface-Slug) | constant | ×0 | ×0 |  | `src/backend/routes/models.py:21` |
| [`delete_prompt`](#interface-delete_prompt) | function | ×0 | ×0 |  | `src/backend/routes/models.py:178-182` |
| [`get_models`](#interface-get_models) | function | ×0 | ×0 |  | `src/backend/routes/models.py:69-70` |
| [`get_pi_models`](#interface-get_pi_models) | function | ×0 | ×0 | Providers pi-host's gateway serves, and their models. | `src/backend/routes/models.py:129-135` |
| [`get_prompt`](#interface-get_prompt) | function | ×0 | ×0 |  | `src/backend/routes/models.py:154-158` |
| [`get_prompts`](#interface-get_prompts) | function | ×0 | ×0 |  | `src/backend/routes/models.py:139-140` |
| [`get_provider_usage`](#interface-get_provider_usage) | function | ×0 | ×0 | Subscription rate-limit usage of Pi's login; `refresh` bypasses pi-host's 60 s cache. | `src/backend/routes/models.py:74-77` |
| [`get_reasoning_levels`](#interface-get_reasoning_levels) | function | ×0 | ×0 | Ordered `reasoning_effort` levels `model` accepts per the gateway, empty when it can't reason or isn't listed. | `src/backend/routes/models.py:81-83` |
| [`list_blocks`](#interface-list_blocks) | function | ×0 | ×0 |  | `src/backend/routes/models.py:149-150` |
| [`list_prompts`](#interface-list_prompts) | function | ×0 | ×0 |  | `src/backend/routes/models.py:144-145` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/models.py:15` |
| [`save_model_defaults`](#interface-save_model_defaults) | function | ×0 | ×0 |  | `src/backend/routes/models.py:115-118` |
| [`save_model_providers`](#interface-save_model_providers) | function | ×0 | ×0 |  | `src/backend/routes/models.py:106-111` |
| [`save_model_tab_order`](#interface-save_model_tab_order) | function | ×0 | ×0 |  | `src/backend/routes/models.py:122-125` |
| [`save_prompt`](#interface-save_prompt) | function | ×0 | ×0 |  | `src/backend/routes/models.py:172-174` |
| [`set_prompt_order`](#interface-set_prompt_order) | function | ×0 | ×0 |  | `src/backend/routes/models.py:162-164` |

<a id="interface-ModelDefaults"></a>

**`ModelDefaults`** · `src/backend/routes/models.py:98-102` · class · ×0 files · ×0 uses

```python
class ModelDefaults(BaseModel)
```

<a id="interface-Models"></a>

**`Models`** · `src/backend/routes/models.py:17` · constant · ×0 files · ×0 uses

```python
Models
```

<a id="interface-OrderBody"></a>

**`OrderBody`** · `src/backend/routes/models.py:64-65` · class · ×0 files · ×0 uses

```python
class OrderBody(BaseModel)
```

<a id="interface-PromptSave"></a>

**`PromptSave`** · `src/backend/routes/models.py:167-168` · class · ×0 files · ×0 uses

```python
class PromptSave(BaseModel)
```

<a id="interface-Prompts"></a>

**`Prompts`** · `src/backend/routes/models.py:18` · constant · ×0 files · ×0 uses

```python
Prompts
```

<a id="interface-ProviderCatalog"></a>

**`ProviderCatalog`** · `src/backend/routes/models.py:94-95` · class · ×0 files · ×0 uses

```python
class ProviderCatalog(BaseModel)
```

<a id="interface-ProviderDefinition"></a>

**`ProviderDefinition`** · `src/backend/routes/models.py:86-91` · class · ×0 files · ×0 uses

```python
class ProviderDefinition(BaseModel)
```

<a id="interface-Slug"></a>

**`Slug`** · `src/backend/routes/models.py:21` · constant · ×0 files · ×0 uses

```python
Slug
```

<a id="interface-delete_prompt"></a>

**`delete_prompt`** · `src/backend/routes/models.py:178-182` · function · ×0 files · ×0 uses

```python
def delete_prompt(slug: Slug, store: Prompts) -> dict[str, bool]
```

<a id="interface-get_models"></a>

**`get_models`** · `src/backend/routes/models.py:69-70` · function · ×0 files · ×0 uses

```python
async def get_models(store: Models) -> dict
```

<a id="interface-get_pi_models"></a>

**`get_pi_models`** · `src/backend/routes/models.py:129-135` · function · ×0 files · ×0 uses

```python
async def get_pi_models(refresh: bool = False) -> dict
```

Providers pi-host's gateway serves, and their models.

Reachability is part of the payload, never an HTTP error: pi-host can be
stopped, and the settings panel renders that instead of failing to load.

<a id="interface-get_prompt"></a>

**`get_prompt`** · `src/backend/routes/models.py:154-158` · function · ×0 files · ×0 uses

```python
def get_prompt(slug: Slug, store: Prompts) -> dict[str, str]
```

<a id="interface-get_prompts"></a>

**`get_prompts`** · `src/backend/routes/models.py:139-140` · function · ×0 files · ×0 uses

```python
def get_prompts(store: Prompts) -> dict[str, dict[str, str]]
```

<a id="interface-get_provider_usage"></a>

**`get_provider_usage`** · `src/backend/routes/models.py:74-77` · function · ×0 files · ×0 uses

```python
async def get_provider_usage(refresh: bool = False) -> dict
```

Subscription rate-limit usage of Pi's login; `refresh` bypasses pi-host's 60 s cache.

<a id="interface-get_reasoning_levels"></a>

**`get_reasoning_levels`** · `src/backend/routes/models.py:81-83` · function · ×0 files · ×0 uses

```python
async def get_reasoning_levels(model: str) -> dict
```

Ordered `reasoning_effort` levels `model` accepts per the gateway, empty when it can't reason or isn't listed.

<a id="interface-list_blocks"></a>

**`list_blocks`** · `src/backend/routes/models.py:149-150` · function · ×0 files · ×0 uses

```python
def list_blocks(store: Prompts) -> dict[str, str]
```

<a id="interface-list_prompts"></a>

**`list_prompts`** · `src/backend/routes/models.py:144-145` · function · ×0 files · ×0 uses

```python
def list_prompts(store: Prompts) -> list[dict]
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/models.py:15` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-save_model_defaults"></a>

**`save_model_defaults`** · `src/backend/routes/models.py:115-118` · function · ×0 files · ×0 uses

```python
async def save_model_defaults(body: ModelDefaults, store: Models) -> dict
```

<a id="interface-save_model_providers"></a>

**`save_model_providers`** · `src/backend/routes/models.py:106-111` · function · ×0 files · ×0 uses

```python
async def save_model_providers(
    body: ProviderCatalog, store: Models
) -> dict
```

<a id="interface-save_model_tab_order"></a>

**`save_model_tab_order`** · `src/backend/routes/models.py:122-125` · function · ×0 files · ×0 uses

```python
async def save_model_tab_order(body: OrderBody, store: Models) -> dict
```

<a id="interface-save_prompt"></a>

**`save_prompt`** · `src/backend/routes/models.py:172-174` · function · ×0 files · ×0 uses

```python
def save_prompt(slug: Slug, body: PromptSave, store: Prompts) -> dict[str, str]
```

<a id="interface-set_prompt_order"></a>

**`set_prompt_order`** · `src/backend/routes/models.py:162-164` · function · ×0 files · ×0 uses

```python
def set_prompt_order(body: OrderBody, store: Prompts) -> dict[str, bool]
```
