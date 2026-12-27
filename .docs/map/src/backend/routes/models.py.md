# `src/backend/routes/models.py`

HTTP API for choosing models and prompts: model catalog, default models, provider usage limits and saved prompts.

The model picker and the settings pages read and change their data here. The catalog joins what the user configured with the Ollama models installed locally and with what the model gateway (genai-host, the service that runs completions) really serves.

Consumes:
- Model provider store: providers, defaults and tab order of the user.
- Ollama's API, for installed local models.
- genai-host's gateway: served models, reasoning levels and subscription usage.
- Prompt store of the user.

Provides:
- Each model settings change answers the whole refreshed catalog.
- Catalog models the gateway does not serve are listed as `unavailable`.
- The list of what the gateway serves (`/models/pi`) reports an unreachable gateway in its answer, not as an HTTP error, so settings still load while it is stopped; the usage route answers 502 when genai-host fails and no recent report is left.

Invariants:
- The router demands a login for every route. The usage, reasoning and gateway catalog routes take no user store, so nothing in their own signature would: only a dependency on the router can.
- Prompt slugs are limited to letters, digits, `_` and `-`, which blocks path traversal.
- Response models mirror the frontend's `lib/domain/types.ts`; optional keys that are unset stay out of the answer.

Facts:
- Reading the catalog also syncs installed Ollama models into Pi first, so the gateway lists a new pull.
- The catalog's `unavailable` is empty while the gateway is unreachable and nothing is known, which does not mean all models work.
- Usage figures come from genai-host's 60 s cache unless a refresh is asked for.
- Saving a prompt creates it or overwrites the one with that slug; marked `create` it answers 409 for a taken slug and leaves the stored prompt as it is.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/foundation/upstream.py`](../../lib/foundation/upstream.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../../lib/machine_sync/claude_accounts.py.md)
- [`src/lib/machine_sync/login_sync.py`](../../lib/machine_sync/login_sync.py.md)
- [`src/lib/model_access/genai_host.py`](../../lib/model_access/genai_host.py.md)
- [`src/lib/model_access/model_provider_store.py`](../../lib/model_access/model_provider_store.py.md)
- [`src/lib/model_access/ollama_models.py`](../../lib/model_access/ollama_models.py.md)
- [`src/lib/model_access/pi_models.py`](../../lib/model_access/pi_models.py.md)
- [`src/lib/model_access/prompt_store.py`](../../lib/model_access/prompt_store.py.md)
- [`src/lib/model_access/provider_usage.py`](../../lib/model_access/provider_usage.py.md)
- [`src/lib/model_access/reasoning_levels.py`](../../lib/model_access/reasoning_levels.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ClaudeAccountChoice`](#interface-ClaudeAccountChoice) | class | ×0 | ×0 |  | `src/backend/routes/models.py:144-145` |
| [`ModelDefaults`](#interface-ModelDefaults) | class | ×0 | ×0 |  | `src/backend/routes/models.py:98-100` |
| [`ModelProvider`](#interface-ModelProvider) | class | ×0 | ×0 | A catalog provider under its display label. | `src/backend/routes/models.py:103-106` |
| [`Models`](#interface-Models) | constant | ×0 | ×0 |  | `src/backend/routes/models.py:35` |
| [`ModelsResponse`](#interface-ModelsResponse) | class | ×0 | ×0 |  | `src/backend/routes/models.py:109-114` |
| [`OrderBody`](#interface-OrderBody) | class | ×0 | ×0 |  | `src/backend/routes/models.py:82-83` |
| [`PiCatalog`](#interface-PiCatalog) | class | ×0 | ×0 |  | `src/backend/routes/models.py:176-182` |
| [`PiModel`](#interface-PiModel) | class | ×0 | ×0 |  | `src/backend/routes/models.py:162-167` |
| [`PiProvider`](#interface-PiProvider) | class | ×0 | ×0 |  | `src/backend/routes/models.py:170-173` |
| [`PickedModel`](#interface-PickedModel) | class | ×0 | ×0 |  | `src/backend/routes/models.py:225-226` |
| [`PromptDeleted`](#interface-PromptDeleted) | class | ×0 | ×0 |  | `src/backend/routes/models.py:209-210` |
| [`PromptMeta`](#interface-PromptMeta) | class | ×0 | ×0 |  | `src/backend/routes/models.py:189-192` |
| [`PromptOrderSaved`](#interface-PromptOrderSaved) | class | ×0 | ×0 |  | `src/backend/routes/models.py:200-201` |
| [`PromptSave`](#interface-PromptSave) | class | ×0 | ×0 | A prompt's text. With `create` the prompt is new, so a taken slug is refused instead of overwritten. | `src/backend/routes/models.py:359-363` |
| [`PromptSource`](#interface-PromptSource) | class | ×0 | ×0 |  | `src/backend/routes/models.py:195-197` |
| [`Prompts`](#interface-Prompts) | constant | ×0 | ×0 |  | `src/backend/routes/models.py:36` |
| [`PromptsResponse`](#interface-PromptsResponse) | class | ×0 | ×0 |  | `src/backend/routes/models.py:185-186` |
| [`ProviderCatalog`](#interface-ProviderCatalog) | class | ×0 | ×0 |  | `src/backend/routes/models.py:94-95` |
| [`ProviderDefinition`](#interface-ProviderDefinition) | class | ×0 | ×0 |  | `src/backend/routes/models.py:86-91` |
| [`ProviderUsage`](#interface-ProviderUsage) | class | ×0 | ×0 |  | `src/backend/routes/models.py:139-141` |
| [`ProviderUsageReport`](#interface-ProviderUsageReport) | class | ×0 | ×0 |  | `src/backend/routes/models.py:130-136` |
| [`ProviderUsageReset`](#interface-ProviderUsageReset) | class | ×0 | ×0 |  | `src/backend/routes/models.py:123-127` |
| [`ProviderUsageWindow`](#interface-ProviderUsageWindow) | class | ×0 | ×0 |  | `src/backend/routes/models.py:117-120` |
| [`ReasoningLevels`](#interface-ReasoningLevels) | class | ×0 | ×0 |  | `src/backend/routes/models.py:158-159` |
| [`SavedPrompt`](#interface-SavedPrompt) | class | ×0 | ×0 |  | `src/backend/routes/models.py:204-206` |
| [`Slug`](#interface-Slug) | constant | ×0 | ×0 |  | `src/backend/routes/models.py:39` |
| [`UsageResetRequest`](#interface-UsageResetRequest) | class | ×0 | ×0 |  | `src/backend/routes/models.py:148-151` |
| [`UsageResetResult`](#interface-UsageResetResult) | class | ×0 | ×0 |  | `src/backend/routes/models.py:154-155` |
| [`delete_prompt`](#interface-delete_prompt) | function | ×0 | ×0 |  | `src/backend/routes/models.py:374-378` |
| [`get_claude_accounts`](#interface-get_claude_accounts) | function | ×0 | ×0 | The Claude subscriptions Pi can use: the one it uses now and the others. | `src/backend/routes/models.py:255-258` |
| [`get_models`](#interface-get_models) | function | ×0 | ×0 |  | `src/backend/routes/models.py:215-216` |
| [`get_pi_models`](#interface-get_pi_models) | function | ×0 | ×0 | Providers genai-host's gateway serves, and their models. | `src/backend/routes/models.py:321-327` |
| [`get_preview_models`](#interface-get_preview_models) | function | ×0 | ×0 | What a preview's model calls run on whatever model they name, null outside a preview. | `src/backend/routes/models.py:220-222` |
| [`get_prompt`](#interface-get_prompt) | function | ×0 | ×0 |  | `src/backend/routes/models.py:346-350` |
| [`get_prompts`](#interface-get_prompts) | function | ×0 | ×0 |  | `src/backend/routes/models.py:331-332` |
| [`get_provider_usage`](#interface-get_provider_usage) | function | ×0 | ×0 | Subscription rate-limit usage of Pi's login; `refresh` bypasses genai-host's 60 s cache. | `src/backend/routes/models.py:237-240` |
| [`get_reasoning_levels`](#interface-get_reasoning_levels) | function | ×0 | ×0 | Ordered `reasoning_effort` levels `model` accepts per the gateway, empty when it can't reason or isn't listed. | `src/backend/routes/models.py:292-294` |
| [`list_blocks`](#interface-list_blocks) | function | ×0 | ×0 |  | `src/backend/routes/models.py:341-342` |
| [`list_prompts`](#interface-list_prompts) | function | ×0 | ×0 |  | `src/backend/routes/models.py:336-337` |
| [`pick_preview_model`](#interface-pick_preview_model) | function | ×0 | ×0 | Let the preview run the selector the user just picked in a model menu. Requests, chats and roles naming it do not count. | `src/backend/routes/models.py:230-232` |
| [`remove_claude_account`](#interface-remove_claude_account) | function | ×0 | ×0 | Forget a subscription Pi does not use now. | `src/backend/routes/models.py:285-288` |
| [`reset_provider_usage`](#interface-reset_provider_usage) | function | ×0 | ×0 | Spend a banked rate-limit reset of the Claude account Pi uses, which must still be `account`. | `src/backend/routes/models.py:270-281` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/models.py:31` |
| [`save_model_defaults`](#interface-save_model_defaults) | function | ×0 | ×0 |  | `src/backend/routes/models.py:307-310` |
| [`save_model_providers`](#interface-save_model_providers) | function | ×0 | ×0 |  | `src/backend/routes/models.py:298-303` |
| [`save_model_tab_order`](#interface-save_model_tab_order) | function | ×0 | ×0 |  | `src/backend/routes/models.py:314-317` |
| [`save_prompt`](#interface-save_prompt) | function | ×0 | ×0 |  | `src/backend/routes/models.py:367-370` |
| [`set_prompt_order`](#interface-set_prompt_order) | function | ×0 | ×0 |  | `src/backend/routes/models.py:354-356` |
| [`switch_claude_account`](#interface-switch_claude_account) | function | ×0 | ×0 | Have Pi use another subscription, on every host and in running threads too. | `src/backend/routes/models.py:262-266` |

<a id="interface-ClaudeAccountChoice"></a>

**`ClaudeAccountChoice`** · `src/backend/routes/models.py:144-145` · class · ×0 files · ×0 uses

```python
class ClaudeAccountChoice(BaseModel)
```

<a id="interface-ModelDefaults"></a>

**`ModelDefaults`** · `src/backend/routes/models.py:98-100` · class · ×0 files · ×0 uses

```python
class ModelDefaults(BaseModel)
```

<a id="interface-ModelProvider"></a>

**`ModelProvider`** · `src/backend/routes/models.py:103-106` · class · ×0 files · ×0 uses

```python
class ModelProvider(ProviderDefinition)
```

A catalog provider under its display label.

<a id="interface-Models"></a>

**`Models`** · `src/backend/routes/models.py:35` · constant · ×0 files · ×0 uses

```python
Models
```

<a id="interface-ModelsResponse"></a>

**`ModelsResponse`** · `src/backend/routes/models.py:109-114` · class · ×0 files · ×0 uses

```python
class ModelsResponse(BaseModel)
```

<a id="interface-OrderBody"></a>

**`OrderBody`** · `src/backend/routes/models.py:82-83` · class · ×0 files · ×0 uses

```python
class OrderBody(BaseModel)
```

<a id="interface-PiCatalog"></a>

**`PiCatalog`** · `src/backend/routes/models.py:176-182` · class · ×0 files · ×0 uses

```python
class PiCatalog(BaseModel)
```

<a id="interface-PiModel"></a>

**`PiModel`** · `src/backend/routes/models.py:162-167` · class · ×0 files · ×0 uses

```python
class PiModel(BaseModel)
```

<a id="interface-PiProvider"></a>

**`PiProvider`** · `src/backend/routes/models.py:170-173` · class · ×0 files · ×0 uses

```python
class PiProvider(BaseModel)
```

<a id="interface-PickedModel"></a>

**`PickedModel`** · `src/backend/routes/models.py:225-226` · class · ×0 files · ×0 uses

```python
class PickedModel(BaseModel)
```

<a id="interface-PromptDeleted"></a>

**`PromptDeleted`** · `src/backend/routes/models.py:209-210` · class · ×0 files · ×0 uses

```python
class PromptDeleted(BaseModel)
```

<a id="interface-PromptMeta"></a>

**`PromptMeta`** · `src/backend/routes/models.py:189-192` · class · ×0 files · ×0 uses

```python
class PromptMeta(BaseModel)
```

<a id="interface-PromptOrderSaved"></a>

**`PromptOrderSaved`** · `src/backend/routes/models.py:200-201` · class · ×0 files · ×0 uses

```python
class PromptOrderSaved(BaseModel)
```

<a id="interface-PromptSave"></a>

**`PromptSave`** · `src/backend/routes/models.py:359-363` · class · ×0 files · ×0 uses

```python
class PromptSave(BaseModel)
```

A prompt's text. With `create` the prompt is new, so a taken slug is refused instead of overwritten.

<a id="interface-PromptSource"></a>

**`PromptSource`** · `src/backend/routes/models.py:195-197` · class · ×0 files · ×0 uses

```python
class PromptSource(BaseModel)
```

<a id="interface-Prompts"></a>

**`Prompts`** · `src/backend/routes/models.py:36` · constant · ×0 files · ×0 uses

```python
Prompts
```

<a id="interface-PromptsResponse"></a>

**`PromptsResponse`** · `src/backend/routes/models.py:185-186` · class · ×0 files · ×0 uses

```python
class PromptsResponse(BaseModel)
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

<a id="interface-ProviderUsage"></a>

**`ProviderUsage`** · `src/backend/routes/models.py:139-141` · class · ×0 files · ×0 uses

```python
class ProviderUsage(BaseModel)
```

<a id="interface-ProviderUsageReport"></a>

**`ProviderUsageReport`** · `src/backend/routes/models.py:130-136` · class · ×0 files · ×0 uses

```python
class ProviderUsageReport(BaseModel)
```

<a id="interface-ProviderUsageReset"></a>

**`ProviderUsageReset`** · `src/backend/routes/models.py:123-127` · class · ×0 files · ×0 uses

```python
class ProviderUsageReset(BaseModel)
```

<a id="interface-ProviderUsageWindow"></a>

**`ProviderUsageWindow`** · `src/backend/routes/models.py:117-120` · class · ×0 files · ×0 uses

```python
class ProviderUsageWindow(BaseModel)
```

<a id="interface-ReasoningLevels"></a>

**`ReasoningLevels`** · `src/backend/routes/models.py:158-159` · class · ×0 files · ×0 uses

```python
class ReasoningLevels(BaseModel)
```

<a id="interface-SavedPrompt"></a>

**`SavedPrompt`** · `src/backend/routes/models.py:204-206` · class · ×0 files · ×0 uses

```python
class SavedPrompt(BaseModel)
```

<a id="interface-Slug"></a>

**`Slug`** · `src/backend/routes/models.py:39` · constant · ×0 files · ×0 uses

```python
Slug
```

<a id="interface-UsageResetRequest"></a>

**`UsageResetRequest`** · `src/backend/routes/models.py:148-151` · class · ×0 files · ×0 uses

```python
class UsageResetRequest(BaseModel)
```

<a id="interface-UsageResetResult"></a>

**`UsageResetResult`** · `src/backend/routes/models.py:154-155` · class · ×0 files · ×0 uses

```python
class UsageResetResult(BaseModel)
```

<a id="interface-delete_prompt"></a>

**`delete_prompt`** · `src/backend/routes/models.py:374-378` · function · ×0 files · ×0 uses

```python
def delete_prompt(slug: Slug, store: Prompts) -> dict[str, bool]
```

<a id="interface-get_claude_accounts"></a>

**`get_claude_accounts`** · `src/backend/routes/models.py:255-258` · function · ×0 files · ×0 uses

```python
def get_claude_accounts() -> ClaudeAccounts
```

The Claude subscriptions Pi can use: the one it uses now and the others.

<a id="interface-get_models"></a>

**`get_models`** · `src/backend/routes/models.py:215-216` · function · ×0 files · ×0 uses

```python
async def get_models(store: Models) -> dict
```

<a id="interface-get_pi_models"></a>

**`get_pi_models`** · `src/backend/routes/models.py:321-327` · function · ×0 files · ×0 uses

```python
async def get_pi_models(refresh: bool = False) -> dict
```

Providers genai-host's gateway serves, and their models.

Reachability is part of the payload, never an HTTP error: genai-host can be
stopped, and the settings panel renders that instead of failing to load.

<a id="interface-get_preview_models"></a>

**`get_preview_models`** · `src/backend/routes/models.py:220-222` · function · ×0 files · ×0 uses

```python
async def get_preview_models() -> genai_host.PreviewModels | None
```

What a preview's model calls run on whatever model they name, null outside a preview.

<a id="interface-get_prompt"></a>

**`get_prompt`** · `src/backend/routes/models.py:346-350` · function · ×0 files · ×0 uses

```python
def get_prompt(slug: Slug, store: Prompts) -> dict[str, str]
```

<a id="interface-get_prompts"></a>

**`get_prompts`** · `src/backend/routes/models.py:331-332` · function · ×0 files · ×0 uses

```python
def get_prompts(store: Prompts) -> dict[str, dict[str, str]]
```

<a id="interface-get_provider_usage"></a>

**`get_provider_usage`** · `src/backend/routes/models.py:237-240` · function · ×0 files · ×0 uses

```python
async def get_provider_usage(refresh: bool = False) -> dict
```

Subscription rate-limit usage of Pi's login; `refresh` bypasses genai-host's 60 s cache.

<a id="interface-get_reasoning_levels"></a>

**`get_reasoning_levels`** · `src/backend/routes/models.py:292-294` · function · ×0 files · ×0 uses

```python
async def get_reasoning_levels(model: str) -> dict
```

Ordered `reasoning_effort` levels `model` accepts per the gateway, empty when it can't reason or isn't listed.

<a id="interface-list_blocks"></a>

**`list_blocks`** · `src/backend/routes/models.py:341-342` · function · ×0 files · ×0 uses

```python
def list_blocks(store: Prompts) -> dict[str, str]
```

<a id="interface-list_prompts"></a>

**`list_prompts`** · `src/backend/routes/models.py:336-337` · function · ×0 files · ×0 uses

```python
def list_prompts(store: Prompts) -> list[dict]
```

<a id="interface-pick_preview_model"></a>

**`pick_preview_model`** · `src/backend/routes/models.py:230-232` · function · ×0 files · ×0 uses

```python
async def pick_preview_model(body: PickedModel) -> genai_host.PreviewModels
```

Let the preview run the selector the user just picked in a model menu. Requests, chats and roles naming it do not count.

<a id="interface-remove_claude_account"></a>

**`remove_claude_account`** · `src/backend/routes/models.py:285-288` · function · ×0 files · ×0 uses

```python
def remove_claude_account(body: ClaudeAccountChoice) -> None
```

Forget a subscription Pi does not use now.

<a id="interface-reset_provider_usage"></a>

**`reset_provider_usage`** · `src/backend/routes/models.py:270-281` · function · ×0 files · ×0 uses

```python
def reset_provider_usage(body: UsageResetRequest) -> UsageResetResult
```

Spend a banked rate-limit reset of the Claude account Pi uses, which must still be `account`.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/models.py:31` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-save_model_defaults"></a>

**`save_model_defaults`** · `src/backend/routes/models.py:307-310` · function · ×0 files · ×0 uses

```python
async def save_model_defaults(body: ModelDefaults, store: Models) -> dict
```

<a id="interface-save_model_providers"></a>

**`save_model_providers`** · `src/backend/routes/models.py:298-303` · function · ×0 files · ×0 uses

```python
async def save_model_providers(
    body: ProviderCatalog, store: Models
) -> dict
```

<a id="interface-save_model_tab_order"></a>

**`save_model_tab_order`** · `src/backend/routes/models.py:314-317` · function · ×0 files · ×0 uses

```python
async def save_model_tab_order(body: OrderBody, store: Models) -> dict
```

<a id="interface-save_prompt"></a>

**`save_prompt`** · `src/backend/routes/models.py:367-370` · function · ×0 files · ×0 uses

```python
def save_prompt(slug: Slug, body: PromptSave, store: Prompts) -> dict[str, str]
```

<a id="interface-set_prompt_order"></a>

**`set_prompt_order`** · `src/backend/routes/models.py:354-356` · function · ×0 files · ×0 uses

```python
def set_prompt_order(body: OrderBody, store: Prompts) -> dict[str, bool]
```

<a id="interface-switch_claude_account"></a>

**`switch_claude_account`** · `src/backend/routes/models.py:262-266` · function · ×0 files · ×0 uses

```python
def switch_claude_account(body: ClaudeAccountChoice) -> None
```

Have Pi use another subscription, on every host and in running threads too.
