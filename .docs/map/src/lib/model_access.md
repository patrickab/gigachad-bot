# `src/lib/model_access`

The backend's access to language models: model calls, the model catalogue, stored prompts and usage figures.

Backend routes and other modules of the app reach models through this package, so that provider settings, prompts and usage have one home. Completions go to genai-host, the companion service that runs model calls. The one client of that service also lives here (`genai_host.py`): it serves the code that drives agent threads and also genai-host's other routes, such as sign-in, the store, the user's memory and notes and the findings, and checks their answers against models generated from genai-host's schemas. The package also reads the session files of coding harnesses that are not agent threads, as transcripts and for usage counts.

## Boundaries

- `generated_models.py` is written by `scripts/sync-factory-answers.sh` and never edited by hand

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                                 | Description |
| -------------------------------------------------------------------- | --- |
| [`__init__.py`](model_access/__init__.py.md)                         | ? |
| [`completions.py`](model_access/completions.py.md)                   | Runs the backend's model calls through genai-host's OpenAI-compatible gateway and builds their messages and images. |
| [`genai_host.py`](model_access/genai_host.py.md)                     | The backend's HTTP client of genai-host: its address and token, its typed routes and their answer shapes. |
| [`model_provider_store.py`](model_access/model_provider_store.py.md) | Stores a user's model providers, default helper models and the order of the model tabs. |
| [`ollama_models.py`](model_access/ollama_models.py.md)               | Installed Ollama chat models, served to chats through Pi as the custom provider `ollama`. |
| [`pi_models.py`](model_access/pi_models.py.md)                       | Lists the models Pi serves through genai-host and translates stored model ids to theirs. |
| [`pi_models_json.py`](model_access/pi_models_json.py.md)             | Safely edits the provider list in Pi's model configuration file, `models.json` |
| [`pi_session_files.py`](model_access/pi_session_files.py.md)         | Reads Pi and OMP session files that are not threads and turns them into thread-view transcripts. |
| [`prompt_store.py`](model_access/prompt_store.py.md)                 | Prompt store backed by the database-native ``prompt`` namespace. |
| [`provider_usage.py`](model_access/provider_usage.py.md)             | Answers how much of each model subscription's quota is used, from genai-host. |
| [`pyproject.toml`](model_access/pyproject.toml.md)                   | ? |
| [`reasoning_levels.py`](model_access/reasoning_levels.py.md)         | Which `reasoning_effort` levels a model accepts, read from the gateway's `/v1/models` `thinking_levels`. |
| [`usage_report.py`](model_access/usage_report.py.md)                 | Counts tokens and cost from every coding harness's session files for the usage dashboard. |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/foundation/`](foundation.md)
- [`src/lib/storage/`](storage.md)

## Imported by

- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)
- [`src/lib/assistant/`](assistant.md)
- [`src/lib/machine_sync/`](machine_sync.md)
- [`src/lib/threads/`](threads.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ContractModel`](model_access/genai_host.py.md#interface-ContractModel) | class | ×6 | ×97 | genai-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes). | `src/lib/model_access/genai_host.py:100-103` |
| [`ModelProviderStore`](model_access/model_provider_store.py.md#interface-ModelProviderStore) | class | ×4 | ×7 | Persists the editable provider catalog, defaults and tab order in the ``model`` namespace. | `src/lib/model_access/model_provider_store.py:176-259` |
| [`PromptStore`](model_access/prompt_store.py.md#interface-PromptStore) | class | ×2 | ×3 | Reads, resolves, and manages stored prompt definitions. The library is read on first use. | `src/lib/model_access/prompt_store.py:77-183` |
| [`DEFAULT_MODEL_DEFAULTS`](model_access/model_provider_store.py.md#interface-DEFAULT_MODEL_DEFAULTS) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:32` |
| [`DEFAULT_PROVIDERS`](model_access/model_provider_store.py.md#interface-DEFAULT_PROVIDERS) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:25-29` |
| [`Login`](model_access/genai_host.py.md#interface-Login) | class | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:305-311` |
| [`LoginMethod`](model_access/genai_host.py.md#interface-LoginMethod) | constant | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:297` |
| [`MODEL_DEFAULTS_FILE`](model_access/model_provider_store.py.md#interface-MODEL_DEFAULTS_FILE) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:19` |
| [`MODEL_PROVIDERS_FILE`](model_access/model_provider_store.py.md#interface-MODEL_PROVIDERS_FILE) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:18` |
| [`MODEL_TAB_ORDER_FILE`](model_access/model_provider_store.py.md#interface-MODEL_TAB_ORDER_FILE) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:20` |
| [`PromptNameConflict`](model_access/prompt_store.py.md#interface-PromptNameConflict) | class | ×1 | ×1 | Another prompt already has the slug of the new one. | `src/lib/model_access/prompt_store.py:73-74` |
| [`SessionFacts`](model_access/pi_session_files.py.md#interface-SessionFacts) | class | ×1 | ×1 | What a session file's entries say about the session as a whole; None where no entry says it. | `src/lib/model_access/pi_session_files.py:79-89` |
| [`SessionHeader`](model_access/pi_session_files.py.md#interface-SessionHeader) | class | ×1 | ×1 | A session file's header line; `title` only where OMP stores one. | `src/lib/model_access/pi_session_files.py:63-75` |
| [`SessionSource`](model_access/pi_session_files.py.md#interface-SessionSource) | constant | ×1 | ×1 |  | `src/lib/model_access/pi_session_files.py:59` |
| [`SessionTranscript`](model_access/pi_session_files.py.md#interface-SessionTranscript) | class | ×1 | ×3 |  | `src/lib/model_access/pi_session_files.py:106-108` |
| [`SignInFlow`](model_access/genai_host.py.md#interface-SignInFlow) | class | ×1 | ×3 |  | `src/lib/model_access/genai_host.py:346-354` |
| [`StoreItemDetail`](model_access/genai_host.py.md#interface-StoreItemDetail) | class | ×1 | ×3 |  | `src/lib/model_access/genai_host.py:414-418` |
| [`StoreItemPage`](model_access/genai_host.py.md#interface-StoreItemPage) | class | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:421-424` |
| [`THUMBNAIL_MIME`](model_access/completions.py.md#interface-THUMBNAIL_MIME) | constant | ×1 | ×1 |  | `src/lib/model_access/completions.py:201` |
| [`UsageUnavailable`](model_access/provider_usage.py.md#interface-UsageUnavailable) | class | ×1 | ×2 | genai-host did not answer, or answered something unreadable, and no provider has a recent report. | `src/lib/model_access/provider_usage.py:41-42` |
| [`downscale_img`](model_access/completions.py.md#interface-downscale_img) | function | ×1 | ×1 | Shrink an image (bytes or data URI) to *max_tokens* vision patches, aspect kept, as a JPEG data URI. | `src/lib/model_access/completions.py:179-198` |
| [`forget_report`](model_access/provider_usage.py.md#interface-forget_report) | function | ×1 | ×2 | Drop the last good report of *provider*: it belongs to another account now. | `src/lib/model_access/provider_usage.py:187-190` |
| [`image_thumbnail`](model_access/completions.py.md#interface-image_thumbnail) | function | ×1 | ×1 | *content* as a small WebP, None when it is no image Pillow reads or is smaller as it is. | `src/lib/model_access/completions.py:206-215` |
| [`is_valid_document`](model_access/model_provider_store.py.md#interface-is_valid_document) | function | ×1 | ×1 | Whether the store of this version accepts *text* as its file *filename* without migrating or resetting it. | `src/lib/model_access/model_provider_store.py:159-173` |
| [`provider_usage`](model_access/provider_usage.py.md#interface-provider_usage) | function | ×1 | ×1 | Usage per provider, the shape the route returns as is. | `src/lib/model_access/provider_usage.py:193-232` |
| [`providers_for_ui`](model_access/model_provider_store.py.md#interface-providers_for_ui) | function | ×1 | ×1 | The stored catalog plus the OpenAI default when `OPENAI_API_KEY` is set, and in a preview the factory's models. | `src/lib/model_access/model_provider_store.py:46-51` |
| [`redeem_reset`](model_access/provider_usage.py.md#interface-redeem_reset) | function | ×1 | ×1 | Spend one banked reset of the Claude login Pi uses; returns Anthropic's result (`reset`, `cooldown`, ...). | `src/lib/model_access/provider_usage.py:96-116` |
| [`seed_prompts`](model_access/prompt_store.py.md#interface-seed_prompts) | function | ×1 | ×1 | Initialize editable prompts once from the shipped defaults. | `src/lib/model_access/prompt_store.py:54-70` |

**`ContractModel`** · `src/lib/model_access/genai_host.py:100-103` · class · ×6 files · ×97 uses

```python
class ContractModel(BaseModel)
```

genai-host JSON is camelCase and passes through to the browser as camelCase (the Pi feature speaks Pi's shapes).

**`ModelProviderStore`** · `src/lib/model_access/model_provider_store.py:176-259` · class · ×4 files · ×7 uses

```python
class ModelProviderStore
```

Persists the editable provider catalog, defaults and tab order in the ``model`` namespace.

**`PromptStore`** · `src/lib/model_access/prompt_store.py:77-183` · class · ×2 files · ×3 uses

```python
class PromptStore
```

Reads, resolves, and manages stored prompt definitions. The library is read on first use.

**`DEFAULT_MODEL_DEFAULTS`** · `src/lib/model_access/model_provider_store.py:32` · constant · ×1 files · ×1 uses

```python
DEFAULT_MODEL_DEFAULTS
```

**`DEFAULT_PROVIDERS`** · `src/lib/model_access/model_provider_store.py:25-29` · constant · ×1 files · ×1 uses

```python
DEFAULT_PROVIDERS
```

**`Login`** · `src/lib/model_access/genai_host.py:305-311` · class · ×1 files · ×1 uses

```python
class Login(ContractModel)
```

**`LoginMethod`** · `src/lib/model_access/genai_host.py:297` · constant · ×1 files · ×1 uses

```python
LoginMethod
```

**`MODEL_DEFAULTS_FILE`** · `src/lib/model_access/model_provider_store.py:19` · constant · ×1 files · ×1 uses

```python
MODEL_DEFAULTS_FILE
```

**`MODEL_PROVIDERS_FILE`** · `src/lib/model_access/model_provider_store.py:18` · constant · ×1 files · ×1 uses

```python
MODEL_PROVIDERS_FILE
```

**`MODEL_TAB_ORDER_FILE`** · `src/lib/model_access/model_provider_store.py:20` · constant · ×1 files · ×1 uses

```python
MODEL_TAB_ORDER_FILE
```

**`PromptNameConflict`** · `src/lib/model_access/prompt_store.py:73-74` · class · ×1 files · ×1 uses

```python
class PromptNameConflict(Exception)
```

Another prompt already has the slug of the new one.

**`SessionFacts`** · `src/lib/model_access/pi_session_files.py:79-89` · class · ×1 files · ×1 uses

```python
class SessionFacts
```

What a session file's entries say about the session as a whole; None where no entry says it.

`name` is Pi's last `session_info` name, `model` the last model change as `provider/id`, `thinking` the last
thinking level and `updated_at` the last entry's timestamp.

**`SessionHeader`** · `src/lib/model_access/pi_session_files.py:63-75` · class · ×1 files · ×1 uses

```python
class SessionHeader
```

A session file's header line; `title` only where OMP stores one.

`imported_from` is set on an engine's own copy of an imported session (it names the original there): that copy is
a thread's file, never a session of the user's.

**`SessionSource`** · `src/lib/model_access/pi_session_files.py:59` · constant · ×1 files · ×1 uses

```python
SessionSource
```

**`SessionTranscript`** · `src/lib/model_access/pi_session_files.py:106-108` · class · ×1 files · ×3 uses

```python
class SessionTranscript
```

**`SignInFlow`** · `src/lib/model_access/genai_host.py:346-354` · class · ×1 files · ×3 uses

```python
class SignInFlow(ContractModel)
```

**`StoreItemDetail`** · `src/lib/model_access/genai_host.py:414-418` · class · ×1 files · ×3 uses

```python
class StoreItemDetail(StoreItem)
```

**`StoreItemPage`** · `src/lib/model_access/genai_host.py:421-424` · class · ×1 files · ×1 uses

```python
class StoreItemPage(ContractModel)
```

**`THUMBNAIL_MIME`** · `src/lib/model_access/completions.py:201` · constant · ×1 files · ×1 uses

```python
THUMBNAIL_MIME
```

**`UsageUnavailable`** · `src/lib/model_access/provider_usage.py:41-42` · class · ×1 files · ×2 uses

```python
class UsageUnavailable(RuntimeError)
```

genai-host did not answer, or answered something unreadable, and no provider has a recent report.

**`downscale_img`** · `src/lib/model_access/completions.py:179-198` · function · ×1 files · ×1 uses

```python
def downscale_img(img: bytes | str, max_tokens: int) -> str
```

Shrink an image (bytes or data URI) to *max_tokens* vision patches, aspect kept, as a JPEG data URI.

**`forget_report`** · `src/lib/model_access/provider_usage.py:187-190` · function · ×1 files · ×2 uses

```python
def forget_report(provider: str) -> None
```

Drop the last good report of *provider*: it belongs to another account now.

**`image_thumbnail`** · `src/lib/model_access/completions.py:206-215` · function · ×1 files · ×1 uses

```python
def image_thumbnail(content: bytes) -> bytes | None
```

*content* as a small WebP, None when it is no image Pillow reads or is smaller as it is.

**`is_valid_document`** · `src/lib/model_access/model_provider_store.py:159-173` · function · ×1 files · ×1 uses

```python
def is_valid_document(filename: str, text: str) -> bool
```

Whether the store of this version accepts *text* as its file *filename* without migrating or resetting it.

**`provider_usage`** · `src/lib/model_access/provider_usage.py:193-232` · function · ×1 files · ×1 uses

```python
def provider_usage(refresh: bool = False) -> dict[str, Any]
```

Usage per provider, the shape the route returns as is.

`{"generated_at", "reports": [{"provider", "account", "no_limits", "windows": [window]}]}`,
a window being `{"id", "percent", "resets_in_minutes"}`; a provider whose quota could not be read
additionally carries `"unavailable": true`, with `no_limits` false and no windows, after its last good report
has stood in for an hour.

**`providers_for_ui`** · `src/lib/model_access/model_provider_store.py:46-51` · function · ×1 files · ×1 uses

```python
def providers_for_ui(providers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]
```

The stored catalog plus the OpenAI default when `OPENAI_API_KEY` is set, and in a preview the factory's models.

**`redeem_reset`** · `src/lib/model_access/provider_usage.py:96-116` · function · ×1 files · ×1 uses

```python
def redeem_reset(grant_id: str, request_id: str) -> str
```

Spend one banked reset of the Claude login Pi uses; returns Anthropic's result (`reset`, `cooldown`, ...).

Raises `UsageUnavailable`. A repeated *request_id* redeems once.

**`seed_prompts`** · `src/lib/model_access/prompt_store.py:54-70` · function · ×1 files · ×1 uses

```python
def seed_prompts(store: DataStore) -> None
```

Initialize editable prompts once from the shipped defaults.

An existing collection is authoritative, including deleted prompts. Defaults
remain source assets; all subsequent editor writes go to persistent storage.
The files appear at once: `lib.machine_sync.settings_sync` takes one missing from the collection for a deleted one.
