# `src/lib/model_access`

The backend's access to language models: model calls, the model catalogue, stored prompts and usage figures.

Backend routes and other modules of the app reach models through this package, so that provider settings, prompts and usage have one home. Completions go to genai-host, the companion service that runs model calls. The one client of that service also lives here (`genai_host.py`): it serves the code that drives agent threads and also genai-host's other routes, such as sign-in, the store, the user's memory and notes and the findings, and checks their answers against the models it defines. The package also reads the session files of coding harnesses that are not agent threads, as transcripts and for usage counts.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                                 | Description |
| -------------------------------------------------------------------- | --- |
| [`__init__.py`](model_access/__init__.py.md)                         | ? |
| [`completions.py`](model_access/completions.py.md)                   | Runs the backend's model calls through genai-host's OpenAI-compatible gateway and builds their messages and images. |
| [`genai_host.py`](model_access/genai_host.py.md)                     | The backend's HTTP client of genai-host: its address and token, its typed routes and their answer shapes. |
| [`model_provider_store.py`](model_access/model_provider_store.py.md) | Stores a user's model providers, default helper models and the order of the model tabs. |
| [`ollama_models.py`](model_access/ollama_models.py.md)               | Makes the installed Ollama chat models known to Pi, whose provider `ollama` then serves them to chats. |
| [`pi_models.py`](model_access/pi_models.py.md)                       | Lists the models Pi serves through genai-host and translates stored model ids to theirs. |
| [`pi_models_json.py`](model_access/pi_models_json.py.md)             | Safely edits the provider list in Pi's model configuration file, `models.json` |
| [`pi_session_files.py`](model_access/pi_session_files.py.md)         | Reads Pi and OMP session files that are not threads and turns them into thread-view transcripts. |
| [`prompt_store.py`](model_access/prompt_store.py.md)                 | The user's stored chat prompts: Markdown with YAML frontmatter, in which `{{name}}` includes a shared block. |
| [`provider_usage.py`](model_access/provider_usage.py.md)             | Answers how much of each model subscription's quota is used, from genai-host. |
| [`pyproject.toml`](model_access/pyproject.toml.md)                   | ? |
| [`reasoning_levels.py`](model_access/reasoning_levels.py.md)         | Which levels of reasoning effort a model accepts, and how a completion asks for one. |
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
| [`ContractModel`](model_access/genai_host.py.md#interface-ContractModel) | class | ×6 | ×98 | A JSON object of genai-host, camelCase there and in the browser. | `src/lib/model_access/genai_host.py:72-75` |
| [`ModelProviderStore`](model_access/model_provider_store.py.md#interface-ModelProviderStore) | class | ×4 | ×7 |  | `src/lib/model_access/model_provider_store.py:181-251` |
| [`PromptStore`](model_access/prompt_store.py.md#interface-PromptStore) | class | ×2 | ×3 |  | `src/lib/model_access/prompt_store.py:69-174` |
| [`DEFAULT_MODEL_DEFAULTS`](model_access/model_provider_store.py.md#interface-DEFAULT_MODEL_DEFAULTS) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:29` |
| [`DEFAULT_PROVIDERS`](model_access/model_provider_store.py.md#interface-DEFAULT_PROVIDERS) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:23-27` |
| [`Login`](model_access/genai_host.py.md#interface-Login) | class | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:271-277` |
| [`LoginMethod`](model_access/genai_host.py.md#interface-LoginMethod) | constant | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:263` |
| [`MODEL_DEFAULTS_FILE`](model_access/model_provider_store.py.md#interface-MODEL_DEFAULTS_FILE) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:19` |
| [`MODEL_PROVIDERS_FILE`](model_access/model_provider_store.py.md#interface-MODEL_PROVIDERS_FILE) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:18` |
| [`MODEL_TAB_ORDER_FILE`](model_access/model_provider_store.py.md#interface-MODEL_TAB_ORDER_FILE) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:20` |
| [`PromptNameConflict`](model_access/prompt_store.py.md#interface-PromptNameConflict) | class | ×1 | ×1 | Another prompt already has the slug of the new one. | `src/lib/model_access/prompt_store.py:65-66` |
| [`SessionFacts`](model_access/pi_session_files.py.md#interface-SessionFacts) | class | ×1 | ×1 | What a session file last says about the session; None where it says nothing. | `src/lib/model_access/pi_session_files.py:57-64` |
| [`SessionHeader`](model_access/pi_session_files.py.md#interface-SessionHeader) | class | ×1 | ×1 | A session file's header; `title` only where OMP stores one. | `src/lib/model_access/pi_session_files.py:44-53` |
| [`SessionSource`](model_access/pi_session_files.py.md#interface-SessionSource) | constant | ×1 | ×1 |  | `src/lib/model_access/pi_session_files.py:40` |
| [`SessionTranscript`](model_access/pi_session_files.py.md#interface-SessionTranscript) | class | ×1 | ×3 |  | `src/lib/model_access/pi_session_files.py:79-82` |
| [`SignInFlow`](model_access/genai_host.py.md#interface-SignInFlow) | class | ×1 | ×3 |  | `src/lib/model_access/genai_host.py:312-320` |
| [`StoreItemDetail`](model_access/genai_host.py.md#interface-StoreItemDetail) | class | ×1 | ×3 |  | `src/lib/model_access/genai_host.py:380-384` |
| [`StoreItemPage`](model_access/genai_host.py.md#interface-StoreItemPage) | class | ×1 | ×1 |  | `src/lib/model_access/genai_host.py:387-390` |
| [`THUMBNAIL_MIME`](model_access/completions.py.md#interface-THUMBNAIL_MIME) | constant | ×1 | ×1 |  | `src/lib/model_access/completions.py:192` |
| [`UsageUnavailable`](model_access/provider_usage.py.md#interface-UsageUnavailable) | class | ×1 | ×2 | The quota could not be read. | `src/lib/model_access/provider_usage.py:57-58` |
| [`downscale_img`](model_access/completions.py.md#interface-downscale_img) | function | ×1 | ×1 | Shrink an image (bytes or data URI) until it costs at most *max_tokens*, as a JPEG data URI. | `src/lib/model_access/completions.py:170-189` |
| [`forget_report`](model_access/provider_usage.py.md#interface-forget_report) | function | ×1 | ×1 | Stop answering the last good report of *provider*, whose quota has changed since. | `src/lib/model_access/provider_usage.py:223-226` |
| [`image_thumbnail`](model_access/completions.py.md#interface-image_thumbnail) | function | ×1 | ×1 | *content* as a small WebP, None when it is no image Pillow reads or is smaller as it is. | `src/lib/model_access/completions.py:197-206` |
| [`is_valid_document`](model_access/model_provider_store.py.md#interface-is_valid_document) | function | ×1 | ×1 | Whether *text* is exactly what this version would save as *filename*, with nothing missing or outdated. | `src/lib/model_access/model_provider_store.py:164-178` |
| [`provider_usage`](model_access/provider_usage.py.md#interface-provider_usage) | function | ×1 | ×1 | Usage per provider with a login; *refresh* reads it anew instead of up to a minute old. | `src/lib/model_access/provider_usage.py:229-269` |
| [`providers_for_ui`](model_access/model_provider_store.py.md#interface-providers_for_ui) | function | ×1 | ×1 | *providers* plus OpenAI when `OPENAI_API_KEY` is set, and in a preview the factory's models. | `src/lib/model_access/model_provider_store.py:41-46` |
| [`redeem_reset`](model_access/provider_usage.py.md#interface-redeem_reset) | function | ×1 | ×1 | Spend one banked reset of the Claude login Pi uses; returns Anthropic's result (`reset`, `cooldown`, ...). | `src/lib/model_access/provider_usage.py:144-164` |
| [`seed_prompts`](model_access/prompt_store.py.md#interface-seed_prompts) | function | ×1 | ×1 | Store the shipped prompts unless there is a collection already, even an emptied one. | `src/lib/model_access/prompt_store.py:50-62` |

**`ContractModel`** · `src/lib/model_access/genai_host.py:72-75` · class · ×6 files · ×98 uses

```python
class ContractModel(BaseModel)
```

A JSON object of genai-host, camelCase there and in the browser.

**`ModelProviderStore`** · `src/lib/model_access/model_provider_store.py:181-251` · class · ×4 files · ×7 uses

```python
class ModelProviderStore
```

**`PromptStore`** · `src/lib/model_access/prompt_store.py:69-174` · class · ×2 files · ×3 uses

```python
class PromptStore
```

**`DEFAULT_MODEL_DEFAULTS`** · `src/lib/model_access/model_provider_store.py:29` · constant · ×1 files · ×1 uses

```python
DEFAULT_MODEL_DEFAULTS
```

**`DEFAULT_PROVIDERS`** · `src/lib/model_access/model_provider_store.py:23-27` · constant · ×1 files · ×1 uses

```python
DEFAULT_PROVIDERS
```

**`Login`** · `src/lib/model_access/genai_host.py:271-277` · class · ×1 files · ×1 uses

```python
class Login(ContractModel)
```

**`LoginMethod`** · `src/lib/model_access/genai_host.py:263` · constant · ×1 files · ×1 uses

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

**`PromptNameConflict`** · `src/lib/model_access/prompt_store.py:65-66` · class · ×1 files · ×1 uses

```python
class PromptNameConflict(Exception)
```

Another prompt already has the slug of the new one.

**`SessionFacts`** · `src/lib/model_access/pi_session_files.py:57-64` · class · ×1 files · ×1 uses

```python
class SessionFacts
```

What a session file last says about the session; None where it says nothing.

**`SessionHeader`** · `src/lib/model_access/pi_session_files.py:44-53` · class · ×1 files · ×1 uses

```python
class SessionHeader
```

A session file's header; `title` only where OMP stores one.

**`SessionSource`** · `src/lib/model_access/pi_session_files.py:40` · constant · ×1 files · ×1 uses

```python
SessionSource
```

**`SessionTranscript`** · `src/lib/model_access/pi_session_files.py:79-82` · class · ×1 files · ×3 uses

```python
class SessionTranscript
```

**`SignInFlow`** · `src/lib/model_access/genai_host.py:312-320` · class · ×1 files · ×3 uses

```python
class SignInFlow(ContractModel)
```

**`StoreItemDetail`** · `src/lib/model_access/genai_host.py:380-384` · class · ×1 files · ×3 uses

```python
class StoreItemDetail(StoreItem)
```

**`StoreItemPage`** · `src/lib/model_access/genai_host.py:387-390` · class · ×1 files · ×1 uses

```python
class StoreItemPage(ContractModel)
```

**`THUMBNAIL_MIME`** · `src/lib/model_access/completions.py:192` · constant · ×1 files · ×1 uses

```python
THUMBNAIL_MIME
```

**`UsageUnavailable`** · `src/lib/model_access/provider_usage.py:57-58` · class · ×1 files · ×2 uses

```python
class UsageUnavailable(RuntimeError)
```

The quota could not be read.

**`downscale_img`** · `src/lib/model_access/completions.py:170-189` · function · ×1 files · ×1 uses

```python
def downscale_img(img: bytes | str, max_tokens: int) -> str
```

Shrink an image (bytes or data URI) until it costs at most *max_tokens*, as a JPEG data URI.

**`forget_report`** · `src/lib/model_access/provider_usage.py:223-226` · function · ×1 files · ×1 uses

```python
def forget_report(provider: str) -> None
```

Stop answering the last good report of *provider*, whose quota has changed since.

**`image_thumbnail`** · `src/lib/model_access/completions.py:197-206` · function · ×1 files · ×1 uses

```python
def image_thumbnail(content: bytes) -> bytes | None
```

*content* as a small WebP, None when it is no image Pillow reads or is smaller as it is.

**`is_valid_document`** · `src/lib/model_access/model_provider_store.py:164-178` · function · ×1 files · ×1 uses

```python
def is_valid_document(filename: str, text: str) -> bool
```

Whether *text* is exactly what this version would save as *filename*, with nothing missing or outdated.

**`provider_usage`** · `src/lib/model_access/provider_usage.py:229-269` · function · ×1 files · ×1 uses

```python
def provider_usage(refresh: bool = False) -> dict[str, Any]
```

Usage per provider with a login; *refresh* reads it anew instead of up to a minute old.

While a quota cannot be read, the last good report of the same login stands in for an hour, then the provider is
`unavailable`. A renewed token counts as a new login.

**`providers_for_ui`** · `src/lib/model_access/model_provider_store.py:41-46` · function · ×1 files · ×1 uses

```python
def providers_for_ui(providers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]
```

*providers* plus OpenAI when `OPENAI_API_KEY` is set, and in a preview the factory's models.

**`redeem_reset`** · `src/lib/model_access/provider_usage.py:144-164` · function · ×1 files · ×1 uses

```python
def redeem_reset(grant_id: str, request_id: str) -> str
```

Spend one banked reset of the Claude login Pi uses; returns Anthropic's result (`reset`, `cooldown`, ...).

A repeated *request_id* redeems once.

**`seed_prompts`** · `src/lib/model_access/prompt_store.py:50-62` · function · ×1 files · ×1 uses

```python
def seed_prompts(store: DataStore) -> None
```

Store the shipped prompts unless there is a collection already, even an emptied one.
