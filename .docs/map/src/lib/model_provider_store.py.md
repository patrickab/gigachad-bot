# `src/lib/model_provider_store.py`

User-managed model providers, each a selector prefix and its model names.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/pi_models.py`](pi_models.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`src/backend/routes/config.py`](../backend/routes/config.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/models.py`](../backend/routes/models.py.md)
- [`src/backend/routes/ocr.py`](../backend/routes/ocr.py.md)
- [`src/lib/learnharness_config.py`](learnharness_config.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelProviderStore`](#interface-ModelProviderStore) | class | ×5 | ×8 | Persists the editable provider catalog, defaults and tab order in the ``model`` namespace. | `src/lib/model_provider_store.py:156-235` |
| [`providers_for_ui`](#interface-providers_for_ui) | function | ×2 | ×2 | The stored catalog plus the OpenAI default when `OPENAI_API_KEY` is set. | `src/lib/model_provider_store.py:46-50` |
| [`DEFAULT_MODEL_DEFAULTS`](#interface-DEFAULT_MODEL_DEFAULTS) | constant | ×0 | ×0 |  | `src/lib/model_provider_store.py:30` |
| [`DEFAULT_PROVIDERS`](#interface-DEFAULT_PROVIDERS) | constant | ×0 | ×0 |  | `src/lib/model_provider_store.py:23-27` |
| [`LEGACY_LABEL`](#interface-LEGACY_LABEL) | constant | ×0 | ×0 |  | `src/lib/model_provider_store.py:35` |
| [`LEGACY_MEMORY_MODEL_KEY`](#interface-LEGACY_MEMORY_MODEL_KEY) | constant | ×0 | ×0 |  | `src/lib/model_provider_store.py:40` |
| [`LEGACY_PROVIDER_ID_KEY`](#interface-LEGACY_PROVIDER_ID_KEY) | constant | ×0 | ×0 |  | `src/lib/model_provider_store.py:42` |
| [`LEGACY_SANDBOX_MODEL_KEY`](#interface-LEGACY_SANDBOX_MODEL_KEY) | constant | ×0 | ×0 |  | `src/lib/model_provider_store.py:37` |
| [`LEGACY_SOURCE`](#interface-LEGACY_SOURCE) | constant | ×0 | ×0 |  | `src/lib/model_provider_store.py:34` |
| [`MODEL_DEFAULTS_FILE`](#interface-MODEL_DEFAULTS_FILE) | constant | ×0 | ×0 |  | `src/lib/model_provider_store.py:17` |
| [`MODEL_PROVIDERS_FILE`](#interface-MODEL_PROVIDERS_FILE) | constant | ×0 | ×0 |  | `src/lib/model_provider_store.py:16` |
| [`MODEL_TAB_ORDER_FILE`](#interface-MODEL_TAB_ORDER_FILE) | constant | ×0 | ×0 |  | `src/lib/model_provider_store.py:18` |
| [`OPENAI_PROVIDER`](#interface-OPENAI_PROVIDER) | constant | ×0 | ×0 |  | `src/lib/model_provider_store.py:28` |
| [`PROVIDER_ID_KEY`](#interface-PROVIDER_ID_KEY) | constant | ×0 | ×0 |  | `src/lib/model_provider_store.py:43` |
| [`Provider`](#interface-Provider) | class | ×0 | ×0 | One catalog entry: a selector prefix, its model names, and an optional origin marker. | `src/lib/model_provider_store.py:117-143` |
| [`SANDBOX_MODEL_KEY`](#interface-SANDBOX_MODEL_KEY) | constant | ×0 | ×0 |  | `src/lib/model_provider_store.py:38` |

<a id="interface-ModelProviderStore"></a>

**`ModelProviderStore`** · `src/lib/model_provider_store.py:156-235` · class · ×5 files · ×8 uses

```python
class ModelProviderStore
```

Persists the editable provider catalog, defaults and tab order in the ``model`` namespace.

<a id="interface-providers_for_ui"></a>

**`providers_for_ui`** · `src/lib/model_provider_store.py:46-50` · function · ×2 files · ×2 uses

```python
def providers_for_ui(providers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]
```

The stored catalog plus the OpenAI default when `OPENAI_API_KEY` is set.

<a id="interface-DEFAULT_MODEL_DEFAULTS"></a>

**`DEFAULT_MODEL_DEFAULTS`** · `src/lib/model_provider_store.py:30` · constant · ×0 files · ×0 uses

```python
DEFAULT_MODEL_DEFAULTS
```

<a id="interface-DEFAULT_PROVIDERS"></a>

**`DEFAULT_PROVIDERS`** · `src/lib/model_provider_store.py:23-27` · constant · ×0 files · ×0 uses

```python
DEFAULT_PROVIDERS
```

<a id="interface-LEGACY_LABEL"></a>

**`LEGACY_LABEL`** · `src/lib/model_provider_store.py:35` · constant · ×0 files · ×0 uses

```python
LEGACY_LABEL
```

<a id="interface-LEGACY_MEMORY_MODEL_KEY"></a>

**`LEGACY_MEMORY_MODEL_KEY`** · `src/lib/model_provider_store.py:40` · constant · ×0 files · ×0 uses

```python
LEGACY_MEMORY_MODEL_KEY
```

<a id="interface-LEGACY_PROVIDER_ID_KEY"></a>

**`LEGACY_PROVIDER_ID_KEY`** · `src/lib/model_provider_store.py:42` · constant · ×0 files · ×0 uses

```python
LEGACY_PROVIDER_ID_KEY
```

<a id="interface-LEGACY_SANDBOX_MODEL_KEY"></a>

**`LEGACY_SANDBOX_MODEL_KEY`** · `src/lib/model_provider_store.py:37` · constant · ×0 files · ×0 uses

```python
LEGACY_SANDBOX_MODEL_KEY
```

<a id="interface-LEGACY_SOURCE"></a>

**`LEGACY_SOURCE`** · `src/lib/model_provider_store.py:34` · constant · ×0 files · ×0 uses

```python
LEGACY_SOURCE
```

<a id="interface-MODEL_DEFAULTS_FILE"></a>

**`MODEL_DEFAULTS_FILE`** · `src/lib/model_provider_store.py:17` · constant · ×0 files · ×0 uses

```python
MODEL_DEFAULTS_FILE
```

<a id="interface-MODEL_PROVIDERS_FILE"></a>

**`MODEL_PROVIDERS_FILE`** · `src/lib/model_provider_store.py:16` · constant · ×0 files · ×0 uses

```python
MODEL_PROVIDERS_FILE
```

<a id="interface-MODEL_TAB_ORDER_FILE"></a>

**`MODEL_TAB_ORDER_FILE`** · `src/lib/model_provider_store.py:18` · constant · ×0 files · ×0 uses

```python
MODEL_TAB_ORDER_FILE
```

<a id="interface-OPENAI_PROVIDER"></a>

**`OPENAI_PROVIDER`** · `src/lib/model_provider_store.py:28` · constant · ×0 files · ×0 uses

```python
OPENAI_PROVIDER
```

<a id="interface-PROVIDER_ID_KEY"></a>

**`PROVIDER_ID_KEY`** · `src/lib/model_provider_store.py:43` · constant · ×0 files · ×0 uses

```python
PROVIDER_ID_KEY
```

<a id="interface-Provider"></a>

**`Provider`** · `src/lib/model_provider_store.py:117-143` · class · ×0 files · ×0 uses

```python
class Provider
```

One catalog entry: a selector prefix, its model names, and an optional origin marker.

<a id="interface-SANDBOX_MODEL_KEY"></a>

**`SANDBOX_MODEL_KEY`** · `src/lib/model_provider_store.py:38` · constant · ×0 files · ×0 uses

```python
SANDBOX_MODEL_KEY
```
