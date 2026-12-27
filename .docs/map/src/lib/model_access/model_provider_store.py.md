# `src/lib/model_access/model_provider_store.py`

Stores a user's model providers, default helper models and the order of the model tabs.

Consumes:
- YAML documents in the user's `model/` namespace

Provides:
- Seeding, validation and one-time migration of old spellings

Facts:
- A defaults file whose keys differ from the current ones is overwritten with the shipped defaults, losing the user's choices
- The settings sync special-cases that reset so it does not count as a user's choice

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/model_access/pi_models.py`](pi_models.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`src/backend/routes/config.py`](../../backend/routes/config.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)
- [`src/backend/routes/ocr.py`](../../backend/routes/ocr.py.md)
- [`src/lib/machine_sync/settings_sync.py`](../machine_sync/settings_sync.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ModelProviderStore`](#interface-ModelProviderStore) | class | ×4 | ×7 | Persists the editable provider catalog, defaults and tab order in the ``model`` namespace. | `src/lib/model_access/model_provider_store.py:164-247` |
| [`DEFAULT_MODEL_DEFAULTS`](#interface-DEFAULT_MODEL_DEFAULTS) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:30` |
| [`DEFAULT_PROVIDERS`](#interface-DEFAULT_PROVIDERS) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:23-27` |
| [`MODEL_DEFAULTS_FILE`](#interface-MODEL_DEFAULTS_FILE) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:17` |
| [`MODEL_PROVIDERS_FILE`](#interface-MODEL_PROVIDERS_FILE) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:16` |
| [`MODEL_TAB_ORDER_FILE`](#interface-MODEL_TAB_ORDER_FILE) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:18` |
| [`is_valid_document`](#interface-is_valid_document) | function | ×1 | ×1 | Whether the store of this version accepts *text* as its file *filename* without migrating or resetting it. | `src/lib/model_access/model_provider_store.py:147-161` |
| [`providers_for_ui`](#interface-providers_for_ui) | function | ×1 | ×1 | The stored catalog plus the OpenAI default when `OPENAI_API_KEY` is set. | `src/lib/model_access/model_provider_store.py:44-48` |
| [`LEGACY_DEFAULT_KEYS`](#interface-LEGACY_DEFAULT_KEYS) | constant | ×0 | ×0 |  | `src/lib/model_access/model_provider_store.py:38` |
| [`LEGACY_LABEL`](#interface-LEGACY_LABEL) | constant | ×0 | ×0 |  | `src/lib/model_access/model_provider_store.py:35` |
| [`LEGACY_PROVIDER_ID_KEY`](#interface-LEGACY_PROVIDER_ID_KEY) | constant | ×0 | ×0 |  | `src/lib/model_access/model_provider_store.py:40` |
| [`LEGACY_SOURCE`](#interface-LEGACY_SOURCE) | constant | ×0 | ×0 |  | `src/lib/model_access/model_provider_store.py:34` |
| [`OPENAI_PROVIDER`](#interface-OPENAI_PROVIDER) | constant | ×0 | ×0 |  | `src/lib/model_access/model_provider_store.py:28` |
| [`PROVIDER_ID_KEY`](#interface-PROVIDER_ID_KEY) | constant | ×0 | ×0 |  | `src/lib/model_access/model_provider_store.py:41` |
| [`Provider`](#interface-Provider) | class | ×0 | ×0 | One catalog entry: a selector prefix, its model names, and an optional origin marker. | `src/lib/model_access/model_provider_store.py:108-134` |

<a id="interface-ModelProviderStore"></a>

**`ModelProviderStore`** · `src/lib/model_access/model_provider_store.py:164-247` · class · ×4 files · ×7 uses

```python
class ModelProviderStore
```

Persists the editable provider catalog, defaults and tab order in the ``model`` namespace.

<a id="interface-DEFAULT_MODEL_DEFAULTS"></a>

**`DEFAULT_MODEL_DEFAULTS`** · `src/lib/model_access/model_provider_store.py:30` · constant · ×1 files · ×1 uses

```python
DEFAULT_MODEL_DEFAULTS
```

<a id="interface-DEFAULT_PROVIDERS"></a>

**`DEFAULT_PROVIDERS`** · `src/lib/model_access/model_provider_store.py:23-27` · constant · ×1 files · ×1 uses

```python
DEFAULT_PROVIDERS
```

<a id="interface-MODEL_DEFAULTS_FILE"></a>

**`MODEL_DEFAULTS_FILE`** · `src/lib/model_access/model_provider_store.py:17` · constant · ×1 files · ×1 uses

```python
MODEL_DEFAULTS_FILE
```

<a id="interface-MODEL_PROVIDERS_FILE"></a>

**`MODEL_PROVIDERS_FILE`** · `src/lib/model_access/model_provider_store.py:16` · constant · ×1 files · ×1 uses

```python
MODEL_PROVIDERS_FILE
```

<a id="interface-MODEL_TAB_ORDER_FILE"></a>

**`MODEL_TAB_ORDER_FILE`** · `src/lib/model_access/model_provider_store.py:18` · constant · ×1 files · ×1 uses

```python
MODEL_TAB_ORDER_FILE
```

<a id="interface-is_valid_document"></a>

**`is_valid_document`** · `src/lib/model_access/model_provider_store.py:147-161` · function · ×1 files · ×1 uses

```python
def is_valid_document(filename: str, text: str) -> bool
```

Whether the store of this version accepts *text* as its file *filename* without migrating or resetting it.

<a id="interface-providers_for_ui"></a>

**`providers_for_ui`** · `src/lib/model_access/model_provider_store.py:44-48` · function · ×1 files · ×1 uses

```python
def providers_for_ui(providers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]
```

The stored catalog plus the OpenAI default when `OPENAI_API_KEY` is set.

<a id="interface-LEGACY_DEFAULT_KEYS"></a>

**`LEGACY_DEFAULT_KEYS`** · `src/lib/model_access/model_provider_store.py:38` · constant · ×0 files · ×0 uses

```python
LEGACY_DEFAULT_KEYS
```

<a id="interface-LEGACY_LABEL"></a>

**`LEGACY_LABEL`** · `src/lib/model_access/model_provider_store.py:35` · constant · ×0 files · ×0 uses

```python
LEGACY_LABEL
```

<a id="interface-LEGACY_PROVIDER_ID_KEY"></a>

**`LEGACY_PROVIDER_ID_KEY`** · `src/lib/model_access/model_provider_store.py:40` · constant · ×0 files · ×0 uses

```python
LEGACY_PROVIDER_ID_KEY
```

<a id="interface-LEGACY_SOURCE"></a>

**`LEGACY_SOURCE`** · `src/lib/model_access/model_provider_store.py:34` · constant · ×0 files · ×0 uses

```python
LEGACY_SOURCE
```

<a id="interface-OPENAI_PROVIDER"></a>

**`OPENAI_PROVIDER`** · `src/lib/model_access/model_provider_store.py:28` · constant · ×0 files · ×0 uses

```python
OPENAI_PROVIDER
```

<a id="interface-PROVIDER_ID_KEY"></a>

**`PROVIDER_ID_KEY`** · `src/lib/model_access/model_provider_store.py:41` · constant · ×0 files · ×0 uses

```python
PROVIDER_ID_KEY
```

<a id="interface-Provider"></a>

**`Provider`** · `src/lib/model_access/model_provider_store.py:108-134` · class · ×0 files · ×0 uses

```python
class Provider
```

One catalog entry: a selector prefix, its model names, and an optional origin marker.
