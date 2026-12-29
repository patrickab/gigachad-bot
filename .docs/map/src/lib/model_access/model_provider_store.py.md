# `src/lib/model_access/model_provider_store.py`

Stores a user's model providers, default helper models and the order of the model tabs.

Consumes:
- YAML documents in the user's `model/` namespace

Provides:
- Seeding of the shipped catalog and defaults where no file is stored, and validation of what is loaded and saved
- Defaults that always hold exactly the current keys, the shipped value where no usable one is stored
- A strict check whether a document has the form this version saves, which the settings sync applies to another host's model documents

Facts:
- Loading converts no other spelling: a stored provider row without `provider_id` fails `load` with a `ValueError`
- Reading defaults does not rewrite a file with other keys, so they stay stored until the user saves, which writes the current keys only
- The settings sync does not take over a defaults document whose keys differ from this version's
- Retired default keys are removed from stored documents by the schema step `db/schema/0059_model_default_keys.sql`, not by this module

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
| [`ModelProviderStore`](#interface-ModelProviderStore) | class | ×4 | ×7 |  | `src/lib/model_access/model_provider_store.py:135-191` |
| [`DEFAULT_MODEL_DEFAULTS`](#interface-DEFAULT_MODEL_DEFAULTS) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:29` |
| [`DEFAULT_PROVIDERS`](#interface-DEFAULT_PROVIDERS) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:23-27` |
| [`MODEL_DEFAULTS_FILE`](#interface-MODEL_DEFAULTS_FILE) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:19` |
| [`MODEL_PROVIDERS_FILE`](#interface-MODEL_PROVIDERS_FILE) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:18` |
| [`MODEL_TAB_ORDER_FILE`](#interface-MODEL_TAB_ORDER_FILE) | constant | ×1 | ×1 |  | `src/lib/model_access/model_provider_store.py:20` |
| [`is_valid_document`](#interface-is_valid_document) | function | ×1 | ×1 | Whether *text* is exactly what this version would save as *filename*, with nothing missing or outdated. | `src/lib/model_access/model_provider_store.py:118-132` |
| [`providers_for_ui`](#interface-providers_for_ui) | function | ×1 | ×1 | *providers* plus OpenAI when `OPENAI_API_KEY` is set, and in a preview the factory's models. | `src/lib/model_access/model_provider_store.py:32-37` |
| [`FACTORY_CONFIG`](#interface-FACTORY_CONFIG) | constant | ×0 | ×0 |  | `src/lib/model_access/model_provider_store.py:17` |
| [`OPENAI_PROVIDER`](#interface-OPENAI_PROVIDER) | constant | ×0 | ×0 |  | `src/lib/model_access/model_provider_store.py:28` |
| [`Provider`](#interface-Provider) | class | ×0 | ×0 |  | `src/lib/model_access/model_provider_store.py:81-105` |

<a id="interface-ModelProviderStore"></a>

**`ModelProviderStore`** · `src/lib/model_access/model_provider_store.py:135-191` · class · ×4 files · ×7 uses

```python
class ModelProviderStore
```

<a id="interface-DEFAULT_MODEL_DEFAULTS"></a>

**`DEFAULT_MODEL_DEFAULTS`** · `src/lib/model_access/model_provider_store.py:29` · constant · ×1 files · ×1 uses

```python
DEFAULT_MODEL_DEFAULTS
```

<a id="interface-DEFAULT_PROVIDERS"></a>

**`DEFAULT_PROVIDERS`** · `src/lib/model_access/model_provider_store.py:23-27` · constant · ×1 files · ×1 uses

```python
DEFAULT_PROVIDERS
```

<a id="interface-MODEL_DEFAULTS_FILE"></a>

**`MODEL_DEFAULTS_FILE`** · `src/lib/model_access/model_provider_store.py:19` · constant · ×1 files · ×1 uses

```python
MODEL_DEFAULTS_FILE
```

<a id="interface-MODEL_PROVIDERS_FILE"></a>

**`MODEL_PROVIDERS_FILE`** · `src/lib/model_access/model_provider_store.py:18` · constant · ×1 files · ×1 uses

```python
MODEL_PROVIDERS_FILE
```

<a id="interface-MODEL_TAB_ORDER_FILE"></a>

**`MODEL_TAB_ORDER_FILE`** · `src/lib/model_access/model_provider_store.py:20` · constant · ×1 files · ×1 uses

```python
MODEL_TAB_ORDER_FILE
```

<a id="interface-is_valid_document"></a>

**`is_valid_document`** · `src/lib/model_access/model_provider_store.py:118-132` · function · ×1 files · ×1 uses

```python
def is_valid_document(filename: str, text: str) -> bool
```

Whether *text* is exactly what this version would save as *filename*, with nothing missing or outdated.

<a id="interface-providers_for_ui"></a>

**`providers_for_ui`** · `src/lib/model_access/model_provider_store.py:32-37` · function · ×1 files · ×1 uses

```python
def providers_for_ui(providers: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]
```

*providers* plus OpenAI when `OPENAI_API_KEY` is set, and in a preview the factory's models.

<a id="interface-FACTORY_CONFIG"></a>

**`FACTORY_CONFIG`** · `src/lib/model_access/model_provider_store.py:17` · constant · ×0 files · ×0 uses

```python
FACTORY_CONFIG
```

<a id="interface-OPENAI_PROVIDER"></a>

**`OPENAI_PROVIDER`** · `src/lib/model_access/model_provider_store.py:28` · constant · ×0 files · ×0 uses

```python
OPENAI_PROVIDER
```

<a id="interface-Provider"></a>

**`Provider`** · `src/lib/model_access/model_provider_store.py:81-105` · class · ×0 files · ×0 uses

```python
class Provider
```
