# `src/lib/prompt_store.py`

Prompt store backed by the database-native ``prompt`` namespace.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/models.py`](../backend/routes/models.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PromptStore`](#interface-PromptStore) | class | ×2 | ×3 | Reads, resolves, and manages stored prompt definitions. The library is read on first use. | `src/lib/prompt_store.py:64-157` |
| [`seed_prompts`](#interface-seed_prompts) | function | ×1 | ×1 | Initialize editable prompts once from the shipped defaults. | `src/lib/prompt_store.py:45-61` |
| [`ORDER_KEY`](#interface-ORDER_KEY) | constant | ×0 | ×0 |  | `src/lib/prompt_store.py:28` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/prompt_store.py:24` |

<a id="interface-PromptStore"></a>

**`PromptStore`** · `src/lib/prompt_store.py:64-157` · class · ×2 files · ×3 uses

```python
class PromptStore
```

Reads, resolves, and manages stored prompt definitions. The library is read on first use.

<a id="interface-seed_prompts"></a>

**`seed_prompts`** · `src/lib/prompt_store.py:45-61` · function · ×1 files · ×1 uses

```python
def seed_prompts(store: DataStore) -> None
```

Initialize editable prompts once from the shipped defaults.

An existing collection is authoritative, including deleted prompts. Defaults
remain source assets; all subsequent editor writes go to persistent storage.

<a id="interface-ORDER_KEY"></a>

**`ORDER_KEY`** · `src/lib/prompt_store.py:28` · constant · ×0 files · ×0 uses

```python
ORDER_KEY
```

<a id="interface-log"></a>

**`log`** · `src/lib/prompt_store.py:24` · constant · ×0 files · ×0 uses

```python
log
```
