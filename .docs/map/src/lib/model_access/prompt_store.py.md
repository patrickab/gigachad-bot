# `src/lib/model_access/prompt_store.py`

Prompt store backed by the database-native ``prompt`` namespace.

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/models.py`](../../backend/routes/models.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PromptStore`](#interface-PromptStore) | class | ×2 | ×3 | Reads, resolves, and manages stored prompt definitions. The library is read on first use. | `src/lib/model_access/prompt_store.py:77-183` |
| [`PromptNameConflict`](#interface-PromptNameConflict) | class | ×1 | ×1 | Another prompt already has the slug of the new one. | `src/lib/model_access/prompt_store.py:73-74` |
| [`seed_prompts`](#interface-seed_prompts) | function | ×1 | ×1 | Initialize editable prompts once from the shipped defaults. | `src/lib/model_access/prompt_store.py:54-70` |
| [`ORDER_KEY`](#interface-ORDER_KEY) | constant | ×0 | ×0 |  | `src/lib/model_access/prompt_store.py:37` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/model_access/prompt_store.py:33` |

<a id="interface-PromptStore"></a>

**`PromptStore`** · `src/lib/model_access/prompt_store.py:77-183` · class · ×2 files · ×3 uses

```python
class PromptStore
```

Reads, resolves, and manages stored prompt definitions. The library is read on first use.

<a id="interface-PromptNameConflict"></a>

**`PromptNameConflict`** · `src/lib/model_access/prompt_store.py:73-74` · class · ×1 files · ×1 uses

```python
class PromptNameConflict(Exception)
```

Another prompt already has the slug of the new one.

<a id="interface-seed_prompts"></a>

**`seed_prompts`** · `src/lib/model_access/prompt_store.py:54-70` · function · ×1 files · ×1 uses

```python
def seed_prompts(store: DataStore) -> None
```

Initialize editable prompts once from the shipped defaults.

An existing collection is authoritative, including deleted prompts. Defaults
remain source assets; all subsequent editor writes go to persistent storage.
The files appear at once: `lib.machine_sync.settings_sync` takes one missing from the collection for a deleted one.

<a id="interface-ORDER_KEY"></a>

**`ORDER_KEY`** · `src/lib/model_access/prompt_store.py:37` · constant · ×0 files · ×0 uses

```python
ORDER_KEY
```

<a id="interface-log"></a>

**`log`** · `src/lib/model_access/prompt_store.py:33` · constant · ×0 files · ×0 uses

```python
log
```
