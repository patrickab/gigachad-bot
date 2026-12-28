# `src/lib/model_access/prompt_store.py`

The user's stored chat prompts: Markdown with YAML frontmatter, in which `{{name}}` includes a shared block.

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
| [`PromptStore`](#interface-PromptStore) | class | ×2 | ×3 |  | `src/lib/model_access/prompt_store.py:69-174` |
| [`PromptNameConflict`](#interface-PromptNameConflict) | class | ×1 | ×1 | Another prompt already has the slug of the new one. | `src/lib/model_access/prompt_store.py:65-66` |
| [`seed_prompts`](#interface-seed_prompts) | function | ×1 | ×1 | Store the shipped prompts unless there is a collection already, even an emptied one. | `src/lib/model_access/prompt_store.py:50-62` |
| [`ORDER_KEY`](#interface-ORDER_KEY) | constant | ×0 | ×0 |  | `src/lib/model_access/prompt_store.py:33` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/model_access/prompt_store.py:29` |

<a id="interface-PromptStore"></a>

**`PromptStore`** · `src/lib/model_access/prompt_store.py:69-174` · class · ×2 files · ×3 uses

```python
class PromptStore
```

<a id="interface-PromptNameConflict"></a>

**`PromptNameConflict`** · `src/lib/model_access/prompt_store.py:65-66` · class · ×1 files · ×1 uses

```python
class PromptNameConflict(Exception)
```

Another prompt already has the slug of the new one.

<a id="interface-seed_prompts"></a>

**`seed_prompts`** · `src/lib/model_access/prompt_store.py:50-62` · function · ×1 files · ×1 uses

```python
def seed_prompts(store: DataStore) -> None
```

Store the shipped prompts unless there is a collection already, even an emptied one.

<a id="interface-ORDER_KEY"></a>

**`ORDER_KEY`** · `src/lib/model_access/prompt_store.py:33` · constant · ×0 files · ×0 uses

```python
ORDER_KEY
```

<a id="interface-log"></a>

**`log`** · `src/lib/model_access/prompt_store.py:29` · constant · ×0 files · ×0 uses

```python
log
```
