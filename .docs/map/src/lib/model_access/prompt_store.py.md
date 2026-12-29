# `src/lib/model_access/prompt_store.py`

Stores the user's chat system prompts and fills the shared text blocks they include.

A prompt is a Markdown file with YAML frontmatter in the data store; `{{name}}` inserts a block from the `_blocks` folder. The user's display order is stored beside the prompts.

Consumes:
- A `DataStore` holding the prompts under the `prompt` key prefix
- The shipped prompts in `templates/prompts` for the first seeding

Provides:
- `seed_prompts`: stores the shipped prompts when the user has no prompt collection yet
- `PromptStore`: create, save, delete, reorder and list prompts, and each prompt's resolved text by name
- `PromptNameConflict` when a new prompt's slug is taken

State:
- A `PromptStore` instance reads the order, the blocks and the resolved prompts once and keeps them

Facts:
- The instance's own writes do not refresh what it has cached
- An emptied collection is not seeded again, because its folders are kept
- Seeding writes all files in one step: the exchange between hosts takes a prompt missing from the collection for a deleted one
- Includes are expanded one level: a `{{name}}` inside a block stays as text
- An unknown include stays as written and is logged
- `prompt_map` is keyed by the frontmatter name, so two prompts of one name leave one entry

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
