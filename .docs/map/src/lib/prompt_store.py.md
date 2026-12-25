# `src/lib/prompt_store.py`

Stores the user's editable prompt library and expands the shared text blocks prompts include.

Prompts are Markdown documents with YAML frontmatter, kept in the database. The shipped templates only fill the library once; from then on the stored copies are what the app reads and edits.

Consumes:
- Shipped defaults under templates/prompts
- The prompt namespace of the user's data store

Provides:
- Prompt texts by name with their {{block}} includes replaced
- Raw prompt text for editing, plus saving, deleting and ordering
- One-time seeding of a new user's library
- Creating a prompt only when its slug is free, refused with PromptNameConflict otherwise

Invariants:
- An existing collection is never seeded again, so deleted prompts stay deleted

State:
- Order, blocks and resolved prompts are cached per store instance on first read

Facts:
- Writes do not clear the instance's caches, so resolved texts and order stay as first read; use a new instance after a write
- Changes to shipped templates do not reach users who already have a library
- Includes inside a block are not expanded: replacement runs once over the prompt body
- An unknown include is logged and left in the text
- Invalid frontmatter is treated as empty, so the prompt falls back to its file name
- Prompts are keyed by their frontmatter name when resolved, but by file name when read, saved or deleted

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
| [`PromptStore`](#interface-PromptStore) | class | ×2 | ×3 | Reads, resolves, and manages stored prompt definitions. The library is read on first use. | `src/lib/prompt_store.py:69-175` |
| [`PromptNameConflict`](#interface-PromptNameConflict) | class | ×1 | ×1 | Another prompt already has the slug of the new one. | `src/lib/prompt_store.py:65-66` |
| [`seed_prompts`](#interface-seed_prompts) | function | ×1 | ×1 | Initialize editable prompts once from the shipped defaults. | `src/lib/prompt_store.py:46-62` |
| [`ORDER_KEY`](#interface-ORDER_KEY) | constant | ×0 | ×0 |  | `src/lib/prompt_store.py:29` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/prompt_store.py:25` |

<a id="interface-PromptStore"></a>

**`PromptStore`** · `src/lib/prompt_store.py:69-175` · class · ×2 files · ×3 uses

```python
class PromptStore
```

Reads, resolves, and manages stored prompt definitions. The library is read on first use.

<a id="interface-PromptNameConflict"></a>

**`PromptNameConflict`** · `src/lib/prompt_store.py:65-66` · class · ×1 files · ×1 uses

```python
class PromptNameConflict(Exception)
```

Another prompt already has the slug of the new one.

<a id="interface-seed_prompts"></a>

**`seed_prompts`** · `src/lib/prompt_store.py:46-62` · function · ×1 files · ×1 uses

```python
def seed_prompts(store: DataStore) -> None
```

Initialize editable prompts once from the shipped defaults.

An existing collection is authoritative, including deleted prompts. Defaults
remain source assets; all subsequent editor writes go to persistent storage.
The files appear at once: `lib.settings_sync` takes one missing from the collection for a deleted one.

<a id="interface-ORDER_KEY"></a>

**`ORDER_KEY`** · `src/lib/prompt_store.py:29` · constant · ×0 files · ×0 uses

```python
ORDER_KEY
```

<a id="interface-log"></a>

**`log`** · `src/lib/prompt_store.py:25` · constant · ×0 files · ×0 uses

```python
log
```
