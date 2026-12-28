# `src/lib/content/chat_store.py`

Stores a user's saved chats and does every read, save, listing, search, branch, merge and delete of them.

Consumes:
- The per-user document store and its JSON reader and writer

Provides:
- Chat listings, newest first, from stored metadata without reading bodies; a branch's entry says whether its parent has diverged, so that a merge would be refused
- Case-insensitive content search over questions and answers
- Revision-guarded saves, branching and merging
- A move answers the new path of every chat that moved, by its old one

Invariants:
- Writes and deletes of a chat that was read are guarded by the revision read
- An unreadable stored chat is not replaced: save, branch, move and a merge that would rewrite it raise; deleting it still works
- A save that names no expected revision overwrites the stored messages without a check

Facts:
- A save stores the fields that are not None over the stored ones, so an empty string replaces; an empty message list never replaces the stored messages
- The branch listing leaves out children that no longer exist and rewrites no chat file for it
- Search has no index: it reads chat bodies from the database in batches of 50, newest first, parses each and runs a regular expression, until enough chats matched, so a query with few hits reads every chat
- Chats in hidden folders or with names starting `_` are not listed or searched

## Directory

- [`src/lib/content/`](../content.md)

## Imports

- [`src/lib/content/references.py`](references.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/json_docs.py`](../storage/json_docs.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`scripts/compact_stored_data.py`](../../../scripts/compact_stored_data.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/histories.py`](../../backend/routes/histories.py.md)
- [`src/lib/assistant/sandbox_files.py`](../assistant/sandbox_files.py.md)
- [`src/lib/content/project_store.py`](project_store.py.md)
- [`src/lib/content/references.py`](references.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatStore`](#interface-ChatStore) | class | ×6 | ×20 | The chats of one user, addressed by their file name below the chat root. | `src/lib/content/chat_store.py:83-571` |
| [`GUARDED_ATTEMPTS`](#interface-GUARDED_ATTEMPTS) | constant | ×1 | ×1 |  | `src/lib/content/chat_store.py:29` |
| [`ParentDiverged`](#interface-ParentDiverged) | class | ×1 | ×1 | The parent chat gained pairs after the branch point, so a merge would interleave histories. | `src/lib/content/chat_store.py:32-33` |
| [`_is_chat_key`](#interface-_is_chat_key) | function | ×1 | ×1 |  | `src/lib/content/chat_store.py:586-587` |
| [`_tree_meta`](#interface-_tree_meta) | function | ×1 | ×1 | A chat's place in the branch tree, title and used files, stored beside it. None when *raw* is no chat. | `src/lib/content/chat_store.py:688-708` |
| [`Chat`](#interface-Chat) | class | ×0 | ×0 | A stored chat. Files of older versions hold a bare message list. | `src/lib/content/chat_store.py:37-68` |
| [`ChatTxn`](#interface-ChatTxn) | class | ×0 | ×0 | The writes and deletes of one operation, committed together. | `src/lib/content/chat_store.py:72-80` |
| [`SEARCH_MATCH_CAP`](#interface-SEARCH_MATCH_CAP) | constant | ×0 | ×0 |  | `src/lib/content/chat_store.py:712` |
| [`SNIPPET_CONTEXT`](#interface-SNIPPET_CONTEXT) | constant | ×0 | ×0 |  | `src/lib/content/chat_store.py:714` |

<a id="interface-ChatStore"></a>

**`ChatStore`** · `src/lib/content/chat_store.py:83-571` · class · ×6 files · ×20 uses

```python
class ChatStore
```

The chats of one user, addressed by their file name below the chat root.

<a id="interface-GUARDED_ATTEMPTS"></a>

**`GUARDED_ATTEMPTS`** · `src/lib/content/chat_store.py:29` · constant · ×1 files · ×1 uses

```python
GUARDED_ATTEMPTS
```

<a id="interface-ParentDiverged"></a>

**`ParentDiverged`** · `src/lib/content/chat_store.py:32-33` · class · ×1 files · ×1 uses

```python
class ParentDiverged(ValueError)
```

The parent chat gained pairs after the branch point, so a merge would interleave histories.

<a id="interface-_is_chat_key"></a>

**`_is_chat_key`** · `src/lib/content/chat_store.py:586-587` · function · ×1 files · ×1 uses

```python
def _is_chat_key(key: str) -> bool
```

<a id="interface-_tree_meta"></a>

**`_tree_meta`** · `src/lib/content/chat_store.py:688-708` · function · ×1 files · ×1 uses

```python
def _tree_meta(raw: object) -> Meta | None
```

A chat's place in the branch tree, title and used files, stored beside it. None when *raw* is no chat.

<a id="interface-Chat"></a>

**`Chat`** · `src/lib/content/chat_store.py:37-68` · class · ×0 files · ×0 uses

```python
class Chat
```

A stored chat. Files of older versions hold a bare message list.

<a id="interface-ChatTxn"></a>

**`ChatTxn`** · `src/lib/content/chat_store.py:72-80` · class · ×0 files · ×0 uses

```python
class ChatTxn
```

The writes and deletes of one operation, committed together.

<a id="interface-SEARCH_MATCH_CAP"></a>

**`SEARCH_MATCH_CAP`** · `src/lib/content/chat_store.py:712` · constant · ×0 files · ×0 uses

```python
SEARCH_MATCH_CAP
```

<a id="interface-SNIPPET_CONTEXT"></a>

**`SNIPPET_CONTEXT`** · `src/lib/content/chat_store.py:714` · constant · ×0 files · ×0 uses

```python
SNIPPET_CONTEXT
```
