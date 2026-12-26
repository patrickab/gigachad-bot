# `src/lib/content/chat_store.py`

Stores a user's saved chats and does every read, save, listing, search, branch, merge and delete of them.

Consumes:
- The per-user document store and its JSON reader and writer

Provides:
- Chat listings, newest first, from stored metadata without reading bodies
- Case-insensitive content search over questions and answers
- Revision-guarded saves, branching and merging

Invariants:
- Writes and deletes of a chat that was read are guarded by the revision read

Facts:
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
- [`src/lib/assistant/sandbox_service.py`](../assistant/sandbox_service.py.md)
- [`src/lib/content/project_store.py`](project_store.py.md)
- [`src/lib/content/references.py`](references.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatStore`](#interface-ChatStore) | class | ×6 | ×20 | Owns all chat-file reads, writes, deletes, branching, merging, and indexing. | `src/lib/content/chat_store.py:93-611` |
| [`GUARDED_ATTEMPTS`](#interface-GUARDED_ATTEMPTS) | constant | ×1 | ×1 |  | `src/lib/content/chat_store.py:36` |
| [`ParentDiverged`](#interface-ParentDiverged) | class | ×1 | ×1 | The parent chat gained pairs after the branch point, so a merge would interleave histories. | `src/lib/content/chat_store.py:39-40` |
| [`_is_chat_key`](#interface-_is_chat_key) | function | ×1 | ×1 | Whether the file at storage *key* is a chat. | `src/lib/content/chat_store.py:619-621` |
| [`_tree_meta`](#interface-_tree_meta) | function | ×1 | ×1 | Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat. | `src/lib/content/chat_store.py:708-728` |
| [`Chat`](#interface-Chat) | class | ×0 | ×0 | A stored chat in its canonical fields. Legacy files hold a bare message list. | `src/lib/content/chat_store.py:44-76` |
| [`ChatTxn`](#interface-ChatTxn) | class | ×0 | ×0 | The writes and deletes of one tree operation, committed together. | `src/lib/content/chat_store.py:80-90` |
| [`SEARCH_MATCH_CAP`](#interface-SEARCH_MATCH_CAP) | constant | ×0 | ×0 |  | `src/lib/content/chat_store.py:732` |
| [`SNIPPET_CONTEXT`](#interface-SNIPPET_CONTEXT) | constant | ×0 | ×0 |  | `src/lib/content/chat_store.py:733` |

<a id="interface-ChatStore"></a>

**`ChatStore`** · `src/lib/content/chat_store.py:93-611` · class · ×6 files · ×20 uses

```python
class ChatStore
```

Owns all chat-file reads, writes, deletes, branching, merging, and indexing.

<a id="interface-GUARDED_ATTEMPTS"></a>

**`GUARDED_ATTEMPTS`** · `src/lib/content/chat_store.py:36` · constant · ×1 files · ×1 uses

```python
GUARDED_ATTEMPTS
```

<a id="interface-ParentDiverged"></a>

**`ParentDiverged`** · `src/lib/content/chat_store.py:39-40` · class · ×1 files · ×1 uses

```python
class ParentDiverged(ValueError)
```

The parent chat gained pairs after the branch point, so a merge would interleave histories.

<a id="interface-_is_chat_key"></a>

**`_is_chat_key`** · `src/lib/content/chat_store.py:619-621` · function · ×1 files · ×1 uses

```python
def _is_chat_key(key: str) -> bool
```

Whether the file at storage *key* is a chat.

<a id="interface-_tree_meta"></a>

**`_tree_meta`** · `src/lib/content/chat_store.py:708-728` · function · ×1 files · ×1 uses

```python
def _tree_meta(raw: object) -> Meta | None
```

Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat.

<a id="interface-Chat"></a>

**`Chat`** · `src/lib/content/chat_store.py:44-76` · class · ×0 files · ×0 uses

```python
class Chat
```

A stored chat in its canonical fields. Legacy files hold a bare message list.

<a id="interface-ChatTxn"></a>

**`ChatTxn`** · `src/lib/content/chat_store.py:80-90` · class · ×0 files · ×0 uses

```python
class ChatTxn
```

The writes and deletes of one tree operation, committed together.

- A key with an `expected` revision is guarded by it
- `continued` holds the revision each moved chat had at its old key, so its count goes on at the new one

<a id="interface-SEARCH_MATCH_CAP"></a>

**`SEARCH_MATCH_CAP`** · `src/lib/content/chat_store.py:732` · constant · ×0 files · ×0 uses

```python
SEARCH_MATCH_CAP
```

<a id="interface-SNIPPET_CONTEXT"></a>

**`SNIPPET_CONTEXT`** · `src/lib/content/chat_store.py:733` · constant · ×0 files · ×0 uses

```python
SNIPPET_CONTEXT
```
