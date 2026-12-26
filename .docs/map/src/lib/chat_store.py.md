# `src/lib/chat_store.py`

Stores all chats and does everything to them: save, delete, move, branch, merge, list and search.

Chats are JSON files that form trees: a branch is a chat of its own that names its parent, and the parent lists its children. Saving, deleting, moving, branching and merging chats goes through here, so tree links and the lookup by chat id stay consistent; deleting a single chat or a tree also drops its project tabs. Renaming or deleting a project and relocating a document change chat files without it.

Consumes:
- The JSON document layer over the data store, with small metadata stored beside each chat
- `project.json` of a project for its tabs; a folder counts as a project only when that file exists

Provides:
- A save that names the revision its caller read is refused with a storage conflict when the stored chat changed since
- Branch, merge, move and delete run again on the newer chats after a conflict, and raise a storage conflict once 10 runs met one
- Tree operations whose writes and deletes commit in one transaction
- A moved chat and its moved branches carry their version on, so a revision read before the move matches no later state
- Lists and tree metadata without reading chat bodies, except those whose stored metadata is missing or outdated
- Case-insensitive text search, newest chats first, read in batches until enough matched
- A record of what deleted chats referenced and which uploads and sandbox files they showed, for the caller to clean up

Invariants:
- Every write and delete of a readable chat is guarded by the revision this store read, so a turn another device stored meanwhile is not removed; deleting a whole folder is the exception
- A chat written to a new file (branch, move) is refused when that file exists by then
- Uploads and derived data of deleted chats are released by the caller after the commit, never before
- Two messages make one question-answer pair, and pair indexes must match the frontend's pairing
- A chat file keeps the chat id it was saved with

State:
- An index from chat id to storage key, built on first use, kept per store instance, updated after each commit and dropped after a conflict

Facts:
- A save without a revision still replaces the stored messages: only a change between the store's own read and write is noticed
- An unreadable chat file has no revision here and is written and deleted unguarded
- Pruning in a listing gives up silently when the chat changed meanwhile; a later listing prunes it
- A merge whose parent went on meanwhile is refused as diverged, one whose branch went on takes the new turns along
- A save under another chat's id is refused as a mismatch, before the revision is compared
- Saving merges over the stored chat, so empty messages, titles or usage never clear what is there
- A merge finds what both histories share by comparing role and text from the start, and appends only the child's messages after that
- A merge is refused once the parent has pairs beyond the branch point
- Reading tree metadata also removes links to missing children from the chat files
- Loading returns nothing for any failed read, a missing chat and a storage error alike; a filename that is no valid key raises
- Files starting with `_` are left out of lists and search but count as histories; folders starting with `_` are hidden from all three
- Legacy chats are bare message lists and are still read
- A delete leaves an unreadable `project.json` as it is instead of replacing it
- Chat metadata lists the sandbox files a chat's messages name (`sandbox_assets`), found by storage key anywhere in the messages; metadata stored without the field is derived again

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/json_docs.py`](json_docs.py.md)
- [`src/lib/references.py`](references.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`scripts/compact_stored_data.py`](../../scripts/compact_stored_data.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/histories.py`](../backend/routes/histories.py.md)
- [`src/lib/project_store.py`](project_store.py.md)
- [`src/lib/references.py`](references.py.md)
- [`src/lib/sandbox_service.py`](sandbox_service.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatStore`](#interface-ChatStore) | class | ×5 | ×19 | Owns all chat-file reads, writes, deletes, branching, merging, and indexing. | `src/lib/chat_store.py:93-611` |
| [`GUARDED_ATTEMPTS`](#interface-GUARDED_ATTEMPTS) | constant | ×1 | ×1 |  | `src/lib/chat_store.py:36` |
| [`ParentDiverged`](#interface-ParentDiverged) | class | ×1 | ×1 | The parent chat gained pairs after the branch point, so a merge would interleave histories. | `src/lib/chat_store.py:39-40` |
| [`_is_chat_key`](#interface-_is_chat_key) | function | ×1 | ×1 | Whether the file at storage *key* is a chat. | `src/lib/chat_store.py:619-621` |
| [`_tree_meta`](#interface-_tree_meta) | function | ×1 | ×1 | Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat. | `src/lib/chat_store.py:708-728` |
| [`Chat`](#interface-Chat) | class | ×0 | ×0 | A stored chat in its canonical fields. Legacy files hold a bare message list. | `src/lib/chat_store.py:44-76` |
| [`ChatTxn`](#interface-ChatTxn) | class | ×0 | ×0 | The writes and deletes of one tree operation, committed together. | `src/lib/chat_store.py:80-90` |
| [`SEARCH_MATCH_CAP`](#interface-SEARCH_MATCH_CAP) | constant | ×0 | ×0 |  | `src/lib/chat_store.py:732` |
| [`SNIPPET_CONTEXT`](#interface-SNIPPET_CONTEXT) | constant | ×0 | ×0 |  | `src/lib/chat_store.py:733` |

<a id="interface-ChatStore"></a>

**`ChatStore`** · `src/lib/chat_store.py:93-611` · class · ×5 files · ×19 uses

```python
class ChatStore
```

Owns all chat-file reads, writes, deletes, branching, merging, and indexing.

<a id="interface-GUARDED_ATTEMPTS"></a>

**`GUARDED_ATTEMPTS`** · `src/lib/chat_store.py:36` · constant · ×1 files · ×1 uses

```python
GUARDED_ATTEMPTS
```

<a id="interface-ParentDiverged"></a>

**`ParentDiverged`** · `src/lib/chat_store.py:39-40` · class · ×1 files · ×1 uses

```python
class ParentDiverged(ValueError)
```

The parent chat gained pairs after the branch point, so a merge would interleave histories.

<a id="interface-_is_chat_key"></a>

**`_is_chat_key`** · `src/lib/chat_store.py:619-621` · function · ×1 files · ×1 uses

```python
def _is_chat_key(key: str) -> bool
```

Whether the file at storage *key* is a chat.

<a id="interface-_tree_meta"></a>

**`_tree_meta`** · `src/lib/chat_store.py:708-728` · function · ×1 files · ×1 uses

```python
def _tree_meta(raw: object) -> Meta | None
```

Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat.

<a id="interface-Chat"></a>

**`Chat`** · `src/lib/chat_store.py:44-76` · class · ×0 files · ×0 uses

```python
class Chat
```

A stored chat in its canonical fields. Legacy files hold a bare message list.

<a id="interface-ChatTxn"></a>

**`ChatTxn`** · `src/lib/chat_store.py:80-90` · class · ×0 files · ×0 uses

```python
class ChatTxn
```

The writes and deletes of one tree operation, committed together.

- A key with an `expected` revision is guarded by it
- `continued` holds the revision each moved chat had at its old key, so its count goes on at the new one

<a id="interface-SEARCH_MATCH_CAP"></a>

**`SEARCH_MATCH_CAP`** · `src/lib/chat_store.py:732` · constant · ×0 files · ×0 uses

```python
SEARCH_MATCH_CAP
```

<a id="interface-SNIPPET_CONTEXT"></a>

**`SNIPPET_CONTEXT`** · `src/lib/chat_store.py:733` · constant · ×0 files · ×0 uses

```python
SNIPPET_CONTEXT
```
