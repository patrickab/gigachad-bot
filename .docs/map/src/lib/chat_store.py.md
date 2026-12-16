# `src/lib/chat_store.py`

Single seam for all chat-file I/O, validation, indexing, and cleanup.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/json_docs.py`](json_docs.py.md)
- [`src/lib/references.py`](references.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/histories.py`](../backend/routes/histories.py.md)
- [`src/lib/project_store.py`](project_store.py.md)
- [`src/lib/references.py`](references.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatStore`](#interface-ChatStore) | class | ×4 | ×18 | Owns all chat-file reads, writes, deletes, branching, merging, and indexing. | `src/lib/chat_store.py:70-509` |
| [`ParentDiverged`](#interface-ParentDiverged) | class | ×1 | ×1 | The parent chat gained pairs after the branch point, so a merge would interleave histories. | `src/lib/chat_store.py:22-23` |
| [`Chat`](#interface-Chat) | class | ×0 | ×0 | A stored chat in its canonical fields. Legacy files hold a bare message list. | `src/lib/chat_store.py:27-59` |
| [`ChatTxn`](#interface-ChatTxn) | class | ×0 | ×0 | The writes and deletes of one tree operation, committed together. | `src/lib/chat_store.py:63-67` |
| [`SEARCH_MATCH_CAP`](#interface-SEARCH_MATCH_CAP) | constant | ×0 | ×0 |  | `src/lib/chat_store.py:567` |
| [`SNIPPET_CONTEXT`](#interface-SNIPPET_CONTEXT) | constant | ×0 | ×0 |  | `src/lib/chat_store.py:568` |

<a id="interface-ChatStore"></a>

**`ChatStore`** · `src/lib/chat_store.py:70-509` · class · ×4 files · ×18 uses

```python
class ChatStore
```

Owns all chat-file reads, writes, deletes, branching, merging, and indexing.

<a id="interface-ParentDiverged"></a>

**`ParentDiverged`** · `src/lib/chat_store.py:22-23` · class · ×1 files · ×1 uses

```python
class ParentDiverged(ValueError)
```

The parent chat gained pairs after the branch point, so a merge would interleave histories.

<a id="interface-Chat"></a>

**`Chat`** · `src/lib/chat_store.py:27-59` · class · ×0 files · ×0 uses

```python
class Chat
```

A stored chat in its canonical fields. Legacy files hold a bare message list.

<a id="interface-ChatTxn"></a>

**`ChatTxn`** · `src/lib/chat_store.py:63-67` · class · ×0 files · ×0 uses

```python
class ChatTxn
```

The writes and deletes of one tree operation, committed together.

<a id="interface-SEARCH_MATCH_CAP"></a>

**`SEARCH_MATCH_CAP`** · `src/lib/chat_store.py:567` · constant · ×0 files · ×0 uses

```python
SEARCH_MATCH_CAP
```

<a id="interface-SNIPPET_CONTEXT"></a>

**`SNIPPET_CONTEXT`** · `src/lib/chat_store.py:568` · constant · ×0 files · ×0 uses

```python
SNIPPET_CONTEXT
```
