# `src/backend/routes/histories.py`

?

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/chat_cleanup.py`](../../lib/chat_cleanup.py.md)
- [`src/lib/chat_store.py`](../../lib/chat_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BranchRequest`](#interface-BranchRequest) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:20-22` |
| [`MergeRequest`](#interface-MergeRequest) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:25-26` |
| [`MoveRequest`](#interface-MoveRequest) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:15-17` |
| [`cascade_delete`](#interface-cascade_delete) | function | ×0 | ×0 | Delete a chat and all its descendant branches, purging uploads and sandbox state. | `src/backend/routes/histories.py:80-87` |
| [`create_branch`](#interface-create_branch) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:107-109` |
| [`delete_chat_history`](#interface-delete_chat_history) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:91-97` |
| [`get_branch_meta`](#interface-get_branch_meta) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:38-39` |
| [`list_all_chats`](#interface-list_all_chats) | function | ×0 | ×0 | Every chat of the login, project chats included, newest first. | `src/backend/routes/histories.py:44-46` |
| [`list_chat_histories`](#interface-list_chat_histories) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:32-33` |
| [`load_chat_history`](#interface-load_chat_history) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:61-65` |
| [`merge_branch`](#interface-merge_branch) | function | ×0 | ×0 | Merge a branch back into its parent and delete the child, 409 when the parent diverged. | `src/backend/routes/histories.py:113-120` |
| [`move_history`](#interface-move_history) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:101-103` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/histories.py:12` |
| [`save_chat_history`](#interface-save_chat_history) | function | ×0 | ×0 | Save a chat. | `src/backend/routes/histories.py:69-76` |
| [`search_chats`](#interface-search_chats) | function | ×0 | ×0 | Chats whose question or answer text holds *q*, case-insensitive, at most *limit* of them, newest first. | `src/backend/routes/histories.py:51-57` |

<a id="interface-BranchRequest"></a>

**`BranchRequest`** · `src/backend/routes/histories.py:20-22` · class · ×0 files · ×0 uses

```python
class BranchRequest(BaseModel)
```

<a id="interface-MergeRequest"></a>

**`MergeRequest`** · `src/backend/routes/histories.py:25-26` · class · ×0 files · ×0 uses

```python
class MergeRequest(BaseModel)
```

<a id="interface-MoveRequest"></a>

**`MoveRequest`** · `src/backend/routes/histories.py:15-17` · class · ×0 files · ×0 uses

```python
class MoveRequest(BaseModel)
```

<a id="interface-cascade_delete"></a>

**`cascade_delete`** · `src/backend/routes/histories.py:80-87` · function · ×0 files · ×0 uses

```python
async def cascade_delete(
    filename: str,
    store: ChatStore = Depends(get_chat_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, Any]
```

Delete a chat and all its descendant branches, purging uploads and sandbox state.

<a id="interface-create_branch"></a>

**`create_branch`** · `src/backend/routes/histories.py:107-109` · function · ×0 files · ×0 uses

```python
def create_branch(req: BranchRequest, store: ChatStore = Depends(get_chat_store)) -> dict[str, Any]
```

<a id="interface-delete_chat_history"></a>

**`delete_chat_history`** · `src/backend/routes/histories.py:91-97` · function · ×0 files · ×0 uses

```python
async def delete_chat_history(
    filename: str,
    store: ChatStore = Depends(get_chat_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, str]
```

<a id="interface-get_branch_meta"></a>

**`get_branch_meta`** · `src/backend/routes/histories.py:38-39` · function · ×0 files · ×0 uses

```python
def get_branch_meta(store: ChatStore = Depends(get_chat_store)) -> dict[str, dict[str, Any]]
```

<a id="interface-list_all_chats"></a>

**`list_all_chats`** · `src/backend/routes/histories.py:44-46` · function · ×0 files · ×0 uses

```python
def list_all_chats(store: ChatStore = Depends(get_chat_store)) -> dict[str, list[dict[str, Any]]]
```

Every chat of the login, project chats included, newest first.

<a id="interface-list_chat_histories"></a>

**`list_chat_histories`** · `src/backend/routes/histories.py:32-33` · function · ×0 files · ×0 uses

```python
def list_chat_histories(store: ChatStore = Depends(get_chat_store)) -> dict[str, list[str]]
```

<a id="interface-load_chat_history"></a>

**`load_chat_history`** · `src/backend/routes/histories.py:61-65` · function · ×0 files · ×0 uses

```python
def load_chat_history(filename: str, store: ChatStore = Depends(get_chat_store)) -> dict[str, Any]
```

<a id="interface-merge_branch"></a>

**`merge_branch`** · `src/backend/routes/histories.py:113-120` · function · ×0 files · ×0 uses

```python
async def merge_branch(
    req: MergeRequest,
    store: ChatStore = Depends(get_chat_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, Any]
```

Merge a branch back into its parent and delete the child, 409 when the parent diverged.

<a id="interface-move_history"></a>

**`move_history`** · `src/backend/routes/histories.py:101-103` · function · ×0 files · ×0 uses

```python
def move_history(req: MoveRequest, store: ChatStore = Depends(get_chat_store)) -> dict[str, str]
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/histories.py:12` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-save_chat_history"></a>

**`save_chat_history`** · `src/backend/routes/histories.py:69-76` · function · ×0 files · ×0 uses

```python
def save_chat_history(
    filename: str,
    data: ChatSnapshot | None = None,
    store: ChatStore = Depends(get_chat_store),
) -> dict[str, str]
```

Save a chat.

<a id="interface-search_chats"></a>

**`search_chats`** · `src/backend/routes/histories.py:51-57` · function · ×0 files · ×0 uses

```python
def search_chats(
    q: str = Query("", max_length=200), limit: int = Query(20, ge=1, le=100), store: ChatStore = Depends(get_chat_store)
) -> dict[str, list[dict[str, Any]]]
```

Chats whose question or answer text holds *q*, case-insensitive, at most *limit* of them, newest first.
