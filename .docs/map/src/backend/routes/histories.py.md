# `src/backend/routes/histories.py`

HTTP API for a user's saved chats: list, search, load, save, move, branch, merge and delete.

Consumes:
- Chat store: owns the shape of stored chats and their branches.
- Chat cleanup: purges uploads and sandbox state of deleted chats.

Provides:
- Loaded and saved chats carry a revision; a save that names the one it expects answers 412 when the stored chat has another or is gone, a save without one overwrites.
- 409 answers a save under another chat's id.
- Search over question and answer text, newest first.
- Merging a branch into its parent deletes the branch, or answers 409 when the parent diverged.

Invariants:
- Literal paths such as `/search`, `/all` and `/branch-meta` stay registered before the catch-all filename route, which would capture them.
- The response models mirror the frontend's `lib/domain/histories.ts` and never change the answer.

Facts:
- A chat whose body cannot be read appears in the branch overview with an empty entry.
- Cascade deletion also removes every descendant branch.
- Blocking store routes are plain functions, so a slow scan does not stall a concurrent chat load.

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
| [`BranchChild`](#interface-BranchChild) | class | ×0 | ×0 | A branch as its parent chat stores it. | `src/backend/routes/histories.py:40-46` |
| [`BranchMeta`](#interface-BranchMeta) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:49-55` |
| [`BranchRequest`](#interface-BranchRequest) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:27-29` |
| [`CascadeDeleted`](#interface-CascadeDeleted) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:109-110` |
| [`ChatHistoriesResponse`](#interface-ChatHistoriesResponse) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:36-37` |
| [`ChatHistory`](#interface-ChatHistory) | class | ×0 | ×0 | A stored chat with the revision it was read at. | `src/backend/routes/histories.py:90-101` |
| [`ChatListing`](#interface-ChatListing) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:64-68` |
| [`ChatListingsResponse`](#interface-ChatListingsResponse) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:71-72` |
| [`ChatSearchHit`](#interface-ChatSearchHit) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:82-83` |
| [`ChatSearchMatch`](#interface-ChatSearchMatch) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:75-79` |
| [`ChatSearchResponse`](#interface-ChatSearchResponse) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:86-87` |
| [`CreatedBranch`](#interface-CreatedBranch) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:117-119` |
| [`MergeRequest`](#interface-MergeRequest) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:32-33` |
| [`MoveRequest`](#interface-MoveRequest) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:22-24` |
| [`MovedChat`](#interface-MovedChat) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:113-114` |
| [`SavedChat`](#interface-SavedChat) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:104-106` |
| [`UnreadableChatMeta`](#interface-UnreadableChatMeta) | class | ×0 | ×0 | The empty branch meta of a chat whose body cannot be read. | `src/backend/routes/histories.py:58-61` |
| [`cascade_delete`](#interface-cascade_delete) | function | ×0 | ×0 | Delete a chat and all its descendant branches, purging uploads and sandbox state. | `src/backend/routes/histories.py:173-180` |
| [`create_branch`](#interface-create_branch) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:200-202` |
| [`delete_chat_history`](#interface-delete_chat_history) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:184-190` |
| [`get_branch_meta`](#interface-get_branch_meta) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:131-132` |
| [`list_all_chats`](#interface-list_all_chats) | function | ×0 | ×0 | Every chat of the login, project chats included, newest first. | `src/backend/routes/histories.py:137-139` |
| [`list_chat_histories`](#interface-list_chat_histories) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:125-126` |
| [`load_chat_history`](#interface-load_chat_history) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:154-158` |
| [`merge_branch`](#interface-merge_branch) | function | ×0 | ×0 | Merge a branch back into its parent and delete the child, 409 when the parent diverged. | `src/backend/routes/histories.py:206-213` |
| [`move_history`](#interface-move_history) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:194-196` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/histories.py:19` |
| [`save_chat_history`](#interface-save_chat_history) | function | ×0 | ×0 | Save a chat. | `src/backend/routes/histories.py:162-169` |
| [`search_chats`](#interface-search_chats) | function | ×0 | ×0 | Chats whose question or answer text holds *q*, case-insensitive, at most *limit* of them, newest first. | `src/backend/routes/histories.py:144-150` |

<a id="interface-BranchChild"></a>

**`BranchChild`** · `src/backend/routes/histories.py:40-46` · class · ×0 files · ×0 uses

```python
class BranchChild(BaseModel)
```

A branch as its parent chat stores it.

<a id="interface-BranchMeta"></a>

**`BranchMeta`** · `src/backend/routes/histories.py:49-55` · class · ×0 files · ×0 uses

```python
class BranchMeta(BaseModel)
```

<a id="interface-BranchRequest"></a>

**`BranchRequest`** · `src/backend/routes/histories.py:27-29` · class · ×0 files · ×0 uses

```python
class BranchRequest(BaseModel)
```

<a id="interface-CascadeDeleted"></a>

**`CascadeDeleted`** · `src/backend/routes/histories.py:109-110` · class · ×0 files · ×0 uses

```python
class CascadeDeleted(StatusResponse)
```

<a id="interface-ChatHistoriesResponse"></a>

**`ChatHistoriesResponse`** · `src/backend/routes/histories.py:36-37` · class · ×0 files · ×0 uses

```python
class ChatHistoriesResponse(BaseModel)
```

<a id="interface-ChatHistory"></a>

**`ChatHistory`** · `src/backend/routes/histories.py:90-101` · class · ×0 files · ×0 uses

```python
class ChatHistory(BaseModel)
```

A stored chat with the revision it was read at.

<a id="interface-ChatListing"></a>

**`ChatListing`** · `src/backend/routes/histories.py:64-68` · class · ×0 files · ×0 uses

```python
class ChatListing(BaseModel)
```

<a id="interface-ChatListingsResponse"></a>

**`ChatListingsResponse`** · `src/backend/routes/histories.py:71-72` · class · ×0 files · ×0 uses

```python
class ChatListingsResponse(BaseModel)
```

<a id="interface-ChatSearchHit"></a>

**`ChatSearchHit`** · `src/backend/routes/histories.py:82-83` · class · ×0 files · ×0 uses

```python
class ChatSearchHit(ChatListing)
```

<a id="interface-ChatSearchMatch"></a>

**`ChatSearchMatch`** · `src/backend/routes/histories.py:75-79` · class · ×0 files · ×0 uses

```python
class ChatSearchMatch(BaseModel)
```

<a id="interface-ChatSearchResponse"></a>

**`ChatSearchResponse`** · `src/backend/routes/histories.py:86-87` · class · ×0 files · ×0 uses

```python
class ChatSearchResponse(BaseModel)
```

<a id="interface-CreatedBranch"></a>

**`CreatedBranch`** · `src/backend/routes/histories.py:117-119` · class · ×0 files · ×0 uses

```python
class CreatedBranch(StatusResponse)
```

<a id="interface-MergeRequest"></a>

**`MergeRequest`** · `src/backend/routes/histories.py:32-33` · class · ×0 files · ×0 uses

```python
class MergeRequest(BaseModel)
```

<a id="interface-MoveRequest"></a>

**`MoveRequest`** · `src/backend/routes/histories.py:22-24` · class · ×0 files · ×0 uses

```python
class MoveRequest(BaseModel)
```

<a id="interface-MovedChat"></a>

**`MovedChat`** · `src/backend/routes/histories.py:113-114` · class · ×0 files · ×0 uses

```python
class MovedChat(StatusResponse)
```

<a id="interface-SavedChat"></a>

**`SavedChat`** · `src/backend/routes/histories.py:104-106` · class · ×0 files · ×0 uses

```python
class SavedChat(StatusResponse)
```

<a id="interface-UnreadableChatMeta"></a>

**`UnreadableChatMeta`** · `src/backend/routes/histories.py:58-61` · class · ×0 files · ×0 uses

```python
class UnreadableChatMeta(BaseModel)
```

The empty branch meta of a chat whose body cannot be read.

<a id="interface-cascade_delete"></a>

**`cascade_delete`** · `src/backend/routes/histories.py:173-180` · function · ×0 files · ×0 uses

```python
async def cascade_delete(
    filename: str,
    store: ChatStore = Depends(get_chat_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, Any]
```

Delete a chat and all its descendant branches, purging uploads and sandbox state.

<a id="interface-create_branch"></a>

**`create_branch`** · `src/backend/routes/histories.py:200-202` · function · ×0 files · ×0 uses

```python
def create_branch(req: BranchRequest, store: ChatStore = Depends(get_chat_store)) -> dict[str, Any]
```

<a id="interface-delete_chat_history"></a>

**`delete_chat_history`** · `src/backend/routes/histories.py:184-190` · function · ×0 files · ×0 uses

```python
async def delete_chat_history(
    filename: str,
    store: ChatStore = Depends(get_chat_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, str]
```

<a id="interface-get_branch_meta"></a>

**`get_branch_meta`** · `src/backend/routes/histories.py:131-132` · function · ×0 files · ×0 uses

```python
def get_branch_meta(store: ChatStore = Depends(get_chat_store)) -> dict[str, dict[str, Any]]
```

<a id="interface-list_all_chats"></a>

**`list_all_chats`** · `src/backend/routes/histories.py:137-139` · function · ×0 files · ×0 uses

```python
def list_all_chats(store: ChatStore = Depends(get_chat_store)) -> dict[str, list[dict[str, Any]]]
```

Every chat of the login, project chats included, newest first.

<a id="interface-list_chat_histories"></a>

**`list_chat_histories`** · `src/backend/routes/histories.py:125-126` · function · ×0 files · ×0 uses

```python
def list_chat_histories(store: ChatStore = Depends(get_chat_store)) -> dict[str, list[str]]
```

<a id="interface-load_chat_history"></a>

**`load_chat_history`** · `src/backend/routes/histories.py:154-158` · function · ×0 files · ×0 uses

```python
def load_chat_history(filename: str, store: ChatStore = Depends(get_chat_store)) -> dict[str, Any]
```

<a id="interface-merge_branch"></a>

**`merge_branch`** · `src/backend/routes/histories.py:206-213` · function · ×0 files · ×0 uses

```python
async def merge_branch(
    req: MergeRequest,
    store: ChatStore = Depends(get_chat_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, Any]
```

Merge a branch back into its parent and delete the child, 409 when the parent diverged.

<a id="interface-move_history"></a>

**`move_history`** · `src/backend/routes/histories.py:194-196` · function · ×0 files · ×0 uses

```python
def move_history(req: MoveRequest, store: ChatStore = Depends(get_chat_store)) -> dict[str, str]
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/histories.py:19` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-save_chat_history"></a>

**`save_chat_history`** · `src/backend/routes/histories.py:162-169` · function · ×0 files · ×0 uses

```python
def save_chat_history(
    filename: str,
    data: ChatSnapshot | None = None,
    store: ChatStore = Depends(get_chat_store),
) -> dict[str, str]
```

Save a chat.

<a id="interface-search_chats"></a>

**`search_chats`** · `src/backend/routes/histories.py:144-150` · function · ×0 files · ×0 uses

```python
def search_chats(
    q: str = Query("", max_length=200), limit: int = Query(20, ge=1, le=100), store: ChatStore = Depends(get_chat_store)
) -> dict[str, list[dict[str, Any]]]
```

Chats whose question or answer text holds *q*, case-insensitive, at most *limit* of them, newest first.
