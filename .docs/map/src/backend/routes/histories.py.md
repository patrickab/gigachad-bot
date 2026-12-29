# `src/backend/routes/histories.py`

HTTP API for a user's saved chats: list, search, load, save, move, branch, merge and delete.

Consumes:
- Chat store: owns the shape of stored chats and their branches.
- Chat cleanup: purges uploads and sandbox state of deleted chats.

Provides:
- Loaded and saved chats carry a revision; a save that names the one it expects answers 412 when the stored chat has another or is gone, a save without one overwrites.
- 409 answers a save under another chat's id, and a save over a stored chat that cannot be read.
- Search over question and answer text, newest first.
- Merging a branch into its parent deletes the branch, or answers 409 when the parent diverged.
- The branch overview says which branches' parents diverged, so a client need not offer a merge that would be refused.
- A move answers the new path of every moved chat, descendants included, by its old one.

Invariants:
- Literal paths such as `/search`, `/all` and `/branch-meta` stay registered before the catch-all filename route, which would capture them.

Facts:
- The frontend's chat types in `lib/domain/histories.ts` are derived from these response models through the generated OpenAPI client, so a model change needs that client regenerated.
- A chat whose body cannot be read appears in the branch overview with an empty entry.
- Cascade deletion also removes every descendant branch.
- The 412 of a stale revision comes from the app-wide handler of storage conflicts, not from this file.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/assistant/chat_cleanup.py`](../../lib/assistant/chat_cleanup.py.md)
- [`src/lib/content/chat_store.py`](../../lib/content/chat_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BranchChild`](#interface-BranchChild) | class | ×0 | ×0 | A branch as its parent chat stores it. | `src/backend/routes/histories.py:35-41` |
| [`BranchMeta`](#interface-BranchMeta) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:44-52` |
| [`BranchRequest`](#interface-BranchRequest) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:22-24` |
| [`CascadeDeleted`](#interface-CascadeDeleted) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:106-107` |
| [`ChatHistoriesResponse`](#interface-ChatHistoriesResponse) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:31-32` |
| [`ChatHistory`](#interface-ChatHistory) | class | ×0 | ×0 | A stored chat with the revision it was read at. | `src/backend/routes/histories.py:87-98` |
| [`ChatListing`](#interface-ChatListing) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:61-65` |
| [`ChatListingsResponse`](#interface-ChatListingsResponse) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:68-69` |
| [`ChatSearchHit`](#interface-ChatSearchHit) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:79-80` |
| [`ChatSearchMatch`](#interface-ChatSearchMatch) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:72-76` |
| [`ChatSearchResponse`](#interface-ChatSearchResponse) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:83-84` |
| [`CreatedBranch`](#interface-CreatedBranch) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:116-118` |
| [`MergeRequest`](#interface-MergeRequest) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:27-28` |
| [`MoveRequest`](#interface-MoveRequest) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:17-19` |
| [`MovedChat`](#interface-MovedChat) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:110-113` |
| [`SavedChat`](#interface-SavedChat) | class | ×0 | ×0 |  | `src/backend/routes/histories.py:101-103` |
| [`UnreadableChatMeta`](#interface-UnreadableChatMeta) | class | ×0 | ×0 | The empty branch meta of a chat whose body cannot be read. | `src/backend/routes/histories.py:55-58` |
| [`cascade_delete`](#interface-cascade_delete) | function | ×0 | ×0 | Delete a chat and all its descendant branches, with the uploads and files only they use. | `src/backend/routes/histories.py:171-178` |
| [`create_branch`](#interface-create_branch) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:198-200` |
| [`delete_chat_history`](#interface-delete_chat_history) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:182-188` |
| [`get_branch_meta`](#interface-get_branch_meta) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:128-129` |
| [`list_all_chats`](#interface-list_all_chats) | function | ×0 | ×0 | Every chat of the login, project chats included, newest first. | `src/backend/routes/histories.py:133-135` |
| [`list_chat_histories`](#interface-list_chat_histories) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:123-124` |
| [`load_chat_history`](#interface-load_chat_history) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:149-153` |
| [`merge_branch`](#interface-merge_branch) | function | ×0 | ×0 | Merge a branch back into its parent and delete it, 409 when the parent went on after the branch point. | `src/backend/routes/histories.py:204-211` |
| [`move_history`](#interface-move_history) | function | ×0 | ×0 |  | `src/backend/routes/histories.py:192-194` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/histories.py:14` |
| [`save_chat_history`](#interface-save_chat_history) | function | ×0 | ×0 | Save a chat. | `src/backend/routes/histories.py:157-167` |
| [`search_chats`](#interface-search_chats) | function | ×0 | ×0 | The chats whose question or answer text holds *q*, case-insensitive, newest first. | `src/backend/routes/histories.py:139-145` |

<a id="interface-BranchChild"></a>

**`BranchChild`** · `src/backend/routes/histories.py:35-41` · class · ×0 files · ×0 uses

```python
class BranchChild(BaseModel)
```

A branch as its parent chat stores it.

<a id="interface-BranchMeta"></a>

**`BranchMeta`** · `src/backend/routes/histories.py:44-52` · class · ×0 files · ×0 uses

```python
class BranchMeta(BaseModel)
```

<a id="interface-BranchRequest"></a>

**`BranchRequest`** · `src/backend/routes/histories.py:22-24` · class · ×0 files · ×0 uses

```python
class BranchRequest(BaseModel)
```

<a id="interface-CascadeDeleted"></a>

**`CascadeDeleted`** · `src/backend/routes/histories.py:106-107` · class · ×0 files · ×0 uses

```python
class CascadeDeleted(BaseModel)
```

<a id="interface-ChatHistoriesResponse"></a>

**`ChatHistoriesResponse`** · `src/backend/routes/histories.py:31-32` · class · ×0 files · ×0 uses

```python
class ChatHistoriesResponse(BaseModel)
```

<a id="interface-ChatHistory"></a>

**`ChatHistory`** · `src/backend/routes/histories.py:87-98` · class · ×0 files · ×0 uses

```python
class ChatHistory(BaseModel)
```

A stored chat with the revision it was read at.

<a id="interface-ChatListing"></a>

**`ChatListing`** · `src/backend/routes/histories.py:61-65` · class · ×0 files · ×0 uses

```python
class ChatListing(BaseModel)
```

<a id="interface-ChatListingsResponse"></a>

**`ChatListingsResponse`** · `src/backend/routes/histories.py:68-69` · class · ×0 files · ×0 uses

```python
class ChatListingsResponse(BaseModel)
```

<a id="interface-ChatSearchHit"></a>

**`ChatSearchHit`** · `src/backend/routes/histories.py:79-80` · class · ×0 files · ×0 uses

```python
class ChatSearchHit(ChatListing)
```

<a id="interface-ChatSearchMatch"></a>

**`ChatSearchMatch`** · `src/backend/routes/histories.py:72-76` · class · ×0 files · ×0 uses

```python
class ChatSearchMatch(BaseModel)
```

<a id="interface-ChatSearchResponse"></a>

**`ChatSearchResponse`** · `src/backend/routes/histories.py:83-84` · class · ×0 files · ×0 uses

```python
class ChatSearchResponse(BaseModel)
```

<a id="interface-CreatedBranch"></a>

**`CreatedBranch`** · `src/backend/routes/histories.py:116-118` · class · ×0 files · ×0 uses

```python
class CreatedBranch(BaseModel)
```

<a id="interface-MergeRequest"></a>

**`MergeRequest`** · `src/backend/routes/histories.py:27-28` · class · ×0 files · ×0 uses

```python
class MergeRequest(BaseModel)
```

<a id="interface-MoveRequest"></a>

**`MoveRequest`** · `src/backend/routes/histories.py:17-19` · class · ×0 files · ×0 uses

```python
class MoveRequest(BaseModel)
```

<a id="interface-MovedChat"></a>

**`MovedChat`** · `src/backend/routes/histories.py:110-113` · class · ×0 files · ×0 uses

```python
class MovedChat(BaseModel)
```

<a id="interface-SavedChat"></a>

**`SavedChat`** · `src/backend/routes/histories.py:101-103` · class · ×0 files · ×0 uses

```python
class SavedChat(BaseModel)
```

<a id="interface-UnreadableChatMeta"></a>

**`UnreadableChatMeta`** · `src/backend/routes/histories.py:55-58` · class · ×0 files · ×0 uses

```python
class UnreadableChatMeta(BaseModel)
```

The empty branch meta of a chat whose body cannot be read.

<a id="interface-cascade_delete"></a>

**`cascade_delete`** · `src/backend/routes/histories.py:171-178` · function · ×0 files · ×0 uses

```python
async def cascade_delete(
    filename: str,
    store: ChatStore = Depends(get_chat_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, list[str]]
```

Delete a chat and all its descendant branches, with the uploads and files only they use.

<a id="interface-create_branch"></a>

**`create_branch`** · `src/backend/routes/histories.py:198-200` · function · ×0 files · ×0 uses

```python
def create_branch(req: BranchRequest, store: ChatStore = Depends(get_chat_store)) -> dict[str, Any]
```

<a id="interface-delete_chat_history"></a>

**`delete_chat_history`** · `src/backend/routes/histories.py:182-188` · function · ×0 files · ×0 uses

```python
async def delete_chat_history(
    filename: str,
    store: ChatStore = Depends(get_chat_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> None
```

<a id="interface-get_branch_meta"></a>

**`get_branch_meta`** · `src/backend/routes/histories.py:128-129` · function · ×0 files · ×0 uses

```python
def get_branch_meta(store: ChatStore = Depends(get_chat_store)) -> dict[str, dict[str, Any]]
```

<a id="interface-list_all_chats"></a>

**`list_all_chats`** · `src/backend/routes/histories.py:133-135` · function · ×0 files · ×0 uses

```python
def list_all_chats(store: ChatStore = Depends(get_chat_store)) -> dict[str, list[dict[str, Any]]]
```

Every chat of the login, project chats included, newest first.

<a id="interface-list_chat_histories"></a>

**`list_chat_histories`** · `src/backend/routes/histories.py:123-124` · function · ×0 files · ×0 uses

```python
def list_chat_histories(store: ChatStore = Depends(get_chat_store)) -> dict[str, list[str]]
```

<a id="interface-load_chat_history"></a>

**`load_chat_history`** · `src/backend/routes/histories.py:149-153` · function · ×0 files · ×0 uses

```python
def load_chat_history(filename: str, store: ChatStore = Depends(get_chat_store)) -> dict[str, Any]
```

<a id="interface-merge_branch"></a>

**`merge_branch`** · `src/backend/routes/histories.py:204-211` · function · ×0 files · ×0 uses

```python
async def merge_branch(
    req: MergeRequest,
    store: ChatStore = Depends(get_chat_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> None
```

Merge a branch back into its parent and delete it, 409 when the parent went on after the branch point.

<a id="interface-move_history"></a>

**`move_history`** · `src/backend/routes/histories.py:192-194` · function · ×0 files · ×0 uses

```python
def move_history(req: MoveRequest, store: ChatStore = Depends(get_chat_store)) -> dict[str, Any]
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/histories.py:14` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-save_chat_history"></a>

**`save_chat_history`** · `src/backend/routes/histories.py:157-167` · function · ×0 files · ×0 uses

```python
def save_chat_history(
    filename: str,
    data: ChatSnapshot | None = None,
    store: ChatStore = Depends(get_chat_store),
) -> dict[str, str]
```

Save a chat.

409 when the file holds another chat or the stored chat cannot be read, 412 when it no longer has the expected revision.

<a id="interface-search_chats"></a>

**`search_chats`** · `src/backend/routes/histories.py:139-145` · function · ×0 files · ×0 uses

```python
def search_chats(
    q: str = Query("", max_length=200), limit: int = Query(20, ge=1, le=100), store: ChatStore = Depends(get_chat_store)
) -> dict[str, list[dict[str, Any]]]
```

The chats whose question or answer text holds *q*, case-insensitive, newest first.
