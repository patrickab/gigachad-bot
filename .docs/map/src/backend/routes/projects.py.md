# `src/backend/routes/projects.py`

HTTP routes for projects: list, create, rename, archive and delete them, and edit their kanban cards and chat tabs.

A project groups a user's files, kanban cards and chat tabs. The web app reads and changes them here; the routes translate requests and errors and leave the data itself to the project store.

Consumes:
- The project store of the requesting user, whose exceptions are mapped here to 404, 400 and 409, and a stale-revision conflict while saving a tab to 412; in the card routes the app itself answers that conflict with 412
- Chat cleanup, which wraps a project deletion and receives what the deletion released
- The host's plugins folder, one per host and named by project slug

Provides:
- Typed answers for the OpenAPI schema, from which the frontend's `lib/domain/projects.ts` derives its types
- The host's plugin folder follows a project whose rename changed its slug, unless the new slug already has one

Invariants:
- Store calls block on Postgres: a handler stays sync or moves the call to a thread, else it stalls every request and SSE stream
- A rename moves the plugins folder only for a login with host access, and only when no project of any user still has the old slug

Facts:
- Card and tab models allow extra keys, so unknown stored keys still reach the client; a stricter model would drop them
- Project list, read and create answers leave unset fields out: a tab without `name` or `title`, a new project without `linked_root`
- Saving a tab answers the saved chat's revision, and 409 on a ValueError such as another chat's id in the file; creating or updating a project 400; the other routes do not map it

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/chat_cleanup.py`](../../lib/chat_cleanup.py.md)
- [`src/lib/data_store.py`](../../lib/data_store.py.md)
- [`src/lib/plugins.py`](../../lib/plugins.py.md)
- [`src/lib/postgres_pool.py`](../../lib/postgres_pool.py.md)
- [`src/lib/project_store.py`](../../lib/project_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AddCardRequest`](#interface-AddCardRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:32-35` |
| [`CreateProjectRequest`](#interface-CreateProjectRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:28-29` |
| [`KanbanCard`](#interface-KanbanCard) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:56-62` |
| [`MoveCardRequest`](#interface-MoveCardRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:38-39` |
| [`ProjectData`](#interface-ProjectData) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:89-95` |
| [`ProjectList`](#interface-ProjectList) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:85-86` |
| [`ProjectListItem`](#interface-ProjectListItem) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:75-82` |
| [`ProjectTab`](#interface-ProjectTab) | class | ×0 | ×0 | A chat tab of the project, `name` set by the user, `title` by the chat. | `src/backend/routes/projects.py:65-72` |
| [`SaveTabRequest`](#interface-SaveTabRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:42-43` |
| [`SavedTab`](#interface-SavedTab) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:46-48` |
| [`UpdateProjectRequest`](#interface-UpdateProjectRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:51-53` |
| [`UpdatedProject`](#interface-UpdatedProject) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:98-101` |
| [`add_card`](#interface-add_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:151-153` |
| [`create_project`](#interface-create_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:119-121` |
| [`delete_card`](#interface-delete_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:168-170` |
| [`delete_project`](#interface-delete_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:141-147` |
| [`get_project`](#interface-get_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:113-115` |
| [`list_projects`](#interface-list_projects) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:108-109` |
| [`move_card`](#interface-move_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:157-164` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/projects.py:23` |
| [`save_project_tab`](#interface-save_project_tab) | function | ×0 | ×0 | Save a project's chat and its tab: 409 when the file holds another chat, 412 when it no longer has the expected… | `src/backend/routes/projects.py:174-182` |
| [`update_project`](#interface-update_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:125-137` |

<a id="interface-AddCardRequest"></a>

**`AddCardRequest`** · `src/backend/routes/projects.py:32-35` · class · ×0 files · ×0 uses

```python
class AddCardRequest(BaseModel)
```

<a id="interface-CreateProjectRequest"></a>

**`CreateProjectRequest`** · `src/backend/routes/projects.py:28-29` · class · ×0 files · ×0 uses

```python
class CreateProjectRequest(BaseModel)
```

<a id="interface-KanbanCard"></a>

**`KanbanCard`** · `src/backend/routes/projects.py:56-62` · class · ×0 files · ×0 uses

```python
class KanbanCard(BaseModel)
```

<a id="interface-MoveCardRequest"></a>

**`MoveCardRequest`** · `src/backend/routes/projects.py:38-39` · class · ×0 files · ×0 uses

```python
class MoveCardRequest(BaseModel)
```

<a id="interface-ProjectData"></a>

**`ProjectData`** · `src/backend/routes/projects.py:89-95` · class · ×0 files · ×0 uses

```python
class ProjectData(BaseModel)
```

<a id="interface-ProjectList"></a>

**`ProjectList`** · `src/backend/routes/projects.py:85-86` · class · ×0 files · ×0 uses

```python
class ProjectList(BaseModel)
```

<a id="interface-ProjectListItem"></a>

**`ProjectListItem`** · `src/backend/routes/projects.py:75-82` · class · ×0 files · ×0 uses

```python
class ProjectListItem(BaseModel)
```

<a id="interface-ProjectTab"></a>

**`ProjectTab`** · `src/backend/routes/projects.py:65-72` · class · ×0 files · ×0 uses

```python
class ProjectTab(BaseModel)
```

A chat tab of the project, `name` set by the user, `title` by the chat.

<a id="interface-SaveTabRequest"></a>

**`SaveTabRequest`** · `src/backend/routes/projects.py:42-43` · class · ×0 files · ×0 uses

```python
class SaveTabRequest(ChatSnapshot)
```

<a id="interface-SavedTab"></a>

**`SavedTab`** · `src/backend/routes/projects.py:46-48` · class · ×0 files · ×0 uses

```python
class SavedTab(StatusResponse)
```

<a id="interface-UpdateProjectRequest"></a>

**`UpdateProjectRequest`** · `src/backend/routes/projects.py:51-53` · class · ×0 files · ×0 uses

```python
class UpdateProjectRequest(BaseModel)
```

<a id="interface-UpdatedProject"></a>

**`UpdatedProject`** · `src/backend/routes/projects.py:98-101` · class · ×0 files · ×0 uses

```python
class UpdatedProject(BaseModel)
```

<a id="interface-add_card"></a>

**`add_card`** · `src/backend/routes/projects.py:151-153` · function · ×0 files · ×0 uses

```python
def add_card(slug: str, req: AddCardRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-create_project"></a>

**`create_project`** · `src/backend/routes/projects.py:119-121` · function · ×0 files · ×0 uses

```python
def create_project(req: CreateProjectRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-delete_card"></a>

**`delete_card`** · `src/backend/routes/projects.py:168-170` · function · ×0 files · ×0 uses

```python
def delete_card(slug: str, card_id: str, store: ProjectStore = Depends(get_project_store)) -> dict[str, str]
```

<a id="interface-delete_project"></a>

**`delete_project`** · `src/backend/routes/projects.py:141-147` · function · ×0 files · ×0 uses

```python
async def delete_project(
    slug: str,
    store: ProjectStore = Depends(get_project_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, str]
```

<a id="interface-get_project"></a>

**`get_project`** · `src/backend/routes/projects.py:113-115` · function · ×0 files · ×0 uses

```python
def get_project(slug: str, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-list_projects"></a>

**`list_projects`** · `src/backend/routes/projects.py:108-109` · function · ×0 files · ×0 uses

```python
def list_projects(store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-move_card"></a>

**`move_card`** · `src/backend/routes/projects.py:157-164` · function · ×0 files · ×0 uses

```python
def move_card(
    slug: str,
    card_id: str,
    req: MoveCardRequest,
    store: ProjectStore = Depends(get_project_store),
) -> dict[str, Any]
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/projects.py:23` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-save_project_tab"></a>

**`save_project_tab`** · `src/backend/routes/projects.py:174-182` · function · ×0 files · ×0 uses

```python
def save_project_tab(
    slug: str,
    filename: str,
    data: SaveTabRequest,
    store: ProjectStore = Depends(get_project_store),
) -> dict[str, str]
```

Save a project's chat and its tab: 409 when the file holds another chat, 412 when it no longer has the expected revision.

<a id="interface-update_project"></a>

**`update_project`** · `src/backend/routes/projects.py:125-137` · function · ×0 files · ×0 uses

```python
def update_project(
    slug: str,
    req: UpdateProjectRequest,
    store: ProjectStore = Depends(get_project_store),
    identity: RequestIdentity = Depends(get_request_identity),
) -> dict[str, Any]
```
