# `src/backend/routes/projects.py`

HTTP routes for projects: list, create, rename, archive and delete them, and edit their kanban cards and chat tabs.

A project groups a user's files, kanban cards and chat tabs. The web app reads and changes them here; the routes translate requests and errors and leave the data itself to the project store.

Consumes:
- The project store of the requesting user, whose exceptions are mapped here to 404, 400 and 409, and a stale-revision conflict while saving a tab to 412; in the card routes the app itself answers that conflict with 412
- The caller's mounted folders, for the project list only
- Chat cleanup, which wraps a project deletion and receives what the deletion released
- The host's plugins folder, one per host and named by project slug

Provides:
- Typed answers for the OpenAPI schema, from which the frontend's `lib/domain/projects.ts` derives its types
- The project list names each project's folder on disk in `folder`, always present and null without one; `linked_root` stays what the user linked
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
- [`src/lib/assistant/chat_cleanup.py`](../../lib/assistant/chat_cleanup.py.md)
- [`src/lib/content/project_store.py`](../../lib/content/project_store.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_programs/plugins.py`](../../lib/host_programs/plugins.py.md)
- [`src/lib/storage/data_store.py`](../../lib/storage/data_store.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AddCardRequest`](#interface-AddCardRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:33-36` |
| [`CreateProjectRequest`](#interface-CreateProjectRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:29-30` |
| [`KanbanCard`](#interface-KanbanCard) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:57-63` |
| [`MoveCardRequest`](#interface-MoveCardRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:39-40` |
| [`ProjectData`](#interface-ProjectData) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:92-98` |
| [`ProjectList`](#interface-ProjectList) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:88-89` |
| [`ProjectListItem`](#interface-ProjectListItem) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:76-85` |
| [`ProjectTab`](#interface-ProjectTab) | class | ×0 | ×0 | A chat tab of the project, `name` set by the user, `title` by the chat. | `src/backend/routes/projects.py:66-73` |
| [`SaveTabRequest`](#interface-SaveTabRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:43-44` |
| [`SavedTab`](#interface-SavedTab) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:47-49` |
| [`UpdateProjectRequest`](#interface-UpdateProjectRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:52-54` |
| [`UpdatedProject`](#interface-UpdatedProject) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:101-104` |
| [`add_card`](#interface-add_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:156-158` |
| [`create_project`](#interface-create_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:124-126` |
| [`delete_card`](#interface-delete_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:173-175` |
| [`delete_project`](#interface-delete_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:146-152` |
| [`get_project`](#interface-get_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:118-120` |
| [`list_projects`](#interface-list_projects) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:111-114` |
| [`move_card`](#interface-move_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:162-169` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/projects.py:24` |
| [`save_project_tab`](#interface-save_project_tab) | function | ×0 | ×0 | Save a project's chat and its tab: 409 when the file holds another chat, 412 when it no longer has the expected… | `src/backend/routes/projects.py:179-187` |
| [`update_project`](#interface-update_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:130-142` |

<a id="interface-AddCardRequest"></a>

**`AddCardRequest`** · `src/backend/routes/projects.py:33-36` · class · ×0 files · ×0 uses

```python
class AddCardRequest(BaseModel)
```

<a id="interface-CreateProjectRequest"></a>

**`CreateProjectRequest`** · `src/backend/routes/projects.py:29-30` · class · ×0 files · ×0 uses

```python
class CreateProjectRequest(BaseModel)
```

<a id="interface-KanbanCard"></a>

**`KanbanCard`** · `src/backend/routes/projects.py:57-63` · class · ×0 files · ×0 uses

```python
class KanbanCard(BaseModel)
```

<a id="interface-MoveCardRequest"></a>

**`MoveCardRequest`** · `src/backend/routes/projects.py:39-40` · class · ×0 files · ×0 uses

```python
class MoveCardRequest(BaseModel)
```

<a id="interface-ProjectData"></a>

**`ProjectData`** · `src/backend/routes/projects.py:92-98` · class · ×0 files · ×0 uses

```python
class ProjectData(BaseModel)
```

<a id="interface-ProjectList"></a>

**`ProjectList`** · `src/backend/routes/projects.py:88-89` · class · ×0 files · ×0 uses

```python
class ProjectList(BaseModel)
```

<a id="interface-ProjectListItem"></a>

**`ProjectListItem`** · `src/backend/routes/projects.py:76-85` · class · ×0 files · ×0 uses

```python
class ProjectListItem(BaseModel)
```

<a id="interface-ProjectTab"></a>

**`ProjectTab`** · `src/backend/routes/projects.py:66-73` · class · ×0 files · ×0 uses

```python
class ProjectTab(BaseModel)
```

A chat tab of the project, `name` set by the user, `title` by the chat.

<a id="interface-SaveTabRequest"></a>

**`SaveTabRequest`** · `src/backend/routes/projects.py:43-44` · class · ×0 files · ×0 uses

```python
class SaveTabRequest(ChatSnapshot)
```

<a id="interface-SavedTab"></a>

**`SavedTab`** · `src/backend/routes/projects.py:47-49` · class · ×0 files · ×0 uses

```python
class SavedTab(StatusResponse)
```

<a id="interface-UpdateProjectRequest"></a>

**`UpdateProjectRequest`** · `src/backend/routes/projects.py:52-54` · class · ×0 files · ×0 uses

```python
class UpdateProjectRequest(BaseModel)
```

<a id="interface-UpdatedProject"></a>

**`UpdatedProject`** · `src/backend/routes/projects.py:101-104` · class · ×0 files · ×0 uses

```python
class UpdatedProject(BaseModel)
```

<a id="interface-add_card"></a>

**`add_card`** · `src/backend/routes/projects.py:156-158` · function · ×0 files · ×0 uses

```python
def add_card(slug: str, req: AddCardRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-create_project"></a>

**`create_project`** · `src/backend/routes/projects.py:124-126` · function · ×0 files · ×0 uses

```python
def create_project(req: CreateProjectRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-delete_card"></a>

**`delete_card`** · `src/backend/routes/projects.py:173-175` · function · ×0 files · ×0 uses

```python
def delete_card(slug: str, card_id: str, store: ProjectStore = Depends(get_project_store)) -> dict[str, str]
```

<a id="interface-delete_project"></a>

**`delete_project`** · `src/backend/routes/projects.py:146-152` · function · ×0 files · ×0 uses

```python
async def delete_project(
    slug: str,
    store: ProjectStore = Depends(get_project_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, str]
```

<a id="interface-get_project"></a>

**`get_project`** · `src/backend/routes/projects.py:118-120` · function · ×0 files · ×0 uses

```python
def get_project(slug: str, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-list_projects"></a>

**`list_projects`** · `src/backend/routes/projects.py:111-114` · function · ×0 files · ×0 uses

```python
def list_projects(
    store: ProjectStore = Depends(get_project_store), roots: FileRoots = Depends(get_file_roots)
) -> dict[str, Any]
```

<a id="interface-move_card"></a>

**`move_card`** · `src/backend/routes/projects.py:162-169` · function · ×0 files · ×0 uses

```python
def move_card(
    slug: str,
    card_id: str,
    req: MoveCardRequest,
    store: ProjectStore = Depends(get_project_store),
) -> dict[str, Any]
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/projects.py:24` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-save_project_tab"></a>

**`save_project_tab`** · `src/backend/routes/projects.py:179-187` · function · ×0 files · ×0 uses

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

**`update_project`** · `src/backend/routes/projects.py:130-142` · function · ×0 files · ×0 uses

```python
def update_project(
    slug: str,
    req: UpdateProjectRequest,
    store: ProjectStore = Depends(get_project_store),
    identity: RequestIdentity = Depends(get_request_identity),
) -> dict[str, Any]
```
