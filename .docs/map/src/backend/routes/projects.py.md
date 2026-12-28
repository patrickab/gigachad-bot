# `src/backend/routes/projects.py`

HTTP routes for projects: list, create, rename, archive and delete them, and edit their kanban cards and chat tabs.

A project groups a user's files, kanban cards and chat tabs. The web app reads and changes them here; the routes translate requests and errors and leave the data itself to the project store.

Consumes:
- The project store of the requesting user, whose missing-item and invalid-input exceptions are mapped here to 404 and 400
- The app-wide handlers of storage errors: 409 for a taken project name, 412 for a stale revision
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
- Project list, read and create answers leave unset fields out, such as a tab without `name` or `title`
- Saving a tab answers the saved chat's revision, and 409 on a ValueError: another chat's id in the file, or a stored chat that cannot be read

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
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AddCardRequest`](#interface-AddCardRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:27-30` |
| [`CreateProjectRequest`](#interface-CreateProjectRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:23-24` |
| [`KanbanCard`](#interface-KanbanCard) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:51-57` |
| [`MoveCardRequest`](#interface-MoveCardRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:33-34` |
| [`ProjectData`](#interface-ProjectData) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:86-91` |
| [`ProjectList`](#interface-ProjectList) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:82-83` |
| [`ProjectListItem`](#interface-ProjectListItem) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:70-79` |
| [`ProjectTab`](#interface-ProjectTab) | class | ×0 | ×0 | A chat tab of the project, `name` set by the user, `title` by the chat. | `src/backend/routes/projects.py:60-67` |
| [`SaveTabRequest`](#interface-SaveTabRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:37-38` |
| [`SavedTab`](#interface-SavedTab) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:41-43` |
| [`UpdateProjectRequest`](#interface-UpdateProjectRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:46-48` |
| [`UpdatedProject`](#interface-UpdatedProject) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:94-97` |
| [`add_card`](#interface-add_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:148-150` |
| [`create_project`](#interface-create_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:116-118` |
| [`delete_card`](#interface-delete_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:165-167` |
| [`delete_project`](#interface-delete_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:138-144` |
| [`get_project`](#interface-get_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:110-112` |
| [`list_projects`](#interface-list_projects) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:103-106` |
| [`move_card`](#interface-move_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:154-161` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/projects.py:18` |
| [`save_project_tab`](#interface-save_project_tab) | function | ×0 | ×0 | Save a project's chat and its tab. | `src/backend/routes/projects.py:171-182` |
| [`update_project`](#interface-update_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:122-134` |

<a id="interface-AddCardRequest"></a>

**`AddCardRequest`** · `src/backend/routes/projects.py:27-30` · class · ×0 files · ×0 uses

```python
class AddCardRequest(BaseModel)
```

<a id="interface-CreateProjectRequest"></a>

**`CreateProjectRequest`** · `src/backend/routes/projects.py:23-24` · class · ×0 files · ×0 uses

```python
class CreateProjectRequest(BaseModel)
```

<a id="interface-KanbanCard"></a>

**`KanbanCard`** · `src/backend/routes/projects.py:51-57` · class · ×0 files · ×0 uses

```python
class KanbanCard(BaseModel)
```

<a id="interface-MoveCardRequest"></a>

**`MoveCardRequest`** · `src/backend/routes/projects.py:33-34` · class · ×0 files · ×0 uses

```python
class MoveCardRequest(BaseModel)
```

<a id="interface-ProjectData"></a>

**`ProjectData`** · `src/backend/routes/projects.py:86-91` · class · ×0 files · ×0 uses

```python
class ProjectData(BaseModel)
```

<a id="interface-ProjectList"></a>

**`ProjectList`** · `src/backend/routes/projects.py:82-83` · class · ×0 files · ×0 uses

```python
class ProjectList(BaseModel)
```

<a id="interface-ProjectListItem"></a>

**`ProjectListItem`** · `src/backend/routes/projects.py:70-79` · class · ×0 files · ×0 uses

```python
class ProjectListItem(BaseModel)
```

<a id="interface-ProjectTab"></a>

**`ProjectTab`** · `src/backend/routes/projects.py:60-67` · class · ×0 files · ×0 uses

```python
class ProjectTab(BaseModel)
```

A chat tab of the project, `name` set by the user, `title` by the chat.

<a id="interface-SaveTabRequest"></a>

**`SaveTabRequest`** · `src/backend/routes/projects.py:37-38` · class · ×0 files · ×0 uses

```python
class SaveTabRequest(ChatSnapshot)
```

<a id="interface-SavedTab"></a>

**`SavedTab`** · `src/backend/routes/projects.py:41-43` · class · ×0 files · ×0 uses

```python
class SavedTab(StatusResponse)
```

<a id="interface-UpdateProjectRequest"></a>

**`UpdateProjectRequest`** · `src/backend/routes/projects.py:46-48` · class · ×0 files · ×0 uses

```python
class UpdateProjectRequest(BaseModel)
```

<a id="interface-UpdatedProject"></a>

**`UpdatedProject`** · `src/backend/routes/projects.py:94-97` · class · ×0 files · ×0 uses

```python
class UpdatedProject(BaseModel)
```

<a id="interface-add_card"></a>

**`add_card`** · `src/backend/routes/projects.py:148-150` · function · ×0 files · ×0 uses

```python
def add_card(slug: str, req: AddCardRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-create_project"></a>

**`create_project`** · `src/backend/routes/projects.py:116-118` · function · ×0 files · ×0 uses

```python
def create_project(req: CreateProjectRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-delete_card"></a>

**`delete_card`** · `src/backend/routes/projects.py:165-167` · function · ×0 files · ×0 uses

```python
def delete_card(slug: str, card_id: str, store: ProjectStore = Depends(get_project_store)) -> dict[str, str]
```

<a id="interface-delete_project"></a>

**`delete_project`** · `src/backend/routes/projects.py:138-144` · function · ×0 files · ×0 uses

```python
async def delete_project(
    slug: str,
    store: ProjectStore = Depends(get_project_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, str]
```

<a id="interface-get_project"></a>

**`get_project`** · `src/backend/routes/projects.py:110-112` · function · ×0 files · ×0 uses

```python
def get_project(slug: str, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-list_projects"></a>

**`list_projects`** · `src/backend/routes/projects.py:103-106` · function · ×0 files · ×0 uses

```python
def list_projects(
    store: ProjectStore = Depends(get_project_store), roots: FileRoots = Depends(get_file_roots)
) -> dict[str, Any]
```

<a id="interface-move_card"></a>

**`move_card`** · `src/backend/routes/projects.py:154-161` · function · ×0 files · ×0 uses

```python
def move_card(
    slug: str,
    card_id: str,
    req: MoveCardRequest,
    store: ProjectStore = Depends(get_project_store),
) -> dict[str, Any]
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/projects.py:18` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-save_project_tab"></a>

**`save_project_tab`** · `src/backend/routes/projects.py:171-182` · function · ×0 files · ×0 uses

```python
def save_project_tab(
    slug: str,
    filename: str,
    data: SaveTabRequest,
    store: ProjectStore = Depends(get_project_store),
) -> dict[str, str]
```

Save a project's chat and its tab.

409 when the file holds another chat or the stored chat cannot be read, 412 when it no longer has the expected revision.

<a id="interface-update_project"></a>

**`update_project`** · `src/backend/routes/projects.py:122-134` · function · ×0 files · ×0 uses

```python
def update_project(
    slug: str,
    req: UpdateProjectRequest,
    store: ProjectStore = Depends(get_project_store),
    identity: RequestIdentity = Depends(get_request_identity),
) -> dict[str, Any]
```
