# `src/backend/routes/projects.py`

Project routes: catalog by slug, kanban cards, chat tabs, rename, archive, delete.

Projects are addressed by slug; the only folder association is the optional linked_root field. No route reads or sets a project's role, model or agent settings.

Consumes:
- lib.project_store.ProjectStore
- lib.chat_cleanup

Provides:
- /api/projects*

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/histories.py`](histories.py.md)
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/chat_cleanup.py`](../../lib/chat_cleanup.py.md)
- [`src/lib/data_store.py`](../../lib/data_store.py.md)
- [`src/lib/learnharness.py`](../../lib/learnharness.py.md)
- [`src/lib/project_store.py`](../../lib/project_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AddCardRequest`](#interface-AddCardRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:32-35` |
| [`CreateProjectRequest`](#interface-CreateProjectRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:28-29` |
| [`KanbanCard`](#interface-KanbanCard) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:51-57` |
| [`MoveCardRequest`](#interface-MoveCardRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:38-39` |
| [`ProjectData`](#interface-ProjectData) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:84-90` |
| [`ProjectList`](#interface-ProjectList) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:80-81` |
| [`ProjectListItem`](#interface-ProjectListItem) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:70-77` |
| [`ProjectTab`](#interface-ProjectTab) | class | ×0 | ×0 | A chat tab of the project, `name` set by the user, `title` by the chat. | `src/backend/routes/projects.py:60-67` |
| [`SaveTabRequest`](#interface-SaveTabRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:42-43` |
| [`UpdateProjectRequest`](#interface-UpdateProjectRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:46-48` |
| [`UpdatedProject`](#interface-UpdatedProject) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:93-96` |
| [`add_card`](#interface-add_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:145-147` |
| [`create_project`](#interface-create_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:114-116` |
| [`delete_card`](#interface-delete_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:162-164` |
| [`delete_project`](#interface-delete_project) | function | ×0 | ×0 | Delete the project's learn sessions (their Knowledge stays), then the project. A refused session delete keeps the… | `src/backend/routes/projects.py:126-141` |
| [`get_project`](#interface-get_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:108-110` |
| [`list_projects`](#interface-list_projects) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:103-104` |
| [`move_card`](#interface-move_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:151-158` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/projects.py:23` |
| [`save_project_tab`](#interface-save_project_tab) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:168-175` |
| [`update_project`](#interface-update_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:120-122` |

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

**`KanbanCard`** · `src/backend/routes/projects.py:51-57` · class · ×0 files · ×0 uses

```python
class KanbanCard(BaseModel)
```

<a id="interface-MoveCardRequest"></a>

**`MoveCardRequest`** · `src/backend/routes/projects.py:38-39` · class · ×0 files · ×0 uses

```python
class MoveCardRequest(BaseModel)
```

<a id="interface-ProjectData"></a>

**`ProjectData`** · `src/backend/routes/projects.py:84-90` · class · ×0 files · ×0 uses

```python
class ProjectData(BaseModel)
```

<a id="interface-ProjectList"></a>

**`ProjectList`** · `src/backend/routes/projects.py:80-81` · class · ×0 files · ×0 uses

```python
class ProjectList(BaseModel)
```

<a id="interface-ProjectListItem"></a>

**`ProjectListItem`** · `src/backend/routes/projects.py:70-77` · class · ×0 files · ×0 uses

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

**`SaveTabRequest`** · `src/backend/routes/projects.py:42-43` · class · ×0 files · ×0 uses

```python
class SaveTabRequest(ChatSnapshot)
```

<a id="interface-UpdateProjectRequest"></a>

**`UpdateProjectRequest`** · `src/backend/routes/projects.py:46-48` · class · ×0 files · ×0 uses

```python
class UpdateProjectRequest(BaseModel)
```

<a id="interface-UpdatedProject"></a>

**`UpdatedProject`** · `src/backend/routes/projects.py:93-96` · class · ×0 files · ×0 uses

```python
class UpdatedProject(BaseModel)
```

<a id="interface-add_card"></a>

**`add_card`** · `src/backend/routes/projects.py:145-147` · function · ×0 files · ×0 uses

```python
def add_card(slug: str, req: AddCardRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-create_project"></a>

**`create_project`** · `src/backend/routes/projects.py:114-116` · function · ×0 files · ×0 uses

```python
def create_project(req: CreateProjectRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-delete_card"></a>

**`delete_card`** · `src/backend/routes/projects.py:162-164` · function · ×0 files · ×0 uses

```python
def delete_card(slug: str, card_id: str, store: ProjectStore = Depends(get_project_store)) -> dict[str, str]
```

<a id="interface-delete_project"></a>

**`delete_project`** · `src/backend/routes/projects.py:126-141` · function · ×0 files · ×0 uses

```python
async def delete_project(
    slug: str,
    store: ProjectStore = Depends(get_project_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, str]
```

Delete the project's learn sessions (their Knowledge stays), then the project. A refused session delete keeps the project.

Each deleted session leaves the mapping at once, so a refusal midway leaves exactly the sessions that still exist.
The mapping is read again until it is empty: a session assigned meanwhile (the tool, the frame) is deleted too.

<a id="interface-get_project"></a>

**`get_project`** · `src/backend/routes/projects.py:108-110` · function · ×0 files · ×0 uses

```python
def get_project(slug: str, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-list_projects"></a>

**`list_projects`** · `src/backend/routes/projects.py:103-104` · function · ×0 files · ×0 uses

```python
def list_projects(store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-move_card"></a>

**`move_card`** · `src/backend/routes/projects.py:151-158` · function · ×0 files · ×0 uses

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

**`save_project_tab`** · `src/backend/routes/projects.py:168-175` · function · ×0 files · ×0 uses

```python
def save_project_tab(
    slug: str,
    filename: str,
    data: SaveTabRequest,
    store: ProjectStore = Depends(get_project_store),
) -> dict[str, str]
```

<a id="interface-update_project"></a>

**`update_project`** · `src/backend/routes/projects.py:120-122` · function · ×0 files · ×0 uses

```python
def update_project(slug: str, req: UpdateProjectRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```
