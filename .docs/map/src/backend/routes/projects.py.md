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
- [`src/backend/routes/schemas.py`](schemas.py.md)
- [`src/lib/chat_cleanup.py`](../../lib/chat_cleanup.py.md)
- [`src/lib/data_store.py`](../../lib/data_store.py.md)
- [`src/lib/project_store.py`](../../lib/project_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AddCardRequest`](#interface-AddCardRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:29-32` |
| [`CreateProjectRequest`](#interface-CreateProjectRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:25-26` |
| [`KanbanCard`](#interface-KanbanCard) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:48-54` |
| [`MoveCardRequest`](#interface-MoveCardRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:35-36` |
| [`ProjectData`](#interface-ProjectData) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:81-87` |
| [`ProjectList`](#interface-ProjectList) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:77-78` |
| [`ProjectListItem`](#interface-ProjectListItem) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:67-74` |
| [`ProjectTab`](#interface-ProjectTab) | class | ×0 | ×0 | A chat tab of the project, `name` set by the user, `title` by the chat. | `src/backend/routes/projects.py:57-64` |
| [`SaveTabRequest`](#interface-SaveTabRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:39-40` |
| [`UpdateProjectRequest`](#interface-UpdateProjectRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:43-45` |
| [`UpdatedProject`](#interface-UpdatedProject) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:90-93` |
| [`add_card`](#interface-add_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:133-135` |
| [`create_project`](#interface-create_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:111-113` |
| [`delete_card`](#interface-delete_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:150-152` |
| [`delete_project`](#interface-delete_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:123-129` |
| [`get_project`](#interface-get_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:105-107` |
| [`list_projects`](#interface-list_projects) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:100-101` |
| [`move_card`](#interface-move_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:139-146` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/projects.py:20` |
| [`save_project_tab`](#interface-save_project_tab) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:156-163` |
| [`update_project`](#interface-update_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:117-119` |

<a id="interface-AddCardRequest"></a>

**`AddCardRequest`** · `src/backend/routes/projects.py:29-32` · class · ×0 files · ×0 uses

```python
class AddCardRequest(BaseModel)
```

<a id="interface-CreateProjectRequest"></a>

**`CreateProjectRequest`** · `src/backend/routes/projects.py:25-26` · class · ×0 files · ×0 uses

```python
class CreateProjectRequest(BaseModel)
```

<a id="interface-KanbanCard"></a>

**`KanbanCard`** · `src/backend/routes/projects.py:48-54` · class · ×0 files · ×0 uses

```python
class KanbanCard(BaseModel)
```

<a id="interface-MoveCardRequest"></a>

**`MoveCardRequest`** · `src/backend/routes/projects.py:35-36` · class · ×0 files · ×0 uses

```python
class MoveCardRequest(BaseModel)
```

<a id="interface-ProjectData"></a>

**`ProjectData`** · `src/backend/routes/projects.py:81-87` · class · ×0 files · ×0 uses

```python
class ProjectData(BaseModel)
```

<a id="interface-ProjectList"></a>

**`ProjectList`** · `src/backend/routes/projects.py:77-78` · class · ×0 files · ×0 uses

```python
class ProjectList(BaseModel)
```

<a id="interface-ProjectListItem"></a>

**`ProjectListItem`** · `src/backend/routes/projects.py:67-74` · class · ×0 files · ×0 uses

```python
class ProjectListItem(BaseModel)
```

<a id="interface-ProjectTab"></a>

**`ProjectTab`** · `src/backend/routes/projects.py:57-64` · class · ×0 files · ×0 uses

```python
class ProjectTab(BaseModel)
```

A chat tab of the project, `name` set by the user, `title` by the chat.

<a id="interface-SaveTabRequest"></a>

**`SaveTabRequest`** · `src/backend/routes/projects.py:39-40` · class · ×0 files · ×0 uses

```python
class SaveTabRequest(ChatSnapshot)
```

<a id="interface-UpdateProjectRequest"></a>

**`UpdateProjectRequest`** · `src/backend/routes/projects.py:43-45` · class · ×0 files · ×0 uses

```python
class UpdateProjectRequest(BaseModel)
```

<a id="interface-UpdatedProject"></a>

**`UpdatedProject`** · `src/backend/routes/projects.py:90-93` · class · ×0 files · ×0 uses

```python
class UpdatedProject(BaseModel)
```

<a id="interface-add_card"></a>

**`add_card`** · `src/backend/routes/projects.py:133-135` · function · ×0 files · ×0 uses

```python
def add_card(slug: str, req: AddCardRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-create_project"></a>

**`create_project`** · `src/backend/routes/projects.py:111-113` · function · ×0 files · ×0 uses

```python
def create_project(req: CreateProjectRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-delete_card"></a>

**`delete_card`** · `src/backend/routes/projects.py:150-152` · function · ×0 files · ×0 uses

```python
def delete_card(slug: str, card_id: str, store: ProjectStore = Depends(get_project_store)) -> dict[str, str]
```

<a id="interface-delete_project"></a>

**`delete_project`** · `src/backend/routes/projects.py:123-129` · function · ×0 files · ×0 uses

```python
async def delete_project(
    slug: str,
    store: ProjectStore = Depends(get_project_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, str]
```

<a id="interface-get_project"></a>

**`get_project`** · `src/backend/routes/projects.py:105-107` · function · ×0 files · ×0 uses

```python
def get_project(slug: str, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-list_projects"></a>

**`list_projects`** · `src/backend/routes/projects.py:100-101` · function · ×0 files · ×0 uses

```python
def list_projects(store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-move_card"></a>

**`move_card`** · `src/backend/routes/projects.py:139-146` · function · ×0 files · ×0 uses

```python
def move_card(
    slug: str,
    card_id: str,
    req: MoveCardRequest,
    store: ProjectStore = Depends(get_project_store),
) -> dict[str, Any]
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/projects.py:20` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-save_project_tab"></a>

**`save_project_tab`** · `src/backend/routes/projects.py:156-163` · function · ×0 files · ×0 uses

```python
def save_project_tab(
    slug: str,
    filename: str,
    data: SaveTabRequest,
    store: ProjectStore = Depends(get_project_store),
) -> dict[str, str]
```

<a id="interface-update_project"></a>

**`update_project`** · `src/backend/routes/projects.py:117-119` · function · ×0 files · ×0 uses

```python
def update_project(slug: str, req: UpdateProjectRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```
