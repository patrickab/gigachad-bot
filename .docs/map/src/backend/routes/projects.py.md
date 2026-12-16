# `src/backend/routes/projects.py`

?

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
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
| [`AddCardRequest`](#interface-AddCardRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:24-27` |
| [`CreateProjectRequest`](#interface-CreateProjectRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:20-21` |
| [`MoveCardRequest`](#interface-MoveCardRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:30-31` |
| [`SaveTabRequest`](#interface-SaveTabRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:34-35` |
| [`UpdateProjectRequest`](#interface-UpdateProjectRequest) | class | ×0 | ×0 |  | `src/backend/routes/projects.py:38-40` |
| [`add_card`](#interface-add_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:88-90` |
| [`create_project`](#interface-create_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:57-59` |
| [`delete_card`](#interface-delete_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:105-107` |
| [`delete_project`](#interface-delete_project) | function | ×0 | ×0 | Delete the project's learn sessions (their Knowledge stays), then the project. A refused session delete keeps the… | `src/backend/routes/projects.py:69-84` |
| [`get_project`](#interface-get_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:51-53` |
| [`list_projects`](#interface-list_projects) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:46-47` |
| [`move_card`](#interface-move_card) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:94-101` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/projects.py:15` |
| [`save_project_tab`](#interface-save_project_tab) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:111-118` |
| [`update_project`](#interface-update_project) | function | ×0 | ×0 |  | `src/backend/routes/projects.py:63-65` |

<a id="interface-AddCardRequest"></a>

**`AddCardRequest`** · `src/backend/routes/projects.py:24-27` · class · ×0 files · ×0 uses

```python
class AddCardRequest(BaseModel)
```

<a id="interface-CreateProjectRequest"></a>

**`CreateProjectRequest`** · `src/backend/routes/projects.py:20-21` · class · ×0 files · ×0 uses

```python
class CreateProjectRequest(BaseModel)
```

<a id="interface-MoveCardRequest"></a>

**`MoveCardRequest`** · `src/backend/routes/projects.py:30-31` · class · ×0 files · ×0 uses

```python
class MoveCardRequest(BaseModel)
```

<a id="interface-SaveTabRequest"></a>

**`SaveTabRequest`** · `src/backend/routes/projects.py:34-35` · class · ×0 files · ×0 uses

```python
class SaveTabRequest(ChatSnapshot)
```

<a id="interface-UpdateProjectRequest"></a>

**`UpdateProjectRequest`** · `src/backend/routes/projects.py:38-40` · class · ×0 files · ×0 uses

```python
class UpdateProjectRequest(BaseModel)
```

<a id="interface-add_card"></a>

**`add_card`** · `src/backend/routes/projects.py:88-90` · function · ×0 files · ×0 uses

```python
def add_card(slug: str, req: AddCardRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-create_project"></a>

**`create_project`** · `src/backend/routes/projects.py:57-59` · function · ×0 files · ×0 uses

```python
def create_project(req: CreateProjectRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-delete_card"></a>

**`delete_card`** · `src/backend/routes/projects.py:105-107` · function · ×0 files · ×0 uses

```python
def delete_card(slug: str, card_id: str, store: ProjectStore = Depends(get_project_store)) -> dict[str, str]
```

<a id="interface-delete_project"></a>

**`delete_project`** · `src/backend/routes/projects.py:69-84` · function · ×0 files · ×0 uses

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

**`get_project`** · `src/backend/routes/projects.py:51-53` · function · ×0 files · ×0 uses

```python
def get_project(slug: str, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-list_projects"></a>

**`list_projects`** · `src/backend/routes/projects.py:46-47` · function · ×0 files · ×0 uses

```python
def list_projects(store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```

<a id="interface-move_card"></a>

**`move_card`** · `src/backend/routes/projects.py:94-101` · function · ×0 files · ×0 uses

```python
def move_card(
    slug: str,
    card_id: str,
    req: MoveCardRequest,
    store: ProjectStore = Depends(get_project_store),
) -> dict[str, Any]
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/projects.py:15` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-save_project_tab"></a>

**`save_project_tab`** · `src/backend/routes/projects.py:111-118` · function · ×0 files · ×0 uses

```python
def save_project_tab(
    slug: str,
    filename: str,
    data: SaveTabRequest,
    store: ProjectStore = Depends(get_project_store),
) -> dict[str, str]
```

<a id="interface-update_project"></a>

**`update_project`** · `src/backend/routes/projects.py:63-65` · function · ×0 files · ×0 uses

```python
def update_project(slug: str, req: UpdateProjectRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]
```
