# `src/backend/routes/learn.py`

?

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/data_store.py`](../../lib/data_store.py.md)
- [`src/lib/learnharness.py`](../../lib/learnharness.py.md)
- [`src/lib/project_store.py`](../../lib/project_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LearnSessionEntry`](#interface-LearnSessionEntry) | class | ×0 | ×0 |  | `src/backend/routes/learn.py:22-32` |
| [`ProjectStoreDep`](#interface-ProjectStoreDep) | constant | ×0 | ×0 |  | `src/backend/routes/learn.py:19` |
| [`SessionId`](#interface-SessionId) | constant | ×0 | ×0 |  | `src/backend/routes/learn.py:18` |
| [`SessionMarkdown`](#interface-SessionMarkdown) | class | ×0 | ×0 |  | `src/backend/routes/learn.py:82-85` |
| [`SessionProject`](#interface-SessionProject) | class | ×0 | ×0 |  | `src/backend/routes/learn.py:35-36` |
| [`SessionTitle`](#interface-SessionTitle) | class | ×0 | ×0 |  | `src/backend/routes/learn.py:39-40` |
| [`delete_session`](#interface-delete_session) | function | ×0 | ×0 | Delete the session in LearnHarness, its Knowledge kept or (`delete-nodes`) its graph traces too, then drop it from its… | `src/backend/routes/learn.py:71-79` |
| [`get_session_markdown`](#interface-get_session_markdown) | function | ×0 | ×0 | The session as LearnHarness exports it: one Markdown document and its file name (a header the browser hides… | `src/backend/routes/learn.py:89-92` |
| [`get_sessions`](#interface-get_sessions) | function | ×0 | ×0 | Every learn session with its project. Mapped sessions LearnHarness no longer lists are dropped from their project. | `src/backend/routes/learn.py:44-54` |
| [`patch_session`](#interface-patch_session) | function | ×0 | ×0 | Rename the session in LearnHarness, answering the title it stored. | `src/backend/routes/learn.py:65-67` |
| [`put_session_project`](#interface-put_session_project) | function | ×0 | ×0 | Group the session under a project (out of any other), or under none. | `src/backend/routes/learn.py:58-61` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/learn.py:15` |

<a id="interface-LearnSessionEntry"></a>

**`LearnSessionEntry`** · `src/backend/routes/learn.py:22-32` · class · ×0 files · ×0 uses

```python
class LearnSessionEntry(BaseModel)
```

<a id="interface-ProjectStoreDep"></a>

**`ProjectStoreDep`** · `src/backend/routes/learn.py:19` · constant · ×0 files · ×0 uses

```python
ProjectStoreDep
```

<a id="interface-SessionId"></a>

**`SessionId`** · `src/backend/routes/learn.py:18` · constant · ×0 files · ×0 uses

```python
SessionId
```

<a id="interface-SessionMarkdown"></a>

**`SessionMarkdown`** · `src/backend/routes/learn.py:82-85` · class · ×0 files · ×0 uses

```python
class SessionMarkdown(BaseModel)
```

<a id="interface-SessionProject"></a>

**`SessionProject`** · `src/backend/routes/learn.py:35-36` · class · ×0 files · ×0 uses

```python
class SessionProject(BaseModel)
```

<a id="interface-SessionTitle"></a>

**`SessionTitle`** · `src/backend/routes/learn.py:39-40` · class · ×0 files · ×0 uses

```python
class SessionTitle(BaseModel)
```

<a id="interface-delete_session"></a>

**`delete_session`** · `src/backend/routes/learn.py:71-79` · function · ×0 files · ×0 uses

```python
async def delete_session(session_id: SessionId, store: ProjectStoreDep, mode: learnharness.DeleteMode = "preserve-graph") -> None
```

Delete the session in LearnHarness, its Knowledge kept or (`delete-nodes`) its graph traces too, then drop it from its project.

`delete-nodes` is upstream's "Also remove its graph traces".

<a id="interface-get_session_markdown"></a>

**`get_session_markdown`** · `src/backend/routes/learn.py:89-92` · function · ×0 files · ×0 uses

```python
async def get_session_markdown(session_id: SessionId) -> SessionMarkdown
```

The session as LearnHarness exports it: one Markdown document and its file name (a header the browser hides cross-origin).

<a id="interface-get_sessions"></a>

**`get_sessions`** · `src/backend/routes/learn.py:44-54` · function · ×0 files · ×0 uses

```python
async def get_sessions(store: ProjectStoreDep) -> list[LearnSessionEntry]
```

Every learn session with its project. Mapped sessions LearnHarness no longer lists are dropped from their project.

<a id="interface-patch_session"></a>

**`patch_session`** · `src/backend/routes/learn.py:65-67` · function · ×0 files · ×0 uses

```python
async def patch_session(session_id: SessionId, body: SessionTitle) -> SessionTitle
```

Rename the session in LearnHarness, answering the title it stored.

<a id="interface-put_session_project"></a>

**`put_session_project`** · `src/backend/routes/learn.py:58-61` · function · ×0 files · ×0 uses

```python
def put_session_project(session_id: SessionId, body: SessionProject, store: ProjectStoreDep) -> None
```

Group the session under a project (out of any other), or under none.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/learn.py:15` · constant · ×0 files · ×0 uses

```python
router
```
