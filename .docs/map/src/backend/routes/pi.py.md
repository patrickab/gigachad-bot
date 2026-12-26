# `src/backend/routes/pi.py`

Supporting HTTP API of the agent chat tab: start folders, file mentions, videos, packages, findings and user memory.

The Pi tab is where the user talks to coding agents running on the host; the conversations themselves have their own routes. This file supplies what its message box and side windows need around them.

Consumes:
- Repository index: the host's repositories by name
- The user's agent threads, to order repositories by last use
- File roots and the workbench folder, which bound the folders a request may name as `cwd`
- genai-host's user memory and exploration routes
- Pi's user `settings.json`, for installed packages
- genai-host's list of agents a thread can start with

Provides:
- The agents a new thread can start with on this host, genai-host's list unchanged; empty when genai-host does not know the route yet
- Repositories, the most recently used first; without the engine they keep their discovery order
- Files for `@` completion, unranked: the browser ranks them
- The Findings panel's reads, dismiss, reopen and clean-up, relayed to genai-host for the repository a folder belongs to
- Memory and findings answers and refusals of genai-host, passed on with their status

Invariants:
- Every route needs host access
- A request for files or pastes names either a repository or an absolute folder, never both or neither
- A `cwd` for `@` completion must lie in the file roots or the workbench folder
- A finding ref reaches genai-host only when it names `<repository>/explorations/<name>` of the request's repository, else 400

Facts:
- A findings `repo` is a folder path, not a repository name: a worktree answers for its primary checkout, whose folder name is the repository
- Listing repositories builds the summaries of all the user's threads to order them, so it costs as much server time as the thread list
- Worktrees under `~/git/worktrees` are left out of the repositories
- Generated map pages and repomix dumps are left out of file completion
- Completion is capped at 20,000 files when the request names no limit
- Pasted videos are stored in the session folder's `.pi/pastes/`, at most 200 MB

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/git.py`](../../lib/foundation/git.py.md)
- [`src/lib/host_files/file_roots.py`](../../lib/host_files/file_roots.py.md)
- [`src/lib/host_files/file_walk.py`](../../lib/host_files/file_walk.py.md)
- [`src/lib/model_access/genai_host.py`](../../lib/model_access/genai_host.py.md)
- [`src/lib/threads/engine.py`](../../lib/threads/engine.py.md)
- [`src/lib/threads/pi_pastes.py`](../../lib/threads/pi_pastes.py.md)
- [`src/lib/threads/repository_index.py`](../../lib/threads/repository_index.py.md)
- [`src/lib/threads/thread_imports.py`](../../lib/threads/thread_imports.py.md)
- [`src/lib/threads/thread_owners.py`](../../lib/threads/thread_owners.py.md)
- [`src/lib/threads/user_threads.py`](../../lib/threads/user_threads.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DismissFindingsRequest`](#interface-DismissFindingsRequest) | class | ×0 | ×0 |  | `src/backend/routes/pi.py:257-258` |
| [`FileList`](#interface-FileList) | class | ×0 | ×0 |  | `src/backend/routes/pi.py:70-71` |
| [`FileMatch`](#interface-FileMatch) | class | ×0 | ×0 | A completion candidate: *path* relative to the folder; *score* is always 0, the UI ranks. | `src/backend/routes/pi.py:63-67` |
| [`FindingsRepoRequest`](#interface-FindingsRepoRequest) | class | ×0 | ×0 |  | `src/backend/routes/pi.py:249-250` |
| [`FindingsRequest`](#interface-FindingsRequest) | class | ×0 | ×0 |  | `src/backend/routes/pi.py:253-254` |
| [`GENERATED_FILE`](#interface-GENERATED_FILE) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:51` |
| [`InstalledPackage`](#interface-InstalledPackage) | class | ×0 | ×0 | A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source. | `src/backend/routes/pi.py:88-92` |
| [`MAX_COMPLETION_FILES`](#interface-MAX_COMPLETION_FILES) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:49` |
| [`MemoryEditRequest`](#interface-MemoryEditRequest) | class | ×0 | ×0 | The plugin's `TopicEdit` list, passed on unchecked: the plugin answers a bad edit in its result. | `src/backend/routes/pi.py:211-214` |
| [`PastedVideo`](#interface-PastedVideo) | class | ×0 | ×0 | A stored paste: `path` absolute, `mention` relative to the session folder (what the composer puts after `@`). | `src/backend/routes/pi.py:74-78` |
| [`RepositoryOut`](#interface-RepositoryOut) | class | ×0 | ×0 |  | `src/backend/routes/pi.py:58-60` |
| [`get_agents`](#interface-get_agents) | function | ×0 | ×0 | The agents a thread can start with, the owner's own first. | `src/backend/routes/pi.py:118-120` |
| [`get_files`](#interface-get_files) | function | ×0 | ×0 | Files of *repo*, or of the absolute folder *cwd* of a workbench chat, for `@` completion: unranked (the UI ranks it),… | `src/backend/routes/pi.py:168-180` |
| [`get_findings_panel`](#interface-get_findings_panel) | function | ×0 | ×0 | The Findings panel of the repository at folder *repo*; *open* names the collapsed sections to fill. | `src/backend/routes/pi.py:275-283` |
| [`get_memory_topic`](#interface-get_memory_topic) | function | ×0 | ×0 | The user memory's topic *path* with its facts. | `src/backend/routes/pi.py:232-234` |
| [`get_memory_tree`](#interface-get_memory_tree) | function | ×0 | ×0 | The user memory's topics below *path*, the whole tree without it. | `src/backend/routes/pi.py:226-228` |
| [`get_packages`](#interface-get_packages) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:113-114` |
| [`get_repositories`](#interface-get_repositories) | function | ×0 | ×0 | Start folders, the most recently used (newest thread activity) first, never-used ones after. | `src/backend/routes/pi.py:124-146` |
| [`http_router`](#interface-http_router) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:55` |
| [`post_dismiss_findings`](#interface-post_dismiss_findings) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:294-297` |
| [`post_finding_details`](#interface-post_finding_details) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:287-290` |
| [`post_findings_clean_up`](#interface-post_findings_clean_up) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:308-310` |
| [`post_memory_edit`](#interface-post_memory_edit) | function | ×0 | ×0 | Apply *edits* to the user memory as the user, one result per edit. | `src/backend/routes/pi.py:238-240` |
| [`post_paste`](#interface-post_paste) | function | ×0 | ×0 | Store a video pasted into the composer of a session in *repo* or the absolute folder *cwd* as… | `src/backend/routes/pi.py:184-208` |
| [`post_reopen_findings`](#interface-post_reopen_findings) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:301-304` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:54` |

<a id="interface-DismissFindingsRequest"></a>

**`DismissFindingsRequest`** · `src/backend/routes/pi.py:257-258` · class · ×0 files · ×0 uses

```python
class DismissFindingsRequest(FindingsRequest)
```

<a id="interface-FileList"></a>

**`FileList`** · `src/backend/routes/pi.py:70-71` · class · ×0 files · ×0 uses

```python
class FileList(BaseModel)
```

<a id="interface-FileMatch"></a>

**`FileMatch`** · `src/backend/routes/pi.py:63-67` · class · ×0 files · ×0 uses

```python
class FileMatch(BaseModel)
```

A completion candidate: *path* relative to the folder; *score* is always 0, the UI ranks.

<a id="interface-FindingsRepoRequest"></a>

**`FindingsRepoRequest`** · `src/backend/routes/pi.py:249-250` · class · ×0 files · ×0 uses

```python
class FindingsRepoRequest(BaseModel)
```

<a id="interface-FindingsRequest"></a>

**`FindingsRequest`** · `src/backend/routes/pi.py:253-254` · class · ×0 files · ×0 uses

```python
class FindingsRequest(FindingsRepoRequest)
```

<a id="interface-GENERATED_FILE"></a>

**`GENERATED_FILE`** · `src/backend/routes/pi.py:51` · constant · ×0 files · ×0 uses

```python
GENERATED_FILE
```

<a id="interface-InstalledPackage"></a>

**`InstalledPackage`** · `src/backend/routes/pi.py:88-92` · class · ×0 files · ×0 uses

```python
class InstalledPackage(BaseModel)
```

A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source.

<a id="interface-MAX_COMPLETION_FILES"></a>

**`MAX_COMPLETION_FILES`** · `src/backend/routes/pi.py:49` · constant · ×0 files · ×0 uses

```python
MAX_COMPLETION_FILES
```

<a id="interface-MemoryEditRequest"></a>

**`MemoryEditRequest`** · `src/backend/routes/pi.py:211-214` · class · ×0 files · ×0 uses

```python
class MemoryEditRequest(BaseModel)
```

The plugin's `TopicEdit` list, passed on unchecked: the plugin answers a bad edit in its result.

<a id="interface-PastedVideo"></a>

**`PastedVideo`** · `src/backend/routes/pi.py:74-78` · class · ×0 files · ×0 uses

```python
class PastedVideo(BaseModel)
```

A stored paste: `path` absolute, `mention` relative to the session folder (what the composer puts after `@`).

<a id="interface-RepositoryOut"></a>

**`RepositoryOut`** · `src/backend/routes/pi.py:58-60` · class · ×0 files · ×0 uses

```python
class RepositoryOut(BaseModel)
```

<a id="interface-get_agents"></a>

**`get_agents`** · `src/backend/routes/pi.py:118-120` · function · ×0 files · ×0 uses

```python
async def get_agents() -> list[engine.AgentChoice]
```

The agents a thread can start with, the owner's own first.

<a id="interface-get_files"></a>

**`get_files`** · `src/backend/routes/pi.py:168-180` · function · ×0 files · ×0 uses

```python
async def get_files(
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    repo: str | None = None,
    cwd: str | None = None,
    limit: int | None = Query(default=None, ge=1, le=500),
) -> FileList
```

Files of *repo*, or of the absolute folder *cwd* of a workbench chat, for `@` completion: unranked (the UI
ranks it), cut to *limit* when given.

<a id="interface-get_findings_panel"></a>

**`get_findings_panel`** · `src/backend/routes/pi.py:275-283` · function · ×0 files · ×0 uses

```python
async def get_findings_panel(
    repo: str,
    session: Annotated[list[str] | None, Query()] = None,
    exploration: str | None = None,
    open_sections: Annotated[list[genai_host.PanelSection] | None, Query(alias="open")] = None,
) -> genai_host.FindingsPanel | JSONResponse
```

The Findings panel of the repository at folder *repo*; *open* names the collapsed sections to fill.

<a id="interface-get_memory_topic"></a>

**`get_memory_topic`** · `src/backend/routes/pi.py:232-234` · function · ×0 files · ×0 uses

```python
async def get_memory_topic(path: str | None = None) -> genai_host.Topic | JSONResponse
```

The user memory's topic *path* with its facts.

<a id="interface-get_memory_tree"></a>

**`get_memory_tree`** · `src/backend/routes/pi.py:226-228` · function · ×0 files · ×0 uses

```python
async def get_memory_tree(path: str | None = None) -> list[genai_host.TopicNode] | JSONResponse
```

The user memory's topics below *path*, the whole tree without it.

<a id="interface-get_packages"></a>

**`get_packages`** · `src/backend/routes/pi.py:113-114` · function · ×0 files · ×0 uses

```python
async def get_packages() -> list[InstalledPackage]
```

<a id="interface-get_repositories"></a>

**`get_repositories`** · `src/backend/routes/pi.py:124-146` · function · ×0 files · ×0 uses

```python
async def get_repositories(
    owners: Annotated[ThreadOwners, Depends(get_thread_owners)],
    imports: Annotated[ThreadImports, Depends(get_thread_imports)],
    secrets: Secrets,
) -> list[RepositoryOut]
```

Start folders, the most recently used (newest thread activity) first, never-used ones after.

Worktrees in `~/git/worktrees` are left out: the sidebar lists them under their clone, and their sessions belong to it.

<a id="interface-http_router"></a>

**`http_router`** · `src/backend/routes/pi.py:55` · constant · ×0 files · ×0 uses

```python
http_router
```

<a id="interface-post_dismiss_findings"></a>

**`post_dismiss_findings`** · `src/backend/routes/pi.py:294-297` · function · ×0 files · ×0 uses

```python
async def post_dismiss_findings(request: DismissFindingsRequest) -> genai_host.Acknowledged | JSONResponse
```

<a id="interface-post_finding_details"></a>

**`post_finding_details`** · `src/backend/routes/pi.py:287-290` · function · ×0 files · ×0 uses

```python
async def post_finding_details(request: FindingsRequest) -> genai_host.FindingDetailsList | JSONResponse
```

<a id="interface-post_findings_clean_up"></a>

**`post_findings_clean_up`** · `src/backend/routes/pi.py:308-310` · function · ×0 files · ×0 uses

```python
async def post_findings_clean_up(request: FindingsRepoRequest) -> genai_host.Acknowledged | JSONResponse
```

<a id="interface-post_memory_edit"></a>

**`post_memory_edit`** · `src/backend/routes/pi.py:238-240` · function · ×0 files · ×0 uses

```python
async def post_memory_edit(request: MemoryEditRequest) -> genai_host.EditResults | JSONResponse
```

Apply *edits* to the user memory as the user, one result per edit.

<a id="interface-post_paste"></a>

**`post_paste`** · `src/backend/routes/pi.py:184-208` · function · ×0 files · ×0 uses

```python
async def post_paste(
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    file: Annotated[UploadFile, File()],
    repo: str | None = None,
    cwd: str | None = None,
) -> PastedVideo
```

Store a video pasted into the composer of a session in *repo* or the absolute folder *cwd* as
`.pi/pastes/<YYYYMMDD-HHMMSS>-<name>.<ext>`. Unknown folder 404, no mp4/webm/mov/mkv 400, over 200 MB 413.

<a id="interface-post_reopen_findings"></a>

**`post_reopen_findings`** · `src/backend/routes/pi.py:301-304` · function · ×0 files · ×0 uses

```python
async def post_reopen_findings(request: FindingsRequest) -> genai_host.Acknowledged | JSONResponse
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/pi.py:54` · constant · ×0 files · ×0 uses

```python
router
```
