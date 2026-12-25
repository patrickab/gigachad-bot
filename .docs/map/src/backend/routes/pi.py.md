# `src/backend/routes/pi.py`

Supporting HTTP API of the agent chat tab: start folders, file mentions, pasted videos, packages and user memory.

The Pi tab is where the user talks to coding agents running on the host; the conversations themselves (threads) have their own routes. This file supplies what its message box and side windows need around them.

Consumes:
- Repository index: the host's repositories by name.
- The user's agent threads, to order repositories by last use.
- File roots and the workbench folder, which bound the folders a request may name as `cwd`.
- genai-host's user memory routes.
- Pi's user `settings.json`, for installed packages.

Provides:
- Repositories, the most recently used first; without the engine they keep their discovery order.
- Files for `@` completion, unranked: the browser ranks them.
- Memory answers and refusals of genai-host, passed on unchanged with their status.

Invariants:
- Every route needs host access.
- A request names either a repository or an absolute folder, never both or neither.
- A `cwd` for `@` completion must lie in the file roots or the workbench folder; a `repo` may also be the absolute path of any existing folder, which is then stored as a repository.

Facts:
- Worktrees under `~/git/worktrees` are left out of the repositories, because the sidebar lists them under their clone.
- Generated map pages and repomix dumps are left out of file completion, as they would crowd out real files.
- Completion is capped at 20,000 files when the request names no limit.
- Pasted videos are stored in the session folder's `.pi/pastes/`, at most 200 MB; the user's own Pi extension previews them.
- Memory edits are not validated here; a bad edit is reported in the result.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/routes/threads.py`](threads.py.md)
- [`src/config.py`](../../config.py.md)
- [`src/lib/engine.py`](../../lib/engine.py.md)
- [`src/lib/file_roots.py`](../../lib/file_roots.py.md)
- [`src/lib/file_walk.py`](../../lib/file_walk.py.md)
- [`src/lib/genai_host.py`](../../lib/genai_host.py.md)
- [`src/lib/git.py`](../../lib/git.py.md)
- [`src/lib/pi_pastes.py`](../../lib/pi_pastes.py.md)
- [`src/lib/repository_index.py`](../../lib/repository_index.py.md)
- [`src/lib/thread_imports.py`](../../lib/thread_imports.py.md)
- [`src/lib/thread_owners.py`](../../lib/thread_owners.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileList`](#interface-FileList) | class | ×0 | ×0 |  | `src/backend/routes/pi.py:67-68` |
| [`FileMatch`](#interface-FileMatch) | class | ×0 | ×0 | A completion candidate: *path* relative to the folder; *score* is always 0, the UI ranks. | `src/backend/routes/pi.py:60-64` |
| [`GENERATED_FILE`](#interface-GENERATED_FILE) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:48` |
| [`InstalledPackage`](#interface-InstalledPackage) | class | ×0 | ×0 | A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source. | `src/backend/routes/pi.py:85-89` |
| [`MAX_COMPLETION_FILES`](#interface-MAX_COMPLETION_FILES) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:46` |
| [`MemoryEditRequest`](#interface-MemoryEditRequest) | class | ×0 | ×0 | The plugin's `TopicEdit` list, passed on unchecked: the plugin answers a bad edit in its result. | `src/backend/routes/pi.py:201-204` |
| [`PastedVideo`](#interface-PastedVideo) | class | ×0 | ×0 | A stored paste: `path` absolute, `mention` relative to the session folder (what the composer puts after `@`). | `src/backend/routes/pi.py:71-75` |
| [`RepositoryOut`](#interface-RepositoryOut) | class | ×0 | ×0 |  | `src/backend/routes/pi.py:55-57` |
| [`get_explorations`](#interface-get_explorations) | function | ×0 | ×0 | The explorations of the repository at folder *repo*, a worktree's under the repository it belongs to. | `src/backend/routes/pi.py:234-241` |
| [`get_files`](#interface-get_files) | function | ×0 | ×0 | Files of *repo*, or of the absolute folder *cwd* of a workbench chat, for `@` completion: unranked (the UI ranks it),… | `src/backend/routes/pi.py:158-170` |
| [`get_findings_overview`](#interface-get_findings_overview) | function | ×0 | ×0 | The findings of the exploration at *path* as Markdown, with *session* ids only those these recorded. | `src/backend/routes/pi.py:245-249` |
| [`get_memory_topic`](#interface-get_memory_topic) | function | ×0 | ×0 | The user memory's topic *path* with its facts. | `src/backend/routes/pi.py:222-224` |
| [`get_memory_tree`](#interface-get_memory_tree) | function | ×0 | ×0 | The user memory's topics below *path*, the whole tree without it. | `src/backend/routes/pi.py:216-218` |
| [`get_packages`](#interface-get_packages) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:110-111` |
| [`get_repositories`](#interface-get_repositories) | function | ×0 | ×0 | Start folders, the most recently used (newest thread activity) first, never-used ones after. | `src/backend/routes/pi.py:115-136` |
| [`http_router`](#interface-http_router) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:52` |
| [`post_memory_edit`](#interface-post_memory_edit) | function | ×0 | ×0 | Apply *edits* to the user memory as the user, one result per edit. | `src/backend/routes/pi.py:228-230` |
| [`post_paste`](#interface-post_paste) | function | ×0 | ×0 | Store a video pasted into the composer of a session in *repo* or the absolute folder *cwd* as… | `src/backend/routes/pi.py:174-198` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:51` |

<a id="interface-FileList"></a>

**`FileList`** · `src/backend/routes/pi.py:67-68` · class · ×0 files · ×0 uses

```python
class FileList(BaseModel)
```

<a id="interface-FileMatch"></a>

**`FileMatch`** · `src/backend/routes/pi.py:60-64` · class · ×0 files · ×0 uses

```python
class FileMatch(BaseModel)
```

A completion candidate: *path* relative to the folder; *score* is always 0, the UI ranks.

<a id="interface-GENERATED_FILE"></a>

**`GENERATED_FILE`** · `src/backend/routes/pi.py:48` · constant · ×0 files · ×0 uses

```python
GENERATED_FILE
```

<a id="interface-InstalledPackage"></a>

**`InstalledPackage`** · `src/backend/routes/pi.py:85-89` · class · ×0 files · ×0 uses

```python
class InstalledPackage(BaseModel)
```

A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source.

<a id="interface-MAX_COMPLETION_FILES"></a>

**`MAX_COMPLETION_FILES`** · `src/backend/routes/pi.py:46` · constant · ×0 files · ×0 uses

```python
MAX_COMPLETION_FILES
```

<a id="interface-MemoryEditRequest"></a>

**`MemoryEditRequest`** · `src/backend/routes/pi.py:201-204` · class · ×0 files · ×0 uses

```python
class MemoryEditRequest(BaseModel)
```

The plugin's `TopicEdit` list, passed on unchecked: the plugin answers a bad edit in its result.

<a id="interface-PastedVideo"></a>

**`PastedVideo`** · `src/backend/routes/pi.py:71-75` · class · ×0 files · ×0 uses

```python
class PastedVideo(BaseModel)
```

A stored paste: `path` absolute, `mention` relative to the session folder (what the composer puts after `@`).

<a id="interface-RepositoryOut"></a>

**`RepositoryOut`** · `src/backend/routes/pi.py:55-57` · class · ×0 files · ×0 uses

```python
class RepositoryOut(BaseModel)
```

<a id="interface-get_explorations"></a>

**`get_explorations`** · `src/backend/routes/pi.py:234-241` · function · ×0 files · ×0 uses

```python
async def get_explorations(repo: str, session: Annotated[list[str] | None, Query()] = None) -> genai_host.Explorations | JSONResponse
```

The explorations of the repository at folder *repo*, a worktree's under the repository it belongs to.

With *session* ids only those holding a finding one of these agent sessions recorded.

<a id="interface-get_files"></a>

**`get_files`** · `src/backend/routes/pi.py:158-170` · function · ×0 files · ×0 uses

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

<a id="interface-get_findings_overview"></a>

**`get_findings_overview`** · `src/backend/routes/pi.py:245-249` · function · ×0 files · ×0 uses

```python
async def get_findings_overview(
    path: str, session: Annotated[list[str] | None, Query()] = None
) -> genai_host.FindingsOverview | JSONResponse
```

The findings of the exploration at *path* as Markdown, with *session* ids only those these recorded.

<a id="interface-get_memory_topic"></a>

**`get_memory_topic`** · `src/backend/routes/pi.py:222-224` · function · ×0 files · ×0 uses

```python
async def get_memory_topic(path: str | None = None) -> genai_host.Topic | JSONResponse
```

The user memory's topic *path* with its facts.

<a id="interface-get_memory_tree"></a>

**`get_memory_tree`** · `src/backend/routes/pi.py:216-218` · function · ×0 files · ×0 uses

```python
async def get_memory_tree(path: str | None = None) -> list[genai_host.TopicNode] | JSONResponse
```

The user memory's topics below *path*, the whole tree without it.

<a id="interface-get_packages"></a>

**`get_packages`** · `src/backend/routes/pi.py:110-111` · function · ×0 files · ×0 uses

```python
async def get_packages() -> list[InstalledPackage]
```

<a id="interface-get_repositories"></a>

**`get_repositories`** · `src/backend/routes/pi.py:115-136` · function · ×0 files · ×0 uses

```python
async def get_repositories(
    owners: Annotated[ThreadOwners, Depends(get_thread_owners)],
    imports: Annotated[ThreadImports, Depends(get_thread_imports)],
) -> list[RepositoryOut]
```

Start folders, the most recently used (newest thread activity) first, never-used ones after.

Worktrees in `~/git/worktrees` are left out: the sidebar lists them under their clone, and their sessions belong to it.

<a id="interface-http_router"></a>

**`http_router`** · `src/backend/routes/pi.py:52` · constant · ×0 files · ×0 uses

```python
http_router
```

<a id="interface-post_memory_edit"></a>

**`post_memory_edit`** · `src/backend/routes/pi.py:228-230` · function · ×0 files · ×0 uses

```python
async def post_memory_edit(request: MemoryEditRequest) -> genai_host.EditResults | JSONResponse
```

Apply *edits* to the user memory as the user, one result per edit.

<a id="interface-post_paste"></a>

**`post_paste`** · `src/backend/routes/pi.py:174-198` · function · ×0 files · ×0 uses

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

<a id="interface-router"></a>

**`router`** · `src/backend/routes/pi.py:51` · constant · ×0 files · ×0 uses

```python
router
```
