# `src/backend/routes/pi.py`

`/api/pi/*`: what the thread-based Pi tab needs besides threads, for logins with host access…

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
- [`src/lib/pi_host.py`](../../lib/pi_host.py.md)
- [`src/lib/pi_models_json.py`](../../lib/pi_models_json.py.md)
- [`src/lib/pi_pastes.py`](../../lib/pi_pastes.py.md)
- [`src/lib/repository_index.py`](../../lib/repository_index.py.md)
- [`src/lib/thread_imports.py`](../../lib/thread_imports.py.md)
- [`src/lib/thread_owners.py`](../../lib/thread_owners.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileList`](#interface-FileList) | class | ×0 | ×0 |  | `src/backend/routes/pi.py:61-62` |
| [`FileMatch`](#interface-FileMatch) | class | ×0 | ×0 | A completion candidate: *path* relative to the folder; *score* is always 0, the UI ranks. | `src/backend/routes/pi.py:54-58` |
| [`GENERATED_FILE`](#interface-GENERATED_FILE) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:42` |
| [`InstalledPackage`](#interface-InstalledPackage) | class | ×0 | ×0 | A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source. | `src/backend/routes/pi.py:79-83` |
| [`MAX_COMPLETION_FILES`](#interface-MAX_COMPLETION_FILES) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:40` |
| [`PastedVideo`](#interface-PastedVideo) | class | ×0 | ×0 | A stored paste: `path` absolute, `mention` relative to the session folder (what the composer puts after `@`). | `src/backend/routes/pi.py:65-69` |
| [`RepositoryOut`](#interface-RepositoryOut) | class | ×0 | ×0 |  | `src/backend/routes/pi.py:49-51` |
| [`get_files`](#interface-get_files) | function | ×0 | ×0 | Files of *repo*, or of the absolute folder *cwd* of a workbench chat, for `@` completion: unranked (the UI ranks it),… | `src/backend/routes/pi.py:152-164` |
| [`get_packages`](#interface-get_packages) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:104-105` |
| [`get_repositories`](#interface-get_repositories) | function | ×0 | ×0 | Start folders, the most recently used (newest thread activity) first, never-used ones after. | `src/backend/routes/pi.py:109-130` |
| [`http_router`](#interface-http_router) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:46` |
| [`post_paste`](#interface-post_paste) | function | ×0 | ×0 | Store a video pasted into the composer of a session in *repo* or the absolute folder *cwd* as… | `src/backend/routes/pi.py:168-192` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:45` |

<a id="interface-FileList"></a>

**`FileList`** · `src/backend/routes/pi.py:61-62` · class · ×0 files · ×0 uses

```python
class FileList(BaseModel)
```

<a id="interface-FileMatch"></a>

**`FileMatch`** · `src/backend/routes/pi.py:54-58` · class · ×0 files · ×0 uses

```python
class FileMatch(BaseModel)
```

A completion candidate: *path* relative to the folder; *score* is always 0, the UI ranks.

<a id="interface-GENERATED_FILE"></a>

**`GENERATED_FILE`** · `src/backend/routes/pi.py:42` · constant · ×0 files · ×0 uses

```python
GENERATED_FILE
```

<a id="interface-InstalledPackage"></a>

**`InstalledPackage`** · `src/backend/routes/pi.py:79-83` · class · ×0 files · ×0 uses

```python
class InstalledPackage(BaseModel)
```

A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source.

<a id="interface-MAX_COMPLETION_FILES"></a>

**`MAX_COMPLETION_FILES`** · `src/backend/routes/pi.py:40` · constant · ×0 files · ×0 uses

```python
MAX_COMPLETION_FILES
```

<a id="interface-PastedVideo"></a>

**`PastedVideo`** · `src/backend/routes/pi.py:65-69` · class · ×0 files · ×0 uses

```python
class PastedVideo(BaseModel)
```

A stored paste: `path` absolute, `mention` relative to the session folder (what the composer puts after `@`).

<a id="interface-RepositoryOut"></a>

**`RepositoryOut`** · `src/backend/routes/pi.py:49-51` · class · ×0 files · ×0 uses

```python
class RepositoryOut(BaseModel)
```

<a id="interface-get_files"></a>

**`get_files`** · `src/backend/routes/pi.py:152-164` · function · ×0 files · ×0 uses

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

<a id="interface-get_packages"></a>

**`get_packages`** · `src/backend/routes/pi.py:104-105` · function · ×0 files · ×0 uses

```python
async def get_packages() -> list[InstalledPackage]
```

<a id="interface-get_repositories"></a>

**`get_repositories`** · `src/backend/routes/pi.py:109-130` · function · ×0 files · ×0 uses

```python
async def get_repositories(
    owners: Annotated[ThreadOwners, Depends(get_thread_owners)],
    imports: Annotated[ThreadImports, Depends(get_thread_imports)],
) -> list[RepositoryOut]
```

Start folders, the most recently used (newest thread activity) first, never-used ones after.

Worktrees in `~/git/worktrees` are left out: the sidebar lists them under their clone, and their sessions belong to it.

<a id="interface-http_router"></a>

**`http_router`** · `src/backend/routes/pi.py:46` · constant · ×0 files · ×0 uses

```python
http_router
```

<a id="interface-post_paste"></a>

**`post_paste`** · `src/backend/routes/pi.py:168-192` · function · ×0 files · ×0 uses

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

**`router`** · `src/backend/routes/pi.py:45` · constant · ×0 files · ×0 uses

```python
router
```
