# `src/backend/routes/pi.py`

`/api/pi/*`: Pi coding sessions for logins with host access (`backend.identity.HOST_CAPABILITY`), served by pi-host.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/reverse_proxy.py`](../reverse_proxy.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/websocket_origin.py`](../websocket_origin.py.md)
- [`src/config.py`](../../config.py.md)
- [`src/lib/file_roots.py`](../../lib/file_roots.py.md)
- [`src/lib/pi_host.py`](../../lib/pi_host.py.md)
- [`src/lib/pi_media.py`](../../lib/pi_media.py.md)
- [`src/lib/pi_models_json.py`](../../lib/pi_models_json.py.md)
- [`src/lib/pi_pastes.py`](../../lib/pi_pastes.py.md)
- [`src/lib/project_store.py`](../../lib/project_store.py.md)
- [`src/lib/repository_index.py`](../../lib/repository_index.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`IMMUTABLE`](#interface-IMMUTABLE) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:74` |
| [`InstalledPackage`](#interface-InstalledPackage) | class | ×0 | ×0 | A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source. | `src/backend/routes/pi.py:111-115` |
| [`MediaHash`](#interface-MediaHash) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:73` |
| [`OpenSessionBody`](#interface-OpenSessionBody) | class | ×0 | ×0 |  | `src/backend/routes/pi.py:85-90` |
| [`PastedVideo`](#interface-PastedVideo) | class | ×0 | ×0 | A stored paste: `path` absolute, `mention` relative to the session folder (what the composer puts after `@`). | `src/backend/routes/pi.py:97-101` |
| [`PinBody`](#interface-PinBody) | class | ×0 | ×0 |  | `src/backend/routes/pi.py:93-94` |
| [`RepositoryOut`](#interface-RepositoryOut) | class | ×0 | ×0 |  | `src/backend/routes/pi.py:80-82` |
| [`SessionId`](#interface-SessionId) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:77` |
| [`TurnDeleteBody`](#interface-TurnDeleteBody) | class | ×0 | ×0 |  | `src/backend/routes/pi.py:222-223` |
| [`delete_session`](#interface-delete_session) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:207-208` |
| [`get_entries`](#interface-get_entries) | function | ×0 | ×0 | The session's persisted entries, for a preview of a session that is not open; *turns* keeps only the last ones. | `src/backend/routes/pi.py:246-260` |
| [`get_files`](#interface-get_files) | function | ×0 | ×0 | Files of *repo*, or of the absolute folder *cwd* of a workbench chat, for `@` completion: the whole list unranked, cut… | `src/backend/routes/pi.py:289-300` |
| [`get_media`](#interface-get_media) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:332-334` |
| [`get_media_thumbnail`](#interface-get_media_thumbnail) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:342-354` |
| [`get_packages`](#interface-get_packages) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:136-137` |
| [`get_repositories`](#interface-get_repositories) | function | ×0 | ×0 | Start folders, the most recently used (newest session activity) first, never-used ones after. | `src/backend/routes/pi.py:152-163` |
| [`get_search`](#interface-get_search) | function | ×0 | ×0 | Live sessions of every repo whose transcript matches *q*, best first (M24). | `src/backend/routes/pi.py:264-266` |
| [`get_session_matches`](#interface-get_session_matches) | function | ×0 | ×0 | The best *limit* hits of the session's transcript for *q*, ranked, each addressed by entry id and ordinal. | `src/backend/routes/pi.py:270-274` |
| [`get_sessions`](#interface-get_sessions) | function | ×0 | ×0 | Sessions newest first, of *repo* when given, factory tasks left out (the factory core lists those), so the session… | `src/backend/routes/pi.py:179-193` |
| [`get_settings`](#interface-get_settings) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:141-142` |
| [`http_router`](#interface-http_router) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:71` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:52` |
| [`pi_socket`](#interface-pi_socket) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:358-371` |
| [`post_archive`](#interface-post_archive) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:218-219` |
| [`post_close`](#interface-post_close) | function | ×0 | ×0 | Stop the session's Pi child, its file stays. | `src/backend/routes/pi.py:212-214` |
| [`post_delete_turn`](#interface-post_delete_turn) | function | ×0 | ×0 | Delete a turn for good. Its thumbnails of the removed tool images go too: pi-host's cleanup does not reach them. | `src/backend/routes/pi.py:227-232` |
| [`post_paste`](#interface-post_paste) | function | ×0 | ×0 | Store a video pasted into the composer of a session in *repo* or the absolute folder *cwd* as… | `src/backend/routes/pi.py:304-328` |
| [`post_restore`](#interface-post_restore) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:236-237` |
| [`post_session`](#interface-post_session) | function | ×0 | ×0 | Open a coding session in *repo*: new (`resume` null), a given file (`{sessionPath}`) or a fork of one up to an entry… | `src/backend/routes/pi.py:197-203` |
| [`put_pin`](#interface-put_pin) | function | ×0 | ×0 |  | `src/backend/routes/pi.py:241-242` |
| [`put_settings`](#interface-put_settings) | function | ×0 | ×0 | Store pi-host's settings, `autoResume`: reopen the runs a pi-host crash or reboot interrupted (off by default). | `src/backend/routes/pi.py:146-148` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/pi.py:70` |

<a id="interface-IMMUTABLE"></a>

**`IMMUTABLE`** · `src/backend/routes/pi.py:74` · constant · ×0 files · ×0 uses

```python
IMMUTABLE
```

<a id="interface-InstalledPackage"></a>

**`InstalledPackage`** · `src/backend/routes/pi.py:111-115` · class · ×0 files · ×0 uses

```python
class InstalledPackage(BaseModel)
```

A `packages` entry of Pi's user `settings.json`: its source as written, the npm name for an `npm:` source.

<a id="interface-MediaHash"></a>

**`MediaHash`** · `src/backend/routes/pi.py:73` · constant · ×0 files · ×0 uses

```python
MediaHash
```

<a id="interface-OpenSessionBody"></a>

**`OpenSessionBody`** · `src/backend/routes/pi.py:85-90` · class · ×0 files · ×0 uses

```python
class OpenSessionBody(pi_host.ContractModel)
```

<a id="interface-PastedVideo"></a>

**`PastedVideo`** · `src/backend/routes/pi.py:97-101` · class · ×0 files · ×0 uses

```python
class PastedVideo(BaseModel)
```

A stored paste: `path` absolute, `mention` relative to the session folder (what the composer puts after `@`).

<a id="interface-PinBody"></a>

**`PinBody`** · `src/backend/routes/pi.py:93-94` · class · ×0 files · ×0 uses

```python
class PinBody(pi_host.ContractModel)
```

<a id="interface-RepositoryOut"></a>

**`RepositoryOut`** · `src/backend/routes/pi.py:80-82` · class · ×0 files · ×0 uses

```python
class RepositoryOut(BaseModel)
```

<a id="interface-SessionId"></a>

**`SessionId`** · `src/backend/routes/pi.py:77` · constant · ×0 files · ×0 uses

```python
SessionId
```

<a id="interface-TurnDeleteBody"></a>

**`TurnDeleteBody`** · `src/backend/routes/pi.py:222-223` · class · ×0 files · ×0 uses

```python
class TurnDeleteBody(BaseModel)
```

<a id="interface-delete_session"></a>

**`delete_session`** · `src/backend/routes/pi.py:207-208` · function · ×0 files · ×0 uses

```python
async def delete_session(session_id: SessionId) -> None
```

<a id="interface-get_entries"></a>

**`get_entries`** · `src/backend/routes/pi.py:246-260` · function · ×0 files · ×0 uses

```python
async def get_entries(
    session_id: SessionId,
    turns: int | None = Query(default=None, ge=1),
    custom_type: str | None = Query(default=None, alias="customType"),
    since: str | None = None,
    assistant: bool = False,
) -> pi_host.SessionEntries
```

The session's persisted entries, for a preview of a session that is not open; *turns* keeps only the last ones.

*customType* keeps the `custom` entries whose type starts with it and *since* those after that entry id: the
timeline of a factory task. pi-host refuses them together with *turns* (400 `invalid_query`) and a *since* it
does not know (400 `invalid_since`). *assistant* adds the assistant answers among them (text, model, usage): what
the coder said in each round.

<a id="interface-get_files"></a>

**`get_files`** · `src/backend/routes/pi.py:289-300` · function · ×0 files · ×0 uses

```python
async def get_files(
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    repo: str | None = None,
    cwd: str | None = None,
    limit: int | None = Query(default=None, ge=1, le=500),
) -> pi_host.FileList
```

Files of *repo*, or of the absolute folder *cwd* of a workbench chat, for `@` completion: the whole list unranked,
cut to *limit* when given (K6: the UI ranks it).

<a id="interface-get_media"></a>

**`get_media`** · `src/backend/routes/pi.py:332-334` · function · ×0 files · ×0 uses

```python
async def get_media(request: Request, media_hash: MediaHash) -> Response
```

<a id="interface-get_media_thumbnail"></a>

**`get_media_thumbnail`** · `src/backend/routes/pi.py:342-354` · function · ×0 files · ×0 uses

```python
async def get_media_thumbnail(request: Request, media_hash: MediaHash) -> Response
```

<a id="interface-get_packages"></a>

**`get_packages`** · `src/backend/routes/pi.py:136-137` · function · ×0 files · ×0 uses

```python
async def get_packages() -> list[InstalledPackage]
```

<a id="interface-get_repositories"></a>

**`get_repositories`** · `src/backend/routes/pi.py:152-163` · function · ×0 files · ×0 uses

```python
async def get_repositories() -> list[RepositoryOut]
```

Start folders, the most recently used (newest session activity) first, never-used ones after.

<a id="interface-get_search"></a>

**`get_search`** · `src/backend/routes/pi.py:264-266` · function · ×0 files · ×0 uses

```python
async def get_search(q: str, limit: int = Query(default=20, ge=1, le=100)) -> pi_host.SearchResult
```

Live sessions of every repo whose transcript matches *q*, best first (M24).

<a id="interface-get_session_matches"></a>

**`get_session_matches`** · `src/backend/routes/pi.py:270-274` · function · ×0 files · ×0 uses

```python
async def get_session_matches(
    session_id: SessionId, q: str, limit: int = Query(default=50, ge=1, le=500)
) -> pi_host.SessionMatches
```

The best *limit* hits of the session's transcript for *q*, ranked, each addressed by entry id and ordinal.

<a id="interface-get_sessions"></a>

**`get_sessions`** · `src/backend/routes/pi.py:179-193` · function · ×0 files · ×0 uses

```python
async def get_sessions(
    roots: Annotated[FileRoots, Depends(get_file_roots)],
    projects: Annotated[ProjectStore, Depends(get_project_store)],
    repo: str | None = None,
    archived: bool = False,
) -> pi_host.SessionList
```

Sessions newest first, of *repo* when given, factory tasks left out (the factory core lists those), so the
session picker and sidebar never show one, also an older task whose file sits in Pi's normal root.

- Mounts the repositories the sessions ran in (`_mount_session_repositories`), factory tasks included

<a id="interface-get_settings"></a>

**`get_settings`** · `src/backend/routes/pi.py:141-142` · function · ×0 files · ×0 uses

```python
async def get_settings() -> pi_host.PiSettings
```

<a id="interface-http_router"></a>

**`http_router`** · `src/backend/routes/pi.py:71` · constant · ×0 files · ×0 uses

```python
http_router
```

<a id="interface-log"></a>

**`log`** · `src/backend/routes/pi.py:52` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-pi_socket"></a>

**`pi_socket`** · `src/backend/routes/pi.py:358-371` · function · ×0 files · ×0 uses

```python
async def pi_socket(websocket: WebSocket, identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> None
```

<a id="interface-post_archive"></a>

**`post_archive`** · `src/backend/routes/pi.py:218-219` · function · ×0 files · ×0 uses

```python
async def post_archive(session_id: SessionId) -> pi_host.SessionAnswer
```

<a id="interface-post_close"></a>

**`post_close`** · `src/backend/routes/pi.py:212-214` · function · ×0 files · ×0 uses

```python
async def post_close(session_id: SessionId) -> None
```

Stop the session's Pi child, its file stays.

<a id="interface-post_delete_turn"></a>

**`post_delete_turn`** · `src/backend/routes/pi.py:227-232` · function · ×0 files · ×0 uses

```python
async def post_delete_turn(session_id: SessionId, entry_id: SessionId, body: TurnDeleteBody) -> pi_host.TurnDeleted
```

Delete a turn for good. Its thumbnails of the removed tool images go too: pi-host's cleanup does not reach them.

<a id="interface-post_paste"></a>

**`post_paste`** · `src/backend/routes/pi.py:304-328` · function · ×0 files · ×0 uses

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

<a id="interface-post_restore"></a>

**`post_restore`** · `src/backend/routes/pi.py:236-237` · function · ×0 files · ×0 uses

```python
async def post_restore(session_id: SessionId) -> pi_host.SessionAnswer
```

<a id="interface-post_session"></a>

**`post_session`** · `src/backend/routes/pi.py:197-203` · function · ×0 files · ×0 uses

```python
async def post_session(body: OpenSessionBody) -> pi_host.SessionAnswer
```

Open a coding session in *repo*: new (`resume` null), a given file (`{sessionPath}`)
or a fork of one up to an entry (`{forkOf: {sessionPath, entryId}}`). *takeover* ends an idle Pi process that
holds the resumed file, e.g. a terminal's.

<a id="interface-put_pin"></a>

**`put_pin`** · `src/backend/routes/pi.py:241-242` · function · ×0 files · ×0 uses

```python
async def put_pin(session_id: SessionId, body: PinBody) -> pi_host.SessionAnswer
```

<a id="interface-put_settings"></a>

**`put_settings`** · `src/backend/routes/pi.py:146-148` · function · ×0 files · ×0 uses

```python
async def put_settings(body: pi_host.PiSettings) -> pi_host.PiSettings
```

Store pi-host's settings, `autoResume`: reopen the runs a pi-host crash or reboot interrupted (off by default).

<a id="interface-router"></a>

**`router`** · `src/backend/routes/pi.py:70` · constant · ×0 files · ×0 uses

```python
router
```
