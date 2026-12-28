# `src`

The app's source: Python backend and its libraries, web frontend, native app and the diagram service.

The user works in the web frontend, a set of static files shown by a browser or by the window of the native app for Linux, Windows and Android (`desktop/`). The user's data and live updates come from the backend.

A request from the frontend reaches a route in `backend/`, which, apart from a few routes such as dictation, checks who is asking and leaves most of the work to `lib/`. There the rules are applied and most user data is stored in PostgreSQL, while the workbench's LaTeX and Markdown documents and mounted folders are files on disk; chat completions and agent threads go on to genai-host, a companion service outside this directory, and architecture diagrams to the small service in `c4/`. A stored change is announced by the database, and the backend passes it on to the user's open tabs. The settings that both the backend and its libraries read sit at this level.

## Boundaries

- Most of the frontend's data types are generated from the backend's API schema: a schema change has to be regenerated there; the types of agent events are derived from harness-bridge's contract
- The diagram service writes nothing to disk and keeps a few recent answers in memory: the backend owns the diagrams

## Where to change

- Add or change something the user does from screen to storage: `src/backend/routes`, `src/frontend/features`, `src/frontend/lib/client`, `src/lib`
- Add a backend setting read from the environment: `src/config.py`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                               | Description |
| ---------------------------------- | --- |
| [`backend/`](src/backend.md)       | The Python web server behind the app: its web API, access checks, live sync and helper processes. |
| [`c4/`](src/c4.md)                 | The diagram service: parses, lays out and edits architecture diagrams for the Python backend. |
| [`desktop/`](src/desktop.md)       | The app for Linux, Windows and Android: a native window around the web frontend, with notifications and self-updates. |
| [`frontend/`](src/frontend.md)     | The app's web frontend: the desktop workspace, the phone UI and shared-link pages, built with Next.js as static files. |
| [`heavy_jobs/`](src/heavy_jobs.md) | The PDF parsing program, with a Python environment apart from the app's. |
| [`lib/`](src/lib.md)               | The backend's logic behind its routes: storage, model calls, agent threads, factory access, previews and documents. |
| [`config.py`](src/config.py.md)    | Backend settings from the environment: storage folders, allowed browser origins, deployment mode and model keys. |

## Imports from

- [`deploy/`](deploy.md)
- [`packages/harness-bridge/src/`](packages/harness-bridge/src.md)
- [`perf/`](perf.md)

## Imported by

- [`factory/`](factory.md)
- [`perf/`](perf.md)
- [`scripts/`](scripts.md)
- [`templates/latex/`](templates/latex.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UserScope`](src/lib/storage/changes.py.md#interface-UserScope) | class | ×2 | ×6 | The user, and the device they act from, that database access is limited to. | `src/lib/storage/changes.py:28-69` |
| [`database_url`](src/lib/storage/db_schema.py.md#interface-database_url) | function | ×2 | ×2 | *explicit_url*, else that of the environment. RuntimeError without either. | `src/lib/storage/db_schema.py:40-47` |
| [`git_text`](src/lib/foundation/git.py.md#interface-git_text) | function | ×2 | ×4 | What git prints in *directory*, *errors* as in `run_git`. Any failure raises GitError. | `src/lib/foundation/git.py:66-79` |
| [`AssetStore`](src/lib/storage/asset_store.py.md#interface-AssetStore) | class | ×1 | ×1 | One user's binary assets. | `src/lib/storage/asset_store.py:45-177` |
| [`COPY_ACTIONS`](src/lib/previews/preview_plans.py.md#interface-COPY_ACTIONS) | constant | ×1 | ×1 |  | `src/lib/previews/preview_plans.py:41` |
| [`ChatStore`](src/lib/content/chat_store.py.md#interface-ChatStore) | class | ×1 | ×1 | The chats of one user, addressed by their file name below the chat root. | `src/lib/content/chat_store.py:83-571` |
| [`FACTORY_CLI`](src/lib/previews/preview_plans.py.md#interface-FACTORY_CLI) | constant | ×1 | ×1 |  | `src/lib/previews/preview_plans.py:37` |
| [`FactoryCallError`](src/lib/factory_client/factory_cli.py.md#interface-FactoryCallError) | class | ×1 | ×1 | The factory refused an action or gave no answer. | `src/lib/factory_client/factory_cli.py:31-41` |
| [`FactoryCliMissing`](src/lib/factory_client/factory_cli.py.md#interface-FactoryCliMissing) | class | ×1 | ×2 | No factory CLI could be started. | `src/lib/factory_client/factory_cli.py:27-28` |
| [`FedFolders`](src/lib/previews/preview_plans.py.md#interface-FedFolders) | class | ×1 | ×2 | Where a preview keeps what it is fed. | `src/lib/previews/preview_plans.py:60-90` |
| [`FileRoots`](src/lib/host_files/file_roots.py.md#interface-FileRoots) | class | ×1 | ×1 |  | `src/lib/host_files/file_roots.py:69-292` |
| [`GitError`](src/lib/foundation/git.py.md#interface-GitError) | class | ×1 | ×1 | A git command failed, with git's own message (or the timeout/OS error). | `src/lib/foundation/git.py:62-63` |
| [`InvalidCanvasSnapshot`](src/lib/content/canvas_store.py.md#interface-InvalidCanvasSnapshot) | class | ×1 | ×1 | The stored content is not a canvas this version can read. | `src/lib/content/canvas_store.py:51-52` |
| [`Meta`](src/lib/storage/data_store.py.md#interface-Meta) | constant | ×1 | ×1 |  | `src/lib/storage/data_store.py:14` |
| [`PLOTLY_MEDIA_TYPE`](src/lib/assistant/sandbox_files.py.md#interface-PLOTLY_MEDIA_TYPE) | constant | ×1 | ×1 |  | `src/lib/assistant/sandbox_files.py:18` |
| [`PostgresDataStore`](src/lib/storage/postgres_data_store.py.md#interface-PostgresDataStore) | class | ×1 | ×1 | One user's files. Every write and delete is logged for the user's devices. | `src/lib/storage/postgres_data_store.py:28-336` |
| [`PostgresFileRootRepository`](src/lib/host_files/file_roots_repository.py.md#interface-PostgresFileRootRepository) | class | ×1 | ×1 |  | `src/lib/host_files/file_roots_repository.py:40-90` |
| [`PostgresProjectRenamer`](src/lib/content/project_rename.py.md#interface-PostgresProjectRenamer) | class | ×1 | ×1 | Renames projects of one user. | `src/lib/content/project_rename.py:235-314` |
| [`ProjectStore`](src/lib/content/project_store.py.md#interface-ProjectStore) | class | ×1 | ×1 | Reads and changes one user's projects. A change made while another device writes is applied to what that device stored. | `src/lib/content/project_store.py:91-455` |
| [`StandInScope`](src/lib/previews/preview_plans.py.md#interface-StandInScope) | class | ×1 | ×1 | What a stand-in shows and lets a preview change. | `src/lib/previews/preview_plans.py:94-121` |
| [`ThreadOwners`](src/lib/threads/thread_owners.py.md#interface-ThreadOwners) | class | ×1 | ×1 | The threads one user owns. | `src/lib/threads/thread_owners.py:108-238` |
| [`WORKBENCH`](src/config.py.md#interface-WORKBENCH) | constant | ×1 | ×1 |  | `src/config.py:8` |
| [`_is_chat_key`](src/lib/content/chat_store.py.md#interface-_is_chat_key) | function | ×1 | ×1 |  | `src/lib/content/chat_store.py:586-587` |
| [`_tree_meta`](src/lib/content/chat_store.py.md#interface-_tree_meta) | function | ×1 | ×1 | A chat's place in the branch tree, title and used files, stored beside it. None when *raw* is no chat. | `src/lib/content/chat_store.py:688-708` |
| [`bun_program`](src/lib/previews/preview_plans.py.md#interface-bun_program) | function | ×1 | ×1 | The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give. | `src/lib/previews/preview_plans.py:226-231` |
| [`canonical_snapshot`](src/lib/content/canvas_store.py.md#interface-canonical_snapshot) | function | ×1 | ×1 | The canvas in *content*, older shapes upgraded and every entity with an id; blank content is an empty canvas. | `src/lib/content/canvas_store.py:128-164` |
| [`canvas_meta`](src/lib/content/references.py.md#interface-canvas_meta) | function | ×1 | ×1 | The meta stored beside a canvas. | `src/lib/content/references.py:86-88` |
| [`document_folder`](src/lib/content/workbench.py.md#interface-document_folder) | function | ×1 | ×1 | The folder of document *stem* of project *slug*, ValueError when either cannot name a folder. | `src/lib/content/workbench.py:48-50` |
| [`dump_json`](src/lib/foundation/json_io.py.md#interface-dump_json) | function | ×1 | ×1 | *data* as compact UTF-8, ValueError when a text cannot be encoded. | `src/lib/foundation/json_io.py:18-24` |
| [`factory_actions`](src/lib/factory_client/factory_cli.py.md#interface-factory_actions) | function | ×1 | ×1 | Each action by name: its summary, the JSON schema of its params and whether it changes anything. | `src/lib/factory_client/factory_cli.py:98-103` |
| [`factory_call`](src/lib/factory_client/factory_cli.py.md#interface-factory_call) | function | ×1 | ×1 | The result of the factory's *action*, None when it answers nothing; *origin* is the Pi session it runs for. | `src/lib/factory_client/factory_cli.py:44-52` |
| [`finding_answers`](src/lib/threads/workspace_reviews.py.md#interface-finding_answers) | function | ×1 | ×1 | The agent's answers to the round's findings by their ids; empty until it reported. | `src/lib/threads/workspace_reviews.py:282-299` |
| [`get_postgres_pool`](src/lib/storage/postgres_pool.py.md#interface-get_postgres_pool) | function | ×1 | ×1 |  | `src/lib/storage/postgres_pool.py:105-118` |
| [`install_stand_in`](src/lib/previews/preview_plans.py.md#interface-install_stand_in) | function | ×1 | ×1 | Put a stand-in before the factory's CLI *command* that shows and lets change only what *scope* allows. | `src/lib/previews/preview_plans.py:234-267` |
| [`is_canvas_key`](src/lib/content/canvas_store.py.md#interface-is_canvas_key) | function | ×1 | ×3 |  | `src/lib/content/canvas_store.py:104-105` |
| [`load_json`](src/lib/foundation/json_io.py.md#interface-load_json) | function | ×1 | ×1 | Parse *content*, ValueError when it is malformed. | `src/lib/foundation/json_io.py:9-15` |
| [`machine_settings`](src/lib/foundation/machine_settings.py.md#interface-machine_settings) | function | ×1 | ×1 | Read the settings anew, waiting for a subprocess. Raises `MachineFileError` or `MachineSettingsUnavailable`. | `src/lib/foundation/machine_settings.py:40-43` |
| [`remove_fed_data`](src/lib/previews/preview_plans.py.md#interface-remove_fed_data) | function | ×1 | ×1 | Remove all a feeding wrote. | `src/lib/previews/preview_plans.py:176-184` |
| [`resolve_user`](src/lib/storage/identity_store.py.md#interface-resolve_user) | function | ×1 | ×1 | The user owning *login*, registered with *device_id* when new. Refreshes the device every `DEVICE_SEEN_INTERVAL`. | `src/lib/storage/identity_store.py:16-47` |
| [`sandbox_asset`](src/lib/storage/storage_namespace.py.md#interface-sandbox_asset) | function | ×1 | ×1 | An asset of the sandbox, one for all chats that hold the same content. | `src/lib/storage/storage_namespace.py:160-162` |
| [`stored_findings`](src/lib/threads/workspace_reviews.py.md#interface-stored_findings) | function | ×1 | ×1 | The round's findings, also those of an older round, stored as lines. | `src/lib/threads/workspace_reviews.py:268-275` |
| [`upgrade`](src/lib/storage/db_schema.py.md#interface-upgrade) | function | ×1 | ×1 | Apply all pending steps or none, return their names. RuntimeError when an applied one was edited. | `src/lib/storage/db_schema.py:84-103` |
| [`write_atomically`](src/lib/foundation/atomic_write.py.md#interface-write_atomically) | function | ×1 | ×1 | Replace *path*, whose directory must exist, with *content*; False when *unless* holds right before that. | `src/lib/foundation/atomic_write.py:16-38` |

**`UserScope`** · `src/lib/storage/changes.py:28-69` · class · ×2 files · ×6 uses

```python
class UserScope
```

The user, and the device they act from, that database access is limited to.

**`database_url`** · `src/lib/storage/db_schema.py:40-47` · function · ×2 files · ×2 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

*explicit_url*, else that of the environment. RuntimeError without either.

**`git_text`** · `src/lib/foundation/git.py:66-79` · function · ×2 files · ×4 uses

```python
def git_text(
    directory: Path,
    *args: str,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
    env: Mapping[str, str] | None = None,
    errors: str | None = None,
) -> str
```

What git prints in *directory*, *errors* as in `run_git`. Any failure raises GitError.

**`AssetStore`** · `src/lib/storage/asset_store.py:45-177` · class · ×1 files · ×1 uses

```python
class AssetStore
```

One user's binary assets.

**`COPY_ACTIONS`** · `src/lib/previews/preview_plans.py:41` · constant · ×1 files · ×1 uses

```python
COPY_ACTIONS
```

**`ChatStore`** · `src/lib/content/chat_store.py:83-571` · class · ×1 files · ×1 uses

```python
class ChatStore
```

The chats of one user, addressed by their file name below the chat root.

**`FACTORY_CLI`** · `src/lib/previews/preview_plans.py:37` · constant · ×1 files · ×1 uses

```python
FACTORY_CLI
```

**`FactoryCallError`** · `src/lib/factory_client/factory_cli.py:31-41` · class · ×1 files · ×1 uses

```python
class FactoryCallError(RuntimeError)
```

The factory refused an action or gave no answer.

`detail` is the core's hint, if any: `{"force": true}` when the parameter `force` would allow a refused removal.

**`FactoryCliMissing`** · `src/lib/factory_client/factory_cli.py:27-28` · class · ×1 files · ×2 uses

```python
class FactoryCliMissing(RuntimeError)
```

No factory CLI could be started.

**`FedFolders`** · `src/lib/previews/preview_plans.py:60-90` · class · ×1 files · ×2 uses

```python
class FedFolders
```

Where a preview keeps what it is fed.

**`FileRoots`** · `src/lib/host_files/file_roots.py:69-292` · class · ×1 files · ×1 uses

```python
class FileRoots
```

**`GitError`** · `src/lib/foundation/git.py:62-63` · class · ×1 files · ×1 uses

```python
class GitError(RuntimeError)
```

A git command failed, with git's own message (or the timeout/OS error).

**`InvalidCanvasSnapshot`** · `src/lib/content/canvas_store.py:51-52` · class · ×1 files · ×1 uses

```python
class InvalidCanvasSnapshot(CanvasError)
```

The stored content is not a canvas this version can read.

**`Meta`** · `src/lib/storage/data_store.py:14` · constant · ×1 files · ×1 uses

```python
Meta
```

**`PLOTLY_MEDIA_TYPE`** · `src/lib/assistant/sandbox_files.py:18` · constant · ×1 files · ×1 uses

```python
PLOTLY_MEDIA_TYPE
```

**`PostgresDataStore`** · `src/lib/storage/postgres_data_store.py:28-336` · class · ×1 files · ×1 uses

```python
class PostgresDataStore
```

One user's files. Every write and delete is logged for the user's devices.

**`PostgresFileRootRepository`** · `src/lib/host_files/file_roots_repository.py:40-90` · class · ×1 files · ×1 uses

```python
class PostgresFileRootRepository
```

**`PostgresProjectRenamer`** · `src/lib/content/project_rename.py:235-314` · class · ×1 files · ×1 uses

```python
class PostgresProjectRenamer
```

Renames projects of one user.

**`ProjectStore`** · `src/lib/content/project_store.py:91-455` · class · ×1 files · ×1 uses

```python
class ProjectStore
```

Reads and changes one user's projects. A change made while another device writes is applied to what that device stored.

**`StandInScope`** · `src/lib/previews/preview_plans.py:94-121` · class · ×1 files · ×1 uses

```python
class StandInScope
```

What a stand-in shows and lets a preview change.

Attributes
----------
fed_stores : list[str]
    Memory stores of the shown plans, which `remove_fed_data` removes.
changeable_repositories : Path
    The brainstorms of the repositories below it can be changed.
workspace_folders : Path
    A thread can start in a folder below it: the stand-in answers that the repository is not registered.
thread_folder : Path
    The repository whose plans are shown.
copy_actions : tuple[str, ...]
    Actions that run with the factory home that knows no repository.
allows_approval : bool
    A plan can be approved: only where the repositories have no `factory.yaml`, for which the factory refuses its start.
notice : str
    Why every other change is refused, as the user reads it.

**`ThreadOwners`** · `src/lib/threads/thread_owners.py:108-238` · class · ×1 files · ×1 uses

```python
class ThreadOwners
```

The threads one user owns.

**`WORKBENCH`** · `src/config.py:8` · constant · ×1 files · ×1 uses

```python
WORKBENCH
```

**`_is_chat_key`** · `src/lib/content/chat_store.py:586-587` · function · ×1 files · ×1 uses

```python
def _is_chat_key(key: str) -> bool
```

**`_tree_meta`** · `src/lib/content/chat_store.py:688-708` · function · ×1 files · ×1 uses

```python
def _tree_meta(raw: object) -> Meta | None
```

A chat's place in the branch tree, title and used files, stored beside it. None when *raw* is no chat.

**`bun_program`** · `src/lib/previews/preview_plans.py:226-231` · function · ×1 files · ×1 uses

```python
def bun_program(path: str) -> str
```

The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give.

**`canonical_snapshot`** · `src/lib/content/canvas_store.py:128-164` · function · ×1 files · ×1 uses

```python
def canonical_snapshot(content: bytes) -> dict[str, Any]
```

The canvas in *content*, older shapes upgraded and every entity with an id; blank content is an empty canvas.

Unknown top-level fields stay, so a write does not lose what a newer version stored.

**`canvas_meta`** · `src/lib/content/references.py:86-88` · function · ×1 files · ×1 uses

```python
def canvas_meta(document: object) -> Meta
```

The meta stored beside a canvas.

**`document_folder`** · `src/lib/content/workbench.py:48-50` · function · ×1 files · ×1 uses

```python
def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path
```

The folder of document *stem* of project *slug*, ValueError when either cannot name a folder.

**`dump_json`** · `src/lib/foundation/json_io.py:18-24` · function · ×1 files · ×1 uses

```python
def dump_json(data: dict[str, Any] | list[Any]) -> bytes
```

*data* as compact UTF-8, ValueError when a text cannot be encoded.

**`factory_actions`** · `src/lib/factory_client/factory_cli.py:98-103` · function · ×1 files · ×1 uses

```python
async def factory_actions() -> dict[str, Any]
```

Each action by name: its summary, the JSON schema of its params and whether it changes anything.

**`factory_call`** · `src/lib/factory_client/factory_cli.py:44-52` · function · ×1 files · ×1 uses

```python
async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

The result of the factory's *action*, None when it answers nothing; *origin* is the Pi session it runs for.

**`finding_answers`** · `src/lib/threads/workspace_reviews.py:282-299` · function · ×1 files · ×1 uses

```python
def finding_answers(row: dict) -> dict[str, FindingAnswer]
```

The agent's answers to the round's findings by their ids; empty until it reported.

**`get_postgres_pool`** · `src/lib/storage/postgres_pool.py:105-118` · function · ×1 files · ×1 uses

```python
def get_postgres_pool() -> ConnectionPool
```

**`install_stand_in`** · `src/lib/previews/preview_plans.py:234-267` · function · ×1 files · ×1 uses

```python
def install_stand_in(command: list[str], folders: FedFolders, scope: StandInScope) -> None
```

Put a stand-in before the factory's CLI *command* that shows and lets change only what *scope* allows.

**`is_canvas_key`** · `src/lib/content/canvas_store.py:104-105` · function · ×1 files · ×3 uses

```python
def is_canvas_key(key: str) -> bool
```

**`load_json`** · `src/lib/foundation/json_io.py:9-15` · function · ×1 files · ×1 uses

```python
def load_json(content: bytes) -> Any
```

Parse *content*, ValueError when it is malformed.

**`machine_settings`** · `src/lib/foundation/machine_settings.py:40-43` · function · ×1 files · ×1 uses

```python
def machine_settings() -> MachineSettings
```

Read the settings anew, waiting for a subprocess. Raises `MachineFileError` or `MachineSettingsUnavailable`.

**`remove_fed_data`** · `src/lib/previews/preview_plans.py:176-184` · function · ×1 files · ×1 uses

```python
def remove_fed_data(folders: FedFolders) -> None
```

Remove all a feeding wrote.

**`resolve_user`** · `src/lib/storage/identity_store.py:16-47` · function · ×1 files · ×1 uses

```python
def resolve_user(pool: ConnectionPool, login: str, device_id: UUID | None) -> UUID
```

The user owning *login*, registered with *device_id* when new. Refreshes the device every `DEVICE_SEEN_INTERVAL`.

**`sandbox_asset`** · `src/lib/storage/storage_namespace.py:160-162` · function · ×1 files · ×1 uses

```python
def sandbox_asset(sha256: str) -> str
```

An asset of the sandbox, one for all chats that hold the same content.

**`stored_findings`** · `src/lib/threads/workspace_reviews.py:268-275` · function · ×1 files · ×1 uses

```python
def stored_findings(row: dict) -> list[WorkspaceFinding]
```

The round's findings, also those of an older round, stored as lines.

**`upgrade`** · `src/lib/storage/db_schema.py:84-103` · function · ×1 files · ×1 uses

```python
def upgrade(url: str) -> list[str]
```

Apply all pending steps or none, return their names. RuntimeError when an applied one was edited.

**`write_atomically`** · `src/lib/foundation/atomic_write.py:16-38` · function · ×1 files · ×1 uses

```python
def write_atomically(
    path: Path, content: bytes, *, mode: int | None = None, unless: Callable[[], bool] | None = None
) -> bool
```

Replace *path*, whose directory must exist, with *content*; False when *unless* holds right before that.

*mode* sets the permission bits exactly, regardless of the umask. Without it they are those of a plain `open`.
