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
| [`UserScope`](src/lib/storage/changes.py.md#interface-UserScope) | class | ×2 | ×6 | One authenticated user (and the device acting for them) over the shared connection pool. | `src/lib/storage/changes.py:29-63` |
| [`AssetStore`](src/lib/storage/asset_store.py.md#interface-AssetStore) | class | ×1 | ×1 | A binary asset store permanently scoped to one authenticated user. | `src/lib/storage/asset_store.py:51-186` |
| [`COPY_ACTIONS`](src/lib/previews/preview_plans.py.md#interface-COPY_ACTIONS) | constant | ×1 | ×1 |  | `src/lib/previews/preview_plans.py:59` |
| [`ChatStore`](src/lib/content/chat_store.py.md#interface-ChatStore) | class | ×1 | ×1 | Owns all chat-file reads, writes, deletes, branching, merging, and indexing. | `src/lib/content/chat_store.py:93-611` |
| [`FACTORY_CLI`](src/lib/previews/preview_plans.py.md#interface-FACTORY_CLI) | constant | ×1 | ×1 |  | `src/lib/previews/preview_plans.py:55` |
| [`FactoryCallError`](src/lib/factory_client/factory_cli.py.md#interface-FactoryCallError) | class | ×1 | ×1 | The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence, `detail`… | `src/lib/factory_client/factory_cli.py:53-61` |
| [`FactoryPluginMissing`](src/lib/factory_client/factory_cli.py.md#interface-FactoryPluginMissing) | class | ×1 | ×1 | No factory CLI could be started: the message names the command and where the factory comes from. | `src/lib/factory_client/factory_cli.py:49-50` |
| [`FedFolders`](src/lib/previews/preview_plans.py.md#interface-FedFolders) | class | ×1 | ×2 | Where a preview with the data folder *data_dir* and the memory stores *stores* keeps what it is fed. | `src/lib/previews/preview_plans.py:78-108` |
| [`FileRoots`](src/lib/host_files/file_roots.py.md#interface-FileRoots) | class | ×1 | ×1 | All access to the user's file-root roots goes through this class. | `src/lib/host_files/file_roots.py:85-327` |
| [`InvalidCanvasSnapshot`](src/lib/content/canvas_store.py.md#interface-InvalidCanvasSnapshot) | class | ×1 | ×1 | A stored canvas cannot be safely materialized as a mutation target. | `src/lib/content/canvas_store.py:57-58` |
| [`Meta`](src/lib/storage/data_store.py.md#interface-Meta) | constant | ×1 | ×1 |  | `src/lib/storage/data_store.py:18` |
| [`PLOTLY_MEDIA_TYPE`](src/lib/assistant/sandbox_files.py.md#interface-PLOTLY_MEDIA_TYPE) | constant | ×1 | ×1 |  | `src/lib/assistant/sandbox_files.py:23` |
| [`PostgresDataStore`](src/lib/storage/postgres_data_store.py.md#interface-PostgresDataStore) | class | ×1 | ×1 | A document store permanently scoped to one authenticated user. | `src/lib/storage/postgres_data_store.py:28-349` |
| [`PostgresFileRootRepository`](src/lib/host_files/file_roots_repository.py.md#interface-PostgresFileRootRepository) | class | ×1 | ×1 | The registry is ``vault_roots`` rows for one authenticated user. | `src/lib/host_files/file_roots_repository.py:41-99` |
| [`PostgresProjectRenamer`](src/lib/content/project_rename.py.md#interface-PostgresProjectRenamer) | class | ×1 | ×1 | Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations. | `src/lib/content/project_rename.py:255-340` |
| [`ProjectStore`](src/lib/content/project_store.py.md#interface-ProjectStore) | class | ×1 | ×1 | Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management. | `src/lib/content/project_store.py:103-482` |
| [`StandInScope`](src/lib/previews/preview_plans.py.md#interface-StandInScope) | class | ×1 | ×1 | What a stand-in shows and lets a preview change. | `src/lib/previews/preview_plans.py:112-139` |
| [`ThreadOwners`](src/lib/threads/thread_owners.py.md#interface-ThreadOwners) | class | ×1 | ×1 | One user's view of thread ownership. | `src/lib/threads/thread_owners.py:117-250` |
| [`WORKBENCH`](src/config.py.md#interface-WORKBENCH) | constant | ×1 | ×1 |  | `src/config.py:15` |
| [`_is_chat_key`](src/lib/content/chat_store.py.md#interface-_is_chat_key) | function | ×1 | ×1 | Whether the file at storage *key* is a chat. | `src/lib/content/chat_store.py:619-621` |
| [`_tree_meta`](src/lib/content/chat_store.py.md#interface-_tree_meta) | function | ×1 | ×1 | Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat. | `src/lib/content/chat_store.py:708-728` |
| [`bun_program`](src/lib/previews/preview_plans.py.md#interface-bun_program) | function | ×1 | ×1 | The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give. | `src/lib/previews/preview_plans.py:244-249` |
| [`canonical_snapshot`](src/lib/content/canvas_store.py.md#interface-canonical_snapshot) | function | ×1 | ×1 | Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else. | `src/lib/content/canvas_store.py:135-173` |
| [`canvas_meta`](src/lib/content/references.py.md#interface-canvas_meta) | function | ×1 | ×1 | The meta stored beside a canvas: its references. | `src/lib/content/references.py:105-107` |
| [`database_url`](src/lib/storage/db_schema.py.md#interface-database_url) | function | ×1 | ×1 | Return an explicit URL or the required runtime configuration value. | `src/lib/storage/db_schema.py:40-47` |
| [`document_folder`](src/lib/content/workbench.py.md#interface-document_folder) | function | ×1 | ×1 | The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control… | `src/lib/content/workbench.py:58-60` |
| [`dump_json`](src/lib/foundation/json_io.py.md#interface-dump_json) | function | ×1 | ×1 | Serialize *data* in the stored format: compact, unescaped unicode, UTF-8. ValueError when a text cannot be encoded. | `src/lib/foundation/json_io.py:21-27` |
| [`factory_actions`](src/lib/factory_client/factory_cli.py.md#interface-factory_actions) | function | ×1 | ×1 | The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything. | `src/lib/factory_client/factory_cli.py:113-118` |
| [`factory_call`](src/lib/factory_client/factory_cli.py.md#interface-factory_call) | function | ×1 | ×1 | Run the factory core's *action* with *params*, as the Pi session *origin* when given; its result, None without one. | `src/lib/factory_client/factory_cli.py:64-72` |
| [`get_postgres_pool`](src/lib/storage/postgres_pool.py.md#interface-get_postgres_pool) | function | ×1 | ×1 | Return the process-wide connection pool for Postgres storage. | `src/lib/storage/postgres_pool.py:111-125` |
| [`git_text`](src/lib/foundation/git.py.md#interface-git_text) | function | ×1 | ×3 | Stdout of ``git -C directory *args``, *errors* as in `run_git`. Any failure raises GitError with git's stderr (else… | `src/lib/foundation/git.py:71-84` |
| [`install_stand_in`](src/lib/previews/preview_plans.py.md#interface-install_stand_in) | function | ×1 | ×1 | Write the stand-in for the factory's CLI *command*, its two factory homes, what it runs with, and last the command… | `src/lib/previews/preview_plans.py:252-285` |
| [`is_canvas_key`](src/lib/content/canvas_store.py.md#interface-is_canvas_key) | function | ×1 | ×3 |  | `src/lib/content/canvas_store.py:110-111` |
| [`load_json`](src/lib/foundation/json_io.py.md#interface-load_json) | function | ×1 | ×1 | Parse a stored document. ValueError when it is malformed. | `src/lib/foundation/json_io.py:12-18` |
| [`machine_settings`](src/lib/foundation/machine_settings.py.md#interface-machine_settings) | function | ×1 | ×1 | Read the settings; `MachineFileError` for a refused file, `MachineSettingsUnavailable` when the reader fails. | `src/lib/foundation/machine_settings.py:46-55` |
| [`remove_fed_data`](src/lib/previews/preview_plans.py.md#interface-remove_fed_data) | function | ×1 | ×1 | Remove all a feeding wrote, the stand-in last: while fed data is there, it guards it. | `src/lib/previews/preview_plans.py:194-201` |
| [`resolve_user`](src/lib/storage/identity_store.py.md#interface-resolve_user) | function | ×1 | ×1 | Return the user owning *login*, registering the user and *device_id* when new, reassigned or not seen recently. | `src/lib/storage/identity_store.py:17-49` |
| [`sandbox_asset`](src/lib/storage/storage_namespace.py.md#interface-sandbox_asset) | function | ×1 | ×1 | Content-addressed asset key shared across all chats. | `src/lib/storage/storage_namespace.py:168-170` |
| [`upgrade`](src/lib/storage/db_schema.py.md#interface-upgrade) | function | ×1 | ×1 | Apply each unapplied step in a single transaction. | `src/lib/storage/db_schema.py:85-104` |
| [`write_atomically`](src/lib/foundation/atomic_write.py.md#interface-write_atomically) | function | ×1 | ×1 | Replace *path* with *content*, False instead when *unless* holds after the write, right before the rename. | `src/lib/foundation/atomic_write.py:22-44` |

**`UserScope`** · `src/lib/storage/changes.py:29-63` · class · ×2 files · ×6 uses

```python
class UserScope
```

One authenticated user (and the device acting for them) over the shared connection pool.

**`AssetStore`** · `src/lib/storage/asset_store.py:51-186` · class · ×1 files · ×1 uses

```python
class AssetStore
```

A binary asset store permanently scoped to one authenticated user.

**`COPY_ACTIONS`** · `src/lib/previews/preview_plans.py:59` · constant · ×1 files · ×1 uses

```python
COPY_ACTIONS
```

**`ChatStore`** · `src/lib/content/chat_store.py:93-611` · class · ×1 files · ×1 uses

```python
class ChatStore
```

Owns all chat-file reads, writes, deletes, branching, merging, and indexing.

**`FACTORY_CLI`** · `src/lib/previews/preview_plans.py:55` · constant · ×1 files · ×1 uses

```python
FACTORY_CLI
```

**`FactoryCallError`** · `src/lib/factory_client/factory_cli.py:53-61` · class · ×1 files · ×1 uses

```python
class FactoryCallError(RuntimeError)
```

The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence,
`detail` the core's structured hint when it gives one (`{"force": true}`: `force` would allow the refused removal).

**`FactoryPluginMissing`** · `src/lib/factory_client/factory_cli.py:49-50` · class · ×1 files · ×1 uses

```python
class FactoryPluginMissing(RuntimeError)
```

No factory CLI could be started: the message names the command and where the factory comes from.

**`FedFolders`** · `src/lib/previews/preview_plans.py:78-108` · class · ×1 files · ×2 uses

```python
class FedFolders
```

Where a preview with the data folder *data_dir* and the memory stores *stores* keeps what it is fed.

**`FileRoots`** · `src/lib/host_files/file_roots.py:85-327` · class · ×1 files · ×1 uses

```python
class FileRoots
```

All access to the user's file-root roots goes through this class.

**`InvalidCanvasSnapshot`** · `src/lib/content/canvas_store.py:57-58` · class · ×1 files · ×1 uses

```python
class InvalidCanvasSnapshot(CanvasError)
```

A stored canvas cannot be safely materialized as a mutation target.

**`Meta`** · `src/lib/storage/data_store.py:18` · constant · ×1 files · ×1 uses

```python
Meta
```

**`PLOTLY_MEDIA_TYPE`** · `src/lib/assistant/sandbox_files.py:23` · constant · ×1 files · ×1 uses

```python
PLOTLY_MEDIA_TYPE
```

**`PostgresDataStore`** · `src/lib/storage/postgres_data_store.py:28-349` · class · ×1 files · ×1 uses

```python
class PostgresDataStore
```

A document store permanently scoped to one authenticated user.

**`PostgresFileRootRepository`** · `src/lib/host_files/file_roots_repository.py:41-99` · class · ×1 files · ×1 uses

```python
class PostgresFileRootRepository
```

The registry is ``vault_roots`` rows for one authenticated user.

Stored paths are whatever spelling the caller registered; ``FileRoots``
re-resolves them on load, so a row migrated from another host is resolved
against *this* host's filesystem.

**`PostgresProjectRenamer`** · `src/lib/content/project_rename.py:255-340` · class · ×1 files · ×1 uses

```python
class PostgresProjectRenamer
```

Renames projects of one user in a single Postgres transaction over documents, assets and canvas mutations.

Workbench folders under `config.WORKBENCH` that may move with the project do so first and move back when the transaction fails.

**`ProjectStore`** · `src/lib/content/project_store.py:103-482` · class · ×1 files · ×1 uses

```python
class ProjectStore
```

Owns all project-catalog reads/writes, slug generation, kanban CRUD, and tab management.

**`StandInScope`** · `src/lib/previews/preview_plans.py:112-139` · class · ×1 files · ×1 uses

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

**`ThreadOwners`** · `src/lib/threads/thread_owners.py:117-250` · class · ×1 files · ×1 uses

```python
class ThreadOwners
```

One user's view of thread ownership.

**`WORKBENCH`** · `src/config.py:15` · constant · ×1 files · ×1 uses

```python
WORKBENCH
```

**`_is_chat_key`** · `src/lib/content/chat_store.py:619-621` · function · ×1 files · ×1 uses

```python
def _is_chat_key(key: str) -> bool
```

Whether the file at storage *key* is a chat.

**`_tree_meta`** · `src/lib/content/chat_store.py:708-728` · function · ×1 files · ×1 uses

```python
def _tree_meta(raw: object) -> Meta | None
```

Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat.

**`bun_program`** · `src/lib/previews/preview_plans.py:244-249` · function · ×1 files · ×1 uses

```python
def bun_program(path: str) -> str
```

The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give.

**`canonical_snapshot`** · `src/lib/content/canvas_store.py:135-173` · function · ×1 files · ×1 uses

```python
def canonical_snapshot(content: bytes) -> dict[str, Any]
```

Parse stored canvas bytes into the ID-keyed v1 shape; fail closed on anything else.

Top-level fields this version does not know stay, so a write never loses what a newer version stored.

**`canvas_meta`** · `src/lib/content/references.py:105-107` · function · ×1 files · ×1 uses

```python
def canvas_meta(document: object) -> Meta
```

The meta stored beside a canvas: its references.

**`database_url`** · `src/lib/storage/db_schema.py:40-47` · function · ×1 files · ×1 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

Return an explicit URL or the required runtime configuration value.

**`document_folder`** · `src/lib/content/workbench.py:58-60` · function · ×1 files · ×1 uses

```python
def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path
```

The folder of document *stem* of project *slug*, ValueError for an empty, nested or hidden segment or a control character.

**`dump_json`** · `src/lib/foundation/json_io.py:21-27` · function · ×1 files · ×1 uses

```python
def dump_json(data: dict[str, Any] | list[Any]) -> bytes
```

Serialize *data* in the stored format: compact, unescaped unicode, UTF-8. ValueError when a text cannot be encoded.

**`factory_actions`** · `src/lib/factory_client/factory_cli.py:113-118` · function · ×1 files · ×1 uses

```python
async def factory_actions() -> dict[str, Any]
```

The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything.

**`factory_call`** · `src/lib/factory_client/factory_cli.py:64-72` · function · ×1 files · ×1 uses

```python
async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

Run the factory core's *action* with *params*, as the Pi session *origin* when given; its result, None without one.

**`get_postgres_pool`** · `src/lib/storage/postgres_pool.py:111-125` · function · ×1 files · ×1 uses

```python
def get_postgres_pool() -> ConnectionPool
```

Return the process-wide connection pool for Postgres storage.

**`git_text`** · `src/lib/foundation/git.py:71-84` · function · ×1 files · ×3 uses

```python
def git_text(
    directory: Path,
    *args: str,
    timeout: float | None = DEFAULT_TIMEOUT_SECONDS,
    env: Mapping[str, str] | None = None,
    errors: str | None = None,
) -> str
```

Stdout of ``git -C directory *args``, *errors* as in `run_git`. Any failure raises GitError with git's stderr (else stdout).

**`install_stand_in`** · `src/lib/previews/preview_plans.py:252-285` · function · ×1 files · ×1 uses

```python
def install_stand_in(command: list[str], folders: FedFolders, scope: StandInScope) -> None
```

Write the stand-in for the factory's CLI *command*, its two factory homes, what it runs with, and last the command itself.

**`is_canvas_key`** · `src/lib/content/canvas_store.py:110-111` · function · ×1 files · ×3 uses

```python
def is_canvas_key(key: str) -> bool
```

**`load_json`** · `src/lib/foundation/json_io.py:12-18` · function · ×1 files · ×1 uses

```python
def load_json(content: bytes) -> Any
```

Parse a stored document. ValueError when it is malformed.

**`machine_settings`** · `src/lib/foundation/machine_settings.py:46-55` · function · ×1 files · ×1 uses

```python
def machine_settings() -> MachineSettings
```

Read the settings; `MachineFileError` for a refused file, `MachineSettingsUnavailable` when the reader fails.

**`remove_fed_data`** · `src/lib/previews/preview_plans.py:194-201` · function · ×1 files · ×1 uses

```python
def remove_fed_data(folders: FedFolders) -> None
```

Remove all a feeding wrote, the stand-in last: while fed data is there, it guards it.

**`resolve_user`** · `src/lib/storage/identity_store.py:17-49` · function · ×1 files · ×1 uses

```python
def resolve_user(pool: ConnectionPool, login: str, device_id: UUID | None) -> UUID
```

Return the user owning *login*, registering the user and *device_id* when new, reassigned or not seen recently.

**`sandbox_asset`** · `src/lib/storage/storage_namespace.py:168-170` · function · ×1 files · ×1 uses

```python
def sandbox_asset(sha256: str) -> str
```

Content-addressed asset key shared across all chats.

**`upgrade`** · `src/lib/storage/db_schema.py:85-104` · function · ×1 files · ×1 uses

```python
def upgrade(url: str) -> list[str]
```

Apply each unapplied step in a single transaction.

**`write_atomically`** · `src/lib/foundation/atomic_write.py:22-44` · function · ×1 files · ×1 uses

```python
def write_atomically(
    path: Path, content: bytes, *, mode: int | None = None, unless: Callable[[], bool] | None = None
) -> bool
```

Replace *path* with *content*, False instead when *unless* holds after the write, right before the rename.

*path*'s directory must exist. *mode* sets the file's permission bits exactly, regardless of the umask.
