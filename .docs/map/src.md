# `src`

The app's source: Python backend and its libraries, web frontend, native app, diagram service and PDF parser.

The user works in the web frontend, a set of static files shown by a browser or by the window of the native app for Linux, Windows and Android (`desktop/`). The user's data and live updates come from the backend.

A request from the frontend reaches a route in `backend/`, which, apart from a few routes such as dictation, checks who is asking and leaves most of the work to `lib/`. There the rules are applied and most user data is stored in PostgreSQL, while the workbench's LaTeX and Markdown documents and mounted folders are files on disk. `lib/` hands model calls and agent threads (agent conversations) to genai-host, a companion service outside this directory, drives the agent factory (background coding tasks) through its command line tool, and reaches architecture diagrams through the small service in `c4/`; PDF parsing runs as a separate process from `heavy_jobs/`, unless a parsing server is configured. A stored change is announced by the database, and the backend passes it on to the user's open tabs. The settings that both the backend and its libraries read sit at this level.

## Boundaries

- Most of the frontend's data types are generated from the backend's API schema, and a schema change has to be regenerated there (`AGENTS.md`); the types of agent events are derived from harness-bridge's contract, those of architecture diagrams from `c4/wire.ts`, and those of most factory answers are copied by a script into `frontend/lib/factory-answers`
- The diagram service stores nothing apart from a cache of recent answers: the backend owns the diagrams

## Where to change

- Add or change something the user does, from screen to storage: `src/backend/routes`, `src/frontend/features`, `src/frontend/lib/client`, `src/lib`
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
- [`packages/memory-store/ts/repo_map/notes/`](packages/memory-store/ts/repo_map/notes.md)
- [`packages/memory-store/ts/repo_map/visualize/`](packages/memory-store/ts/repo_map/visualize.md)
- [`perf/`](perf.md)

## Imported by

- [`factory/`](factory.md)
- [`packages/memory-store/apps/repo-map-explorer/page/`](packages/memory-store/apps/repo-map-explorer/page.md)
- [`packages/memory-store/ts/repo_map/visualize/`](packages/memory-store/ts/repo_map/visualize.md)
- [`packages/memory-store/ts/repo_map/visualize/client/`](packages/memory-store/ts/repo_map/visualize/client.md)
- [`perf/`](perf.md)
- [`perf/bench/`](perf/bench.md)
- [`templates/latex/`](templates/latex.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`$`](src/frontend/lib/repo-map/dom.ts.md#interface-$) | function | ×4 | ×37 | Only for elements that are sure to exist: a missing one is not reported. | `src/frontend/lib/repo-map/dom.ts:4-6` |
| [`escapeHtml`](src/frontend/lib/repo-map/nodes.ts.md#interface-escapeHtml) | function | ×4 | ×31 | Safe as HTML text and as a quoted attribute value. | `src/frontend/lib/repo-map/nodes.ts:53-55` |
| [`insertHtml`](src/frontend/lib/repo-map/dom.ts.md#interface-insertHtml) | function | ×4 | ×19 | The one place HTML reaches the DOM: every string in `html` must be escaped, and markdown sanitised, before. | `src/frontend/lib/repo-map/dom.ts:9-12` |
| [`ROOT_ID`](src/frontend/lib/repo-map/nodes.ts.md#interface-ROOT_ID) | constant | ×3 | ×5 |  | `src/frontend/lib/repo-map/nodes.ts:6` |
| [`STATE_LABELS`](src/frontend/lib/repo-map/nodes.ts.md#interface-STATE_LABELS) | constant | ×3 | ×4 |  | `src/frontend/lib/repo-map/nodes.ts:37-42` |
| [`directoryId`](src/frontend/lib/repo-map/nodes.ts.md#interface-directoryId) | function | ×3 | ×10 |  | `src/frontend/lib/repo-map/nodes.ts:8-10` |
| [`STATE_ORDER`](src/frontend/lib/repo-map/nodes.ts.md#interface-STATE_ORDER) | constant | ×2 | ×4 | What needs attention first. | `src/frontend/lib/repo-map/nodes.ts:28` |
| [`factory_call`](src/lib/factory_client/factory_cli.py.md#interface-factory_call) | function | ×2 | ×3 | The result of the factory's *action*, None when it answers nothing; *origin* is the Pi session it runs for. | `src/lib/factory_client/factory_cli.py:42-50` |
| [`git_text`](src/lib/foundation/git.py.md#interface-git_text) | function | ×2 | ×4 | What git prints in *directory*, *errors* as in `run_git`. Any failure raises GitError. | `src/lib/foundation/git.py:66-79` |
| [`write_atomically`](src/lib/foundation/atomic_write.py.md#interface-write_atomically) | function | ×2 | ×2 | Replace *path*, whose directory must exist, with *content*. | `src/lib/foundation/atomic_write.py:15-32` |
| [`COPY_ACTIONS`](src/lib/previews/preview_plans.py.md#interface-COPY_ACTIONS) | constant | ×1 | ×1 |  | `src/lib/previews/preview_plans.py:41` |
| [`ChatStore`](src/lib/content/chat_store.py.md#interface-ChatStore) | class | ×1 | ×1 | The chats of one user, addressed by their file name below the chat root. | `src/lib/content/chat_store.py:88-568` |
| [`FACTORY_CLI`](src/lib/previews/preview_plans.py.md#interface-FACTORY_CLI) | constant | ×1 | ×1 |  | `src/lib/previews/preview_plans.py:37` |
| [`FactoryCallError`](src/lib/factory_client/factory_cli.py.md#interface-FactoryCallError) | class | ×1 | ×1 | The factory refused an action or gave no answer. | `src/lib/factory_client/factory_cli.py:29-39` |
| [`FactoryCliMissing`](src/lib/factory_client/factory_cli.py.md#interface-FactoryCliMissing) | class | ×1 | ×2 | No factory CLI could be started. | `src/lib/factory_client/factory_cli.py:25-26` |
| [`FedFolders`](src/lib/previews/preview_plans.py.md#interface-FedFolders) | class | ×1 | ×2 | Where a preview keeps what it is fed. | `src/lib/previews/preview_plans.py:60-90` |
| [`FileRoots`](src/lib/host_files/file_roots.py.md#interface-FileRoots) | class | ×1 | ×1 |  | `src/lib/host_files/file_roots.py:69-296` |
| [`GitError`](src/lib/foundation/git.py.md#interface-GitError) | class | ×1 | ×1 | A git command failed, with git's own message (or the timeout/OS error). | `src/lib/foundation/git.py:62-63` |
| [`METHODS`](src/backend/reverse_proxy.py.md#interface-METHODS) | constant | ×1 | ×1 |  | `src/backend/reverse_proxy.py:18` |
| [`OWN_WHEEL_ATTRIBUTE`](src/frontend/lib/wheelGestures.ts.md#interface-OWN_WHEEL_ATTRIBUTE) | constant | ×1 | ×1 | Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the zoom of a desktop app alone. | `src/frontend/lib/wheelGestures.ts:5` |
| [`PostgresDataStore`](src/lib/storage/postgres_data_store.py.md#interface-PostgresDataStore) | class | ×1 | ×1 | One user's files. Every write and delete is logged for the user's devices. | `src/lib/storage/postgres_data_store.py:28-336` |
| [`PostgresFileRootRepository`](src/lib/host_files/file_roots_repository.py.md#interface-PostgresFileRootRepository) | class | ×1 | ×1 |  | `src/lib/host_files/file_roots_repository.py:40-90` |
| [`PostgresProjectRenamer`](src/lib/content/project_rename.py.md#interface-PostgresProjectRenamer) | class | ×1 | ×1 | Renames projects of one user. | `src/lib/content/project_rename.py:235-314` |
| [`PreparedEntry`](src/frontend/lib/repo-map/palette-lib.ts.md#interface-PreparedEntry) | interface | ×1 | ×3 | An entry with what every query compares, so that it is computed once. | `src/frontend/lib/repo-map/palette-lib.ts:31-41` |
| [`ProjectStore`](src/lib/content/project_store.py.md#interface-ProjectStore) | class | ×1 | ×1 | Reads and changes one user's projects. A change made while another device writes is applied to what that device stored. | `src/lib/content/project_store.py:91-449` |
| [`STATE_COLORS`](src/frontend/lib/repo-map/nodes.ts.md#interface-STATE_COLORS) | constant | ×1 | ×1 |  | `src/frontend/lib/repo-map/nodes.ts:30-35` |
| [`SearchResult`](src/frontend/lib/repo-map/palette-lib.ts.md#interface-SearchResult) | interface | ×1 | ×1 |  | `src/frontend/lib/repo-map/palette-lib.ts:20-28` |
| [`StandInScope`](src/lib/previews/preview_plans.py.md#interface-StandInScope) | class | ×1 | ×1 | What a stand-in shows and lets a preview change. | `src/lib/previews/preview_plans.py:94-121` |
| [`ThreadOwners`](src/lib/threads/thread_owners.py.md#interface-ThreadOwners) | class | ×1 | ×1 | The threads one user owns. | `src/lib/threads/thread_owners.py:115-266` |
| [`TreeEntry`](src/frontend/lib/repo-map/sidebar-lib.ts.md#interface-TreeEntry) | interface | ×1 | ×1 |  | `src/frontend/lib/repo-map/sidebar-lib.ts:5-11` |
| [`TreeRow`](src/frontend/lib/repo-map/sidebar-lib.ts.md#interface-TreeRow) | interface | ×1 | ×5 |  | `src/frontend/lib/repo-map/sidebar-lib.ts:13-17` |
| [`UiFiles`](src/backend/ui.py.md#interface-UiFiles) | class | ×1 | ×1 | The current build. Pages still open on a former build get its files while that build is kept. | `src/backend/ui.py:24-78` |
| [`UserScope`](src/lib/storage/changes.py.md#interface-UserScope) | class | ×1 | ×4 | The user, and the device (one loaded page) they act from, that database access is limited to. | `src/lib/storage/changes.py:28-69` |
| [`WORKBENCH`](src/config.py.md#interface-WORKBENCH) | constant | ×1 | ×1 |  | `src/config.py:9` |
| [`ancestorIds`](src/frontend/lib/repo-map/nodes.ts.md#interface-ancestorIds) | function | ×1 | ×2 | The directories above `id`, outermost first; [] for the root. | `src/frontend/lib/repo-map/nodes.ts:21-25` |
| [`buildTree`](src/frontend/lib/repo-map/sidebar-lib.ts.md#interface-buildTree) | function | ×1 | ×1 | Answers the root; throws for a graph without one or with a node whose directory is missing. | `src/frontend/lib/repo-map/sidebar-lib.ts:20-33` |
| [`bun_program`](src/lib/previews/preview_plans.py.md#interface-bun_program) | function | ×1 | ×1 | The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give. | `src/lib/previews/preview_plans.py:226-231` |
| [`database_url`](src/lib/storage/db_schema.py.md#interface-database_url) | function | ×1 | ×1 | *explicit_url*, else that of the environment. RuntimeError without either. | `src/lib/storage/db_schema.py:55-62` |
| [`document_folder`](src/lib/content/workbench.py.md#interface-document_folder) | function | ×1 | ×1 | The folder of document *stem* of project *slug*, ValueError when either cannot name a folder. | `src/lib/content/workbench.py:48-50` |
| [`factory_actions`](src/lib/factory_client/factory_cli.py.md#interface-factory_actions) | function | ×1 | ×1 | Each action by name: its summary, the JSON schema of its params and whether it changes anything. | `src/lib/factory_client/factory_cli.py:96-101` |
| [`finding_answers`](src/lib/threads/workspace_reviews.py.md#interface-finding_answers) | function | ×1 | ×1 | The agent's answers to the round's findings by their ids; empty until it reported. | `src/lib/threads/workspace_reviews.py:302-319` |
| [`forwardable_headers`](src/lib/foundation/upstream.py.md#interface-forwardable_headers) | function | ×1 | ×1 | *headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*. | `src/lib/foundation/upstream.py:80-83` |
| [`get_postgres_pool`](src/lib/storage/postgres_pool.py.md#interface-get_postgres_pool) | function | ×1 | ×1 |  | `src/lib/storage/postgres_pool.py:105-118` |
| [`install_stand_in`](src/lib/previews/preview_plans.py.md#interface-install_stand_in) | function | ×1 | ×1 | Put a stand-in before the factory's CLI *command* that shows and lets change only what *scope* allows. | `src/lib/previews/preview_plans.py:234-267` |
| [`machine_settings`](src/lib/foundation/machine_settings.py.md#interface-machine_settings) | function | ×1 | ×1 | Read the settings anew, waiting for a subprocess. Raises `MachineFileError` or `MachineSettingsUnavailable`. | `src/lib/foundation/machine_settings.py:40-43` |
| [`mountCanvas`](src/frontend/lib/repo-map/canvas.ts.md#interface-mountCanvas) | function | ×1 | ×1 | Draws the map into `region`, which needs a position. Returns what removes it again. | `src/frontend/lib/repo-map/canvas.ts:170-1093` |
| [`parentId`](src/frontend/lib/repo-map/nodes.ts.md#interface-parentId) | function | ×1 | ×1 | The id of the directory directly holding `id` (a node id or a path); null for the root. | `src/frontend/lib/repo-map/nodes.ts:13-18` |
| [`prepareSearch`](src/frontend/lib/repo-map/palette-lib.ts.md#interface-prepareSearch) | function | ×1 | ×2 |  | `src/frontend/lib/repo-map/palette-lib.ts:67-69` |
| [`rankEntries`](src/frontend/lib/repo-map/palette-lib.ts.md#interface-rankEntries) | function | ×1 | ×1 | Best first; none for a query without words. | `src/frontend/lib/repo-map/palette-lib.ts:72-82` |
| [`relay_websocket`](src/backend/reverse_proxy.py.md#interface-relay_websocket) | function | ×1 | ×1 | Accept *websocket* and relay both ways until either side closes, then close both. | `src/backend/reverse_proxy.py:54-65` |
| [`remove_fed_data`](src/lib/previews/preview_plans.py.md#interface-remove_fed_data) | function | ×1 | ×1 | Remove all a feeding wrote. | `src/lib/previews/preview_plans.py:176-184` |
| [`resolve_user`](src/lib/storage/identity_store.py.md#interface-resolve_user) | function | ×1 | ×1 | The user owning *login*, registered with *device_id* when new. | `src/lib/storage/identity_store.py:18-55` |
| [`resultRowHtml`](src/frontend/lib/repo-map/palette-lib.ts.md#interface-resultRowHtml) | function | ×1 | ×1 | `state` is null for an id the graph does not hold. | `src/frontend/lib/repo-map/palette-lib.ts:243-257` |
| [`stored_findings`](src/lib/threads/workspace_reviews.py.md#interface-stored_findings) | function | ×1 | ×1 | The round's findings, also those of an older round, stored as lines. | `src/lib/threads/workspace_reviews.py:288-295` |
| [`streaming_response`](src/backend/reverse_proxy.py.md#interface-streaming_response) | function | ×1 | ×1 | Relay the open *upstream* answer unbuffered, without the headers whose lowercase name *drop* refuses. | `src/backend/reverse_proxy.py:68-77` |
| [`upgrade`](src/lib/storage/db_schema.py.md#interface-upgrade) | function | ×1 | ×1 | Apply all pending steps of *directory*, by default the app's own, or none; return their names. | `src/lib/storage/db_schema.py:108-130` |
| [`user_pi_agent_dir`](src/config.py.md#interface-user_pi_agent_dir) | function | ×1 | ×3 | The user's own agent folder, also for a process that an agent session started. | `src/config.py:28-30` |
| [`visibleRows`](src/frontend/lib/repo-map/sidebar-lib.ts.md#interface-visibleRows) | function | ×1 | ×1 | The root, then depth-first the children of every open directory. | `src/frontend/lib/repo-map/sidebar-lib.ts:36-45` |

**`$`** · `src/frontend/lib/repo-map/dom.ts:4-6` · function · ×4 files · ×37 uses

```ts
export function $(selector: string, root: ParentNode = document): HTMLElement
```

Only for elements that are sure to exist: a missing one is not reported.

**`escapeHtml`** · `src/frontend/lib/repo-map/nodes.ts:53-55` · function · ×4 files · ×31 uses

```ts
export function escapeHtml(value: string): string
```

Safe as HTML text and as a quoted attribute value.

**`insertHtml`** · `src/frontend/lib/repo-map/dom.ts:9-12` · function · ×4 files · ×19 uses

```ts
export function insertHtml(element: HTMLElement, html: string): void
```

The one place HTML reaches the DOM: every string in `html` must be escaped, and markdown sanitised, before.

**`ROOT_ID`** · `src/frontend/lib/repo-map/nodes.ts:6` · constant · ×3 files · ×5 uses

```ts
export const ROOT_ID
```

**`STATE_LABELS`** · `src/frontend/lib/repo-map/nodes.ts:37-42` · constant · ×3 files · ×4 uses

```ts
export const STATE_LABELS: Readonly<Record<FileState, string>>
```

**`directoryId`** · `src/frontend/lib/repo-map/nodes.ts:8-10` · function · ×3 files · ×10 uses

```ts
export function directoryId(directoryPath: string): string
```

**`STATE_ORDER`** · `src/frontend/lib/repo-map/nodes.ts:28` · constant · ×2 files · ×4 uses

```ts
export const STATE_ORDER: readonly FileState[]
```

What needs attention first.

**`factory_call`** · `src/lib/factory_client/factory_cli.py:42-50` · function · ×2 files · ×3 uses

```python
async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any
```

The result of the factory's *action*, None when it answers nothing; *origin* is the Pi session it runs for.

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

**`write_atomically`** · `src/lib/foundation/atomic_write.py:15-32` · function · ×2 files · ×2 uses

```python
def write_atomically(path: Path, content: bytes, *, mode: int | None = None) -> None
```

Replace *path*, whose directory must exist, with *content*.

*mode* sets the permission bits exactly, regardless of the umask. Without it they are those of a plain `open`.

**`COPY_ACTIONS`** · `src/lib/previews/preview_plans.py:41` · constant · ×1 files · ×1 uses

```python
COPY_ACTIONS
```

**`ChatStore`** · `src/lib/content/chat_store.py:88-568` · class · ×1 files · ×1 uses

```python
class ChatStore
```

The chats of one user, addressed by their file name below the chat root.

**`FACTORY_CLI`** · `src/lib/previews/preview_plans.py:37` · constant · ×1 files · ×1 uses

```python
FACTORY_CLI
```

**`FactoryCallError`** · `src/lib/factory_client/factory_cli.py:29-39` · class · ×1 files · ×1 uses

```python
class FactoryCallError(RuntimeError)
```

The factory refused an action or gave no answer.

`detail` is the core's hint, if any: `{"force": true}` when the parameter `force` would allow a refused removal.

**`FactoryCliMissing`** · `src/lib/factory_client/factory_cli.py:25-26` · class · ×1 files · ×2 uses

```python
class FactoryCliMissing(RuntimeError)
```

No factory CLI could be started.

**`FedFolders`** · `src/lib/previews/preview_plans.py:60-90` · class · ×1 files · ×2 uses

```python
class FedFolders
```

Where a preview keeps what it is fed.

**`FileRoots`** · `src/lib/host_files/file_roots.py:69-296` · class · ×1 files · ×1 uses

```python
class FileRoots
```

**`GitError`** · `src/lib/foundation/git.py:62-63` · class · ×1 files · ×1 uses

```python
class GitError(RuntimeError)
```

A git command failed, with git's own message (or the timeout/OS error).

**`METHODS`** · `src/backend/reverse_proxy.py:18` · constant · ×1 files · ×1 uses

```python
METHODS
```

**`OWN_WHEEL_ATTRIBUTE`** · `src/frontend/lib/wheelGestures.ts:5` · constant · ×1 files · ×1 uses

```ts
export const OWN_WHEEL_ATTRIBUTE
```

Marks an element that zooms itself: Ctrl+wheel and pinches inside it leave the zoom of a desktop app alone.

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

**`PreparedEntry`** · `src/frontend/lib/repo-map/palette-lib.ts:31-41` · interface · ×1 files · ×3 uses

```ts
export interface PreparedEntry
```

An entry with what every query compares, so that it is computed once.

**`ProjectStore`** · `src/lib/content/project_store.py:91-449` · class · ×1 files · ×1 uses

```python
class ProjectStore
```

Reads and changes one user's projects. A change made while another device writes is applied to what that device stored.

**`STATE_COLORS`** · `src/frontend/lib/repo-map/nodes.ts:30-35` · constant · ×1 files · ×1 uses

```ts
export const STATE_COLORS: Readonly<Record<FileState, string>>
```

**`SearchResult`** · `src/frontend/lib/repo-map/palette-lib.ts:20-28` · interface · ×1 files · ×1 uses

```ts
export interface SearchResult
```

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

**`ThreadOwners`** · `src/lib/threads/thread_owners.py:115-266` · class · ×1 files · ×1 uses

```python
class ThreadOwners
```

The threads one user owns.

**`TreeEntry`** · `src/frontend/lib/repo-map/sidebar-lib.ts:5-11` · interface · ×1 files · ×1 uses

```ts
export interface TreeEntry
```

**`TreeRow`** · `src/frontend/lib/repo-map/sidebar-lib.ts:13-17` · interface · ×1 files · ×5 uses

```ts
export interface TreeRow
```

**`UiFiles`** · `src/backend/ui.py:24-78` · class · ×1 files · ×1 uses

```python
class UiFiles(StaticFiles)
```

The current build. Pages still open on a former build get its files while that build is kept.

**`UserScope`** · `src/lib/storage/changes.py:28-69` · class · ×1 files · ×4 uses

```python
class UserScope
```

The user, and the device (one loaded page) they act from, that database access is limited to.

**`WORKBENCH`** · `src/config.py:9` · constant · ×1 files · ×1 uses

```python
WORKBENCH
```

**`ancestorIds`** · `src/frontend/lib/repo-map/nodes.ts:21-25` · function · ×1 files · ×2 uses

```ts
export function ancestorIds(id: string): string[]
```

The directories above `id`, outermost first; [] for the root.

**`buildTree`** · `src/frontend/lib/repo-map/sidebar-lib.ts:20-33` · function · ×1 files · ×1 uses

```ts
export function buildTree(graph: MapGraph): TreeEntry
```

Answers the root; throws for a graph without one or with a node whose directory is missing.

**`bun_program`** · `src/lib/previews/preview_plans.py:226-231` · function · ×1 files · ×1 uses

```python
def bun_program(path: str) -> str
```

The bun program itself on *path*: a version manager's shim needs a PATH the stand-in does not give.

**`database_url`** · `src/lib/storage/db_schema.py:55-62` · function · ×1 files · ×1 uses

```python
def database_url(explicit_url: str | None = None) -> str
```

*explicit_url*, else that of the environment. RuntimeError without either.

**`document_folder`** · `src/lib/content/workbench.py:48-50` · function · ×1 files · ×1 uses

```python
def document_folder(root: Path, kind: Kind, slug: str, stem: str) -> Path
```

The folder of document *stem* of project *slug*, ValueError when either cannot name a folder.

**`factory_actions`** · `src/lib/factory_client/factory_cli.py:96-101` · function · ×1 files · ×1 uses

```python
async def factory_actions() -> dict[str, Any]
```

Each action by name: its summary, the JSON schema of its params and whether it changes anything.

**`finding_answers`** · `src/lib/threads/workspace_reviews.py:302-319` · function · ×1 files · ×1 uses

```python
def finding_answers(row: dict) -> dict[str, FindingAnswer]
```

The agent's answers to the round's findings by their ids; empty until it reported.

**`forwardable_headers`** · `src/lib/foundation/upstream.py:80-83` · function · ×1 files · ×1 uses

```python
def forwardable_headers(headers: Iterable[tuple[str, str]], dropped: frozenset[str] = frozenset()) -> list[tuple[str, str]]
```

*headers* of a proxied message without the hop-by-hop fields and the lowercase names in *dropped*.

**`get_postgres_pool`** · `src/lib/storage/postgres_pool.py:105-118` · function · ×1 files · ×1 uses

```python
def get_postgres_pool() -> ConnectionPool
```

**`install_stand_in`** · `src/lib/previews/preview_plans.py:234-267` · function · ×1 files · ×1 uses

```python
def install_stand_in(command: list[str], folders: FedFolders, scope: StandInScope) -> None
```

Put a stand-in before the factory's CLI *command* that shows and lets change only what *scope* allows.

**`machine_settings`** · `src/lib/foundation/machine_settings.py:40-43` · function · ×1 files · ×1 uses

```python
def machine_settings() -> MachineSettings
```

Read the settings anew, waiting for a subprocess. Raises `MachineFileError` or `MachineSettingsUnavailable`.

**`mountCanvas`** · `src/frontend/lib/repo-map/canvas.ts:170-1093` · function · ×1 files · ×1 uses

```ts
export function mountCanvas(region: HTMLElement, app: CanvasHost, { hasFitKey = false }: CanvasOptions = {}): () => void
```

Draws the map into `region`, which needs a position. Returns what removes it again.

**`parentId`** · `src/frontend/lib/repo-map/nodes.ts:13-18` · function · ×1 files · ×1 uses

```ts
export function parentId(id: string): string | null
```

The id of the directory directly holding `id` (a node id or a path); null for the root.

**`prepareSearch`** · `src/frontend/lib/repo-map/palette-lib.ts:67-69` · function · ×1 files · ×2 uses

```ts
export function prepareSearch(entries: readonly SearchEntry[]): PreparedEntry[]
```

**`rankEntries`** · `src/frontend/lib/repo-map/palette-lib.ts:72-82` · function · ×1 files · ×1 uses

```ts
export function rankEntries(prepared: readonly PreparedEntry[], query: string, limit = Number.POSITIVE_INFINITY): SearchResult[]
```

Best first; none for a query without words.

**`relay_websocket`** · `src/backend/reverse_proxy.py:54-65` · function · ×1 files · ×1 uses

```python
async def relay_websocket(websocket: WebSocket, upstream: ClientConnection) -> None
```

Accept *websocket* and relay both ways until either side closes, then close both.

**`remove_fed_data`** · `src/lib/previews/preview_plans.py:176-184` · function · ×1 files · ×1 uses

```python
def remove_fed_data(folders: FedFolders) -> None
```

Remove all a feeding wrote.

**`resolve_user`** · `src/lib/storage/identity_store.py:18-55` · function · ×1 files · ×1 uses

```python
def resolve_user(pool: ConnectionPool, login: str, device_id: UUID | None) -> UUID
```

The user owning *login*, registered with *device_id* when new.

Refreshes the device every `DEVICE_SEEN_INTERVAL` and then removes the user's devices unseen for `DEVICE_RETENTION`.

**`resultRowHtml`** · `src/frontend/lib/repo-map/palette-lib.ts:243-257` · function · ×1 files · ×1 uses

```ts
export function resultRowHtml(result: SearchResult, state: FileState | null, rowIndex: number, rowId: string): string
```

`state` is null for an id the graph does not hold.

**`stored_findings`** · `src/lib/threads/workspace_reviews.py:288-295` · function · ×1 files · ×1 uses

```python
def stored_findings(row: dict) -> list[WorkspaceFinding]
```

The round's findings, also those of an older round, stored as lines.

**`streaming_response`** · `src/backend/reverse_proxy.py:68-77` · function · ×1 files · ×1 uses

```python
def streaming_response(upstream: httpx.Response, drop: Callable[[str], bool] | None = None) -> StreamingResponse
```

Relay the open *upstream* answer unbuffered, without the headers whose lowercase name *drop* refuses.

**`upgrade`** · `src/lib/storage/db_schema.py:108-130` · function · ×1 files · ×1 uses

```python
def upgrade(url: str, directory: Path | None = None) -> list[str]
```

Apply all pending steps of *directory*, by default the app's own, or none; return their names.

RuntimeError when an applied one was edited, or the database misses steps the base replaced.

**`user_pi_agent_dir`** · `src/config.py:28-30` · function · ×1 files · ×3 uses

```python
def user_pi_agent_dir() -> Path
```

The user's own agent folder, also for a process that an agent session started.

**`visibleRows`** · `src/frontend/lib/repo-map/sidebar-lib.ts:36-45` · function · ×1 files · ×1 uses

```ts
export function visibleRows(root: TreeEntry, openIds: ReadonlySet<string>): TreeRow[]
```

The root, then depth-first the children of every open directory.
