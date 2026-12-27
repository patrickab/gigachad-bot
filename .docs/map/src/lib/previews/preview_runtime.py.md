# `src/lib/previews/preview_runtime.py`

The machinery every kind of preview runs on: processes on loopback ports with a database and a data folder of their own.

## Directory

- [`src/lib/previews/`](../previews.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/addresses.py`](../foundation/addresses.py.md)
- [`src/lib/foundation/atomic_write.py`](../foundation/atomic_write.py.md)
- [`src/lib/foundation/heavy_jobs.py`](../foundation/heavy_jobs.py.md)
- [`src/lib/foundation/machine_settings.py`](../foundation/machine_settings.py.md)
- [`src/lib/foundation/ttl_cache.py`](../foundation/ttl_cache.py.md)
- [`src/lib/storage/db_schema.py`](../storage/db_schema.py.md)

## Imported by

- [`src/backend/routes/factory.py`](../../backend/routes/factory.py.md)
- [`src/backend/routes/factory_preview.py`](../../backend/routes/factory_preview.py.md)
- [`src/backend/routes/thread_workspace.py`](../../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/upstream.py`](../../backend/routes/upstream.py.md)
- [`src/lib/previews/app_slots.py`](app_slots.py.md)
- [`src/lib/previews/factory_preview.py`](factory_preview.py.md)
- [`src/lib/previews/preview_cleanup.py`](preview_cleanup.py.md)
- [`src/lib/previews/preview_plans.py`](preview_plans.py.md)
- [`src/lib/previews/workspace_preview.py`](workspace_preview.py.md)
- [`src/lib/threads/decision_asks.py`](../threads/decision_asks.py.md)
- [`src/lib/threads/spare_threads.py`](../threads/spare_threads.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](../threads/workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewError`](#interface-PreviewError) | class | ×10 | ×62 | A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why. | `src/lib/previews/preview_runtime.py:101-102` |
| [`PreviewNotConfigured`](#interface-PreviewNotConfigured) | class | ×4 | ×9 | The workspace's `factory.yaml` has no `preview` section. | `src/lib/previews/preview_runtime.py:109-110` |
| [`PreviewState`](#interface-PreviewState) | class | ×4 | ×8 | What `state.json` keeps of a preview. | `src/lib/previews/preview_runtime.py:264-282` |
| [`preview_directory`](#interface-preview_directory) | function | ×4 | ×13 |  | `src/lib/previews/preview_runtime.py:515-516` |
| [`state_root`](#interface-state_root) | function | ×4 | ×8 |  | `src/lib/previews/preview_runtime.py:511-512` |
| [`stop_preview`](#interface-stop_preview) | function | ×4 | ×5 | End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory. | `src/lib/previews/preview_runtime.py:434-443` |
| [`PreviewConfig`](#interface-PreviewConfig) | class | ×3 | ×17 | The `preview` section of `factory.yaml`. | `src/lib/previews/preview_runtime.py:193-250` |
| [`create_empty_database`](#interface-create_empty_database) | function | ×3 | ×4 | Make *database*, replacing one a crashed start left. | `src/lib/previews/preview_runtime.py:369-371` |
| [`drop_database`](#interface-drop_database) | function | ×3 | ×4 |  | `src/lib/previews/preview_runtime.py:374-375` |
| [`new_state`](#interface-new_state) | function | ×3 | ×3 | The record of a preview under *key* that runs nothing yet: its ports taken, its URLs filled, its database named but not… | `src/lib/previews/preview_runtime.py:337-353` |
| [`preview_lock`](#interface-preview_lock) | function | ×3 | ×13 | Hold the preview *key* alone. Never take it while holding `shared_lock` or another preview's. | `src/lib/previews/preview_runtime.py:530-536` |
| [`read_preview_config`](#interface-read_preview_config) | function | ×3 | ×6 | The `preview` section of the workspace's `factory.yaml`, placeholders as written. | `src/lib/previews/preview_runtime.py:486-495` |
| [`shared_lock`](#interface-shared_lock) | function | ×3 | ×10 | Hold the lock all previews share, so no two take the same port. Nothing slow runs under it. | `src/lib/previews/preview_runtime.py:520-526` |
| [`write_state`](#interface-write_state) | function | ×3 | ×26 | Replace the task's `state.json` in one step: a reader never sees half a file. | `src/lib/previews/preview_runtime.py:554-557` |
| [`DIRECT_OPENER`](#interface-DIRECT_OPENER) | constant | ×2 | ×2 |  | `src/lib/previews/preview_runtime.py:96` |
| [`PREVIEW_ID`](#interface-PREVIEW_ID) | constant | ×2 | ×2 |  | `src/lib/previews/preview_runtime.py:90` |
| [`Preview`](#interface-Preview) | class | ×2 | ×8 | A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail. | `src/lib/previews/preview_runtime.py:123-128` |
| [`ProcessState`](#interface-ProcessState) | class | ×2 | ×3 | A started process. `pid` is also its process group and session, `start_ticks` tells it from a later process with the… | `src/lib/previews/preview_runtime.py:253-261` |
| [`REVIEW_KEY_PREFIX`](#interface-REVIEW_KEY_PREFIX) | constant | ×2 | ×3 |  | `src/lib/previews/preview_runtime.py:88` |
| [`allocate_ports`](#interface-allocate_ports) | function | ×2 | ×3 | A free port of `PREVIEW_PORTS` per name: one no recorded preview holds and nothing listens on. | `src/lib/previews/preview_runtime.py:569-581` |
| [`current_boot_id`](#interface-current_boot_id) | function | ×2 | ×3 |  | `src/lib/previews/preview_runtime.py:627-628` |
| [`database_name`](#interface-database_name) | function | ×2 | ×2 | The database of the preview under state key *key*. | `src/lib/previews/preview_runtime.py:356-358` |
| [`ended_error`](#interface-ended_error) | function | ×2 | ×2 |  | `src/lib/previews/preview_runtime.py:753-754` |
| [`ended_process`](#interface-ended_process) | function | ×2 | ×5 | The first recorded process of *state* that no longer runs. | `src/lib/previews/preview_runtime.py:748-750` |
| [`fill_placeholders`](#interface-fill_placeholders) | function | ×2 | ×7 |  | `src/lib/previews/preview_runtime.py:560-566` |
| [`placeholder_values`](#interface-placeholder_values) | function | ×2 | ×6 |  | `src/lib/previews/preview_runtime.py:378-383` |
| [`preview_processes`](#interface-preview_processes) | function | ×2 | ×6 |  | `src/lib/previews/preview_runtime.py:332-334` |
| [`preview_status`](#interface-preview_status) | function | ×2 | ×4 | The preview as the browser sees it, its URL on the preview gate. | `src/lib/previews/preview_runtime.py:757-762` |
| [`read_log_tail`](#interface-read_log_tail) | function | ×2 | ×2 | The end of the log file *log* as a suffix for an error message, empty without output. | `src/lib/previews/preview_runtime.py:736-745` |
| [`read_state_if_readable`](#interface-read_state_if_readable) | function | ×2 | ×2 | The task's state, None when it cannot be read: one bad file must not block every other preview's start. | `src/lib/previews/preview_runtime.py:546-551` |
| [`reap_children`](#interface-reap_children) | function | ×2 | ×10 | Collect the ended processes this worker started, so they do not stay behind as zombies. | `src/lib/previews/preview_runtime.py:620-624` |
| [`spawn_process`](#interface-spawn_process) | function | ×2 | ×2 | Start *argv* in *workspace* as the leader of a new session, its output going to *log*. | `src/lib/previews/preview_runtime.py:606-617` |
| [`start_processes`](#interface-start_processes) | function | ×2 | ×3 | Run *config*'s setup in *workdir*, then start its processes there, each recorded in *state* as it starts. | `src/lib/previews/preview_runtime.py:404-431` |
| [`still_runs`](#interface-still_runs) | function | ×2 | ×2 | Whether the recorded *process* itself still runs: same boot, same start time, not a zombie. | `src/lib/previews/preview_runtime.py:642-645` |
| [`AppConfig`](#interface-AppConfig) | class | ×1 | ×3 | An app agents can claim (`lib.previews.app_slots`): *processes* of the section under a name, *description* is all they… | `src/lib/previews/preview_runtime.py:175-187` |
| [`CONFIG_NAME`](#interface-CONFIG_NAME) | constant | ×1 | ×1 |  | `src/lib/previews/preview_runtime.py:66` |
| [`LOOPBACK`](#interface-LOOPBACK) | constant | ×1 | ×1 |  | `src/lib/previews/preview_runtime.py:72` |
| [`NoFreePreviewPort`](#interface-NoFreePreviewPort) | class | ×1 | ×1 | Every port of `PREVIEW_PORTS` is held or listened on. | `src/lib/previews/preview_runtime.py:105-106` |
| [`PreviewProcess`](#interface-PreviewProcess) | class | ×1 | ×3 | One process of a preview. Its `name` picks its port (`{port.&lt;name>}`), `ready_url` answers once it serves. | `src/lib/previews/preview_runtime.py:131-142` |
| [`STAND_IN_FOLDER`](#interface-STAND_IN_FOLDER) | constant | ×1 | ×2 |  | `src/lib/previews/preview_runtime.py:78` |
| [`database_keys`](#interface-database_keys) | function | ×1 | ×1 | The state keys starting with *key_prefix* that have a database on the previews' server, with or without a state. | `src/lib/previews/preview_runtime.py:361-366` |
| [`end_processes`](#interface-end_processes) | function | ×1 | ×3 | End the process groups of *state*: SIGTERM, then SIGKILL to what is left. | `src/lib/previews/preview_runtime.py:709-715` |
| [`loopback_status`](#interface-loopback_status) | function | ×1 | ×1 |  | `src/lib/previews/preview_runtime.py:765-780` |
| [`move_onto`](#interface-move_onto) | function | ×1 | ×1 |  | `src/lib/previews/preview_runtime.py:325-329` |
| [`own_groups`](#interface-own_groups) | function | ×1 | ×1 | The process groups of *state* that may be signalled. | `src/lib/previews/preview_runtime.py:648-661` |
| [`preview_gate_url`](#interface-preview_gate_url) | function | ×1 | ×1 | Base URL the browser reaches the preview gate at: `GIGACHAD_PREVIEW_URL`, else the machine's address of the gate. | `src/lib/previews/preview_runtime.py:295-306` |
| [`preview_server_url`](#interface-preview_server_url) | function | ×1 | ×1 | The development database: its server holds every preview's database. The backend's own database when… | `src/lib/previews/preview_runtime.py:446-449` |
| [`process_environment`](#interface-process_environment) | function | ×1 | ×2 | All a preview's process gets: few inherited variables, a small pool and the section's `env`, its names marked as… | `src/lib/previews/preview_runtime.py:386-401` |
| [`process_stat`](#interface-process_stat) | function | ×1 | ×1 | State letter, process group and start time (clock ticks since boot) of *pid*, None when there is no such process. | `src/lib/previews/preview_runtime.py:631-639` |
| [`read_factory_document`](#interface-read_factory_document) | function | ×1 | ×1 | The parsed `factory.yaml` *file*, empty when there is none. | `src/lib/previews/preview_runtime.py:498-508` |
| [`read_state`](#interface-read_state) | function | ×1 | ×4 |  | `src/lib/previews/preview_runtime.py:539-543` |
| [`responds`](#interface-responds) | function | ×1 | ×1 |  | `src/lib/previews/preview_runtime.py:726-733` |
| [`run_setup`](#interface-run_setup) | function | ×1 | ×1 | Run the setup *commands* in turn in *checkout*, output to *log*. `PreviewError` with the log tail on a failure. | `src/lib/previews/preview_runtime.py:467-483` |
| [`signal_groups`](#interface-signal_groups) | function | ×1 | ×1 |  | `src/lib/previews/preview_runtime.py:692-695` |
| [`tear_down`](#interface-tear_down) | function | ×1 | ×3 | End the processes of *state*, drop its database, then remove its directory and with it the state. | `src/lib/previews/preview_runtime.py:718-723` |
| [`through_gate`](#interface-through_gate) | function | ×1 | ×3 | Move a preview's loopback URL onto the preview gate, keeping path and query. Any other URL stays as it is. | `src/lib/previews/preview_runtime.py:320-322` |
| [`wait_until_gone`](#interface-wait_until_gone) | function | ×1 | ×1 |  | `src/lib/previews/preview_runtime.py:698-706` |
| [`AppName`](#interface-AppName) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:190` |
| [`AppVersion`](#interface-AppVersion) | class | ×0 | ×0 | How an app proves which commit it serves: *file* gets *content* with `{commit}` filled, *url* then answers it. | `src/lib/previews/preview_runtime.py:167-172` |
| [`Argv`](#interface-Argv) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:119` |
| [`ConfigModel`](#interface-ConfigModel) | class | ×0 | ×0 | A part of `factory.yaml`. Keys this module does not know are ignored. | `src/lib/previews/preview_runtime.py:113-116` |
| [`DATABASE_CONNECT_TIMEOUT_SECONDS`](#interface-DATABASE_CONNECT_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:86` |
| [`DATABASE_PREFIX`](#interface-DATABASE_PREFIX) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:71` |
| [`INHERITED_ENVIRONMENT`](#interface-INHERITED_ENVIRONMENT) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:74` |
| [`KILL_WAIT_SECONDS`](#interface-KILL_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:82` |
| [`LOG_TAIL_BYTES`](#interface-LOG_TAIL_BYTES) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:83` |
| [`LivePreview`](#interface-LivePreview) | class | ×0 | ×0 | What a workspace's live preview runs instead, in the worktree itself so edits reload. | `src/lib/previews/preview_runtime.py:145-157` |
| [`MACHINE_GATE_MAX_AGE_SECONDS`](#interface-MACHINE_GATE_MAX_AGE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:68` |
| [`MachineSettingsFailure`](#interface-MachineSettingsFailure) | class | ×0 | ×0 | Why the machine's settings could not be read. | `src/lib/previews/preview_runtime.py:286-289` |
| [`POOL_ENVIRONMENT`](#interface-POOL_ENVIRONMENT) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:76` |
| [`PREVIEW_DATABASE_VARIABLE`](#interface-PREVIEW_DATABASE_VARIABLE) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:69` |
| [`PortName`](#interface-PortName) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:120` |
| [`READY_REQUEST_TIMEOUT_SECONDS`](#interface-READY_REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:79` |
| [`SETUP_TIMEOUT_SECONDS`](#interface-SETUP_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:84` |
| [`SyncRule`](#interface-SyncRule) | class | ×0 | ×0 | Brings installed packages in line, in place: *run* when a file matching *when* changed. | `src/lib/previews/preview_runtime.py:160-164` |
| [`TERMINATE_WAIT_SECONDS`](#interface-TERMINATE_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:81` |

<a id="interface-PreviewError"></a>

**`PreviewError`** · `src/lib/previews/preview_runtime.py:101-102` · class · ×10 files · ×62 uses

```python
class PreviewError(RuntimeError)
```

A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why.

<a id="interface-PreviewNotConfigured"></a>

**`PreviewNotConfigured`** · `src/lib/previews/preview_runtime.py:109-110` · class · ×4 files · ×9 uses

```python
class PreviewNotConfigured(LookupError)
```

The workspace's `factory.yaml` has no `preview` section.

<a id="interface-PreviewState"></a>

**`PreviewState`** · `src/lib/previews/preview_runtime.py:264-282` · class · ×4 files · ×8 uses

```python
class PreviewState(BaseModel)
```

What `state.json` keeps of a preview.

- `task_id` is the state key: a task's id for its UI preview, `review-<wave id>` for the wave's review preview
- `ports` holds every process name and `extra_ports`, `processes` those started so far
- `review_url` is the URL on the preview's own gate, when it runs one (review and live previews)

<a id="interface-preview_directory"></a>

**`preview_directory`** · `src/lib/previews/preview_runtime.py:515-516` · function · ×4 files · ×13 uses

```python
def preview_directory(task_id: str) -> Path
```

<a id="interface-state_root"></a>

**`state_root`** · `src/lib/previews/preview_runtime.py:511-512` · function · ×4 files · ×8 uses

```python
def state_root() -> Path
```

<a id="interface-stop_preview"></a>

**`stop_preview`** · `src/lib/previews/preview_runtime.py:434-443` · function · ×4 files · ×5 uses

```python
def stop_preview(task_id: str) -> None
```

End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory.

Nothing to stop is fine. `PreviewError` when the database cannot be dropped: the state stays for another try.

<a id="interface-PreviewConfig"></a>

**`PreviewConfig`** · `src/lib/previews/preview_runtime.py:193-250` · class · ×3 files · ×17 uses

```python
class PreviewConfig(ConfigModel)
```

The `preview` section of `factory.yaml`.

- `extra_ports` names ports a process listens on besides its own; `review_gate` runs only in a review preview
  and a workspace's live preview
- `app`: the repository offers a workspace's live preview as the whole window; `live` its variants

<a id="interface-create_empty_database"></a>

**`create_empty_database`** · `src/lib/previews/preview_runtime.py:369-371` · function · ×3 files · ×4 uses

```python
def create_empty_database(database: str) -> None
```

Make *database*, replacing one a crashed start left.

<a id="interface-drop_database"></a>

**`drop_database`** · `src/lib/previews/preview_runtime.py:374-375` · function · ×3 files · ×4 uses

```python
def drop_database(database: str) -> None
```

<a id="interface-new_state"></a>

**`new_state`** · `src/lib/previews/preview_runtime.py:337-353` · function · ×3 files · ×3 uses

```python
def new_state(key: str, config: PreviewConfig, paths: dict[str, str], with_review_gate: bool) -> PreviewState
```

The record of a preview under *key* that runs nothing yet: its ports taken, its URLs filled, its database
named but not made. Hold `shared_lock` until the state is written: only a written state holds its ports.

*paths* are the path placeholders (`repo_path`, `worktree_path`) and their values.

<a id="interface-preview_lock"></a>

**`preview_lock`** · `src/lib/previews/preview_runtime.py:530-536` · function · ×3 files · ×13 uses

```python
def preview_lock(key: str) -> Iterator[None]
```

Hold the preview *key* alone. Never take it while holding `shared_lock` or another preview's.

<a id="interface-read_preview_config"></a>

**`read_preview_config`** · `src/lib/previews/preview_runtime.py:486-495` · function · ×3 files · ×6 uses

```python
def read_preview_config(workspace: Path) -> PreviewConfig
```

The `preview` section of the workspace's `factory.yaml`, placeholders as written.

<a id="interface-shared_lock"></a>

**`shared_lock`** · `src/lib/previews/preview_runtime.py:520-526` · function · ×3 files · ×10 uses

```python
def shared_lock() -> Iterator[None]
```

Hold the lock all previews share, so no two take the same port. Nothing slow runs under it.

<a id="interface-write_state"></a>

**`write_state`** · `src/lib/previews/preview_runtime.py:554-557` · function · ×3 files · ×26 uses

```python
def write_state(state: PreviewState) -> None
```

Replace the task's `state.json` in one step: a reader never sees half a file.

<a id="interface-DIRECT_OPENER"></a>

**`DIRECT_OPENER`** · `src/lib/previews/preview_runtime.py:96` · constant · ×2 files · ×2 uses

```python
DIRECT_OPENER
```

<a id="interface-PREVIEW_ID"></a>

**`PREVIEW_ID`** · `src/lib/previews/preview_runtime.py:90` · constant · ×2 files · ×2 uses

```python
PREVIEW_ID
```

<a id="interface-Preview"></a>

**`Preview`** · `src/lib/previews/preview_runtime.py:123-128` · class · ×2 files · ×8 uses

```python
class Preview(BaseModel)
```

A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail.

<a id="interface-ProcessState"></a>

**`ProcessState`** · `src/lib/previews/preview_runtime.py:253-261` · class · ×2 files · ×3 uses

```python
class ProcessState(BaseModel)
```

A started process. `pid` is also its process group and session, `start_ticks` tells it from a later process
with the same pid.

<a id="interface-REVIEW_KEY_PREFIX"></a>

**`REVIEW_KEY_PREFIX`** · `src/lib/previews/preview_runtime.py:88` · constant · ×2 files · ×3 uses

```python
REVIEW_KEY_PREFIX
```

<a id="interface-allocate_ports"></a>

**`allocate_ports`** · `src/lib/previews/preview_runtime.py:569-581` · function · ×2 files · ×3 uses

```python
def allocate_ports(names: list[str]) -> dict[str, int]
```

A free port of `PREVIEW_PORTS` per name: one no recorded preview holds and nothing listens on.

<a id="interface-current_boot_id"></a>

**`current_boot_id`** · `src/lib/previews/preview_runtime.py:627-628` · function · ×2 files · ×3 uses

```python
def current_boot_id() -> str
```

<a id="interface-database_name"></a>

**`database_name`** · `src/lib/previews/preview_runtime.py:356-358` · function · ×2 files · ×2 uses

```python
def database_name(key: str) -> str
```

The database of the preview under state key *key*.

<a id="interface-ended_error"></a>

**`ended_error`** · `src/lib/previews/preview_runtime.py:753-754` · function · ×2 files · ×2 uses

```python
def ended_error(process: ProcessState) -> str
```

<a id="interface-ended_process"></a>

**`ended_process`** · `src/lib/previews/preview_runtime.py:748-750` · function · ×2 files · ×5 uses

```python
def ended_process(state: PreviewState) -> ProcessState | None
```

The first recorded process of *state* that no longer runs.

<a id="interface-fill_placeholders"></a>

**`fill_placeholders`** · `src/lib/previews/preview_runtime.py:560-566` · function · ×2 files · ×7 uses

```python
def fill_placeholders(template: str, values: dict[str, str]) -> str
```

<a id="interface-placeholder_values"></a>

**`placeholder_values`** · `src/lib/previews/preview_runtime.py:378-383` · function · ×2 files · ×6 uses

```python
def placeholder_values(state: PreviewState, paths: dict[str, str]) -> dict[str, str]
```

<a id="interface-preview_processes"></a>

**`preview_processes`** · `src/lib/previews/preview_runtime.py:332-334` · function · ×2 files · ×6 uses

```python
def preview_processes(config: PreviewConfig, with_review_gate: bool) -> list[PreviewProcess]
```

<a id="interface-preview_status"></a>

**`preview_status`** · `src/lib/previews/preview_runtime.py:757-762` · function · ×2 files · ×4 uses

```python
def preview_status(state: PreviewState) -> Preview
```

The preview as the browser sees it, its URL on the preview gate.

<a id="interface-read_log_tail"></a>

**`read_log_tail`** · `src/lib/previews/preview_runtime.py:736-745` · function · ×2 files · ×2 uses

```python
def read_log_tail(log: str) -> str
```

The end of the log file *log* as a suffix for an error message, empty without output.

<a id="interface-read_state_if_readable"></a>

**`read_state_if_readable`** · `src/lib/previews/preview_runtime.py:546-551` · function · ×2 files · ×2 uses

```python
def read_state_if_readable(task_id: str) -> PreviewState | None
```

The task's state, None when it cannot be read: one bad file must not block every other preview's start.

<a id="interface-reap_children"></a>

**`reap_children`** · `src/lib/previews/preview_runtime.py:620-624` · function · ×2 files · ×10 uses

```python
def reap_children() -> None
```

Collect the ended processes this worker started, so they do not stay behind as zombies.

<a id="interface-spawn_process"></a>

**`spawn_process`** · `src/lib/previews/preview_runtime.py:606-617` · function · ×2 files · ×2 uses

```python
def spawn_process(name: str, argv: list[str], ready_url: str, workspace: Path, environment: dict[str, str], log: Path) -> ProcessState
```

Start *argv* in *workspace* as the leader of a new session, its output going to *log*.

<a id="interface-start_processes"></a>

**`start_processes`** · `src/lib/previews/preview_runtime.py:404-431` · function · ×2 files · ×3 uses

```python
def start_processes(
    state: PreviewState, config: PreviewConfig, workdir: Path, paths: dict[str, str], with_review_gate: bool,
) -> None
```

Run *config*'s setup in *workdir*, then start its processes there, each recorded in *state* as it starts.

`PreviewError` when a step fails; what started by then keeps running for the caller to end.

<a id="interface-still_runs"></a>

**`still_runs`** · `src/lib/previews/preview_runtime.py:642-645` · function · ×2 files · ×2 uses

```python
def still_runs(state: PreviewState, process: ProcessState) -> bool
```

Whether the recorded *process* itself still runs: same boot, same start time, not a zombie.

<a id="interface-AppConfig"></a>

**`AppConfig`** · `src/lib/previews/preview_runtime.py:175-187` · class · ×1 files · ×3 uses

```python
class AppConfig(ConfigModel)
```

An app agents can claim (`lib.previews.app_slots`): *processes* of the section under a name, *description* is all they see.

`argv` replaces the argv of the processes it names, `on_claim` runs for every new claimant after its data is reset.

<a id="interface-CONFIG_NAME"></a>

**`CONFIG_NAME`** · `src/lib/previews/preview_runtime.py:66` · constant · ×1 files · ×1 uses

```python
CONFIG_NAME
```

<a id="interface-LOOPBACK"></a>

**`LOOPBACK`** · `src/lib/previews/preview_runtime.py:72` · constant · ×1 files · ×1 uses

```python
LOOPBACK
```

<a id="interface-NoFreePreviewPort"></a>

**`NoFreePreviewPort`** · `src/lib/previews/preview_runtime.py:105-106` · class · ×1 files · ×1 uses

```python
class NoFreePreviewPort(PreviewError)
```

Every port of `PREVIEW_PORTS` is held or listened on.

<a id="interface-PreviewProcess"></a>

**`PreviewProcess`** · `src/lib/previews/preview_runtime.py:131-142` · class · ×1 files · ×3 uses

```python
class PreviewProcess(ConfigModel)
```

One process of a preview. Its `name` picks its port (`{port.<name>}`), `ready_url` answers once it serves.

In an app slot (`lib.previews.app_slots`), `keeps_running` lets it serve one claimant after the other: it reloads changed files
by itself and holds no data. `restart_on` names the files whose change restarts it even so; unset, any file's does.

<a id="interface-STAND_IN_FOLDER"></a>

**`STAND_IN_FOLDER`** · `src/lib/previews/preview_runtime.py:78` · constant · ×1 files · ×2 uses

```python
STAND_IN_FOLDER
```

<a id="interface-database_keys"></a>

**`database_keys`** · `src/lib/previews/preview_runtime.py:361-366` · function · ×1 files · ×1 uses

```python
def database_keys(key_prefix: str) -> set[str]
```

The state keys starting with *key_prefix* that have a database on the previews' server, with or without a state.

<a id="interface-end_processes"></a>

**`end_processes`** · `src/lib/previews/preview_runtime.py:709-715` · function · ×1 files · ×3 uses

```python
def end_processes(state: PreviewState) -> None
```

End the process groups of *state*: SIGTERM, then SIGKILL to what is left.

<a id="interface-loopback_status"></a>

**`loopback_status`** · `src/lib/previews/preview_runtime.py:765-780` · function · ×1 files · ×1 uses

```python
def loopback_status(state: PreviewState) -> Preview
```

<a id="interface-move_onto"></a>

**`move_onto`** · `src/lib/previews/preview_runtime.py:325-329` · function · ×1 files · ×1 uses

```python
def move_onto(url: str, gate_url: str) -> str
```

<a id="interface-own_groups"></a>

**`own_groups`** · `src/lib/previews/preview_runtime.py:648-661` · function · ×1 files · ×1 uses

```python
def own_groups(state: PreviewState) -> list[int]
```

The process groups of *state* that may be signalled.

None from another boot, and none whose pid now belongs to a later process. A leader that is gone leaves its
group to what it started (`npm exec` and the server under it): the kernel keeps that id from new processes.

<a id="interface-preview_gate_url"></a>

**`preview_gate_url`** · `src/lib/previews/preview_runtime.py:295-306` · function · ×1 files · ×1 uses

```python
def preview_gate_url() -> str
```

Base URL the browser reaches the preview gate at: `GIGACHAD_PREVIEW_URL`, else the machine's address of the gate.

`PreviewError` when the variable is unset and the machine's settings cannot be read.

<a id="interface-preview_server_url"></a>

**`preview_server_url`** · `src/lib/previews/preview_runtime.py:446-449` · function · ×1 files · ×1 uses

```python
def preview_server_url() -> str
```

The development database: its server holds every preview's database. The backend's own database when
`GIGACHAD_PREVIEW_DATABASE_URL` is unset.

<a id="interface-process_environment"></a>

**`process_environment`** · `src/lib/previews/preview_runtime.py:386-401` · function · ×1 files · ×2 uses

```python
def process_environment(config: PreviewConfig, values: dict[str, str]) -> dict[str, str]
```

All a preview's process gets: few inherited variables, a small pool and the section's `env`, its names marked as sandboxed.

`STAND_IN_FOLDER` comes first on PATH: it exists in a claimed app (`factory/preview_sample_plan.py`) and in a preview
fed with the owner's plans (`lib.previews.preview_plans`).

<a id="interface-process_stat"></a>

**`process_stat`** · `src/lib/previews/preview_runtime.py:631-639` · function · ×1 files · ×1 uses

```python
def process_stat(pid: int) -> tuple[str, int, int] | None
```

State letter, process group and start time (clock ticks since boot) of *pid*, None when there is no such process.

<a id="interface-read_factory_document"></a>

**`read_factory_document`** · `src/lib/previews/preview_runtime.py:498-508` · function · ×1 files · ×1 uses

```python
def read_factory_document(file: Path) -> dict
```

The parsed `factory.yaml` *file*, empty when there is none.

<a id="interface-read_state"></a>

**`read_state`** · `src/lib/previews/preview_runtime.py:539-543` · function · ×1 files · ×4 uses

```python
def read_state(task_id: str) -> PreviewState | None
```

<a id="interface-responds"></a>

**`responds`** · `src/lib/previews/preview_runtime.py:726-733` · function · ×1 files · ×1 uses

```python
def responds(url: str) -> bool
```

<a id="interface-run_setup"></a>

**`run_setup`** · `src/lib/previews/preview_runtime.py:467-483` · function · ×1 files · ×1 uses

```python
def run_setup(commands: list[list[str]], checkout: Path, environment: dict[str, str], log: Path) -> None
```

Run the setup *commands* in turn in *checkout*, output to *log*. `PreviewError` with the log tail on a failure.

<a id="interface-signal_groups"></a>

**`signal_groups`** · `src/lib/previews/preview_runtime.py:692-695` · function · ×1 files · ×1 uses

```python
def signal_groups(groups: list[int], signal_number: signal.Signals) -> None
```

<a id="interface-tear_down"></a>

**`tear_down`** · `src/lib/previews/preview_runtime.py:718-723` · function · ×1 files · ×3 uses

```python
def tear_down(state: PreviewState) -> None
```

End the processes of *state*, drop its database, then remove its directory and with it the state.

<a id="interface-through_gate"></a>

**`through_gate`** · `src/lib/previews/preview_runtime.py:320-322` · function · ×1 files · ×3 uses

```python
def through_gate(url: str) -> str
```

Move a preview's loopback URL onto the preview gate, keeping path and query. Any other URL stays as it is.

<a id="interface-wait_until_gone"></a>

**`wait_until_gone`** · `src/lib/previews/preview_runtime.py:698-706` · function · ×1 files · ×1 uses

```python
def wait_until_gone(groups: list[int], seconds: float) -> bool
```

<a id="interface-AppName"></a>

**`AppName`** · `src/lib/previews/preview_runtime.py:190` · constant · ×0 files · ×0 uses

```python
AppName
```

<a id="interface-AppVersion"></a>

**`AppVersion`** · `src/lib/previews/preview_runtime.py:167-172` · class · ×0 files · ×0 uses

```python
class AppVersion(ConfigModel)
```

How an app proves which commit it serves: *file* gets *content* with `{commit}` filled, *url* then answers it.

<a id="interface-Argv"></a>

**`Argv`** · `src/lib/previews/preview_runtime.py:119` · constant · ×0 files · ×0 uses

```python
Argv
```

<a id="interface-ConfigModel"></a>

**`ConfigModel`** · `src/lib/previews/preview_runtime.py:113-116` · class · ×0 files · ×0 uses

```python
class ConfigModel(BaseModel)
```

A part of `factory.yaml`. Keys this module does not know are ignored.

<a id="interface-DATABASE_CONNECT_TIMEOUT_SECONDS"></a>

**`DATABASE_CONNECT_TIMEOUT_SECONDS`** · `src/lib/previews/preview_runtime.py:86` · constant · ×0 files · ×0 uses

```python
DATABASE_CONNECT_TIMEOUT_SECONDS
```

<a id="interface-DATABASE_PREFIX"></a>

**`DATABASE_PREFIX`** · `src/lib/previews/preview_runtime.py:71` · constant · ×0 files · ×0 uses

```python
DATABASE_PREFIX
```

<a id="interface-INHERITED_ENVIRONMENT"></a>

**`INHERITED_ENVIRONMENT`** · `src/lib/previews/preview_runtime.py:74` · constant · ×0 files · ×0 uses

```python
INHERITED_ENVIRONMENT
```

<a id="interface-KILL_WAIT_SECONDS"></a>

**`KILL_WAIT_SECONDS`** · `src/lib/previews/preview_runtime.py:82` · constant · ×0 files · ×0 uses

```python
KILL_WAIT_SECONDS
```

<a id="interface-LOG_TAIL_BYTES"></a>

**`LOG_TAIL_BYTES`** · `src/lib/previews/preview_runtime.py:83` · constant · ×0 files · ×0 uses

```python
LOG_TAIL_BYTES
```

<a id="interface-LivePreview"></a>

**`LivePreview`** · `src/lib/previews/preview_runtime.py:145-157` · class · ×0 files · ×0 uses

```python
class LivePreview(ConfigModel)
```

What a workspace's live preview runs instead, in the worktree itself so edits reload.

- `setup` replaces the section's `setup`, `argv` the argv of the processes it names, `env` the entries it names
- `database: copy` starts it on a copy of the development database, in which the tables `without_rows` names are
  empty (`lib.storage.database_copy`)

<a id="interface-MACHINE_GATE_MAX_AGE_SECONDS"></a>

**`MACHINE_GATE_MAX_AGE_SECONDS`** · `src/lib/previews/preview_runtime.py:68` · constant · ×0 files · ×0 uses

```python
MACHINE_GATE_MAX_AGE_SECONDS
```

<a id="interface-MachineSettingsFailure"></a>

**`MachineSettingsFailure`** · `src/lib/previews/preview_runtime.py:286-289` · class · ×0 files · ×0 uses

```python
class MachineSettingsFailure
```

Why the machine's settings could not be read.

<a id="interface-POOL_ENVIRONMENT"></a>

**`POOL_ENVIRONMENT`** · `src/lib/previews/preview_runtime.py:76` · constant · ×0 files · ×0 uses

```python
POOL_ENVIRONMENT
```

<a id="interface-PREVIEW_DATABASE_VARIABLE"></a>

**`PREVIEW_DATABASE_VARIABLE`** · `src/lib/previews/preview_runtime.py:69` · constant · ×0 files · ×0 uses

```python
PREVIEW_DATABASE_VARIABLE
```

<a id="interface-PortName"></a>

**`PortName`** · `src/lib/previews/preview_runtime.py:120` · constant · ×0 files · ×0 uses

```python
PortName
```

<a id="interface-READY_REQUEST_TIMEOUT_SECONDS"></a>

**`READY_REQUEST_TIMEOUT_SECONDS`** · `src/lib/previews/preview_runtime.py:79` · constant · ×0 files · ×0 uses

```python
READY_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-SETUP_TIMEOUT_SECONDS"></a>

**`SETUP_TIMEOUT_SECONDS`** · `src/lib/previews/preview_runtime.py:84` · constant · ×0 files · ×0 uses

```python
SETUP_TIMEOUT_SECONDS
```

<a id="interface-SyncRule"></a>

**`SyncRule`** · `src/lib/previews/preview_runtime.py:160-164` · class · ×0 files · ×0 uses

```python
class SyncRule(ConfigModel)
```

Brings installed packages in line, in place: *run* when a file matching *when* changed.

<a id="interface-TERMINATE_WAIT_SECONDS"></a>

**`TERMINATE_WAIT_SECONDS`** · `src/lib/previews/preview_runtime.py:81` · constant · ×0 files · ×0 uses

```python
TERMINATE_WAIT_SECONDS
```
