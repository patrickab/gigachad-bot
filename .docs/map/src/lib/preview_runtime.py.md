# `src/lib/preview_runtime.py`

Shared machinery of all previews: configuration, ports, processes, throwaway databases, state files and locks.

A preview is a running copy of the app that shows an agent's code. Task and review previews, live previews of workspaces and the warm apps agents claim differ in what they show and when they end, but all start and end on what this file offers. It knows none of these kinds, so each can change without reading the others.

Consumes:
- The preview section of factory.yaml in a given folder; unknown keys are ignored
- GIGACHAD_PREVIEW_DATABASE_URL, else the backend's own database, whose server holds every preview's database
- GIGACHAD_PREVIEW_URL, else the machine's settings, for where the browser reaches the preview gate
- Linux /proc for telling whether a recorded process still runs

Provides:
- The configuration model of the preview section, live variants and claimable apps included
- The name of a preview's database and the search for preview databases, both from one prefix
- The environment of every preview's processes, with a database pool of 1 to 3 connections
- Stopping a preview by its state key: processes, database, directory

Invariants:
- Starting and stopping a preview holds that preview's file lock across all backend workers, so a stop waits for a running start
- The lock all previews share covers only choosing ports and writing the state that claims them, so no two take the same port; nothing slow runs under it
- Whoever needs both locks takes the preview's first and never holds two previews' locks
- A process group is signalled only when boot and process start time do not show a reused process id
- Preview processes get only PATH, HOME, USER, LANG, PI_CODING_AGENT_DIR, XDG_STATE_HOME, the small pool sizes, the configured variables and FACTORY_SANDBOX_ENV, which names the configured ones; app slots add two systemd session variables, and only the process that copies a live preview's database gets the backend's whole environment

State:
- One directory per preview under the state directory's factory-previews: state.json, logs and data
- One empty lock file per preview in the state directory's factory-preview-locks, apart from the previews' directories
- A PostgreSQL database gigachad_preview_<key> per preview when the configuration asks for one
- In memory only the processes this worker started, to reap them

Facts:
- A preview's state is written with its ports before its database and setup, so it reads starting without processes meanwhile
- PATH starts with a folder of the preview's data directory that exists only once the preview was fed with the owner's plans: the factory command there keeps the preview off the real factory, so nothing may come before it
- The pool limit does not bound a preview's connections: the backend's LISTEN connections are opened outside the pool
- The configuration's env can override the pool sizes; pool sizes it does not set are not named in FACTORY_SANDBOX_ENV
- When the database cannot be dropped, stopping fails and the state is kept for another try
- Without a preview database URL the backend's PGPASSWORD is written into the preview's database URL, since its processes do not inherit it, unless the backend's own URL already holds a password
- A process is ready on any answer below status 500
- The database prefix, the state folders and the lock names must stay: a new release has to find the previews the old one started

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/addresses.py`](addresses.py.md)
- [`src/lib/atomic_write.py`](atomic_write.py.md)
- [`src/lib/db_schema.py`](db_schema.py.md)
- [`src/lib/machine_settings.py`](machine_settings.py.md)
- [`src/lib/ttl_cache.py`](ttl_cache.py.md)

## Imported by

- [`src/backend/routes/factory.py`](../backend/routes/factory.py.md)
- [`src/backend/routes/factory_preview.py`](../backend/routes/factory_preview.py.md)
- [`src/backend/routes/thread_workspace.py`](../backend/routes/thread_workspace.py.md)
- [`src/backend/routes/upstream.py`](../backend/routes/upstream.py.md)
- [`src/lib/app_slots.py`](app_slots.py.md)
- [`src/lib/decision_asks.py`](decision_asks.py.md)
- [`src/lib/factory_preview.py`](factory_preview.py.md)
- [`src/lib/preview_cleanup.py`](preview_cleanup.py.md)
- [`src/lib/preview_plans.py`](preview_plans.py.md)
- [`src/lib/workspace_follow_ups.py`](workspace_follow_ups.py.md)
- [`src/lib/workspace_preview.py`](workspace_preview.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewError`](#interface-PreviewError) | class | ×9 | ×59 | A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why. | `src/lib/preview_runtime.py:99-100` |
| [`PreviewNotConfigured`](#interface-PreviewNotConfigured) | class | ×4 | ×9 | The workspace's `factory.yaml` has no `preview` section. | `src/lib/preview_runtime.py:103-104` |
| [`PreviewState`](#interface-PreviewState) | class | ×4 | ×8 | What `state.json` keeps of a preview. | `src/lib/preview_runtime.py:258-276` |
| [`preview_directory`](#interface-preview_directory) | function | ×4 | ×13 |  | `src/lib/preview_runtime.py:506-507` |
| [`state_root`](#interface-state_root) | function | ×4 | ×8 |  | `src/lib/preview_runtime.py:502-503` |
| [`stop_preview`](#interface-stop_preview) | function | ×4 | ×5 | End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory. | `src/lib/preview_runtime.py:425-434` |
| [`PreviewConfig`](#interface-PreviewConfig) | class | ×3 | ×17 | The `preview` section of `factory.yaml`. | `src/lib/preview_runtime.py:187-244` |
| [`create_empty_database`](#interface-create_empty_database) | function | ×3 | ×4 | Make *database*, replacing one a crashed start left. | `src/lib/preview_runtime.py:363-365` |
| [`drop_database`](#interface-drop_database) | function | ×3 | ×4 |  | `src/lib/preview_runtime.py:368-369` |
| [`new_state`](#interface-new_state) | function | ×3 | ×3 | The record of a preview under *key* that runs nothing yet: its ports taken, its URLs filled, its database named but not… | `src/lib/preview_runtime.py:331-347` |
| [`preview_lock`](#interface-preview_lock) | function | ×3 | ×13 | Hold the preview *key* alone. Never take it while holding `shared_lock` or another preview's. | `src/lib/preview_runtime.py:521-527` |
| [`read_preview_config`](#interface-read_preview_config) | function | ×3 | ×6 | The `preview` section of the workspace's `factory.yaml`, placeholders as written. | `src/lib/preview_runtime.py:477-486` |
| [`shared_lock`](#interface-shared_lock) | function | ×3 | ×10 | Hold the lock all previews share, so no two take the same port. Nothing slow runs under it. | `src/lib/preview_runtime.py:511-517` |
| [`write_state`](#interface-write_state) | function | ×3 | ×26 | Replace the task's `state.json` in one step: a reader never sees half a file. | `src/lib/preview_runtime.py:545-548` |
| [`DIRECT_OPENER`](#interface-DIRECT_OPENER) | constant | ×2 | ×2 |  | `src/lib/preview_runtime.py:94` |
| [`PREVIEW_ID`](#interface-PREVIEW_ID) | constant | ×2 | ×2 |  | `src/lib/preview_runtime.py:88` |
| [`Preview`](#interface-Preview) | class | ×2 | ×8 | A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail. | `src/lib/preview_runtime.py:117-122` |
| [`ProcessState`](#interface-ProcessState) | class | ×2 | ×3 | A started process. `pid` is also its process group and session, `start_ticks` tells it from a later process with the… | `src/lib/preview_runtime.py:247-255` |
| [`REVIEW_KEY_PREFIX`](#interface-REVIEW_KEY_PREFIX) | constant | ×2 | ×3 |  | `src/lib/preview_runtime.py:86` |
| [`allocate_ports`](#interface-allocate_ports) | function | ×2 | ×3 | A free port of `PREVIEW_PORTS` per name: one no recorded preview holds and nothing listens on. | `src/lib/preview_runtime.py:560-572` |
| [`current_boot_id`](#interface-current_boot_id) | function | ×2 | ×3 |  | `src/lib/preview_runtime.py:618-619` |
| [`database_name`](#interface-database_name) | function | ×2 | ×2 | The database of the preview under state key *key*. | `src/lib/preview_runtime.py:350-352` |
| [`ended_error`](#interface-ended_error) | function | ×2 | ×2 |  | `src/lib/preview_runtime.py:744-745` |
| [`ended_process`](#interface-ended_process) | function | ×2 | ×5 | The first recorded process of *state* that no longer runs. | `src/lib/preview_runtime.py:739-741` |
| [`fill_placeholders`](#interface-fill_placeholders) | function | ×2 | ×7 |  | `src/lib/preview_runtime.py:551-557` |
| [`placeholder_values`](#interface-placeholder_values) | function | ×2 | ×6 |  | `src/lib/preview_runtime.py:372-377` |
| [`preview_processes`](#interface-preview_processes) | function | ×2 | ×6 |  | `src/lib/preview_runtime.py:326-328` |
| [`preview_status`](#interface-preview_status) | function | ×2 | ×4 | The preview as the browser sees it, its URL on the preview gate. | `src/lib/preview_runtime.py:748-753` |
| [`read_log_tail`](#interface-read_log_tail) | function | ×2 | ×2 | The end of the log file *log* as a suffix for an error message, empty without output. | `src/lib/preview_runtime.py:727-736` |
| [`read_state_if_readable`](#interface-read_state_if_readable) | function | ×2 | ×2 | The task's state, None when it cannot be read: one bad file must not block every other preview's start. | `src/lib/preview_runtime.py:537-542` |
| [`reap_children`](#interface-reap_children) | function | ×2 | ×10 | Collect the ended processes this worker started, so they do not stay behind as zombies. | `src/lib/preview_runtime.py:611-615` |
| [`spawn_process`](#interface-spawn_process) | function | ×2 | ×2 | Start *argv* in *workspace* as the leader of a new session, its output going to *log*. | `src/lib/preview_runtime.py:597-608` |
| [`start_processes`](#interface-start_processes) | function | ×2 | ×3 | Run *config*'s setup in *workdir*, then start its processes there, each recorded in *state* as it starts. | `src/lib/preview_runtime.py:395-422` |
| [`still_runs`](#interface-still_runs) | function | ×2 | ×2 | Whether the recorded *process* itself still runs: same boot, same start time, not a zombie. | `src/lib/preview_runtime.py:633-636` |
| [`AppConfig`](#interface-AppConfig) | class | ×1 | ×3 | An app agents can claim (`lib.app_slots`): *processes* of the section under a name, *description* is all they see. | `src/lib/preview_runtime.py:169-181` |
| [`CONFIG_NAME`](#interface-CONFIG_NAME) | constant | ×1 | ×1 |  | `src/lib/preview_runtime.py:64` |
| [`LOOPBACK`](#interface-LOOPBACK) | constant | ×1 | ×1 |  | `src/lib/preview_runtime.py:70` |
| [`PreviewProcess`](#interface-PreviewProcess) | class | ×1 | ×3 | One process of a preview. Its `name` picks its port (`{port.&lt;name>}`), `ready_url` answers once it serves. | `src/lib/preview_runtime.py:125-136` |
| [`STAND_IN_FOLDER`](#interface-STAND_IN_FOLDER) | constant | ×1 | ×2 |  | `src/lib/preview_runtime.py:76` |
| [`database_keys`](#interface-database_keys) | function | ×1 | ×1 | The state keys starting with *key_prefix* that have a database on the previews' server, with or without a state. | `src/lib/preview_runtime.py:355-360` |
| [`end_processes`](#interface-end_processes) | function | ×1 | ×3 | End the process groups of *state*: SIGTERM, then SIGKILL to what is left. | `src/lib/preview_runtime.py:700-706` |
| [`loopback_status`](#interface-loopback_status) | function | ×1 | ×1 |  | `src/lib/preview_runtime.py:756-771` |
| [`move_onto`](#interface-move_onto) | function | ×1 | ×1 |  | `src/lib/preview_runtime.py:319-323` |
| [`own_groups`](#interface-own_groups) | function | ×1 | ×1 | The process groups of *state* that may be signalled. | `src/lib/preview_runtime.py:639-652` |
| [`preview_gate_url`](#interface-preview_gate_url) | function | ×1 | ×1 | Base URL the browser reaches the preview gate at: `GIGACHAD_PREVIEW_URL`, else the machine's address of the gate. | `src/lib/preview_runtime.py:289-300` |
| [`preview_server_url`](#interface-preview_server_url) | function | ×1 | ×1 | The development database: its server holds every preview's database. The backend's own database when… | `src/lib/preview_runtime.py:437-440` |
| [`process_environment`](#interface-process_environment) | function | ×1 | ×2 | All a preview's process gets: few inherited variables, a small pool and the section's `env`, its names marked as… | `src/lib/preview_runtime.py:380-392` |
| [`process_stat`](#interface-process_stat) | function | ×1 | ×1 | State letter, process group and start time (clock ticks since boot) of *pid*, None when there is no such process. | `src/lib/preview_runtime.py:622-630` |
| [`read_factory_document`](#interface-read_factory_document) | function | ×1 | ×1 | The parsed `factory.yaml` *file*, empty when there is none. | `src/lib/preview_runtime.py:489-499` |
| [`read_state`](#interface-read_state) | function | ×1 | ×4 |  | `src/lib/preview_runtime.py:530-534` |
| [`responds`](#interface-responds) | function | ×1 | ×1 |  | `src/lib/preview_runtime.py:717-724` |
| [`run_setup`](#interface-run_setup) | function | ×1 | ×1 | Run the setup *commands* in turn in *checkout*, output to *log*. `PreviewError` with the log tail on a failure. | `src/lib/preview_runtime.py:458-474` |
| [`signal_groups`](#interface-signal_groups) | function | ×1 | ×1 |  | `src/lib/preview_runtime.py:683-686` |
| [`tear_down`](#interface-tear_down) | function | ×1 | ×3 | End the processes of *state*, drop its database, then remove its directory and with it the state. | `src/lib/preview_runtime.py:709-714` |
| [`through_gate`](#interface-through_gate) | function | ×1 | ×3 | Move a preview's loopback URL onto the preview gate, keeping path and query. Any other URL stays as it is. | `src/lib/preview_runtime.py:314-316` |
| [`wait_until_gone`](#interface-wait_until_gone) | function | ×1 | ×1 |  | `src/lib/preview_runtime.py:689-697` |
| [`AppName`](#interface-AppName) | constant | ×0 | ×0 |  | `src/lib/preview_runtime.py:184` |
| [`AppVersion`](#interface-AppVersion) | class | ×0 | ×0 | How an app proves which commit it serves: *file* gets *content* with `{commit}` filled, *url* then answers it. | `src/lib/preview_runtime.py:161-166` |
| [`Argv`](#interface-Argv) | constant | ×0 | ×0 |  | `src/lib/preview_runtime.py:113` |
| [`ConfigModel`](#interface-ConfigModel) | class | ×0 | ×0 | A part of `factory.yaml`. Keys this module does not know are ignored. | `src/lib/preview_runtime.py:107-110` |
| [`DATABASE_CONNECT_TIMEOUT_SECONDS`](#interface-DATABASE_CONNECT_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_runtime.py:84` |
| [`DATABASE_PREFIX`](#interface-DATABASE_PREFIX) | constant | ×0 | ×0 |  | `src/lib/preview_runtime.py:69` |
| [`INHERITED_ENVIRONMENT`](#interface-INHERITED_ENVIRONMENT) | constant | ×0 | ×0 |  | `src/lib/preview_runtime.py:72` |
| [`KILL_WAIT_SECONDS`](#interface-KILL_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_runtime.py:80` |
| [`LOG_TAIL_BYTES`](#interface-LOG_TAIL_BYTES) | constant | ×0 | ×0 |  | `src/lib/preview_runtime.py:81` |
| [`LivePreview`](#interface-LivePreview) | class | ×0 | ×0 | What a workspace's live preview runs instead, in the worktree itself so edits reload. | `src/lib/preview_runtime.py:139-151` |
| [`MACHINE_GATE_MAX_AGE_SECONDS`](#interface-MACHINE_GATE_MAX_AGE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_runtime.py:66` |
| [`MachineSettingsFailure`](#interface-MachineSettingsFailure) | class | ×0 | ×0 | Why the machine's settings could not be read. | `src/lib/preview_runtime.py:280-283` |
| [`POOL_ENVIRONMENT`](#interface-POOL_ENVIRONMENT) | constant | ×0 | ×0 |  | `src/lib/preview_runtime.py:74` |
| [`PREVIEW_DATABASE_VARIABLE`](#interface-PREVIEW_DATABASE_VARIABLE) | constant | ×0 | ×0 |  | `src/lib/preview_runtime.py:67` |
| [`PortName`](#interface-PortName) | constant | ×0 | ×0 |  | `src/lib/preview_runtime.py:114` |
| [`READY_REQUEST_TIMEOUT_SECONDS`](#interface-READY_REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_runtime.py:77` |
| [`SETUP_TIMEOUT_SECONDS`](#interface-SETUP_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_runtime.py:82` |
| [`SyncRule`](#interface-SyncRule) | class | ×0 | ×0 | Brings installed packages in line, in place: *run* when a file matching *when* changed. | `src/lib/preview_runtime.py:154-158` |
| [`TERMINATE_WAIT_SECONDS`](#interface-TERMINATE_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/preview_runtime.py:79` |

<a id="interface-PreviewError"></a>

**`PreviewError`** · `src/lib/preview_runtime.py:99-100` · class · ×9 files · ×59 uses

```python
class PreviewError(RuntimeError)
```

A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why.

<a id="interface-PreviewNotConfigured"></a>

**`PreviewNotConfigured`** · `src/lib/preview_runtime.py:103-104` · class · ×4 files · ×9 uses

```python
class PreviewNotConfigured(LookupError)
```

The workspace's `factory.yaml` has no `preview` section.

<a id="interface-PreviewState"></a>

**`PreviewState`** · `src/lib/preview_runtime.py:258-276` · class · ×4 files · ×8 uses

```python
class PreviewState(BaseModel)
```

What `state.json` keeps of a preview.

- `task_id` is the state key: a task's id for its UI preview, `review-<wave id>` for the wave's review preview
- `ports` holds every process name and `extra_ports`, `processes` those started so far
- `review_url` is the URL on the preview's own gate, when it runs one (review and live previews)

<a id="interface-preview_directory"></a>

**`preview_directory`** · `src/lib/preview_runtime.py:506-507` · function · ×4 files · ×13 uses

```python
def preview_directory(task_id: str) -> Path
```

<a id="interface-state_root"></a>

**`state_root`** · `src/lib/preview_runtime.py:502-503` · function · ×4 files · ×8 uses

```python
def state_root() -> Path
```

<a id="interface-stop_preview"></a>

**`stop_preview`** · `src/lib/preview_runtime.py:425-434` · function · ×4 files · ×5 uses

```python
def stop_preview(task_id: str) -> None
```

End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory.

Nothing to stop is fine. `PreviewError` when the database cannot be dropped: the state stays for another try.

<a id="interface-PreviewConfig"></a>

**`PreviewConfig`** · `src/lib/preview_runtime.py:187-244` · class · ×3 files · ×17 uses

```python
class PreviewConfig(ConfigModel)
```

The `preview` section of `factory.yaml`.

- `extra_ports` names ports a process listens on besides its own; `review_gate` runs only in a review preview
  and a workspace's live preview
- `app`: the repository offers a workspace's live preview as the whole window; `live` its variants

<a id="interface-create_empty_database"></a>

**`create_empty_database`** · `src/lib/preview_runtime.py:363-365` · function · ×3 files · ×4 uses

```python
def create_empty_database(database: str) -> None
```

Make *database*, replacing one a crashed start left.

<a id="interface-drop_database"></a>

**`drop_database`** · `src/lib/preview_runtime.py:368-369` · function · ×3 files · ×4 uses

```python
def drop_database(database: str) -> None
```

<a id="interface-new_state"></a>

**`new_state`** · `src/lib/preview_runtime.py:331-347` · function · ×3 files · ×3 uses

```python
def new_state(key: str, config: PreviewConfig, paths: dict[str, str], with_review_gate: bool) -> PreviewState
```

The record of a preview under *key* that runs nothing yet: its ports taken, its URLs filled, its database
named but not made. Hold `shared_lock` until the state is written: only a written state holds its ports.

*paths* are the path placeholders (`repo_path`, `worktree_path`) and their values.

<a id="interface-preview_lock"></a>

**`preview_lock`** · `src/lib/preview_runtime.py:521-527` · function · ×3 files · ×13 uses

```python
def preview_lock(key: str) -> Iterator[None]
```

Hold the preview *key* alone. Never take it while holding `shared_lock` or another preview's.

<a id="interface-read_preview_config"></a>

**`read_preview_config`** · `src/lib/preview_runtime.py:477-486` · function · ×3 files · ×6 uses

```python
def read_preview_config(workspace: Path) -> PreviewConfig
```

The `preview` section of the workspace's `factory.yaml`, placeholders as written.

<a id="interface-shared_lock"></a>

**`shared_lock`** · `src/lib/preview_runtime.py:511-517` · function · ×3 files · ×10 uses

```python
def shared_lock() -> Iterator[None]
```

Hold the lock all previews share, so no two take the same port. Nothing slow runs under it.

<a id="interface-write_state"></a>

**`write_state`** · `src/lib/preview_runtime.py:545-548` · function · ×3 files · ×26 uses

```python
def write_state(state: PreviewState) -> None
```

Replace the task's `state.json` in one step: a reader never sees half a file.

<a id="interface-DIRECT_OPENER"></a>

**`DIRECT_OPENER`** · `src/lib/preview_runtime.py:94` · constant · ×2 files · ×2 uses

```python
DIRECT_OPENER
```

<a id="interface-PREVIEW_ID"></a>

**`PREVIEW_ID`** · `src/lib/preview_runtime.py:88` · constant · ×2 files · ×2 uses

```python
PREVIEW_ID
```

<a id="interface-Preview"></a>

**`Preview`** · `src/lib/preview_runtime.py:117-122` · class · ×2 files · ×8 uses

```python
class Preview(BaseModel)
```

A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail.

<a id="interface-ProcessState"></a>

**`ProcessState`** · `src/lib/preview_runtime.py:247-255` · class · ×2 files · ×3 uses

```python
class ProcessState(BaseModel)
```

A started process. `pid` is also its process group and session, `start_ticks` tells it from a later process
with the same pid.

<a id="interface-REVIEW_KEY_PREFIX"></a>

**`REVIEW_KEY_PREFIX`** · `src/lib/preview_runtime.py:86` · constant · ×2 files · ×3 uses

```python
REVIEW_KEY_PREFIX
```

<a id="interface-allocate_ports"></a>

**`allocate_ports`** · `src/lib/preview_runtime.py:560-572` · function · ×2 files · ×3 uses

```python
def allocate_ports(names: list[str]) -> dict[str, int]
```

A free port of `PREVIEW_PORTS` per name: one no recorded preview holds and nothing listens on.

<a id="interface-current_boot_id"></a>

**`current_boot_id`** · `src/lib/preview_runtime.py:618-619` · function · ×2 files · ×3 uses

```python
def current_boot_id() -> str
```

<a id="interface-database_name"></a>

**`database_name`** · `src/lib/preview_runtime.py:350-352` · function · ×2 files · ×2 uses

```python
def database_name(key: str) -> str
```

The database of the preview under state key *key*.

<a id="interface-ended_error"></a>

**`ended_error`** · `src/lib/preview_runtime.py:744-745` · function · ×2 files · ×2 uses

```python
def ended_error(process: ProcessState) -> str
```

<a id="interface-ended_process"></a>

**`ended_process`** · `src/lib/preview_runtime.py:739-741` · function · ×2 files · ×5 uses

```python
def ended_process(state: PreviewState) -> ProcessState | None
```

The first recorded process of *state* that no longer runs.

<a id="interface-fill_placeholders"></a>

**`fill_placeholders`** · `src/lib/preview_runtime.py:551-557` · function · ×2 files · ×7 uses

```python
def fill_placeholders(template: str, values: dict[str, str]) -> str
```

<a id="interface-placeholder_values"></a>

**`placeholder_values`** · `src/lib/preview_runtime.py:372-377` · function · ×2 files · ×6 uses

```python
def placeholder_values(state: PreviewState, paths: dict[str, str]) -> dict[str, str]
```

<a id="interface-preview_processes"></a>

**`preview_processes`** · `src/lib/preview_runtime.py:326-328` · function · ×2 files · ×6 uses

```python
def preview_processes(config: PreviewConfig, with_review_gate: bool) -> list[PreviewProcess]
```

<a id="interface-preview_status"></a>

**`preview_status`** · `src/lib/preview_runtime.py:748-753` · function · ×2 files · ×4 uses

```python
def preview_status(state: PreviewState) -> Preview
```

The preview as the browser sees it, its URL on the preview gate.

<a id="interface-read_log_tail"></a>

**`read_log_tail`** · `src/lib/preview_runtime.py:727-736` · function · ×2 files · ×2 uses

```python
def read_log_tail(log: str) -> str
```

The end of the log file *log* as a suffix for an error message, empty without output.

<a id="interface-read_state_if_readable"></a>

**`read_state_if_readable`** · `src/lib/preview_runtime.py:537-542` · function · ×2 files · ×2 uses

```python
def read_state_if_readable(task_id: str) -> PreviewState | None
```

The task's state, None when it cannot be read: one bad file must not block every other preview's start.

<a id="interface-reap_children"></a>

**`reap_children`** · `src/lib/preview_runtime.py:611-615` · function · ×2 files · ×10 uses

```python
def reap_children() -> None
```

Collect the ended processes this worker started, so they do not stay behind as zombies.

<a id="interface-spawn_process"></a>

**`spawn_process`** · `src/lib/preview_runtime.py:597-608` · function · ×2 files · ×2 uses

```python
def spawn_process(name: str, argv: list[str], ready_url: str, workspace: Path, environment: dict[str, str], log: Path) -> ProcessState
```

Start *argv* in *workspace* as the leader of a new session, its output going to *log*.

<a id="interface-start_processes"></a>

**`start_processes`** · `src/lib/preview_runtime.py:395-422` · function · ×2 files · ×3 uses

```python
def start_processes(
    state: PreviewState, config: PreviewConfig, workdir: Path, paths: dict[str, str], with_review_gate: bool,
) -> None
```

Run *config*'s setup in *workdir*, then start its processes there, each recorded in *state* as it starts.

`PreviewError` when a step fails; what started by then keeps running for the caller to end.

<a id="interface-still_runs"></a>

**`still_runs`** · `src/lib/preview_runtime.py:633-636` · function · ×2 files · ×2 uses

```python
def still_runs(state: PreviewState, process: ProcessState) -> bool
```

Whether the recorded *process* itself still runs: same boot, same start time, not a zombie.

<a id="interface-AppConfig"></a>

**`AppConfig`** · `src/lib/preview_runtime.py:169-181` · class · ×1 files · ×3 uses

```python
class AppConfig(ConfigModel)
```

An app agents can claim (`lib.app_slots`): *processes* of the section under a name, *description* is all they see.

`argv` replaces the argv of the processes it names, `on_claim` runs for every new claimant after its data is reset.

<a id="interface-CONFIG_NAME"></a>

**`CONFIG_NAME`** · `src/lib/preview_runtime.py:64` · constant · ×1 files · ×1 uses

```python
CONFIG_NAME
```

<a id="interface-LOOPBACK"></a>

**`LOOPBACK`** · `src/lib/preview_runtime.py:70` · constant · ×1 files · ×1 uses

```python
LOOPBACK
```

<a id="interface-PreviewProcess"></a>

**`PreviewProcess`** · `src/lib/preview_runtime.py:125-136` · class · ×1 files · ×3 uses

```python
class PreviewProcess(ConfigModel)
```

One process of a preview. Its `name` picks its port (`{port.<name>}`), `ready_url` answers once it serves.

In an app slot (`lib.app_slots`), `keeps_running` lets it serve one claimant after the other: it reloads changed files
by itself and holds no data. `restart_on` names the files whose change restarts it even so; unset, any file's does.

<a id="interface-STAND_IN_FOLDER"></a>

**`STAND_IN_FOLDER`** · `src/lib/preview_runtime.py:76` · constant · ×1 files · ×2 uses

```python
STAND_IN_FOLDER
```

<a id="interface-database_keys"></a>

**`database_keys`** · `src/lib/preview_runtime.py:355-360` · function · ×1 files · ×1 uses

```python
def database_keys(key_prefix: str) -> set[str]
```

The state keys starting with *key_prefix* that have a database on the previews' server, with or without a state.

<a id="interface-end_processes"></a>

**`end_processes`** · `src/lib/preview_runtime.py:700-706` · function · ×1 files · ×3 uses

```python
def end_processes(state: PreviewState) -> None
```

End the process groups of *state*: SIGTERM, then SIGKILL to what is left.

<a id="interface-loopback_status"></a>

**`loopback_status`** · `src/lib/preview_runtime.py:756-771` · function · ×1 files · ×1 uses

```python
def loopback_status(state: PreviewState) -> Preview
```

<a id="interface-move_onto"></a>

**`move_onto`** · `src/lib/preview_runtime.py:319-323` · function · ×1 files · ×1 uses

```python
def move_onto(url: str, gate_url: str) -> str
```

<a id="interface-own_groups"></a>

**`own_groups`** · `src/lib/preview_runtime.py:639-652` · function · ×1 files · ×1 uses

```python
def own_groups(state: PreviewState) -> list[int]
```

The process groups of *state* that may be signalled.

None from another boot, and none whose pid now belongs to a later process. A leader that is gone leaves its
group to what it started (`npm exec` and the server under it): the kernel keeps that id from new processes.

<a id="interface-preview_gate_url"></a>

**`preview_gate_url`** · `src/lib/preview_runtime.py:289-300` · function · ×1 files · ×1 uses

```python
def preview_gate_url() -> str
```

Base URL the browser reaches the preview gate at: `GIGACHAD_PREVIEW_URL`, else the machine's address of the gate.

`PreviewError` when the variable is unset and the machine's settings cannot be read.

<a id="interface-preview_server_url"></a>

**`preview_server_url`** · `src/lib/preview_runtime.py:437-440` · function · ×1 files · ×1 uses

```python
def preview_server_url() -> str
```

The development database: its server holds every preview's database. The backend's own database when
`GIGACHAD_PREVIEW_DATABASE_URL` is unset.

<a id="interface-process_environment"></a>

**`process_environment`** · `src/lib/preview_runtime.py:380-392` · function · ×1 files · ×2 uses

```python
def process_environment(config: PreviewConfig, values: dict[str, str]) -> dict[str, str]
```

All a preview's process gets: few inherited variables, a small pool and the section's `env`, its names marked as sandboxed.

`STAND_IN_FOLDER` comes first on PATH: only a preview fed with the owner's plans has it (`lib.preview_plans`).

<a id="interface-process_stat"></a>

**`process_stat`** · `src/lib/preview_runtime.py:622-630` · function · ×1 files · ×1 uses

```python
def process_stat(pid: int) -> tuple[str, int, int] | None
```

State letter, process group and start time (clock ticks since boot) of *pid*, None when there is no such process.

<a id="interface-read_factory_document"></a>

**`read_factory_document`** · `src/lib/preview_runtime.py:489-499` · function · ×1 files · ×1 uses

```python
def read_factory_document(file: Path) -> dict
```

The parsed `factory.yaml` *file*, empty when there is none.

<a id="interface-read_state"></a>

**`read_state`** · `src/lib/preview_runtime.py:530-534` · function · ×1 files · ×4 uses

```python
def read_state(task_id: str) -> PreviewState | None
```

<a id="interface-responds"></a>

**`responds`** · `src/lib/preview_runtime.py:717-724` · function · ×1 files · ×1 uses

```python
def responds(url: str) -> bool
```

<a id="interface-run_setup"></a>

**`run_setup`** · `src/lib/preview_runtime.py:458-474` · function · ×1 files · ×1 uses

```python
def run_setup(commands: list[list[str]], checkout: Path, environment: dict[str, str], log: Path) -> None
```

Run the setup *commands* in turn in *checkout*, output to *log*. `PreviewError` with the log tail on a failure.

<a id="interface-signal_groups"></a>

**`signal_groups`** · `src/lib/preview_runtime.py:683-686` · function · ×1 files · ×1 uses

```python
def signal_groups(groups: list[int], signal_number: signal.Signals) -> None
```

<a id="interface-tear_down"></a>

**`tear_down`** · `src/lib/preview_runtime.py:709-714` · function · ×1 files · ×3 uses

```python
def tear_down(state: PreviewState) -> None
```

End the processes of *state*, drop its database, then remove its directory and with it the state.

<a id="interface-through_gate"></a>

**`through_gate`** · `src/lib/preview_runtime.py:314-316` · function · ×1 files · ×3 uses

```python
def through_gate(url: str) -> str
```

Move a preview's loopback URL onto the preview gate, keeping path and query. Any other URL stays as it is.

<a id="interface-wait_until_gone"></a>

**`wait_until_gone`** · `src/lib/preview_runtime.py:689-697` · function · ×1 files · ×1 uses

```python
def wait_until_gone(groups: list[int], seconds: float) -> bool
```

<a id="interface-AppName"></a>

**`AppName`** · `src/lib/preview_runtime.py:184` · constant · ×0 files · ×0 uses

```python
AppName
```

<a id="interface-AppVersion"></a>

**`AppVersion`** · `src/lib/preview_runtime.py:161-166` · class · ×0 files · ×0 uses

```python
class AppVersion(ConfigModel)
```

How an app proves which commit it serves: *file* gets *content* with `{commit}` filled, *url* then answers it.

<a id="interface-Argv"></a>

**`Argv`** · `src/lib/preview_runtime.py:113` · constant · ×0 files · ×0 uses

```python
Argv
```

<a id="interface-ConfigModel"></a>

**`ConfigModel`** · `src/lib/preview_runtime.py:107-110` · class · ×0 files · ×0 uses

```python
class ConfigModel(BaseModel)
```

A part of `factory.yaml`. Keys this module does not know are ignored.

<a id="interface-DATABASE_CONNECT_TIMEOUT_SECONDS"></a>

**`DATABASE_CONNECT_TIMEOUT_SECONDS`** · `src/lib/preview_runtime.py:84` · constant · ×0 files · ×0 uses

```python
DATABASE_CONNECT_TIMEOUT_SECONDS
```

<a id="interface-DATABASE_PREFIX"></a>

**`DATABASE_PREFIX`** · `src/lib/preview_runtime.py:69` · constant · ×0 files · ×0 uses

```python
DATABASE_PREFIX
```

<a id="interface-INHERITED_ENVIRONMENT"></a>

**`INHERITED_ENVIRONMENT`** · `src/lib/preview_runtime.py:72` · constant · ×0 files · ×0 uses

```python
INHERITED_ENVIRONMENT
```

<a id="interface-KILL_WAIT_SECONDS"></a>

**`KILL_WAIT_SECONDS`** · `src/lib/preview_runtime.py:80` · constant · ×0 files · ×0 uses

```python
KILL_WAIT_SECONDS
```

<a id="interface-LOG_TAIL_BYTES"></a>

**`LOG_TAIL_BYTES`** · `src/lib/preview_runtime.py:81` · constant · ×0 files · ×0 uses

```python
LOG_TAIL_BYTES
```

<a id="interface-LivePreview"></a>

**`LivePreview`** · `src/lib/preview_runtime.py:139-151` · class · ×0 files · ×0 uses

```python
class LivePreview(ConfigModel)
```

What a workspace's live preview runs instead, in the worktree itself so edits reload.

- `setup` replaces the section's `setup`, `argv` the argv of the processes it names, `env` the entries it names
- `database: copy` starts it on a copy of the development database, in which the tables `without_rows` names are
  empty (`lib.database_copy`)

<a id="interface-MACHINE_GATE_MAX_AGE_SECONDS"></a>

**`MACHINE_GATE_MAX_AGE_SECONDS`** · `src/lib/preview_runtime.py:66` · constant · ×0 files · ×0 uses

```python
MACHINE_GATE_MAX_AGE_SECONDS
```

<a id="interface-MachineSettingsFailure"></a>

**`MachineSettingsFailure`** · `src/lib/preview_runtime.py:280-283` · class · ×0 files · ×0 uses

```python
class MachineSettingsFailure
```

Why the machine's settings could not be read.

<a id="interface-POOL_ENVIRONMENT"></a>

**`POOL_ENVIRONMENT`** · `src/lib/preview_runtime.py:74` · constant · ×0 files · ×0 uses

```python
POOL_ENVIRONMENT
```

<a id="interface-PREVIEW_DATABASE_VARIABLE"></a>

**`PREVIEW_DATABASE_VARIABLE`** · `src/lib/preview_runtime.py:67` · constant · ×0 files · ×0 uses

```python
PREVIEW_DATABASE_VARIABLE
```

<a id="interface-PortName"></a>

**`PortName`** · `src/lib/preview_runtime.py:114` · constant · ×0 files · ×0 uses

```python
PortName
```

<a id="interface-READY_REQUEST_TIMEOUT_SECONDS"></a>

**`READY_REQUEST_TIMEOUT_SECONDS`** · `src/lib/preview_runtime.py:77` · constant · ×0 files · ×0 uses

```python
READY_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-SETUP_TIMEOUT_SECONDS"></a>

**`SETUP_TIMEOUT_SECONDS`** · `src/lib/preview_runtime.py:82` · constant · ×0 files · ×0 uses

```python
SETUP_TIMEOUT_SECONDS
```

<a id="interface-SyncRule"></a>

**`SyncRule`** · `src/lib/preview_runtime.py:154-158` · class · ×0 files · ×0 uses

```python
class SyncRule(ConfigModel)
```

Brings installed packages in line, in place: *run* when a file matching *when* changed.

<a id="interface-TERMINATE_WAIT_SECONDS"></a>

**`TERMINATE_WAIT_SECONDS`** · `src/lib/preview_runtime.py:79` · constant · ×0 files · ×0 uses

```python
TERMINATE_WAIT_SECONDS
```
