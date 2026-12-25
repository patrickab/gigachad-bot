# `src/lib/factory_preview.py`

Starts, checks and stops running previews of a factory task's code, each with its own ports, database and data.
Entry: Review preview command the factory runs: python -m lib.factory_preview review-start|review-stop

A preview lets the owner or a reviewer open a task's version of the app in the browser, before or after it is merged. It exports the task's code into a folder of its own, runs the setup and processes that the repository's factory.yaml describes, and is reached through the preview gate, a proxy in front of its loopback ports. The factory runs the same file as a command for the review preview of a wave, and workspace live previews and the warm apps agents claim build on its internals.

Consumes:
- The preview section of factory.yaml in the exported code; unknown keys are ignored
- GIGACHAD_PREVIEW_DATABASE_URL, else the backend's own database, whose server holds every preview's database
- GIGACHAD_PREVIEW_URL, where the browser reaches the preview gate
- Linux /proc for telling whether a recorded process still runs

Provides:
- Task previews whose start answers starting once the export, the setup commands and the process starts are done, without waiting until they serve, and which are then polled until ready or failed
- Review previews that block until they serve, print one URL and leave nothing behind on failure, unless their database cannot be dropped
- The configuration model of the preview section, live variants and claimable apps included
- The shared state, lock and port range for workspace live previews
- The environment of every preview's processes, workspace previews and app slots included, with a database pool of 1 to 3 connections

Invariants:
- Nothing runs in or writes to the task's worktree, which the factory may hand to another task
- Starts and stops hold one file lock across all backend workers, so no two take the same port
- A process group is signalled only when boot and process start time do not show a reused process id
- Preview processes get only PATH, HOME, USER, LANG, PI_CODING_AGENT_DIR, XDG_STATE_HOME, the small pool sizes, the configured variables and FACTORY_SANDBOX_ENV, which names the configured ones; app slots add two systemd session variables, and only the process that copies a live preview's database gets the backend's whole environment
- State keys starting with review- and live- are reserved for review and workspace previews

State:
- One directory per preview under the state directory's factory-previews: state.json, logs, checkout and data
- A PostgreSQL database gigachad_preview_<key> per preview when the configuration asks for one

Facts:
- PATH starts with a folder of the preview's data directory that exists only once the preview was fed with the owner's plans: the factory command there keeps the preview off the real factory, so nothing may come before it
- The pool limit does not bound a preview's connections: the backend's LISTEN connections are opened outside the pool
- The configuration's env can override the pool sizes; pool sizes it does not set are not named in FACTORY_SANDBOX_ENV
- Previews the backend starts outlive its reload, but not a stop or restart of the backend service: they get a session of their own and no systemd scope, so they stay in the service's cgroup; review previews are started by the factory's runner, which has a scope of its own where a systemd user manager runs
- No code here ends a preview but an explicit stop, a start that fails (a review start also when it is not ready in time) or a start that replaces it; `preview_cleanup.py` calls the stop for previews of removed tasks and for reviews over 12 hours old
- A task start keeps a preview that is starting or ready; a review start always replaces the running one
- When the database cannot be dropped, stopping fails and the state is kept for another try
- Without a preview database URL the backend's PGPASSWORD is written into the preview's database URL, since its processes do not inherit it, unless the backend's own URL already holds a password
- A review start stops waiting for readiness 15 seconds before the factory's own timeout would end, counted from after the export, so its teardown can still finish; time spent on the lock and the export is not counted, a running setup command is not cut short, and without review_preview.ready_timeout_s the preview section's own timeout holds
- Setup commands run while the lock is held, up to 300 seconds each, so other starts and stops wait
- A process is ready on any answer below status 500

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/addresses.py`](addresses.py.md)
- [`src/lib/atomic_write.py`](atomic_write.py.md)
- [`src/lib/db_schema.py`](db_schema.py.md)
- [`src/lib/factory_task_code.py`](factory_task_code.py.md)
- [`src/lib/git.py`](git.py.md)
- [`src/lib/machine_settings.py`](machine_settings.py.md)
- [`src/lib/ttl_cache.py`](ttl_cache.py.md)

## Imported by

- [`src/backend/routes/factory.py`](../backend/routes/factory.py.md)
- [`src/backend/routes/factory_preview.py`](../backend/routes/factory_preview.py.md)
- [`src/backend/routes/thread_workspace.py`](../backend/routes/thread_workspace.py.md)
- [`src/lib/app_slots.py`](app_slots.py.md)
- [`src/lib/decision_asks.py`](decision_asks.py.md)
- [`src/lib/preview_cleanup.py`](preview_cleanup.py.md)
- [`src/lib/workspace_follow_ups.py`](workspace_follow_ups.py.md)
- [`src/lib/workspace_preview.py`](workspace_preview.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewError`](#interface-PreviewError) | class | ×6 | ×33 | A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why. | `src/lib/factory_preview.py:105-106` |
| [`PreviewNotConfigured`](#interface-PreviewNotConfigured) | class | ×3 | ×7 | The workspace's `factory.yaml` has no `preview` section. | `src/lib/factory_preview.py:109-110` |
| [`_locked`](#interface-_locked) | function | ×3 | ×17 | Hold the previews' lock: one start or stop at a time over all workers, so no two take the same port. | `src/lib/factory_preview.py:634-640` |
| [`_state_root`](#interface-_state_root) | function | ×3 | ×7 |  | `src/lib/factory_preview.py:625-626` |
| [`_task_directory`](#interface-_task_directory) | function | ×3 | ×10 |  | `src/lib/factory_preview.py:629-630` |
| [`PreviewConfig`](#interface-PreviewConfig) | class | ×2 | ×14 | The `preview` section of `factory.yaml`. | `src/lib/factory_preview.py:193-250` |
| [`PreviewState`](#interface-PreviewState) | class | ×2 | ×2 | What `state.json` keeps of a preview. | `src/lib/factory_preview.py:264-282` |
| [`ProcessState`](#interface-ProcessState) | class | ×2 | ×3 | A started process. `pid` is also its process group and session, `start_ticks` tells it from a later process with the… | `src/lib/factory_preview.py:253-261` |
| [`_allocate_ports`](#interface-_allocate_ports) | function | ×2 | ×2 | A free port of `PREVIEW_PORTS` per name: one no recorded preview holds and nothing listens on. | `src/lib/factory_preview.py:673-685` |
| [`_boot_id`](#interface-_boot_id) | function | ×2 | ×3 |  | `src/lib/factory_preview.py:730-731` |
| [`_create_empty_database`](#interface-_create_empty_database) | function | ×2 | ×3 | Make *database*, replacing one a crashed start left. | `src/lib/factory_preview.py:456-458` |
| [`_drop_database`](#interface-_drop_database) | function | ×2 | ×3 |  | `src/lib/factory_preview.py:461-462` |
| [`_ended_error`](#interface-_ended_error) | function | ×2 | ×2 |  | `src/lib/factory_preview.py:834-835` |
| [`_ended_process`](#interface-_ended_process) | function | ×2 | ×5 | The first recorded process of *state* that no longer runs. | `src/lib/factory_preview.py:829-831` |
| [`_filled`](#interface-_filled) | function | ×2 | ×7 |  | `src/lib/factory_preview.py:664-670` |
| [`_log_tail`](#interface-_log_tail) | function | ×2 | ×2 | The end of the log file *log* as a suffix for an error message, empty without output. | `src/lib/factory_preview.py:817-826` |
| [`_new_state`](#interface-_new_state) | function | ×2 | ×2 | The record of a preview under *key* that runs nothing yet: its ports taken, its URLs filled, its database named but not… | `src/lib/factory_preview.py:437-453` |
| [`_placeholder_values`](#interface-_placeholder_values) | function | ×2 | ×6 |  | `src/lib/factory_preview.py:465-470` |
| [`_preview_config`](#interface-_preview_config) | function | ×2 | ×5 | The `preview` section of the workspace's `factory.yaml`, placeholders as written. | `src/lib/factory_preview.py:587-596` |
| [`_preview_processes`](#interface-_preview_processes) | function | ×2 | ×6 |  | `src/lib/factory_preview.py:432-434` |
| [`_spawn`](#interface-_spawn) | function | ×2 | ×2 | Start *argv* in *workspace* as the leader of a new session, its output going to *log*. | `src/lib/factory_preview.py:710-720` |
| [`_write_state`](#interface-_write_state) | function | ×2 | ×23 | Replace the task's `state.json` in one step: a reader never sees half a file. | `src/lib/factory_preview.py:658-661` |
| [`preview_server_url`](#interface-preview_server_url) | function | ×2 | ×2 | The development database: its server holds every preview's database. The backend's own database when… | `src/lib/factory_preview.py:549-552` |
| [`stop_preview`](#interface-stop_preview) | function | ×2 | ×2 | End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory. | `src/lib/factory_preview.py:522-531` |
| [`AppConfig`](#interface-AppConfig) | class | ×1 | ×3 | An app agents can claim (`lib.app_slots`): *processes* of the section under a name, *description* is all they see. | `src/lib/factory_preview.py:175-187` |
| [`DATABASE_CONNECT_TIMEOUT_SECONDS`](#interface-DATABASE_CONNECT_TIMEOUT_SECONDS) | constant | ×1 | ×1 |  | `src/lib/factory_preview.py:88` |
| [`Preview`](#interface-Preview) | class | ×1 | ×4 | A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail. | `src/lib/factory_preview.py:123-128` |
| [`PreviewProcess`](#interface-PreviewProcess) | class | ×1 | ×3 | One process of a preview. Its `name` picks its port (`{port.&lt;name>}`), `ready_url` answers once it serves. | `src/lib/factory_preview.py:131-142` |
| [`_DIRECT`](#interface-_DIRECT) | constant | ×1 | ×1 |  | `src/lib/factory_preview.py:100` |
| [`_TASK_ID`](#interface-_TASK_ID) | constant | ×1 | ×1 |  | `src/lib/factory_preview.py:94` |
| [`_admin`](#interface-_admin) | function | ×1 | ×1 | Run *statements*, each naming database *name*, on the previews' server; *verb* says what failed. | `src/lib/factory_preview.py:698-707` |
| [`_end_processes`](#interface-_end_processes) | function | ×1 | ×3 | End the process groups of *state*: SIGTERM, then SIGKILL to what is left. | `src/lib/factory_preview.py:790-796` |
| [`_own_groups`](#interface-_own_groups) | function | ×1 | ×1 | The process groups of *state* that may be signalled. | `src/lib/factory_preview.py:751-764` |
| [`_process_environment`](#interface-_process_environment) | function | ×1 | ×2 | All a preview's process gets: few inherited variables, a small pool and the section's `env`, its names marked as… | `src/lib/factory_preview.py:473-481` |
| [`_process_stat`](#interface-_process_stat) | function | ×1 | ×1 | State letter, process group and start time (clock ticks since boot) of *pid*, None when there is no such process. | `src/lib/factory_preview.py:734-742` |
| [`_readable_state`](#interface-_readable_state) | function | ×1 | ×1 | The task's state, None when it cannot be read: one bad file must not block every other preview's start. | `src/lib/factory_preview.py:650-655` |
| [`_reap`](#interface-_reap) | function | ×1 | ×6 | Collect the ended processes this worker started, so they do not stay behind as zombies. | `src/lib/factory_preview.py:723-727` |
| [`_responds`](#interface-_responds) | function | ×1 | ×1 |  | `src/lib/factory_preview.py:807-814` |
| [`_run_setup`](#interface-_run_setup) | function | ×1 | ×1 | Run the setup *commands* in turn in *checkout*, output to *log*. `PreviewError` with the log tail on a failure. | `src/lib/factory_preview.py:570-584` |
| [`_runs`](#interface-_runs) | function | ×1 | ×1 | Whether the recorded *process* itself still runs: same boot, same start time, not a zombie. | `src/lib/factory_preview.py:745-748` |
| [`_signal_groups`](#interface-_signal_groups) | function | ×1 | ×1 |  | `src/lib/factory_preview.py:773-776` |
| [`_start_processes`](#interface-_start_processes) | function | ×1 | ×2 | Run *config*'s setup in *workdir*, then start its processes there, each recorded in *state* as it starts. | `src/lib/factory_preview.py:484-507` |
| [`_status`](#interface-_status) | function | ×1 | ×2 | The preview as the browser sees it, its URL on the preview gate. | `src/lib/factory_preview.py:838-843` |
| [`_wait_until_gone`](#interface-_wait_until_gone) | function | ×1 | ×1 |  | `src/lib/factory_preview.py:779-787` |
| [`get_preview`](#interface-get_preview) | function | ×1 | ×1 | The preview of *task_id*, None when none was started or it was stopped. | `src/lib/factory_preview.py:510-519` |
| [`start_preview`](#interface-start_preview) | function | ×1 | ×1 | Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it… | `src/lib/factory_preview.py:332-349` |
| [`through_gate`](#interface-through_gate) | function | ×1 | ×2 | Move a preview's loopback URL onto the preview gate, keeping path and query. Any other URL stays as it is. | `src/lib/factory_preview.py:320-322` |
| [`AppName`](#interface-AppName) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:190` |
| [`AppVersion`](#interface-AppVersion) | class | ×0 | ×0 | How an app proves which commit it serves: *file* gets *content* with `{commit}` filled, *url* then answers it. | `src/lib/factory_preview.py:167-172` |
| [`Argv`](#interface-Argv) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:119` |
| [`CONFIG_NAME`](#interface-CONFIG_NAME) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:72` |
| [`ConfigModel`](#interface-ConfigModel) | class | ×0 | ×0 | A part of `factory.yaml`. Keys this module does not know are ignored. | `src/lib/factory_preview.py:113-116` |
| [`INHERITED_ENVIRONMENT`](#interface-INHERITED_ENVIRONMENT) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:78` |
| [`KILL_WAIT_SECONDS`](#interface-KILL_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:84` |
| [`LOG_TAIL_BYTES`](#interface-LOG_TAIL_BYTES) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:85` |
| [`LOOPBACK`](#interface-LOOPBACK) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:76` |
| [`LivePreview`](#interface-LivePreview) | class | ×0 | ×0 | What a workspace's live preview runs instead, in the worktree itself so edits reload. | `src/lib/factory_preview.py:145-157` |
| [`MACHINE_GATE_MAX_AGE_SECONDS`](#interface-MACHINE_GATE_MAX_AGE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:74` |
| [`MachineSettingsFailure`](#interface-MachineSettingsFailure) | class | ×0 | ×0 | Why the machine's settings could not be read. | `src/lib/factory_preview.py:286-289` |
| [`POOL_ENVIRONMENT`](#interface-POOL_ENVIRONMENT) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:80` |
| [`PREVIEW_DATABASE_VARIABLE`](#interface-PREVIEW_DATABASE_VARIABLE) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:75` |
| [`PortName`](#interface-PortName) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:120` |
| [`READY_REQUEST_TIMEOUT_SECONDS`](#interface-READY_REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:81` |
| [`REVIEW_KEY_PREFIX`](#interface-REVIEW_KEY_PREFIX) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:89` |
| [`REVIEW_POLL_SECONDS`](#interface-REVIEW_POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:93` |
| [`REVIEW_TEARDOWN_SECONDS`](#interface-REVIEW_TEARDOWN_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:92` |
| [`SETUP_TIMEOUT_SECONDS`](#interface-SETUP_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:86` |
| [`SyncRule`](#interface-SyncRule) | class | ×0 | ×0 | Brings installed packages in line, in place: *run* when a file matching *when* changed. | `src/lib/factory_preview.py:160-164` |
| [`TERMINATE_WAIT_SECONDS`](#interface-TERMINATE_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:83` |
| [`preview_gate_url`](#interface-preview_gate_url) | function | ×0 | ×0 | Base URL the browser reaches the preview gate at: `GIGACHAD_PREVIEW_URL`, else the machine's address of the gate. | `src/lib/factory_preview.py:295-306` |
| [`start_review_preview`](#interface-start_review_preview) | function | ×0 | ×0 | Start the review preview of the commit *worktree* has checked out, block until it serves, answer its URL. | `src/lib/factory_preview.py:352-375` |
| [`stop_review_preview`](#interface-stop_review_preview) | function | ×0 | ×0 | End the review preview of *task_id* like `stop_preview`; nothing to stop is fine. | `src/lib/factory_preview.py:378-380` |

<a id="interface-PreviewError"></a>

**`PreviewError`** · `src/lib/factory_preview.py:105-106` · class · ×6 files · ×33 uses

```python
class PreviewError(RuntimeError)
```

A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why.

<a id="interface-PreviewNotConfigured"></a>

**`PreviewNotConfigured`** · `src/lib/factory_preview.py:109-110` · class · ×3 files · ×7 uses

```python
class PreviewNotConfigured(LookupError)
```

The workspace's `factory.yaml` has no `preview` section.

<a id="interface-_locked"></a>

**`_locked`** · `src/lib/factory_preview.py:634-640` · function · ×3 files · ×17 uses

```python
def _locked() -> Iterator[None]
```

Hold the previews' lock: one start or stop at a time over all workers, so no two take the same port.

<a id="interface-_state_root"></a>

**`_state_root`** · `src/lib/factory_preview.py:625-626` · function · ×3 files · ×7 uses

```python
def _state_root() -> Path
```

<a id="interface-_task_directory"></a>

**`_task_directory`** · `src/lib/factory_preview.py:629-630` · function · ×3 files · ×10 uses

```python
def _task_directory(task_id: str) -> Path
```

<a id="interface-PreviewConfig"></a>

**`PreviewConfig`** · `src/lib/factory_preview.py:193-250` · class · ×2 files · ×14 uses

```python
class PreviewConfig(ConfigModel)
```

The `preview` section of `factory.yaml`.

- `extra_ports` names ports a process listens on besides its own; `review_gate` runs only in a review preview
  and a workspace's live preview
- `app`: the repository offers a workspace's live preview as the whole window; `live` its variants

<a id="interface-PreviewState"></a>

**`PreviewState`** · `src/lib/factory_preview.py:264-282` · class · ×2 files · ×2 uses

```python
class PreviewState(BaseModel)
```

What `state.json` keeps of a preview.

- `task_id` is the state key: a task's id for its UI preview, `review-<wave id>` for the wave's review preview
- `ports` holds every process name and `extra_ports`, `processes` those started so far
- `review_url` is the URL on the preview's own gate, when it runs one (review and live previews)

<a id="interface-ProcessState"></a>

**`ProcessState`** · `src/lib/factory_preview.py:253-261` · class · ×2 files · ×3 uses

```python
class ProcessState(BaseModel)
```

A started process. `pid` is also its process group and session, `start_ticks` tells it from a later process
with the same pid.

<a id="interface-_allocate_ports"></a>

**`_allocate_ports`** · `src/lib/factory_preview.py:673-685` · function · ×2 files · ×2 uses

```python
def _allocate_ports(names: list[str]) -> dict[str, int]
```

A free port of `PREVIEW_PORTS` per name: one no recorded preview holds and nothing listens on.

<a id="interface-_boot_id"></a>

**`_boot_id`** · `src/lib/factory_preview.py:730-731` · function · ×2 files · ×3 uses

```python
def _boot_id() -> str
```

<a id="interface-_create_empty_database"></a>

**`_create_empty_database`** · `src/lib/factory_preview.py:456-458` · function · ×2 files · ×3 uses

```python
def _create_empty_database(database: str) -> None
```

Make *database*, replacing one a crashed start left.

<a id="interface-_drop_database"></a>

**`_drop_database`** · `src/lib/factory_preview.py:461-462` · function · ×2 files · ×3 uses

```python
def _drop_database(database: str) -> None
```

<a id="interface-_ended_error"></a>

**`_ended_error`** · `src/lib/factory_preview.py:834-835` · function · ×2 files · ×2 uses

```python
def _ended_error(process: ProcessState) -> str
```

<a id="interface-_ended_process"></a>

**`_ended_process`** · `src/lib/factory_preview.py:829-831` · function · ×2 files · ×5 uses

```python
def _ended_process(state: PreviewState) -> ProcessState | None
```

The first recorded process of *state* that no longer runs.

<a id="interface-_filled"></a>

**`_filled`** · `src/lib/factory_preview.py:664-670` · function · ×2 files · ×7 uses

```python
def _filled(template: str, values: dict[str, str]) -> str
```

<a id="interface-_log_tail"></a>

**`_log_tail`** · `src/lib/factory_preview.py:817-826` · function · ×2 files · ×2 uses

```python
def _log_tail(log: str) -> str
```

The end of the log file *log* as a suffix for an error message, empty without output.

<a id="interface-_new_state"></a>

**`_new_state`** · `src/lib/factory_preview.py:437-453` · function · ×2 files · ×2 uses

```python
def _new_state(key: str, config: PreviewConfig, paths: dict[str, str], with_review_gate: bool) -> PreviewState
```

The record of a preview under *key* that runs nothing yet: its ports taken, its URLs filled, its database
named but not made. Hold the lock; the state is not written yet.

*paths* are the path placeholders (`repo_path`, `worktree_path`) and their values.

<a id="interface-_placeholder_values"></a>

**`_placeholder_values`** · `src/lib/factory_preview.py:465-470` · function · ×2 files · ×6 uses

```python
def _placeholder_values(state: PreviewState, paths: dict[str, str]) -> dict[str, str]
```

<a id="interface-_preview_config"></a>

**`_preview_config`** · `src/lib/factory_preview.py:587-596` · function · ×2 files · ×5 uses

```python
def _preview_config(workspace: Path) -> PreviewConfig
```

The `preview` section of the workspace's `factory.yaml`, placeholders as written.

<a id="interface-_preview_processes"></a>

**`_preview_processes`** · `src/lib/factory_preview.py:432-434` · function · ×2 files · ×6 uses

```python
def _preview_processes(config: PreviewConfig, with_review_gate: bool) -> list[PreviewProcess]
```

<a id="interface-_spawn"></a>

**`_spawn`** · `src/lib/factory_preview.py:710-720` · function · ×2 files · ×2 uses

```python
def _spawn(name: str, argv: list[str], ready_url: str, workspace: Path, environment: dict[str, str], log: Path) -> ProcessState
```

Start *argv* in *workspace* as the leader of a new session, its output going to *log*.

<a id="interface-_write_state"></a>

**`_write_state`** · `src/lib/factory_preview.py:658-661` · function · ×2 files · ×23 uses

```python
def _write_state(state: PreviewState) -> None
```

Replace the task's `state.json` in one step: a reader never sees half a file.

<a id="interface-preview_server_url"></a>

**`preview_server_url`** · `src/lib/factory_preview.py:549-552` · function · ×2 files · ×2 uses

```python
def preview_server_url() -> str
```

The development database: its server holds every preview's database. The backend's own database when
`GIGACHAD_PREVIEW_DATABASE_URL` is unset.

<a id="interface-stop_preview"></a>

**`stop_preview`** · `src/lib/factory_preview.py:522-531` · function · ×2 files · ×2 uses

```python
def stop_preview(task_id: str) -> None
```

End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory.

Nothing to stop is fine. `PreviewError` when the database cannot be dropped: the state stays for another try.

<a id="interface-AppConfig"></a>

**`AppConfig`** · `src/lib/factory_preview.py:175-187` · class · ×1 files · ×3 uses

```python
class AppConfig(ConfigModel)
```

An app agents can claim (`lib.app_slots`): *processes* of the section under a name, *description* is all they see.

`argv` replaces the argv of the processes it names, `on_claim` runs for every new claimant after its data is reset.

<a id="interface-DATABASE_CONNECT_TIMEOUT_SECONDS"></a>

**`DATABASE_CONNECT_TIMEOUT_SECONDS`** · `src/lib/factory_preview.py:88` · constant · ×1 files · ×1 uses

```python
DATABASE_CONNECT_TIMEOUT_SECONDS
```

<a id="interface-Preview"></a>

**`Preview`** · `src/lib/factory_preview.py:123-128` · class · ×1 files · ×4 uses

```python
class Preview(BaseModel)
```

A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail.

<a id="interface-PreviewProcess"></a>

**`PreviewProcess`** · `src/lib/factory_preview.py:131-142` · class · ×1 files · ×3 uses

```python
class PreviewProcess(ConfigModel)
```

One process of a preview. Its `name` picks its port (`{port.<name>}`), `ready_url` answers once it serves.

In an app slot (`lib.app_slots`), `keeps_running` lets it serve one claimant after the other: it reloads changed files
by itself and holds no data. `restart_on` names the files whose change restarts it even so; unset, any file's does.

<a id="interface-_DIRECT"></a>

**`_DIRECT`** · `src/lib/factory_preview.py:100` · constant · ×1 files · ×1 uses

```python
_DIRECT
```

<a id="interface-_TASK_ID"></a>

**`_TASK_ID`** · `src/lib/factory_preview.py:94` · constant · ×1 files · ×1 uses

```python
_TASK_ID
```

<a id="interface-_admin"></a>

**`_admin`** · `src/lib/factory_preview.py:698-707` · function · ×1 files · ×1 uses

```python
def _admin(name: str, verb: str, *statements: LiteralString) -> None
```

Run *statements*, each naming database *name*, on the previews' server; *verb* says what failed.

<a id="interface-_end_processes"></a>

**`_end_processes`** · `src/lib/factory_preview.py:790-796` · function · ×1 files · ×3 uses

```python
def _end_processes(state: PreviewState) -> None
```

End the process groups of *state*: SIGTERM, then SIGKILL to what is left.

<a id="interface-_own_groups"></a>

**`_own_groups`** · `src/lib/factory_preview.py:751-764` · function · ×1 files · ×1 uses

```python
def _own_groups(state: PreviewState) -> list[int]
```

The process groups of *state* that may be signalled.

None from another boot, and none whose pid now belongs to a later process. A leader that is gone leaves its
group to what it started (`npm exec` and the server under it): the kernel keeps that id from new processes.

<a id="interface-_process_environment"></a>

**`_process_environment`** · `src/lib/factory_preview.py:473-481` · function · ×1 files · ×2 uses

```python
def _process_environment(config: PreviewConfig, values: dict[str, str]) -> dict[str, str]
```

All a preview's process gets: few inherited variables, a small pool and the section's `env`, its names marked as sandboxed.

<a id="interface-_process_stat"></a>

**`_process_stat`** · `src/lib/factory_preview.py:734-742` · function · ×1 files · ×1 uses

```python
def _process_stat(pid: int) -> tuple[str, int, int] | None
```

State letter, process group and start time (clock ticks since boot) of *pid*, None when there is no such process.

<a id="interface-_readable_state"></a>

**`_readable_state`** · `src/lib/factory_preview.py:650-655` · function · ×1 files · ×1 uses

```python
def _readable_state(task_id: str) -> PreviewState | None
```

The task's state, None when it cannot be read: one bad file must not block every other preview's start.

<a id="interface-_reap"></a>

**`_reap`** · `src/lib/factory_preview.py:723-727` · function · ×1 files · ×6 uses

```python
def _reap() -> None
```

Collect the ended processes this worker started, so they do not stay behind as zombies.

<a id="interface-_responds"></a>

**`_responds`** · `src/lib/factory_preview.py:807-814` · function · ×1 files · ×1 uses

```python
def _responds(url: str) -> bool
```

<a id="interface-_run_setup"></a>

**`_run_setup`** · `src/lib/factory_preview.py:570-584` · function · ×1 files · ×1 uses

```python
def _run_setup(commands: list[list[str]], checkout: Path, environment: dict[str, str], log: Path) -> None
```

Run the setup *commands* in turn in *checkout*, output to *log*. `PreviewError` with the log tail on a failure.

<a id="interface-_runs"></a>

**`_runs`** · `src/lib/factory_preview.py:745-748` · function · ×1 files · ×1 uses

```python
def _runs(state: PreviewState, process: ProcessState) -> bool
```

Whether the recorded *process* itself still runs: same boot, same start time, not a zombie.

<a id="interface-_signal_groups"></a>

**`_signal_groups`** · `src/lib/factory_preview.py:773-776` · function · ×1 files · ×1 uses

```python
def _signal_groups(groups: list[int], signal_number: signal.Signals) -> None
```

<a id="interface-_start_processes"></a>

**`_start_processes`** · `src/lib/factory_preview.py:484-507` · function · ×1 files · ×2 uses

```python
def _start_processes(
    state: PreviewState, config: PreviewConfig, workdir: Path, paths: dict[str, str], with_review_gate: bool,
) -> None
```

Run *config*'s setup in *workdir*, then start its processes there, each recorded in *state* as it starts.

`PreviewError` when a step fails; what started by then keeps running for the caller to end.

<a id="interface-_status"></a>

**`_status`** · `src/lib/factory_preview.py:838-843` · function · ×1 files · ×2 uses

```python
def _status(state: PreviewState) -> Preview
```

The preview as the browser sees it, its URL on the preview gate.

<a id="interface-_wait_until_gone"></a>

**`_wait_until_gone`** · `src/lib/factory_preview.py:779-787` · function · ×1 files · ×1 uses

```python
def _wait_until_gone(groups: list[int], seconds: float) -> bool
```

<a id="interface-get_preview"></a>

**`get_preview`** · `src/lib/factory_preview.py:510-519` · function · ×1 files · ×1 uses

```python
def get_preview(task_id: str) -> Preview | None
```

The preview of *task_id*, None when none was started or it was stopped.

`ready` once every `ready_url` answers, `failed` when a process no longer runs or `ready_timeout_s` passed
without all of them answering, else `starting`. A failed preview keeps its logs and ports until it is stopped
or started again.

<a id="interface-start_preview"></a>

**`start_preview`** · `src/lib/factory_preview.py:332-349` · function · ×1 files · ×1 uses

```python
def start_preview(task: FactoryTaskRef) -> Preview
```

Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it serves.

A preview that already starts or serves is answered as it is, a failed one is torn down and started again.
`PreviewNotConfigured` without a `preview` section, `PreviewError` when the gate's address, the task's code, a port,
the database, a setup command or a process fails.

<a id="interface-through_gate"></a>

**`through_gate`** · `src/lib/factory_preview.py:320-322` · function · ×1 files · ×2 uses

```python
def through_gate(url: str) -> str
```

Move a preview's loopback URL onto the preview gate, keeping path and query. Any other URL stays as it is.

<a id="interface-AppName"></a>

**`AppName`** · `src/lib/factory_preview.py:190` · constant · ×0 files · ×0 uses

```python
AppName
```

<a id="interface-AppVersion"></a>

**`AppVersion`** · `src/lib/factory_preview.py:167-172` · class · ×0 files · ×0 uses

```python
class AppVersion(ConfigModel)
```

How an app proves which commit it serves: *file* gets *content* with `{commit}` filled, *url* then answers it.

<a id="interface-Argv"></a>

**`Argv`** · `src/lib/factory_preview.py:119` · constant · ×0 files · ×0 uses

```python
Argv
```

<a id="interface-CONFIG_NAME"></a>

**`CONFIG_NAME`** · `src/lib/factory_preview.py:72` · constant · ×0 files · ×0 uses

```python
CONFIG_NAME
```

<a id="interface-ConfigModel"></a>

**`ConfigModel`** · `src/lib/factory_preview.py:113-116` · class · ×0 files · ×0 uses

```python
class ConfigModel(BaseModel)
```

A part of `factory.yaml`. Keys this module does not know are ignored.

<a id="interface-INHERITED_ENVIRONMENT"></a>

**`INHERITED_ENVIRONMENT`** · `src/lib/factory_preview.py:78` · constant · ×0 files · ×0 uses

```python
INHERITED_ENVIRONMENT
```

<a id="interface-KILL_WAIT_SECONDS"></a>

**`KILL_WAIT_SECONDS`** · `src/lib/factory_preview.py:84` · constant · ×0 files · ×0 uses

```python
KILL_WAIT_SECONDS
```

<a id="interface-LOG_TAIL_BYTES"></a>

**`LOG_TAIL_BYTES`** · `src/lib/factory_preview.py:85` · constant · ×0 files · ×0 uses

```python
LOG_TAIL_BYTES
```

<a id="interface-LOOPBACK"></a>

**`LOOPBACK`** · `src/lib/factory_preview.py:76` · constant · ×0 files · ×0 uses

```python
LOOPBACK
```

<a id="interface-LivePreview"></a>

**`LivePreview`** · `src/lib/factory_preview.py:145-157` · class · ×0 files · ×0 uses

```python
class LivePreview(ConfigModel)
```

What a workspace's live preview runs instead, in the worktree itself so edits reload.

- `setup` replaces the section's `setup`, `argv` the argv of the processes it names, `env` the entries it names
- `database: copy` starts it on a copy of the development database, in which the tables `without_rows` names are
  empty (`lib.database_copy`)

<a id="interface-MACHINE_GATE_MAX_AGE_SECONDS"></a>

**`MACHINE_GATE_MAX_AGE_SECONDS`** · `src/lib/factory_preview.py:74` · constant · ×0 files · ×0 uses

```python
MACHINE_GATE_MAX_AGE_SECONDS
```

<a id="interface-MachineSettingsFailure"></a>

**`MachineSettingsFailure`** · `src/lib/factory_preview.py:286-289` · class · ×0 files · ×0 uses

```python
class MachineSettingsFailure
```

Why the machine's settings could not be read.

<a id="interface-POOL_ENVIRONMENT"></a>

**`POOL_ENVIRONMENT`** · `src/lib/factory_preview.py:80` · constant · ×0 files · ×0 uses

```python
POOL_ENVIRONMENT
```

<a id="interface-PREVIEW_DATABASE_VARIABLE"></a>

**`PREVIEW_DATABASE_VARIABLE`** · `src/lib/factory_preview.py:75` · constant · ×0 files · ×0 uses

```python
PREVIEW_DATABASE_VARIABLE
```

<a id="interface-PortName"></a>

**`PortName`** · `src/lib/factory_preview.py:120` · constant · ×0 files · ×0 uses

```python
PortName
```

<a id="interface-READY_REQUEST_TIMEOUT_SECONDS"></a>

**`READY_REQUEST_TIMEOUT_SECONDS`** · `src/lib/factory_preview.py:81` · constant · ×0 files · ×0 uses

```python
READY_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-REVIEW_KEY_PREFIX"></a>

**`REVIEW_KEY_PREFIX`** · `src/lib/factory_preview.py:89` · constant · ×0 files · ×0 uses

```python
REVIEW_KEY_PREFIX
```

<a id="interface-REVIEW_POLL_SECONDS"></a>

**`REVIEW_POLL_SECONDS`** · `src/lib/factory_preview.py:93` · constant · ×0 files · ×0 uses

```python
REVIEW_POLL_SECONDS
```

<a id="interface-REVIEW_TEARDOWN_SECONDS"></a>

**`REVIEW_TEARDOWN_SECONDS`** · `src/lib/factory_preview.py:92` · constant · ×0 files · ×0 uses

```python
REVIEW_TEARDOWN_SECONDS
```

<a id="interface-SETUP_TIMEOUT_SECONDS"></a>

**`SETUP_TIMEOUT_SECONDS`** · `src/lib/factory_preview.py:86` · constant · ×0 files · ×0 uses

```python
SETUP_TIMEOUT_SECONDS
```

<a id="interface-SyncRule"></a>

**`SyncRule`** · `src/lib/factory_preview.py:160-164` · class · ×0 files · ×0 uses

```python
class SyncRule(ConfigModel)
```

Brings installed packages in line, in place: *run* when a file matching *when* changed.

<a id="interface-TERMINATE_WAIT_SECONDS"></a>

**`TERMINATE_WAIT_SECONDS`** · `src/lib/factory_preview.py:83` · constant · ×0 files · ×0 uses

```python
TERMINATE_WAIT_SECONDS
```

<a id="interface-preview_gate_url"></a>

**`preview_gate_url`** · `src/lib/factory_preview.py:295-306` · function · ×0 files · ×0 uses

```python
def preview_gate_url() -> str
```

Base URL the browser reaches the preview gate at: `GIGACHAD_PREVIEW_URL`, else the machine's address of the gate.

`PreviewError` when the variable is unset and the machine's settings cannot be read.

<a id="interface-start_review_preview"></a>

**`start_review_preview`** · `src/lib/factory_preview.py:352-375` · function · ×0 files · ×0 uses

```python
def start_review_preview(task_id: str, worktree: Path) -> str
```

Start the review preview of the commit *worktree* has checked out, block until it serves, answer its URL.

- Runs the `preview` section's processes and its `review_gate`; the URL is the section's `url` on that gate
- A review preview of the task that runs already is replaced: the reviewed commit may have moved
- Gives up `REVIEW_TEARDOWN_SECONDS` before `review_preview.ready_timeout_s`, else after the section's own timeout
- `PreviewError` when it fails or is not ready in time, `PreviewNotConfigured` without a `preview` section; nothing
  of it is left then

<a id="interface-stop_review_preview"></a>

**`stop_review_preview`** · `src/lib/factory_preview.py:378-380` · function · ×0 files · ×0 uses

```python
def stop_review_preview(task_id: str) -> None
```

End the review preview of *task_id* like `stop_preview`; nothing to stop is fine.
