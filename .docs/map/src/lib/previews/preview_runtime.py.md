# `src/lib/previews/preview_runtime.py`

Starts and stops a preview's processes, ports, database and state, whatever kind of preview it is.

Consumes:
- The `preview` section of a folder's `factory.yaml`, and the development database server or the one `GIGACHAD_PREVIEW_DATABASE_URL` names
- The machine settings or `GIGACHAD_PREVIEW_URL` for the preview gate's address

Provides:
- The schema of the `preview` section and its live variant
- State per preview, two cross-process locks, port allocation and the gate URL
- Setup and start of a section's processes, appended to the preview's state as each starts, so a caller can start a section in parts
- Removal of a preview, also of one whose state cannot be read

Invariants:
- The preview's lock is taken before the shared lock
- No process group is signalled from another boot or when its pid now belongs to a later process; a group whose leader is gone is still signalled

State:
- `state.json` and logs per preview under `factory-previews/<key>` in the app's state folder; the preview locks lie apart in `factory-preview-locks`

Facts:
- Stopping a preview with an unreadable state removes its database and directory but does not end its processes; the warning logs the pids `state.json` still names, an empty list when none can be read from it
- A preview process gets only a few inherited variables; a `PI_CODING_AGENT_DIR` among them is set to the user's agent folder, not an agent session's private one
- `keeps_running` is only declared here: app slots and live previews decide what it does

## Directory

- [`src/lib/previews/`](../previews.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/addresses.py`](../foundation/addresses.py.md)
- [`src/lib/foundation/atomic_write.py`](../foundation/atomic_write.py.md)
- [`src/lib/foundation/file_lock.py`](../foundation/file_lock.py.md)
- [`src/lib/foundation/heavy_jobs.py`](../foundation/heavy_jobs.py.md)
- [`src/lib/foundation/machine_settings.py`](../foundation/machine_settings.py.md)
- [`src/lib/foundation/process_owner.py`](../foundation/process_owner.py.md)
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
- [`src/lib/threads/decisions.py`](../threads/decisions.py.md)
- [`src/lib/threads/spare_threads.py`](../threads/spare_threads.py.md)
- [`src/lib/threads/workspace_follow_ups.py`](../threads/workspace_follow_ups.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewError`](#interface-PreviewError) | class | ×10 | ×67 | A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why. | `src/lib/previews/preview_runtime.py:75-76` |
| [`PreviewNotConfigured`](#interface-PreviewNotConfigured) | class | ×4 | ×10 | The folder's `factory.yaml` has no `preview` section. | `src/lib/previews/preview_runtime.py:83-84` |
| [`PreviewState`](#interface-PreviewState) | class | ×4 | ×8 | What `state.json` keeps of a preview. | `src/lib/previews/preview_runtime.py:232-250` |
| [`preview_directory`](#interface-preview_directory) | function | ×4 | ×12 |  | `src/lib/previews/preview_runtime.py:497-498` |
| [`state_root`](#interface-state_root) | function | ×4 | ×7 |  | `src/lib/previews/preview_runtime.py:493-494` |
| [`stop_preview`](#interface-stop_preview) | function | ×4 | ×5 | End the preview under state key *key* and remove its database and directory. Nothing to stop is fine. | `src/lib/previews/preview_runtime.py:397-414` |
| [`PreviewConfig`](#interface-PreviewConfig) | class | ×3 | ×18 | The `preview` section of `factory.yaml`. | `src/lib/previews/preview_runtime.py:167-219` |
| [`create_empty_database`](#interface-create_empty_database) | function | ×3 | ×4 | Make *database*, replacing one of that name. | `src/lib/previews/preview_runtime.py:337-339` |
| [`new_state`](#interface-new_state) | function | ×3 | ×3 | The record of a preview under *key* that runs nothing yet and whose database is not made. | `src/lib/previews/preview_runtime.py:306-322` |
| [`preview_lock`](#interface-preview_lock) | function | ×3 | ×14 | Hold the preview *key* alone. Never take it while holding `shared_lock` or another preview's. | `src/lib/previews/preview_runtime.py:506-509` |
| [`read_preview_config`](#interface-read_preview_config) | function | ×3 | ×7 | The `preview` section of the workspace's `factory.yaml`, placeholders as written. | `src/lib/previews/preview_runtime.py:468-477` |
| [`shared_lock`](#interface-shared_lock) | function | ×3 | ×10 | Hold the lock all previews share, so no two take the same port. Nothing slow runs under it. | `src/lib/previews/preview_runtime.py:501-503` |
| [`write_state`](#interface-write_state) | function | ×3 | ×27 |  | `src/lib/previews/preview_runtime.py:527-529` |
| [`DIRECT_OPENER`](#interface-DIRECT_OPENER) | constant | ×2 | ×2 |  | `src/lib/previews/preview_runtime.py:70` |
| [`PREVIEW_ID`](#interface-PREVIEW_ID) | constant | ×2 | ×2 |  | `src/lib/previews/preview_runtime.py:67` |
| [`Preview`](#interface-Preview) | class | ×2 | ×8 | A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail. | `src/lib/previews/preview_runtime.py:97-102` |
| [`ProcessState`](#interface-ProcessState) | class | ×2 | ×3 | A started process, the leader of its process group. `start_ticks` tells it from a later one with the same pid. | `src/lib/previews/preview_runtime.py:222-229` |
| [`REVIEW_KEY_PREFIX`](#interface-REVIEW_KEY_PREFIX) | constant | ×2 | ×3 |  | `src/lib/previews/preview_runtime.py:65` |
| [`allocate_ports`](#interface-allocate_ports) | function | ×2 | ×3 | A free port of `PREVIEW_PORTS` per name. Only a written state takes them, so hold `shared_lock` until then. | `src/lib/previews/preview_runtime.py:545-557` |
| [`current_boot_id`](#interface-current_boot_id) | function | ×2 | ×3 |  | `src/lib/previews/preview_runtime.py:602-603` |
| [`database_keys`](#interface-database_keys) | function | ×2 | ×2 | The state keys starting with *key_prefix* that have a database, with or without a state. | `src/lib/previews/preview_runtime.py:329-334` |
| [`drop_database`](#interface-drop_database) | function | ×2 | ×3 |  | `src/lib/previews/preview_runtime.py:342-343` |
| [`ended_error`](#interface-ended_error) | function | ×2 | ×3 |  | `src/lib/previews/preview_runtime.py:715-716` |
| [`ended_process`](#interface-ended_process) | function | ×2 | ×5 | The first recorded process of *state* that no longer runs. | `src/lib/previews/preview_runtime.py:710-712` |
| [`fill_placeholders`](#interface-fill_placeholders) | function | ×2 | ×4 |  | `src/lib/previews/preview_runtime.py:532-538` |
| [`own_groups`](#interface-own_groups) | function | ×2 | ×2 | The process groups of *state* that may be signalled: none from another boot or of a later process with the same pid. | `src/lib/previews/preview_runtime.py:613-624` |
| [`placeholder_values`](#interface-placeholder_values) | function | ×2 | ×6 |  | `src/lib/previews/preview_runtime.py:346-351` |
| [`preview_processes`](#interface-preview_processes) | function | ×2 | ×6 |  | `src/lib/previews/preview_runtime.py:301-303` |
| [`preview_status`](#interface-preview_status) | function | ×2 | ×4 | The preview as the browser sees it, its URL on the preview gate. | `src/lib/previews/preview_runtime.py:719-724` |
| [`read_log_tail`](#interface-read_log_tail) | function | ×2 | ×2 | The end of the log file *log* as a suffix for an error message, empty without output. | `src/lib/previews/preview_runtime.py:698-707` |
| [`read_state_if_readable`](#interface-read_state_if_readable) | function | ×2 | ×2 | The preview's state, None also when it cannot be read: one bad file must not block every other preview. | `src/lib/previews/preview_runtime.py:519-524` |
| [`reap_children`](#interface-reap_children) | function | ×2 | ×10 | Collect the ended processes this worker started, so they do not stay behind as zombies. | `src/lib/previews/preview_runtime.py:595-599` |
| [`responds`](#interface-responds) | function | ×2 | ×2 |  | `src/lib/previews/preview_runtime.py:688-695` |
| [`spawn_process`](#interface-spawn_process) | function | ×2 | ×2 | Start *argv* in *workspace* as the leader of a new session, its output going to *log*. | `src/lib/previews/preview_runtime.py:582-592` |
| [`start_processes`](#interface-start_processes) | function | ×2 | ×3 | Run *config*'s setup in *workdir*, then start its processes there, each recorded in *state* as it starts. | `src/lib/previews/preview_runtime.py:371-394` |
| [`still_runs`](#interface-still_runs) | function | ×2 | ×2 | Whether the recorded *process* itself still runs: same boot, same start time, not a zombie. | `src/lib/previews/preview_runtime.py:606-610` |
| [`wait_until_gone`](#interface-wait_until_gone) | function | ×2 | ×2 |  | `src/lib/previews/preview_runtime.py:660-668` |
| [`AppConfig`](#interface-AppConfig) | class | ×1 | ×3 | An app agents can claim: some of the section's processes under a name. Agents see its `description` alone. | `src/lib/previews/preview_runtime.py:149-161` |
| [`CONFIG_NAME`](#interface-CONFIG_NAME) | constant | ×1 | ×1 |  | `src/lib/previews/preview_runtime.py:44` |
| [`DATABASE_CONNECT_TIMEOUT_SECONDS`](#interface-DATABASE_CONNECT_TIMEOUT_SECONDS) | constant | ×1 | ×1 |  | `src/lib/previews/preview_runtime.py:64` |
| [`LOOPBACK`](#interface-LOOPBACK) | constant | ×1 | ×1 |  | `src/lib/previews/preview_runtime.py:50` |
| [`NoFreePreviewPort`](#interface-NoFreePreviewPort) | class | ×1 | ×1 | Every port of `PREVIEW_PORTS` is held or listened on. | `src/lib/previews/preview_runtime.py:79-80` |
| [`PreviewProcess`](#interface-PreviewProcess) | class | ×1 | ×1 | One process of a preview. Its `name` picks its port (`{port.&lt;name>}`), `ready_url` answers once it serves. | `src/lib/previews/preview_runtime.py:105-117` |
| [`STAND_IN_FOLDER`](#interface-STAND_IN_FOLDER) | constant | ×1 | ×2 |  | `src/lib/previews/preview_runtime.py:56` |
| [`database_name`](#interface-database_name) | function | ×1 | ×1 |  | `src/lib/previews/preview_runtime.py:325-326` |
| [`end_processes`](#interface-end_processes) | function | ×1 | ×3 | End the process groups of *state*: SIGTERM, then SIGKILL to what is left. | `src/lib/previews/preview_runtime.py:671-677` |
| [`fill_argv`](#interface-fill_argv) | function | ×1 | ×3 |  | `src/lib/previews/preview_runtime.py:541-542` |
| [`loopback_status`](#interface-loopback_status) | function | ×1 | ×1 |  | `src/lib/previews/preview_runtime.py:727-742` |
| [`move_onto`](#interface-move_onto) | function | ×1 | ×1 |  | `src/lib/previews/preview_runtime.py:288-292` |
| [`preview_gate_url`](#interface-preview_gate_url) | function | ×1 | ×1 | Base URL the browser reaches the preview gate at. `PreviewError` when the machine's settings cannot be read. | `src/lib/previews/preview_runtime.py:261-269` |
| [`preview_server_url`](#interface-preview_server_url) | function | ×1 | ×2 | The development database, on whose server every preview's database is made. | `src/lib/previews/preview_runtime.py:432-434` |
| [`process_environment`](#interface-process_environment) | function | ×1 | ×2 | All a preview's process gets: few inherited variables, a small pool and the section's `env`. | `src/lib/previews/preview_runtime.py:354-368` |
| [`read_factory_document`](#interface-read_factory_document) | function | ×1 | ×1 | The parsed `factory.yaml` *file*, empty when there is none. | `src/lib/previews/preview_runtime.py:480-490` |
| [`read_state`](#interface-read_state) | function | ×1 | ×4 |  | `src/lib/previews/preview_runtime.py:512-516` |
| [`remove_remains`](#interface-remove_remains) | function | ×1 | ×1 | Remove the database and directory of a preview that has no readable state. Hold its lock. | `src/lib/previews/preview_runtime.py:426-429` |
| [`run_setup`](#interface-run_setup) | function | ×1 | ×1 | Run the setup *commands* in turn in *checkout*, output to *log*. `PreviewError` with the log tail on a failure. | `src/lib/previews/preview_runtime.py:449-465` |
| [`signal_groups`](#interface-signal_groups) | function | ×1 | ×1 |  | `src/lib/previews/preview_runtime.py:654-657` |
| [`tear_down`](#interface-tear_down) | function | ×1 | ×3 | End the processes of *state*, then remove its database and directory. | `src/lib/previews/preview_runtime.py:680-685` |
| [`through_gate`](#interface-through_gate) | function | ×1 | ×3 | Move a preview's loopback URL onto the preview gate, keeping path and query. Any other URL stays as it is. | `src/lib/previews/preview_runtime.py:283-285` |
| [`with_replaced_argv`](#interface-with_replaced_argv) | function | ×1 | ×2 | *process* with the argv *replacements* holds under its name, unchanged when it holds none. | `src/lib/previews/preview_runtime.py:295-298` |
| [`AppName`](#interface-AppName) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:164` |
| [`AppVersion`](#interface-AppVersion) | class | ×0 | ×0 | How an app proves which commit it serves: *file* gets *content* with `{commit}` filled, *url* then answers it. | `src/lib/previews/preview_runtime.py:141-146` |
| [`Argv`](#interface-Argv) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:93` |
| [`ConfigModel`](#interface-ConfigModel) | class | ×0 | ×0 | A part of `factory.yaml`. Keys this module does not know are ignored. | `src/lib/previews/preview_runtime.py:87-90` |
| [`DATABASE_PREFIX`](#interface-DATABASE_PREFIX) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:49` |
| [`INHERITED_ENVIRONMENT`](#interface-INHERITED_ENVIRONMENT) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:52` |
| [`KILL_WAIT_SECONDS`](#interface-KILL_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:60` |
| [`LOG_TAIL_BYTES`](#interface-LOG_TAIL_BYTES) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:61` |
| [`LivePreview`](#interface-LivePreview) | class | ×0 | ×0 | What a workspace's live preview runs instead of the section's own entries. | `src/lib/previews/preview_runtime.py:120-131` |
| [`MACHINE_GATE_MAX_AGE_SECONDS`](#interface-MACHINE_GATE_MAX_AGE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:46` |
| [`MachineSettingsFailure`](#interface-MachineSettingsFailure) | class | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:254-255` |
| [`POOL_ENVIRONMENT`](#interface-POOL_ENVIRONMENT) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:54` |
| [`PREVIEW_DATABASE_VARIABLE`](#interface-PREVIEW_DATABASE_VARIABLE) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:47` |
| [`PortName`](#interface-PortName) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:94` |
| [`READY_REQUEST_TIMEOUT_SECONDS`](#interface-READY_REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:57` |
| [`SETUP_TIMEOUT_SECONDS`](#interface-SETUP_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:62` |
| [`SyncRule`](#interface-SyncRule) | class | ×0 | ×0 | Brings installed packages in line: *run* when a file matching *when* changed. | `src/lib/previews/preview_runtime.py:134-138` |
| [`TERMINATE_WAIT_SECONDS`](#interface-TERMINATE_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:59` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/previews/preview_runtime.py:42` |

<a id="interface-PreviewError"></a>

**`PreviewError`** · `src/lib/previews/preview_runtime.py:75-76` · class · ×10 files · ×67 uses

```python
class PreviewError(RuntimeError)
```

A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why.

<a id="interface-PreviewNotConfigured"></a>

**`PreviewNotConfigured`** · `src/lib/previews/preview_runtime.py:83-84` · class · ×4 files · ×10 uses

```python
class PreviewNotConfigured(LookupError)
```

The folder's `factory.yaml` has no `preview` section.

<a id="interface-PreviewState"></a>

**`PreviewState`** · `src/lib/previews/preview_runtime.py:232-250` · class · ×4 files · ×8 uses

```python
class PreviewState(BaseModel)
```

What `state.json` keeps of a preview.

- `task_id` is its state key, whatever kind of preview it is
- `ports` holds every process name and `extra_ports`, `processes` those started so far
- `review_url`: the URL on the preview's own gate, when it runs one

<a id="interface-preview_directory"></a>

**`preview_directory`** · `src/lib/previews/preview_runtime.py:497-498` · function · ×4 files · ×12 uses

```python
def preview_directory(key: str) -> Path
```

<a id="interface-state_root"></a>

**`state_root`** · `src/lib/previews/preview_runtime.py:493-494` · function · ×4 files · ×7 uses

```python
def state_root() -> Path
```

<a id="interface-stop_preview"></a>

**`stop_preview`** · `src/lib/previews/preview_runtime.py:397-414` · function · ×4 files · ×5 uses

```python
def stop_preview(key: str) -> None
```

End the preview under state key *key* and remove its database and directory. Nothing to stop is fine.

- One whose state cannot be read is removed too; its processes end only by themselves, the log names their pids
- `PreviewError` when the database cannot be dropped: the state stays for another try

<a id="interface-PreviewConfig"></a>

**`PreviewConfig`** · `src/lib/previews/preview_runtime.py:167-219` · class · ×3 files · ×18 uses

```python
class PreviewConfig(ConfigModel)
```

The `preview` section of `factory.yaml`.

- `extra_ports`: ports a process listens on besides its own
- `review_gate` runs only in review previews, live previews and app slots
- `app`: a workspace's live preview is offered as the whole window

<a id="interface-create_empty_database"></a>

**`create_empty_database`** · `src/lib/previews/preview_runtime.py:337-339` · function · ×3 files · ×4 uses

```python
def create_empty_database(database: str) -> None
```

Make *database*, replacing one of that name.

<a id="interface-new_state"></a>

**`new_state`** · `src/lib/previews/preview_runtime.py:306-322` · function · ×3 files · ×3 uses

```python
def new_state(key: str, config: PreviewConfig, paths: dict[str, str], with_review_gate: bool) -> PreviewState
```

The record of a preview under *key* that runs nothing yet and whose database is not made.

*paths* are the path placeholders (`repo_path`, `worktree_path`) and their values. Hold `shared_lock` until the state
is written: only a written state holds its ports.

<a id="interface-preview_lock"></a>

**`preview_lock`** · `src/lib/previews/preview_runtime.py:506-509` · function · ×3 files · ×14 uses

```python
def preview_lock(key: str) -> AbstractContextManager[None]
```

Hold the preview *key* alone. Never take it while holding `shared_lock` or another preview's.

<a id="interface-read_preview_config"></a>

**`read_preview_config`** · `src/lib/previews/preview_runtime.py:468-477` · function · ×3 files · ×7 uses

```python
def read_preview_config(workspace: Path) -> PreviewConfig
```

The `preview` section of the workspace's `factory.yaml`, placeholders as written.

<a id="interface-shared_lock"></a>

**`shared_lock`** · `src/lib/previews/preview_runtime.py:501-503` · function · ×3 files · ×10 uses

```python
def shared_lock() -> AbstractContextManager[None]
```

Hold the lock all previews share, so no two take the same port. Nothing slow runs under it.

<a id="interface-write_state"></a>

**`write_state`** · `src/lib/previews/preview_runtime.py:527-529` · function · ×3 files · ×27 uses

```python
def write_state(state: PreviewState) -> None
```

<a id="interface-DIRECT_OPENER"></a>

**`DIRECT_OPENER`** · `src/lib/previews/preview_runtime.py:70` · constant · ×2 files · ×2 uses

```python
DIRECT_OPENER
```

<a id="interface-PREVIEW_ID"></a>

**`PREVIEW_ID`** · `src/lib/previews/preview_runtime.py:67` · constant · ×2 files · ×2 uses

```python
PREVIEW_ID
```

<a id="interface-Preview"></a>

**`Preview`** · `src/lib/previews/preview_runtime.py:97-102` · class · ×2 files · ×8 uses

```python
class Preview(BaseModel)
```

A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail.

<a id="interface-ProcessState"></a>

**`ProcessState`** · `src/lib/previews/preview_runtime.py:222-229` · class · ×2 files · ×3 uses

```python
class ProcessState(BaseModel)
```

A started process, the leader of its process group. `start_ticks` tells it from a later one with the same pid.

<a id="interface-REVIEW_KEY_PREFIX"></a>

**`REVIEW_KEY_PREFIX`** · `src/lib/previews/preview_runtime.py:65` · constant · ×2 files · ×3 uses

```python
REVIEW_KEY_PREFIX
```

<a id="interface-allocate_ports"></a>

**`allocate_ports`** · `src/lib/previews/preview_runtime.py:545-557` · function · ×2 files · ×3 uses

```python
def allocate_ports(names: list[str]) -> dict[str, int]
```

A free port of `PREVIEW_PORTS` per name. Only a written state takes them, so hold `shared_lock` until then.

<a id="interface-current_boot_id"></a>

**`current_boot_id`** · `src/lib/previews/preview_runtime.py:602-603` · function · ×2 files · ×3 uses

```python
def current_boot_id() -> str
```

<a id="interface-database_keys"></a>

**`database_keys`** · `src/lib/previews/preview_runtime.py:329-334` · function · ×2 files · ×2 uses

```python
def database_keys(key_prefix: str) -> set[str]
```

The state keys starting with *key_prefix* that have a database, with or without a state.

<a id="interface-drop_database"></a>

**`drop_database`** · `src/lib/previews/preview_runtime.py:342-343` · function · ×2 files · ×3 uses

```python
def drop_database(database: str) -> None
```

<a id="interface-ended_error"></a>

**`ended_error`** · `src/lib/previews/preview_runtime.py:715-716` · function · ×2 files · ×3 uses

```python
def ended_error(process: ProcessState) -> str
```

<a id="interface-ended_process"></a>

**`ended_process`** · `src/lib/previews/preview_runtime.py:710-712` · function · ×2 files · ×5 uses

```python
def ended_process(state: PreviewState) -> ProcessState | None
```

The first recorded process of *state* that no longer runs.

<a id="interface-fill_placeholders"></a>

**`fill_placeholders`** · `src/lib/previews/preview_runtime.py:532-538` · function · ×2 files · ×4 uses

```python
def fill_placeholders(template: str, values: dict[str, str]) -> str
```

<a id="interface-own_groups"></a>

**`own_groups`** · `src/lib/previews/preview_runtime.py:613-624` · function · ×2 files · ×2 uses

```python
def own_groups(state: PreviewState) -> list[int]
```

The process groups of *state* that may be signalled: none from another boot or of a later process with the same pid.

<a id="interface-placeholder_values"></a>

**`placeholder_values`** · `src/lib/previews/preview_runtime.py:346-351` · function · ×2 files · ×6 uses

```python
def placeholder_values(state: PreviewState, paths: dict[str, str]) -> dict[str, str]
```

<a id="interface-preview_processes"></a>

**`preview_processes`** · `src/lib/previews/preview_runtime.py:301-303` · function · ×2 files · ×6 uses

```python
def preview_processes(config: PreviewConfig, with_review_gate: bool) -> list[PreviewProcess]
```

<a id="interface-preview_status"></a>

**`preview_status`** · `src/lib/previews/preview_runtime.py:719-724` · function · ×2 files · ×4 uses

```python
def preview_status(state: PreviewState) -> Preview
```

The preview as the browser sees it, its URL on the preview gate.

<a id="interface-read_log_tail"></a>

**`read_log_tail`** · `src/lib/previews/preview_runtime.py:698-707` · function · ×2 files · ×2 uses

```python
def read_log_tail(log: str) -> str
```

The end of the log file *log* as a suffix for an error message, empty without output.

<a id="interface-read_state_if_readable"></a>

**`read_state_if_readable`** · `src/lib/previews/preview_runtime.py:519-524` · function · ×2 files · ×2 uses

```python
def read_state_if_readable(key: str) -> PreviewState | None
```

The preview's state, None also when it cannot be read: one bad file must not block every other preview.

<a id="interface-reap_children"></a>

**`reap_children`** · `src/lib/previews/preview_runtime.py:595-599` · function · ×2 files · ×10 uses

```python
def reap_children() -> None
```

Collect the ended processes this worker started, so they do not stay behind as zombies.

<a id="interface-responds"></a>

**`responds`** · `src/lib/previews/preview_runtime.py:688-695` · function · ×2 files · ×2 uses

```python
def responds(url: str) -> bool
```

<a id="interface-spawn_process"></a>

**`spawn_process`** · `src/lib/previews/preview_runtime.py:582-592` · function · ×2 files · ×2 uses

```python
def spawn_process(name: str, argv: list[str], ready_url: str, workspace: Path, environment: dict[str, str], log: Path) -> ProcessState
```

Start *argv* in *workspace* as the leader of a new session, its output going to *log*.

<a id="interface-start_processes"></a>

**`start_processes`** · `src/lib/previews/preview_runtime.py:371-394` · function · ×2 files · ×3 uses

```python
def start_processes(
    state: PreviewState, config: PreviewConfig, workdir: Path, paths: dict[str, str], with_review_gate: bool,
) -> None
```

Run *config*'s setup in *workdir*, then start its processes there, each recorded in *state* as it starts.

`PreviewError` when a step fails; what started by then keeps running for the caller to end.

<a id="interface-still_runs"></a>

**`still_runs`** · `src/lib/previews/preview_runtime.py:606-610` · function · ×2 files · ×2 uses

```python
def still_runs(state: PreviewState, process: ProcessState) -> bool
```

Whether the recorded *process* itself still runs: same boot, same start time, not a zombie.

<a id="interface-wait_until_gone"></a>

**`wait_until_gone`** · `src/lib/previews/preview_runtime.py:660-668` · function · ×2 files · ×2 uses

```python
def wait_until_gone(groups: list[int], seconds: float) -> bool
```

<a id="interface-AppConfig"></a>

**`AppConfig`** · `src/lib/previews/preview_runtime.py:149-161` · class · ×1 files · ×3 uses

```python
class AppConfig(ConfigModel)
```

An app agents can claim: some of the section's processes under a name. Agents see its `description` alone.

`argv` replaces the argv of the processes it names, `on_claim` runs for every new claimant on fresh data.

<a id="interface-CONFIG_NAME"></a>

**`CONFIG_NAME`** · `src/lib/previews/preview_runtime.py:44` · constant · ×1 files · ×1 uses

```python
CONFIG_NAME
```

<a id="interface-DATABASE_CONNECT_TIMEOUT_SECONDS"></a>

**`DATABASE_CONNECT_TIMEOUT_SECONDS`** · `src/lib/previews/preview_runtime.py:64` · constant · ×1 files · ×1 uses

```python
DATABASE_CONNECT_TIMEOUT_SECONDS
```

<a id="interface-LOOPBACK"></a>

**`LOOPBACK`** · `src/lib/previews/preview_runtime.py:50` · constant · ×1 files · ×1 uses

```python
LOOPBACK
```

<a id="interface-NoFreePreviewPort"></a>

**`NoFreePreviewPort`** · `src/lib/previews/preview_runtime.py:79-80` · class · ×1 files · ×1 uses

```python
class NoFreePreviewPort(PreviewError)
```

Every port of `PREVIEW_PORTS` is held or listened on.

<a id="interface-PreviewProcess"></a>

**`PreviewProcess`** · `src/lib/previews/preview_runtime.py:105-117` · class · ×1 files · ×1 uses

```python
class PreviewProcess(ConfigModel)
```

One process of a preview. Its `name` picks its port (`{port.<name>}`), `ready_url` answers once it serves.

`keeps_running`: it reloads changed files itself and holds no data. An app slot keeps it for one claimant after the
other, a live preview starts it before its database copy is complete. For app slots only, `restart_on` names the files
whose change restarts it even so; unset, any file's does.

<a id="interface-STAND_IN_FOLDER"></a>

**`STAND_IN_FOLDER`** · `src/lib/previews/preview_runtime.py:56` · constant · ×1 files · ×2 uses

```python
STAND_IN_FOLDER
```

<a id="interface-database_name"></a>

**`database_name`** · `src/lib/previews/preview_runtime.py:325-326` · function · ×1 files · ×1 uses

```python
def database_name(key: str) -> str
```

<a id="interface-end_processes"></a>

**`end_processes`** · `src/lib/previews/preview_runtime.py:671-677` · function · ×1 files · ×3 uses

```python
def end_processes(state: PreviewState) -> None
```

End the process groups of *state*: SIGTERM, then SIGKILL to what is left.

<a id="interface-fill_argv"></a>

**`fill_argv`** · `src/lib/previews/preview_runtime.py:541-542` · function · ×1 files · ×3 uses

```python
def fill_argv(argv: list[str], values: dict[str, str]) -> list[str]
```

<a id="interface-loopback_status"></a>

**`loopback_status`** · `src/lib/previews/preview_runtime.py:727-742` · function · ×1 files · ×1 uses

```python
def loopback_status(state: PreviewState) -> Preview
```

<a id="interface-move_onto"></a>

**`move_onto`** · `src/lib/previews/preview_runtime.py:288-292` · function · ×1 files · ×1 uses

```python
def move_onto(url: str, gate_url: str) -> str
```

<a id="interface-preview_gate_url"></a>

**`preview_gate_url`** · `src/lib/previews/preview_runtime.py:261-269` · function · ×1 files · ×1 uses

```python
def preview_gate_url() -> str
```

Base URL the browser reaches the preview gate at. `PreviewError` when the machine's settings cannot be read.

<a id="interface-preview_server_url"></a>

**`preview_server_url`** · `src/lib/previews/preview_runtime.py:432-434` · function · ×1 files · ×2 uses

```python
def preview_server_url() -> str
```

The development database, on whose server every preview's database is made.

<a id="interface-process_environment"></a>

**`process_environment`** · `src/lib/previews/preview_runtime.py:354-368` · function · ×1 files · ×2 uses

```python
def process_environment(config: PreviewConfig, values: dict[str, str]) -> dict[str, str]
```

All a preview's process gets: few inherited variables, a small pool and the section's `env`.

<a id="interface-read_factory_document"></a>

**`read_factory_document`** · `src/lib/previews/preview_runtime.py:480-490` · function · ×1 files · ×1 uses

```python
def read_factory_document(file: Path) -> dict
```

The parsed `factory.yaml` *file*, empty when there is none.

<a id="interface-read_state"></a>

**`read_state`** · `src/lib/previews/preview_runtime.py:512-516` · function · ×1 files · ×4 uses

```python
def read_state(key: str) -> PreviewState | None
```

<a id="interface-remove_remains"></a>

**`remove_remains`** · `src/lib/previews/preview_runtime.py:426-429` · function · ×1 files · ×1 uses

```python
def remove_remains(key: str) -> None
```

Remove the database and directory of a preview that has no readable state. Hold its lock.

<a id="interface-run_setup"></a>

**`run_setup`** · `src/lib/previews/preview_runtime.py:449-465` · function · ×1 files · ×1 uses

```python
def run_setup(commands: list[list[str]], checkout: Path, environment: dict[str, str], log: Path) -> None
```

Run the setup *commands* in turn in *checkout*, output to *log*. `PreviewError` with the log tail on a failure.

<a id="interface-signal_groups"></a>

**`signal_groups`** · `src/lib/previews/preview_runtime.py:654-657` · function · ×1 files · ×1 uses

```python
def signal_groups(groups: list[int], signal_number: signal.Signals) -> None
```

<a id="interface-tear_down"></a>

**`tear_down`** · `src/lib/previews/preview_runtime.py:680-685` · function · ×1 files · ×3 uses

```python
def tear_down(state: PreviewState) -> None
```

End the processes of *state*, then remove its database and directory.

<a id="interface-through_gate"></a>

**`through_gate`** · `src/lib/previews/preview_runtime.py:283-285` · function · ×1 files · ×3 uses

```python
def through_gate(url: str) -> str
```

Move a preview's loopback URL onto the preview gate, keeping path and query. Any other URL stays as it is.

<a id="interface-with_replaced_argv"></a>

**`with_replaced_argv`** · `src/lib/previews/preview_runtime.py:295-298` · function · ×1 files · ×2 uses

```python
def with_replaced_argv(process: PreviewProcess, replacements: dict[str, list[str]]) -> PreviewProcess
```

*process* with the argv *replacements* holds under its name, unchanged when it holds none.

<a id="interface-AppName"></a>

**`AppName`** · `src/lib/previews/preview_runtime.py:164` · constant · ×0 files · ×0 uses

```python
AppName
```

<a id="interface-AppVersion"></a>

**`AppVersion`** · `src/lib/previews/preview_runtime.py:141-146` · class · ×0 files · ×0 uses

```python
class AppVersion(ConfigModel)
```

How an app proves which commit it serves: *file* gets *content* with `{commit}` filled, *url* then answers it.

<a id="interface-Argv"></a>

**`Argv`** · `src/lib/previews/preview_runtime.py:93` · constant · ×0 files · ×0 uses

```python
Argv
```

<a id="interface-ConfigModel"></a>

**`ConfigModel`** · `src/lib/previews/preview_runtime.py:87-90` · class · ×0 files · ×0 uses

```python
class ConfigModel(BaseModel)
```

A part of `factory.yaml`. Keys this module does not know are ignored.

<a id="interface-DATABASE_PREFIX"></a>

**`DATABASE_PREFIX`** · `src/lib/previews/preview_runtime.py:49` · constant · ×0 files · ×0 uses

```python
DATABASE_PREFIX
```

<a id="interface-INHERITED_ENVIRONMENT"></a>

**`INHERITED_ENVIRONMENT`** · `src/lib/previews/preview_runtime.py:52` · constant · ×0 files · ×0 uses

```python
INHERITED_ENVIRONMENT
```

<a id="interface-KILL_WAIT_SECONDS"></a>

**`KILL_WAIT_SECONDS`** · `src/lib/previews/preview_runtime.py:60` · constant · ×0 files · ×0 uses

```python
KILL_WAIT_SECONDS
```

<a id="interface-LOG_TAIL_BYTES"></a>

**`LOG_TAIL_BYTES`** · `src/lib/previews/preview_runtime.py:61` · constant · ×0 files · ×0 uses

```python
LOG_TAIL_BYTES
```

<a id="interface-LivePreview"></a>

**`LivePreview`** · `src/lib/previews/preview_runtime.py:120-131` · class · ×0 files · ×0 uses

```python
class LivePreview(ConfigModel)
```

What a workspace's live preview runs instead of the section's own entries.

- `setup` replaces the section's, `argv` and `env` only the entries they name
- `database: copy` starts it on a copy of the development database, the tables `without_rows` names left empty

<a id="interface-MACHINE_GATE_MAX_AGE_SECONDS"></a>

**`MACHINE_GATE_MAX_AGE_SECONDS`** · `src/lib/previews/preview_runtime.py:46` · constant · ×0 files · ×0 uses

```python
MACHINE_GATE_MAX_AGE_SECONDS
```

<a id="interface-MachineSettingsFailure"></a>

**`MachineSettingsFailure`** · `src/lib/previews/preview_runtime.py:254-255` · class · ×0 files · ×0 uses

```python
class MachineSettingsFailure
```

<a id="interface-POOL_ENVIRONMENT"></a>

**`POOL_ENVIRONMENT`** · `src/lib/previews/preview_runtime.py:54` · constant · ×0 files · ×0 uses

```python
POOL_ENVIRONMENT
```

<a id="interface-PREVIEW_DATABASE_VARIABLE"></a>

**`PREVIEW_DATABASE_VARIABLE`** · `src/lib/previews/preview_runtime.py:47` · constant · ×0 files · ×0 uses

```python
PREVIEW_DATABASE_VARIABLE
```

<a id="interface-PortName"></a>

**`PortName`** · `src/lib/previews/preview_runtime.py:94` · constant · ×0 files · ×0 uses

```python
PortName
```

<a id="interface-READY_REQUEST_TIMEOUT_SECONDS"></a>

**`READY_REQUEST_TIMEOUT_SECONDS`** · `src/lib/previews/preview_runtime.py:57` · constant · ×0 files · ×0 uses

```python
READY_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-SETUP_TIMEOUT_SECONDS"></a>

**`SETUP_TIMEOUT_SECONDS`** · `src/lib/previews/preview_runtime.py:62` · constant · ×0 files · ×0 uses

```python
SETUP_TIMEOUT_SECONDS
```

<a id="interface-SyncRule"></a>

**`SyncRule`** · `src/lib/previews/preview_runtime.py:134-138` · class · ×0 files · ×0 uses

```python
class SyncRule(ConfigModel)
```

Brings installed packages in line: *run* when a file matching *when* changed.

<a id="interface-TERMINATE_WAIT_SECONDS"></a>

**`TERMINATE_WAIT_SECONDS`** · `src/lib/previews/preview_runtime.py:59` · constant · ×0 files · ×0 uses

```python
TERMINATE_WAIT_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/previews/preview_runtime.py:42` · constant · ×0 files · ×0 uses

```python
log
```
