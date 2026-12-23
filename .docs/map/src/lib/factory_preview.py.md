# `src/lib/factory_preview.py`

On-demand previews of a factory task's code, and where the browser reaches them.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/atomic_write.py`](atomic_write.py.md)
- [`src/lib/db_schema.py`](db_schema.py.md)
- [`src/lib/factory_task_code.py`](factory_task_code.py.md)
- [`src/lib/git.py`](git.py.md)
- [`src/lib/upstream.py`](upstream.py.md)

## Imported by

- [`src/backend/preview_gate.py`](../backend/preview_gate.py.md)
- [`src/backend/routes/factory.py`](../backend/routes/factory.py.md)
- [`src/backend/routes/factory_preview.py`](../backend/routes/factory_preview.py.md)
- [`src/backend/routes/thread_workspace.py`](../backend/routes/thread_workspace.py.md)
- [`src/lib/preview_cleanup.py`](preview_cleanup.py.md)
- [`src/lib/workspace_preview.py`](workspace_preview.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PreviewError`](#interface-PreviewError) | class | ×3 | ×7 | A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why. | `src/lib/factory_preview.py:95-96` |
| [`PreviewNotConfigured`](#interface-PreviewNotConfigured) | class | ×2 | ×4 | The workspace's `factory.yaml` has no `preview` section. | `src/lib/factory_preview.py:99-100` |
| [`_locked`](#interface-_locked) | function | ×2 | ×8 | Hold the previews' lock: one start or stop at a time over all workers, so no two take the same port. | `src/lib/factory_preview.py:533-539` |
| [`_state_root`](#interface-_state_root) | function | ×2 | ×2 |  | `src/lib/factory_preview.py:524-525` |
| [`_task_directory`](#interface-_task_directory) | function | ×2 | ×3 |  | `src/lib/factory_preview.py:528-529` |
| [`preview_server_url`](#interface-preview_server_url) | function | ×2 | ×2 | The development database: its server holds every preview's database. The backend's own database when… | `src/lib/factory_preview.py:448-451` |
| [`stop_preview`](#interface-stop_preview) | function | ×2 | ×2 | End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory. | `src/lib/factory_preview.py:421-430` |
| [`DATABASE_CONNECT_TIMEOUT_SECONDS`](#interface-DATABASE_CONNECT_TIMEOUT_SECONDS) | constant | ×1 | ×1 |  | `src/lib/factory_preview.py:81` |
| [`PREVIEW_PORTS`](#interface-PREVIEW_PORTS) | constant | ×1 | ×1 |  | `src/lib/factory_preview.py:69` |
| [`Preview`](#interface-Preview) | class | ×1 | ×4 | A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail. | `src/lib/factory_preview.py:113-118` |
| [`PreviewConfig`](#interface-PreviewConfig) | class | ×1 | ×3 | The `preview` section of `factory.yaml`. | `src/lib/factory_preview.py:144-196` |
| [`PreviewState`](#interface-PreviewState) | class | ×1 | ×1 | What `state.json` keeps of a preview. | `src/lib/factory_preview.py:210-228` |
| [`ProcessState`](#interface-ProcessState) | class | ×1 | ×1 | A started process. `pid` is also its process group and session, `start_ticks` tells it from a later process with the… | `src/lib/factory_preview.py:199-207` |
| [`_TASK_ID`](#interface-_TASK_ID) | constant | ×1 | ×1 |  | `src/lib/factory_preview.py:87` |
| [`_admin`](#interface-_admin) | function | ×1 | ×1 | Run *statements*, each naming database *name*, on the previews' server; *verb* says what failed. | `src/lib/factory_preview.py:597-606` |
| [`_allocate_ports`](#interface-_allocate_ports) | function | ×1 | ×1 | A free port of `PREVIEW_PORTS` per name: one no recorded preview holds and nothing listens on. | `src/lib/factory_preview.py:572-584` |
| [`_boot_id`](#interface-_boot_id) | function | ×1 | ×1 |  | `src/lib/factory_preview.py:629-630` |
| [`_create_empty_database`](#interface-_create_empty_database) | function | ×1 | ×2 | Make *database*, replacing one a crashed start left. | `src/lib/factory_preview.py:364-366` |
| [`_drop_database`](#interface-_drop_database) | function | ×1 | ×2 |  | `src/lib/factory_preview.py:369-370` |
| [`_end_processes`](#interface-_end_processes) | function | ×1 | ×3 | End the process groups of *state*: SIGTERM, then SIGKILL to what is left. | `src/lib/factory_preview.py:689-695` |
| [`_ended_error`](#interface-_ended_error) | function | ×1 | ×1 |  | `src/lib/factory_preview.py:733-734` |
| [`_ended_process`](#interface-_ended_process) | function | ×1 | ×3 | The first recorded process of *state* that no longer runs. | `src/lib/factory_preview.py:728-730` |
| [`_filled`](#interface-_filled) | function | ×1 | ×1 |  | `src/lib/factory_preview.py:563-569` |
| [`_log_tail`](#interface-_log_tail) | function | ×1 | ×1 | The end of the log file *log* as a suffix for an error message, empty without output. | `src/lib/factory_preview.py:716-725` |
| [`_new_state`](#interface-_new_state) | function | ×1 | ×1 | The record of a preview under *key* that runs nothing yet: its ports taken, its URLs filled, its database named but not… | `src/lib/factory_preview.py:345-361` |
| [`_placeholder_values`](#interface-_placeholder_values) | function | ×1 | ×1 |  | `src/lib/factory_preview.py:373-378` |
| [`_preview_config`](#interface-_preview_config) | function | ×1 | ×2 | The `preview` section of the workspace's `factory.yaml`, placeholders as written. | `src/lib/factory_preview.py:486-495` |
| [`_preview_processes`](#interface-_preview_processes) | function | ×1 | ×1 |  | `src/lib/factory_preview.py:340-342` |
| [`_readable_state`](#interface-_readable_state) | function | ×1 | ×1 | The task's state, None when it cannot be read: one bad file must not block every other preview's start. | `src/lib/factory_preview.py:549-554` |
| [`_reap`](#interface-_reap) | function | ×1 | ×5 | Collect the ended processes this worker started, so they do not stay behind as zombies. | `src/lib/factory_preview.py:622-626` |
| [`_spawn`](#interface-_spawn) | function | ×1 | ×1 | Start *argv* in *workspace* as the leader of a new session, its output going to *log*. | `src/lib/factory_preview.py:609-619` |
| [`_start_processes`](#interface-_start_processes) | function | ×1 | ×2 | Run *config*'s setup in *workdir*, then start its processes there, each recorded in *state* as it starts. | `src/lib/factory_preview.py:381-406` |
| [`_status`](#interface-_status) | function | ×1 | ×2 |  | `src/lib/factory_preview.py:737-752` |
| [`_write_state`](#interface-_write_state) | function | ×1 | ×7 | Replace the task's `state.json` in one step: a reader never sees half a file. | `src/lib/factory_preview.py:557-560` |
| [`get_preview`](#interface-get_preview) | function | ×1 | ×1 | The preview of *task_id*, None when none was started or it was stopped. | `src/lib/factory_preview.py:409-418` |
| [`start_preview`](#interface-start_preview) | function | ×1 | ×1 | Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it… | `src/lib/factory_preview.py:248-264` |
| [`through_gate`](#interface-through_gate) | function | ×1 | ×2 | Move a preview's loopback URL onto the preview gate, keeping path and query. Any other URL stays as it is. | `src/lib/factory_preview.py:236-238` |
| [`Argv`](#interface-Argv) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:109` |
| [`CONFIG_NAME`](#interface-CONFIG_NAME) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:68` |
| [`ConfigModel`](#interface-ConfigModel) | class | ×0 | ×0 | A part of `factory.yaml`. Keys this module does not know are ignored. | `src/lib/factory_preview.py:103-106` |
| [`DEFAULT_PREVIEW_URL`](#interface-DEFAULT_PREVIEW_URL) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:70` |
| [`INHERITED_ENVIRONMENT`](#interface-INHERITED_ENVIRONMENT) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:73` |
| [`KILL_WAIT_SECONDS`](#interface-KILL_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:77` |
| [`LOG_TAIL_BYTES`](#interface-LOG_TAIL_BYTES) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:78` |
| [`LOOPBACK`](#interface-LOOPBACK) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:72` |
| [`LivePreview`](#interface-LivePreview) | class | ×0 | ×0 | What a workspace's live preview runs instead, in the worktree itself so edits reload. | `src/lib/factory_preview.py:129-141` |
| [`PREVIEW_DATABASE_VARIABLE`](#interface-PREVIEW_DATABASE_VARIABLE) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:71` |
| [`PortName`](#interface-PortName) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:110` |
| [`PreviewProcess`](#interface-PreviewProcess) | class | ×0 | ×0 | One process of a preview. Its `name` picks its port (`{port.&lt;name>}`), `ready_url` answers once it serves. | `src/lib/factory_preview.py:121-126` |
| [`READY_REQUEST_TIMEOUT_SECONDS`](#interface-READY_REQUEST_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:74` |
| [`REVIEW_KEY_PREFIX`](#interface-REVIEW_KEY_PREFIX) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:82` |
| [`REVIEW_POLL_SECONDS`](#interface-REVIEW_POLL_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:86` |
| [`REVIEW_TEARDOWN_SECONDS`](#interface-REVIEW_TEARDOWN_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:85` |
| [`SETUP_TIMEOUT_SECONDS`](#interface-SETUP_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:79` |
| [`TERMINATE_WAIT_SECONDS`](#interface-TERMINATE_WAIT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/factory_preview.py:76` |
| [`preview_gate_url`](#interface-preview_gate_url) | function | ×0 | ×0 | Base URL the browser reaches the preview gate at. | `src/lib/factory_preview.py:231-233` |
| [`start_review_preview`](#interface-start_review_preview) | function | ×0 | ×0 | Start the review preview of the commit *worktree* has checked out, block until it serves, answer its URL. | `src/lib/factory_preview.py:267-292` |
| [`stop_review_preview`](#interface-stop_review_preview) | function | ×0 | ×0 | End the review preview of *task_id* like `stop_preview`; nothing to stop is fine. | `src/lib/factory_preview.py:295-297` |

<a id="interface-PreviewError"></a>

**`PreviewError`** · `src/lib/factory_preview.py:95-96` · class · ×3 files · ×7 uses

```python
class PreviewError(RuntimeError)
```

A preview could not be started or stopped, or `factory.yaml` is invalid. The message says why.

<a id="interface-PreviewNotConfigured"></a>

**`PreviewNotConfigured`** · `src/lib/factory_preview.py:99-100` · class · ×2 files · ×4 uses

```python
class PreviewNotConfigured(LookupError)
```

The workspace's `factory.yaml` has no `preview` section.

<a id="interface-_locked"></a>

**`_locked`** · `src/lib/factory_preview.py:533-539` · function · ×2 files · ×8 uses

```python
def _locked() -> Iterator[None]
```

Hold the previews' lock: one start or stop at a time over all workers, so no two take the same port.

<a id="interface-_state_root"></a>

**`_state_root`** · `src/lib/factory_preview.py:524-525` · function · ×2 files · ×2 uses

```python
def _state_root() -> Path
```

<a id="interface-_task_directory"></a>

**`_task_directory`** · `src/lib/factory_preview.py:528-529` · function · ×2 files · ×3 uses

```python
def _task_directory(task_id: str) -> Path
```

<a id="interface-preview_server_url"></a>

**`preview_server_url`** · `src/lib/factory_preview.py:448-451` · function · ×2 files · ×2 uses

```python
def preview_server_url() -> str
```

The development database: its server holds every preview's database. The backend's own database when
`GIGACHAD_PREVIEW_DATABASE_URL` is unset.

<a id="interface-stop_preview"></a>

**`stop_preview`** · `src/lib/factory_preview.py:421-430` · function · ×2 files · ×2 uses

```python
def stop_preview(task_id: str) -> None
```

End the preview of *task_id*: its process groups (SIGTERM, then SIGKILL), its database, its directory.

Nothing to stop is fine. `PreviewError` when the database cannot be dropped: the state stays for another try.

<a id="interface-DATABASE_CONNECT_TIMEOUT_SECONDS"></a>

**`DATABASE_CONNECT_TIMEOUT_SECONDS`** · `src/lib/factory_preview.py:81` · constant · ×1 files · ×1 uses

```python
DATABASE_CONNECT_TIMEOUT_SECONDS
```

<a id="interface-PREVIEW_PORTS"></a>

**`PREVIEW_PORTS`** · `src/lib/factory_preview.py:69` · constant · ×1 files · ×1 uses

```python
PREVIEW_PORTS
```

<a id="interface-Preview"></a>

**`Preview`** · `src/lib/factory_preview.py:113-118` · class · ×1 files · ×4 uses

```python
class Preview(BaseModel)
```

A task's preview as the browser sees it. `url` is on the preview gate, `error` ends with a log tail.

<a id="interface-PreviewConfig"></a>

**`PreviewConfig`** · `src/lib/factory_preview.py:144-196` · class · ×1 files · ×3 uses

```python
class PreviewConfig(ConfigModel)
```

The `preview` section of `factory.yaml`.

- `extra_ports` names ports a process listens on besides its own; `review_gate` runs only in a review preview
  and a workspace's live preview
- `app`: the repository offers a workspace's live preview as the whole window; `live` its variants

<a id="interface-PreviewState"></a>

**`PreviewState`** · `src/lib/factory_preview.py:210-228` · class · ×1 files · ×1 uses

```python
class PreviewState(BaseModel)
```

What `state.json` keeps of a preview.

- `task_id` is the state key: a task's id for its UI preview, `review-<wave id>` for the wave's review preview
- `ports` holds every process name and `extra_ports`, `processes` those started so far
- `review_url` is the URL on the preview's own gate, when it runs one (review and live previews)

<a id="interface-ProcessState"></a>

**`ProcessState`** · `src/lib/factory_preview.py:199-207` · class · ×1 files · ×1 uses

```python
class ProcessState(BaseModel)
```

A started process. `pid` is also its process group and session, `start_ticks` tells it from a later process
with the same pid.

<a id="interface-_TASK_ID"></a>

**`_TASK_ID`** · `src/lib/factory_preview.py:87` · constant · ×1 files · ×1 uses

```python
_TASK_ID
```

<a id="interface-_admin"></a>

**`_admin`** · `src/lib/factory_preview.py:597-606` · function · ×1 files · ×1 uses

```python
def _admin(name: str, verb: str, *statements: LiteralString) -> None
```

Run *statements*, each naming database *name*, on the previews' server; *verb* says what failed.

<a id="interface-_allocate_ports"></a>

**`_allocate_ports`** · `src/lib/factory_preview.py:572-584` · function · ×1 files · ×1 uses

```python
def _allocate_ports(names: list[str]) -> dict[str, int]
```

A free port of `PREVIEW_PORTS` per name: one no recorded preview holds and nothing listens on.

<a id="interface-_boot_id"></a>

**`_boot_id`** · `src/lib/factory_preview.py:629-630` · function · ×1 files · ×1 uses

```python
def _boot_id() -> str
```

<a id="interface-_create_empty_database"></a>

**`_create_empty_database`** · `src/lib/factory_preview.py:364-366` · function · ×1 files · ×2 uses

```python
def _create_empty_database(database: str) -> None
```

Make *database*, replacing one a crashed start left.

<a id="interface-_drop_database"></a>

**`_drop_database`** · `src/lib/factory_preview.py:369-370` · function · ×1 files · ×2 uses

```python
def _drop_database(database: str) -> None
```

<a id="interface-_end_processes"></a>

**`_end_processes`** · `src/lib/factory_preview.py:689-695` · function · ×1 files · ×3 uses

```python
def _end_processes(state: PreviewState) -> None
```

End the process groups of *state*: SIGTERM, then SIGKILL to what is left.

<a id="interface-_ended_error"></a>

**`_ended_error`** · `src/lib/factory_preview.py:733-734` · function · ×1 files · ×1 uses

```python
def _ended_error(process: ProcessState) -> str
```

<a id="interface-_ended_process"></a>

**`_ended_process`** · `src/lib/factory_preview.py:728-730` · function · ×1 files · ×3 uses

```python
def _ended_process(state: PreviewState) -> ProcessState | None
```

The first recorded process of *state* that no longer runs.

<a id="interface-_filled"></a>

**`_filled`** · `src/lib/factory_preview.py:563-569` · function · ×1 files · ×1 uses

```python
def _filled(template: str, values: dict[str, str]) -> str
```

<a id="interface-_log_tail"></a>

**`_log_tail`** · `src/lib/factory_preview.py:716-725` · function · ×1 files · ×1 uses

```python
def _log_tail(log: str) -> str
```

The end of the log file *log* as a suffix for an error message, empty without output.

<a id="interface-_new_state"></a>

**`_new_state`** · `src/lib/factory_preview.py:345-361` · function · ×1 files · ×1 uses

```python
def _new_state(key: str, config: PreviewConfig, paths: dict[str, str], with_review_gate: bool) -> PreviewState
```

The record of a preview under *key* that runs nothing yet: its ports taken, its URLs filled, its database
named but not made. Hold the lock; the state is not written yet.

*paths* are the path placeholders (`repo_path`, `worktree_path`) and their values.

<a id="interface-_placeholder_values"></a>

**`_placeholder_values`** · `src/lib/factory_preview.py:373-378` · function · ×1 files · ×1 uses

```python
def _placeholder_values(state: PreviewState, paths: dict[str, str]) -> dict[str, str]
```

<a id="interface-_preview_config"></a>

**`_preview_config`** · `src/lib/factory_preview.py:486-495` · function · ×1 files · ×2 uses

```python
def _preview_config(workspace: Path) -> PreviewConfig
```

The `preview` section of the workspace's `factory.yaml`, placeholders as written.

<a id="interface-_preview_processes"></a>

**`_preview_processes`** · `src/lib/factory_preview.py:340-342` · function · ×1 files · ×1 uses

```python
def _preview_processes(config: PreviewConfig, with_review_gate: bool) -> list[PreviewProcess]
```

<a id="interface-_readable_state"></a>

**`_readable_state`** · `src/lib/factory_preview.py:549-554` · function · ×1 files · ×1 uses

```python
def _readable_state(task_id: str) -> PreviewState | None
```

The task's state, None when it cannot be read: one bad file must not block every other preview's start.

<a id="interface-_reap"></a>

**`_reap`** · `src/lib/factory_preview.py:622-626` · function · ×1 files · ×5 uses

```python
def _reap() -> None
```

Collect the ended processes this worker started, so they do not stay behind as zombies.

<a id="interface-_spawn"></a>

**`_spawn`** · `src/lib/factory_preview.py:609-619` · function · ×1 files · ×1 uses

```python
def _spawn(name: str, argv: list[str], ready_url: str, workspace: Path, environment: dict[str, str], log: Path) -> ProcessState
```

Start *argv* in *workspace* as the leader of a new session, its output going to *log*.

<a id="interface-_start_processes"></a>

**`_start_processes`** · `src/lib/factory_preview.py:381-406` · function · ×1 files · ×2 uses

```python
def _start_processes(
    state: PreviewState, config: PreviewConfig, workdir: Path, paths: dict[str, str], with_review_gate: bool,
) -> None
```

Run *config*'s setup in *workdir*, then start its processes there, each recorded in *state* as it starts.

`PreviewError` when a step fails; what started by then keeps running for the caller to end.

<a id="interface-_status"></a>

**`_status`** · `src/lib/factory_preview.py:737-752` · function · ×1 files · ×2 uses

```python
def _status(state: PreviewState) -> Preview
```

<a id="interface-_write_state"></a>

**`_write_state`** · `src/lib/factory_preview.py:557-560` · function · ×1 files · ×7 uses

```python
def _write_state(state: PreviewState) -> None
```

Replace the task's `state.json` in one step: a reader never sees half a file.

<a id="interface-get_preview"></a>

**`get_preview`** · `src/lib/factory_preview.py:409-418` · function · ×1 files · ×1 uses

```python
def get_preview(task_id: str) -> Preview | None
```

The preview of *task_id*, None when none was started or it was stopped.

`ready` once every `ready_url` answers, `failed` when a process no longer runs or `ready_timeout_s` passed
without all of them answering, else `starting`. A failed preview keeps its logs and ports until it is stopped
or started again.

<a id="interface-start_preview"></a>

**`start_preview`** · `src/lib/factory_preview.py:248-264` · function · ×1 files · ×1 uses

```python
def start_preview(task: FactoryTaskRef) -> Preview
```

Start the preview of *task* in a fresh export of its code and answer `starting` at once, `get_preview` tells when it serves.

A preview that already starts or serves is answered as it is, a failed one is torn down and started again.
`PreviewNotConfigured` without a `preview` section, `PreviewError` when the task's code, a port, the database, a
setup command or a process fails.

<a id="interface-through_gate"></a>

**`through_gate`** · `src/lib/factory_preview.py:236-238` · function · ×1 files · ×2 uses

```python
def through_gate(url: str) -> str
```

Move a preview's loopback URL onto the preview gate, keeping path and query. Any other URL stays as it is.

<a id="interface-Argv"></a>

**`Argv`** · `src/lib/factory_preview.py:109` · constant · ×0 files · ×0 uses

```python
Argv
```

<a id="interface-CONFIG_NAME"></a>

**`CONFIG_NAME`** · `src/lib/factory_preview.py:68` · constant · ×0 files · ×0 uses

```python
CONFIG_NAME
```

<a id="interface-ConfigModel"></a>

**`ConfigModel`** · `src/lib/factory_preview.py:103-106` · class · ×0 files · ×0 uses

```python
class ConfigModel(BaseModel)
```

A part of `factory.yaml`. Keys this module does not know are ignored.

<a id="interface-DEFAULT_PREVIEW_URL"></a>

**`DEFAULT_PREVIEW_URL`** · `src/lib/factory_preview.py:70` · constant · ×0 files · ×0 uses

```python
DEFAULT_PREVIEW_URL
```

<a id="interface-INHERITED_ENVIRONMENT"></a>

**`INHERITED_ENVIRONMENT`** · `src/lib/factory_preview.py:73` · constant · ×0 files · ×0 uses

```python
INHERITED_ENVIRONMENT
```

<a id="interface-KILL_WAIT_SECONDS"></a>

**`KILL_WAIT_SECONDS`** · `src/lib/factory_preview.py:77` · constant · ×0 files · ×0 uses

```python
KILL_WAIT_SECONDS
```

<a id="interface-LOG_TAIL_BYTES"></a>

**`LOG_TAIL_BYTES`** · `src/lib/factory_preview.py:78` · constant · ×0 files · ×0 uses

```python
LOG_TAIL_BYTES
```

<a id="interface-LOOPBACK"></a>

**`LOOPBACK`** · `src/lib/factory_preview.py:72` · constant · ×0 files · ×0 uses

```python
LOOPBACK
```

<a id="interface-LivePreview"></a>

**`LivePreview`** · `src/lib/factory_preview.py:129-141` · class · ×0 files · ×0 uses

```python
class LivePreview(ConfigModel)
```

What a workspace's live preview runs instead, in the worktree itself so edits reload.

- `setup` replaces the section's `setup`, `argv` the argv of the processes it names, `env` the entries it names
- `database: copy` starts it on a copy of the development database, in which the tables `without_rows` names are
  empty (`lib.database_copy`)

<a id="interface-PREVIEW_DATABASE_VARIABLE"></a>

**`PREVIEW_DATABASE_VARIABLE`** · `src/lib/factory_preview.py:71` · constant · ×0 files · ×0 uses

```python
PREVIEW_DATABASE_VARIABLE
```

<a id="interface-PortName"></a>

**`PortName`** · `src/lib/factory_preview.py:110` · constant · ×0 files · ×0 uses

```python
PortName
```

<a id="interface-PreviewProcess"></a>

**`PreviewProcess`** · `src/lib/factory_preview.py:121-126` · class · ×0 files · ×0 uses

```python
class PreviewProcess(ConfigModel)
```

One process of a preview. Its `name` picks its port (`{port.<name>}`), `ready_url` answers once it serves.

<a id="interface-READY_REQUEST_TIMEOUT_SECONDS"></a>

**`READY_REQUEST_TIMEOUT_SECONDS`** · `src/lib/factory_preview.py:74` · constant · ×0 files · ×0 uses

```python
READY_REQUEST_TIMEOUT_SECONDS
```

<a id="interface-REVIEW_KEY_PREFIX"></a>

**`REVIEW_KEY_PREFIX`** · `src/lib/factory_preview.py:82` · constant · ×0 files · ×0 uses

```python
REVIEW_KEY_PREFIX
```

<a id="interface-REVIEW_POLL_SECONDS"></a>

**`REVIEW_POLL_SECONDS`** · `src/lib/factory_preview.py:86` · constant · ×0 files · ×0 uses

```python
REVIEW_POLL_SECONDS
```

<a id="interface-REVIEW_TEARDOWN_SECONDS"></a>

**`REVIEW_TEARDOWN_SECONDS`** · `src/lib/factory_preview.py:85` · constant · ×0 files · ×0 uses

```python
REVIEW_TEARDOWN_SECONDS
```

<a id="interface-SETUP_TIMEOUT_SECONDS"></a>

**`SETUP_TIMEOUT_SECONDS`** · `src/lib/factory_preview.py:79` · constant · ×0 files · ×0 uses

```python
SETUP_TIMEOUT_SECONDS
```

<a id="interface-TERMINATE_WAIT_SECONDS"></a>

**`TERMINATE_WAIT_SECONDS`** · `src/lib/factory_preview.py:76` · constant · ×0 files · ×0 uses

```python
TERMINATE_WAIT_SECONDS
```

<a id="interface-preview_gate_url"></a>

**`preview_gate_url`** · `src/lib/factory_preview.py:231-233` · function · ×0 files · ×0 uses

```python
def preview_gate_url() -> str
```

Base URL the browser reaches the preview gate at.

<a id="interface-start_review_preview"></a>

**`start_review_preview`** · `src/lib/factory_preview.py:267-292` · function · ×0 files · ×0 uses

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

**`stop_review_preview`** · `src/lib/factory_preview.py:295-297` · function · ×0 files · ×0 uses

```python
def stop_review_preview(task_id: str) -> None
```

End the review preview of *task_id* like `stop_preview`; nothing to stop is fine.
