# `src/lib/machine_sync/machines.py`

Knows the user's machines and reserves one of them for a heavy task.

Consumes:
- The machines file, Tailscale, and `ssh` with `flock` and `tmux` or `screen` on each machine
- The session shell functions of `scripts/machine-sessions.sh`

Provides:
- Host list, machine probes and reservations

Invariants:
- `scripts/machine-sessions.sh` is shared with `scripts/machine-job.sh`: a change of the tmux server or of how sessions are listed affects both

Facts:
- The script file is read from the checkout when the module is imported, and sent to the machine ahead of each probe and reservation

## Directory

- [`src/lib/machine_sync/`](../machine_sync.md)

## Imports

- [`src/lib/foundation/atomic_write.py`](../foundation/atomic_write.py.md)

## Imported by

- [`src/backend/routes/machines.py`](../../backend/routes/machines.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/lib/machine_sync/claude_api_keys.py`](claude_api_keys.py.md)
- [`src/lib/machine_sync/login_sync.py`](login_sync.py.md)
- [`src/lib/machine_sync/settings_sync.py`](settings_sync.py.md)
- [`src/lib/machine_sync/usage_sync.py`](usage_sync.py.md)
- [`src/lib/machine_sync/vault_access.py`](vault_access.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MachinesFileInvalid`](#interface-MachinesFileInvalid) | class | ×2 | ×4 |  | `src/lib/machine_sync/machines.py:80-81` |
| [`HostChoice`](#interface-HostChoice) | class | ×1 | ×1 | A host the composer lists. `origin` is where its gigachad answers, None while it does not. | `src/lib/machine_sync/machines.py:153-159` |
| [`Machine`](#interface-Machine) | class | ×1 | ×3 | A machine of the user. A `host` runs gigachad itself, a `workhorse` only takes jobs. | `src/lib/machine_sync/machines.py:92-115` |
| [`MachineStatus`](#interface-MachineStatus) | class | ×1 | ×1 | What a machine reported just now; with a `problem` it takes no work and the rest is unknown or partial. | `src/lib/machine_sync/machines.py:127-140` |
| [`NoRunner`](#interface-NoRunner) | class | ×1 | ×1 | No machine can take the task; the message says why for each. | `src/lib/machine_sync/machines.py:84-85` |
| [`Runner`](#interface-Runner) | class | ×1 | ×1 | A reserved place on a machine: the session to run the job in. | `src/lib/machine_sync/machines.py:162-170` |
| [`RunnerRequest`](#interface-RunnerRequest) | class | ×1 | ×1 | What a job needs. `machine` is an id or an unambiguous name, and the only way to one with preference `manual`. | `src/lib/machine_sync/machines.py:143-150` |
| [`request_runner`](#interface-request_runner) | function | ×1 | ×1 | Reserve a place on the best machine for *request*. Raises `NoRunner`. | `src/lib/machine_sync/machines.py:235-269` |
| [`Gpu`](#interface-Gpu) | class | ×0 | ×0 |  | `src/lib/machine_sync/machines.py:118-124` |
| [`IDLE_SECONDS`](#interface-IDLE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/machine_sync/machines.py:27` |
| [`MachineUnreachable`](#interface-MachineUnreachable) | class | ×0 | ×0 | The machine did not answer, or a script on it failed. | `src/lib/machine_sync/machines.py:88-89` |
| [`Preference`](#interface-Preference) | constant | ×0 | ×0 |  | `src/lib/machine_sync/machines.py:25` |
| [`Task`](#interface-Task) | constant | ×0 | ×0 |  | `src/lib/machine_sync/machines.py:24` |
| [`host_addresses`](#interface-host_addresses) | function | ×0 | ×0 | This host's tailnet address, None when it is no host of a network, and those of the others. | `src/lib/machine_sync/machines.py:313-317` |
| [`host_choices`](#interface-host_choices) | function | ×0 | ×0 | The hosts of the network, each asked now whether its gigachad answers. | `src/lib/machine_sync/machines.py:219-227` |
| [`host_names`](#interface-host_names) | function | ×0 | ×0 | The machines' names by tailnet address, this one by ''. No machine is contacted. | `src/lib/machine_sync/machines.py:320-327` |
| [`known_machines`](#interface-known_machines) | function | ×0 | ×0 | The saved machines, then the user's other Linux machines on the tailnet, which have no task until the user allows one. | `src/lib/machine_sync/machines.py:197-216` |
| [`load_machines`](#interface-load_machines) | function | ×0 | ×0 |  | `src/lib/machine_sync/machines.py:181-188` |
| [`machine_statuses`](#interface-machine_statuses) | function | ×0 | ×0 | The state of every machine that has a task; one that does not answer has a `problem`. | `src/lib/machine_sync/machines.py:230-232` |
| [`machines_file`](#interface-machines_file) | function | ×0 | ×0 |  | `src/lib/machine_sync/machines.py:176-178` |
| [`other_host_addresses`](#interface-other_host_addresses) | function | ×0 | ×0 | The tailnet addresses of the network's other hosts. | `src/lib/machine_sync/machines.py:308-310` |
| [`save_machines`](#interface-save_machines) | function | ×0 | ×0 |  | `src/lib/machine_sync/machines.py:191-194` |
| [`tailnet_login`](#interface-tailnet_login) | function | ×0 | ×0 | The user this machine belongs to on the tailnet, None without one. | `src/lib/machine_sync/machines.py:330-336` |

<a id="interface-MachinesFileInvalid"></a>

**`MachinesFileInvalid`** · `src/lib/machine_sync/machines.py:80-81` · class · ×2 files · ×4 uses

```python
class MachinesFileInvalid(Exception)
```

<a id="interface-HostChoice"></a>

**`HostChoice`** · `src/lib/machine_sync/machines.py:153-159` · class · ×1 files · ×1 uses

```python
class HostChoice(BaseModel)
```

A host the composer lists. `origin` is where its gigachad answers, None while it does not.

<a id="interface-Machine"></a>

**`Machine`** · `src/lib/machine_sync/machines.py:92-115` · class · ×1 files · ×3 uses

```python
class Machine(BaseModel)
```

A machine of the user. A `host` runs gigachad itself, a `workhorse` only takes jobs.

<a id="interface-MachineStatus"></a>

**`MachineStatus`** · `src/lib/machine_sync/machines.py:127-140` · class · ×1 files · ×1 uses

```python
class MachineStatus(BaseModel)
```

What a machine reported just now; with a `problem` it takes no work and the rest is unknown or partial.

<a id="interface-NoRunner"></a>

**`NoRunner`** · `src/lib/machine_sync/machines.py:84-85` · class · ×1 files · ×1 uses

```python
class NoRunner(Exception)
```

No machine can take the task; the message says why for each.

<a id="interface-Runner"></a>

**`Runner`** · `src/lib/machine_sync/machines.py:162-170` · class · ×1 files · ×1 uses

```python
class Runner(BaseModel)
```

A reserved place on a machine: the session to run the job in.

<a id="interface-RunnerRequest"></a>

**`RunnerRequest`** · `src/lib/machine_sync/machines.py:143-150` · class · ×1 files · ×1 uses

```python
class RunnerRequest(BaseModel)
```

What a job needs. `machine` is an id or an unambiguous name, and the only way to one with preference `manual`.

<a id="interface-request_runner"></a>

**`request_runner`** · `src/lib/machine_sync/machines.py:235-269` · function · ×1 files · ×1 uses

```python
async def request_runner(request: RunnerRequest) -> Runner
```

Reserve a place on the best machine for *request*. Raises `NoRunner`.

<a id="interface-Gpu"></a>

**`Gpu`** · `src/lib/machine_sync/machines.py:118-124` · class · ×0 files · ×0 uses

```python
class Gpu(BaseModel)
```

<a id="interface-IDLE_SECONDS"></a>

**`IDLE_SECONDS`** · `src/lib/machine_sync/machines.py:27` · constant · ×0 files · ×0 uses

```python
IDLE_SECONDS
```

<a id="interface-MachineUnreachable"></a>

**`MachineUnreachable`** · `src/lib/machine_sync/machines.py:88-89` · class · ×0 files · ×0 uses

```python
class MachineUnreachable(Exception)
```

The machine did not answer, or a script on it failed.

<a id="interface-Preference"></a>

**`Preference`** · `src/lib/machine_sync/machines.py:25` · constant · ×0 files · ×0 uses

```python
Preference
```

<a id="interface-Task"></a>

**`Task`** · `src/lib/machine_sync/machines.py:24` · constant · ×0 files · ×0 uses

```python
Task
```

<a id="interface-host_addresses"></a>

**`host_addresses`** · `src/lib/machine_sync/machines.py:313-317` · function · ×0 files · ×0 uses

```python
async def host_addresses() -> tuple[str | None, list[str]]
```

This host's tailnet address, None when it is no host of a network, and those of the others.

<a id="interface-host_choices"></a>

**`host_choices`** · `src/lib/machine_sync/machines.py:219-227` · function · ×0 files · ×0 uses

```python
async def host_choices() -> list[HostChoice]
```

The hosts of the network, each asked now whether its gigachad answers.

<a id="interface-host_names"></a>

**`host_names`** · `src/lib/machine_sync/machines.py:320-327` · function · ×0 files · ×0 uses

```python
async def host_names() -> dict[str, str]
```

The machines' names by tailnet address, this one by ''. No machine is contacted.

<a id="interface-known_machines"></a>

**`known_machines`** · `src/lib/machine_sync/machines.py:197-216` · function · ×0 files · ×0 uses

```python
async def known_machines() -> list[Machine]
```

The saved machines, then the user's other Linux machines on the tailnet, which have no task until the user allows one.

A saved machine that left the tailnet is dropped, unless the tailnet cannot be read.

<a id="interface-load_machines"></a>

**`load_machines`** · `src/lib/machine_sync/machines.py:181-188` · function · ×0 files · ×0 uses

```python
def load_machines() -> list[Machine]
```

<a id="interface-machine_statuses"></a>

**`machine_statuses`** · `src/lib/machine_sync/machines.py:230-232` · function · ×0 files · ×0 uses

```python
async def machine_statuses(machines: list[Machine]) -> list[MachineStatus]
```

The state of every machine that has a task; one that does not answer has a `problem`.

<a id="interface-machines_file"></a>

**`machines_file`** · `src/lib/machine_sync/machines.py:176-178` · function · ×0 files · ×0 uses

```python
def machines_file() -> Path
```

<a id="interface-other_host_addresses"></a>

**`other_host_addresses`** · `src/lib/machine_sync/machines.py:308-310` · function · ×0 files · ×0 uses

```python
async def other_host_addresses() -> list[str]
```

The tailnet addresses of the network's other hosts.

<a id="interface-save_machines"></a>

**`save_machines`** · `src/lib/machine_sync/machines.py:191-194` · function · ×0 files · ×0 uses

```python
def save_machines(machines: list[Machine]) -> None
```

<a id="interface-tailnet_login"></a>

**`tailnet_login`** · `src/lib/machine_sync/machines.py:330-336` · function · ×0 files · ×0 uses

```python
async def tailnet_login() -> str | None
```

The user this machine belongs to on the tailnet, None without one.
