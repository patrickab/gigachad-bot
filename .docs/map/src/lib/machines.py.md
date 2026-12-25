# `src/lib/machines.py`

The machines whose compute this gigachad may use, and the choice of one for a task.

Keeps the user's list of hosts (machines running gigachad) and workhorses (compute only, reached over SSH), asks them for their load and reserves a place on the best one. The settings window and the agents' tools use it.

Consumes:
- The list in `~/.config/gigachad/machines.json`, or the file `GIGACHAD_MACHINES_FILE` names
- The tailnet's machine list and the user's own SSH configuration

Provides:
- Loading and replacing the saved machine list
- The hosts the composer can switch to, each asked whether its gigachad answers
- A reserved tmux or screen session on a machine for a task

Invariants:
- A workhorse needs an SSH address and runs no tests

State:
- The machine list in one JSON file per host, outside the database and not per user
- Reservations live as sessions on the reserved machine

Facts:
- A missing file means this machine alone
- A machine with no `ssh` is the one gigachad runs on, so a list copied to another host names the wrong machine as itself
- Other Linux machines of the user on the tailnet are listed without any task until allowed

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/atomic_write.py`](atomic_write.py.md)

## Imported by

- [`src/backend/routes/machines.py`](../backend/routes/machines.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/lib/login_sync.py`](login_sync.py.md)
- [`src/lib/settings_sync.py`](settings_sync.py.md)
- [`src/lib/usage_sync.py`](usage_sync.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MachinesFileInvalid`](#interface-MachinesFileInvalid) | class | ×2 | ×4 | The machines file does not parse. | `src/lib/machines.py:109-110` |
| [`HostChoice`](#interface-HostChoice) | class | ×1 | ×1 | A host the composer lists. `origin` is where its gigachad answers, None while it does not. | `src/lib/machines.py:183-189` |
| [`Machine`](#interface-Machine) | class | ×1 | ×3 | One machine; `ssh` is what follows `ssh` on the command line, None for the machine gigachad runs on. | `src/lib/machines.py:121-142` |
| [`MachineStatus`](#interface-MachineStatus) | class | ×1 | ×1 | What a machine reported just now; `problem` says why it cannot take work, the rest is then unknown or partial. | `src/lib/machines.py:154-167` |
| [`NoRunner`](#interface-NoRunner) | class | ×1 | ×1 | No machine can take the task; the message says why for each. | `src/lib/machines.py:113-114` |
| [`Runner`](#interface-Runner) | class | ×1 | ×1 | A reserved place on a machine: the session to run the job in. | `src/lib/machines.py:192-200` |
| [`RunnerRequest`](#interface-RunnerRequest) | class | ×1 | ×1 | What a task needs. | `src/lib/machines.py:170-180` |
| [`request_runner`](#interface-request_runner) | function | ×1 | ×1 | Reserve a place on the best machine for *request*. Raises `NoRunner`. | `src/lib/machines.py:265-299` |
| [`Gpu`](#interface-Gpu) | class | ×0 | ×0 |  | `src/lib/machines.py:145-151` |
| [`IDLE_SECONDS`](#interface-IDLE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/machines.py:42` |
| [`MachineUnreachable`](#interface-MachineUnreachable) | class | ×0 | ×0 | The machine did not answer, or a script on it failed. | `src/lib/machines.py:117-118` |
| [`Preference`](#interface-Preference) | constant | ×0 | ×0 |  | `src/lib/machines.py:40` |
| [`Task`](#interface-Task) | constant | ×0 | ×0 |  | `src/lib/machines.py:39` |
| [`host_addresses`](#interface-host_addresses) | function | ×0 | ×0 | This host's tailnet address, None when it is no host of a network, and those of the others. | `src/lib/machines.py:343-347` |
| [`host_choices`](#interface-host_choices) | function | ×0 | ×0 | The hosts of the network, each asked now whether its gigachad answers. | `src/lib/machines.py:249-257` |
| [`host_names`](#interface-host_names) | function | ×0 | ×0 | The machines' names by tailnet address, this one by ''. No machine is contacted. | `src/lib/machines.py:350-357` |
| [`known_machines`](#interface-known_machines) | function | ×0 | ×0 | The saved machines with their tailnet addresses, then the user's other Linux machines on the tailnet. | `src/lib/machines.py:227-246` |
| [`load_machines`](#interface-load_machines) | function | ×0 | ×0 |  | `src/lib/machines.py:211-218` |
| [`machine_statuses`](#interface-machine_statuses) | function | ×0 | ×0 | Ask every machine that has a task at once; one that does not answer has a `problem`. | `src/lib/machines.py:260-262` |
| [`machines_file`](#interface-machines_file) | function | ×0 | ×0 |  | `src/lib/machines.py:206-208` |
| [`other_host_addresses`](#interface-other_host_addresses) | function | ×0 | ×0 | The tailnet addresses of the network's other hosts. | `src/lib/machines.py:338-340` |
| [`save_machines`](#interface-save_machines) | function | ×0 | ×0 |  | `src/lib/machines.py:221-224` |
| [`tailnet_login`](#interface-tailnet_login) | function | ×0 | ×0 | The login this machine belongs to on the tailnet, as Serve names it to the other hosts; None without a tailnet. | `src/lib/machines.py:360-366` |

<a id="interface-MachinesFileInvalid"></a>

**`MachinesFileInvalid`** · `src/lib/machines.py:109-110` · class · ×2 files · ×4 uses

```python
class MachinesFileInvalid(Exception)
```

The machines file does not parse.

<a id="interface-HostChoice"></a>

**`HostChoice`** · `src/lib/machines.py:183-189` · class · ×1 files · ×1 uses

```python
class HostChoice(BaseModel)
```

A host the composer lists. `origin` is where its gigachad answers, None while it does not.

<a id="interface-Machine"></a>

**`Machine`** · `src/lib/machines.py:121-142` · class · ×1 files · ×3 uses

```python
class Machine(BaseModel)
```

One machine; `ssh` is what follows `ssh` on the command line, None for the machine gigachad runs on.

<a id="interface-MachineStatus"></a>

**`MachineStatus`** · `src/lib/machines.py:154-167` · class · ×1 files · ×1 uses

```python
class MachineStatus(BaseModel)
```

What a machine reported just now; `problem` says why it cannot take work, the rest is then unknown or partial.

<a id="interface-NoRunner"></a>

**`NoRunner`** · `src/lib/machines.py:113-114` · class · ×1 files · ×1 uses

```python
class NoRunner(Exception)
```

No machine can take the task; the message says why for each.

<a id="interface-Runner"></a>

**`Runner`** · `src/lib/machines.py:192-200` · class · ×1 files · ×1 uses

```python
class Runner(BaseModel)
```

A reserved place on a machine: the session to run the job in.

<a id="interface-RunnerRequest"></a>

**`RunnerRequest`** · `src/lib/machines.py:170-180` · class · ×1 files · ×1 uses

```python
class RunnerRequest(BaseModel)
```

What a task needs.

`machine` names one by its id, or by its name where only one has it. It is the only way to one with preference `manual`.

<a id="interface-request_runner"></a>

**`request_runner`** · `src/lib/machines.py:265-299` · function · ×1 files · ×1 uses

```python
async def request_runner(request: RunnerRequest) -> Runner
```

Reserve a place on the best machine for *request*. Raises `NoRunner`.

<a id="interface-Gpu"></a>

**`Gpu`** · `src/lib/machines.py:145-151` · class · ×0 files · ×0 uses

```python
class Gpu(BaseModel)
```

<a id="interface-IDLE_SECONDS"></a>

**`IDLE_SECONDS`** · `src/lib/machines.py:42` · constant · ×0 files · ×0 uses

```python
IDLE_SECONDS
```

<a id="interface-MachineUnreachable"></a>

**`MachineUnreachable`** · `src/lib/machines.py:117-118` · class · ×0 files · ×0 uses

```python
class MachineUnreachable(Exception)
```

The machine did not answer, or a script on it failed.

<a id="interface-Preference"></a>

**`Preference`** · `src/lib/machines.py:40` · constant · ×0 files · ×0 uses

```python
Preference
```

<a id="interface-Task"></a>

**`Task`** · `src/lib/machines.py:39` · constant · ×0 files · ×0 uses

```python
Task
```

<a id="interface-host_addresses"></a>

**`host_addresses`** · `src/lib/machines.py:343-347` · function · ×0 files · ×0 uses

```python
async def host_addresses() -> tuple[str | None, list[str]]
```

This host's tailnet address, None when it is no host of a network, and those of the others.

<a id="interface-host_choices"></a>

**`host_choices`** · `src/lib/machines.py:249-257` · function · ×0 files · ×0 uses

```python
async def host_choices() -> list[HostChoice]
```

The hosts of the network, each asked now whether its gigachad answers.

<a id="interface-host_names"></a>

**`host_names`** · `src/lib/machines.py:350-357` · function · ×0 files · ×0 uses

```python
async def host_names() -> dict[str, str]
```

The machines' names by tailnet address, this one by ''. No machine is contacted.

<a id="interface-known_machines"></a>

**`known_machines`** · `src/lib/machines.py:227-246` · function · ×0 files · ×0 uses

```python
async def known_machines() -> list[Machine]
```

The saved machines with their tailnet addresses, then the user's other Linux machines on the tailnet.

A saved machine that left the tailnet is dropped, unless the tailnet cannot be read.

<a id="interface-load_machines"></a>

**`load_machines`** · `src/lib/machines.py:211-218` · function · ×0 files · ×0 uses

```python
def load_machines() -> list[Machine]
```

<a id="interface-machine_statuses"></a>

**`machine_statuses`** · `src/lib/machines.py:260-262` · function · ×0 files · ×0 uses

```python
async def machine_statuses(machines: list[Machine]) -> list[MachineStatus]
```

Ask every machine that has a task at once; one that does not answer has a `problem`.

<a id="interface-machines_file"></a>

**`machines_file`** · `src/lib/machines.py:206-208` · function · ×0 files · ×0 uses

```python
def machines_file() -> Path
```

<a id="interface-other_host_addresses"></a>

**`other_host_addresses`** · `src/lib/machines.py:338-340` · function · ×0 files · ×0 uses

```python
async def other_host_addresses() -> list[str]
```

The tailnet addresses of the network's other hosts.

<a id="interface-save_machines"></a>

**`save_machines`** · `src/lib/machines.py:221-224` · function · ×0 files · ×0 uses

```python
def save_machines(machines: list[Machine]) -> None
```

<a id="interface-tailnet_login"></a>

**`tailnet_login`** · `src/lib/machines.py:360-366` · function · ×0 files · ×0 uses

```python
async def tailnet_login() -> str | None
```

The login this machine belongs to on the tailnet, as Serve names it to the other hosts; None without a tailnet.
