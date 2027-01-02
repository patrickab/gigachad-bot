# `src/lib/machine_sync/machines.py`

Knows the user's machines, reserves one for a heavy task and carries the exchanges with the other hosts.

Machines that only take jobs are reached over the user's own `ssh` and need nothing of gigachad. Those that run gigachad themselves (hosts) are also asked over HTTPS for what they hold newer than this one, and the shared question and exchange loop for that live here.

Consumes:
- The machines file, Tailscale, and `ssh` with `flock` and `tmux` or `screen` on each machine
- The session shell functions of `scripts/machine-sessions.sh`
- The HTTPS addresses of the other hosts' gigachad

Provides:
- Host list, machine probes and reservations
- One validated JSON question to another host, with None and a noted failure when there is no valid answer
- A loop that every 30 s tells each other host what this one holds and takes over the answer

Invariants:
- `scripts/machine-sessions.sh` is shared with `scripts/machine-job.sh`: a change of the tmux server or of how sessions are listed affects both
- What the exchange loop sends must name no secret, since a machine may merely look like a host

Facts:
- The script file is read from the checkout when the module is imported, and sent to the machine ahead of each probe and reservation
- A failed question to a host is noted by HTTP status or kind of error only, because the error's text could quote a secret from the answer

## Directory

- [`src/lib/machine_sync/`](../machine_sync.md)

## Imports

- [`src/lib/foundation/atomic_write.py`](../foundation/atomic_write.py.md)
- [`src/lib/foundation/background.py`](../foundation/background.py.md)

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
| [`MachinesFileInvalid`](#interface-MachinesFileInvalid) | class | ×2 | ×4 |  | `src/lib/machine_sync/machines.py:87-88` |
| [`HostChoice`](#interface-HostChoice) | class | ×1 | ×1 | A host the composer lists. `origin` is where its gigachad answers, None while it does not. | `src/lib/machine_sync/machines.py:160-166` |
| [`Machine`](#interface-Machine) | class | ×1 | ×3 | A machine of the user. A `host` runs gigachad itself, a `workhorse` only takes jobs. | `src/lib/machine_sync/machines.py:99-122` |
| [`MachineStatus`](#interface-MachineStatus) | class | ×1 | ×1 | What a machine reported just now; with a `problem` it takes no work and the rest is unknown or partial. | `src/lib/machine_sync/machines.py:134-147` |
| [`NoRunner`](#interface-NoRunner) | class | ×1 | ×1 | No machine can take the task; the message says why for each. | `src/lib/machine_sync/machines.py:91-92` |
| [`Runner`](#interface-Runner) | class | ×1 | ×1 | A reserved place on a machine: the session to run the job in. | `src/lib/machine_sync/machines.py:169-177` |
| [`RunnerRequest`](#interface-RunnerRequest) | class | ×1 | ×1 | What a job needs. `machine` is an id or an unambiguous name, and the only way to one with preference `manual`. | `src/lib/machine_sync/machines.py:150-157` |
| [`request_runner`](#interface-request_runner) | function | ×1 | ×1 | Reserve a place on the best machine for *request*. Raises `NoRunner`. | `src/lib/machine_sync/machines.py:242-276` |
| [`Gpu`](#interface-Gpu) | class | ×0 | ×0 |  | `src/lib/machine_sync/machines.py:125-131` |
| [`IDLE_SECONDS`](#interface-IDLE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/machine_sync/machines.py:32` |
| [`MachineUnreachable`](#interface-MachineUnreachable) | class | ×0 | ×0 | The machine did not answer, or a script on it failed. | `src/lib/machine_sync/machines.py:95-96` |
| [`Preference`](#interface-Preference) | constant | ×0 | ×0 |  | `src/lib/machine_sync/machines.py:30` |
| [`Task`](#interface-Task) | constant | ×0 | ×0 |  | `src/lib/machine_sync/machines.py:29` |
| [`ask_host`](#interface-ask_host) | function | ×0 | ×0 | What the host at *address* answers to the JSON *question*; None, noted in *failures*, without a valid answer. | `src/lib/machine_sync/machines.py:327-348` |
| [`exchange_forever`](#interface-exchange_forever) | function | ×0 | ×0 | Keep telling every other host what this one has *held*, and take over what it answers. | `src/lib/machine_sync/machines.py:351-376` |
| [`host_addresses`](#interface-host_addresses) | function | ×0 | ×0 | This host's tailnet address, None when it is no host of a network, and those of the others. | `src/lib/machine_sync/machines.py:320-324` |
| [`host_choices`](#interface-host_choices) | function | ×0 | ×0 | The hosts of the network, each asked now whether its gigachad answers. | `src/lib/machine_sync/machines.py:226-234` |
| [`host_names`](#interface-host_names) | function | ×0 | ×0 | The machines' names by tailnet address, this one by ''. No machine is contacted. | `src/lib/machine_sync/machines.py:379-386` |
| [`known_machines`](#interface-known_machines) | function | ×0 | ×0 | The saved machines, then the user's other Linux machines on the tailnet, which have no task until the user allows one. | `src/lib/machine_sync/machines.py:204-223` |
| [`load_machines`](#interface-load_machines) | function | ×0 | ×0 |  | `src/lib/machine_sync/machines.py:188-195` |
| [`machine_statuses`](#interface-machine_statuses) | function | ×0 | ×0 | The state of every machine that has a task; one that does not answer has a `problem`. | `src/lib/machine_sync/machines.py:237-239` |
| [`machines_file`](#interface-machines_file) | function | ×0 | ×0 |  | `src/lib/machine_sync/machines.py:183-185` |
| [`other_host_addresses`](#interface-other_host_addresses) | function | ×0 | ×0 | The tailnet addresses of the network's other hosts. | `src/lib/machine_sync/machines.py:315-317` |
| [`save_machines`](#interface-save_machines) | function | ×0 | ×0 |  | `src/lib/machine_sync/machines.py:198-201` |
| [`tailnet_login`](#interface-tailnet_login) | function | ×0 | ×0 | The user this machine belongs to on the tailnet, None without one. | `src/lib/machine_sync/machines.py:389-395` |

<a id="interface-MachinesFileInvalid"></a>

**`MachinesFileInvalid`** · `src/lib/machine_sync/machines.py:87-88` · class · ×2 files · ×4 uses

```python
class MachinesFileInvalid(Exception)
```

<a id="interface-HostChoice"></a>

**`HostChoice`** · `src/lib/machine_sync/machines.py:160-166` · class · ×1 files · ×1 uses

```python
class HostChoice(BaseModel)
```

A host the composer lists. `origin` is where its gigachad answers, None while it does not.

<a id="interface-Machine"></a>

**`Machine`** · `src/lib/machine_sync/machines.py:99-122` · class · ×1 files · ×3 uses

```python
class Machine(BaseModel)
```

A machine of the user. A `host` runs gigachad itself, a `workhorse` only takes jobs.

<a id="interface-MachineStatus"></a>

**`MachineStatus`** · `src/lib/machine_sync/machines.py:134-147` · class · ×1 files · ×1 uses

```python
class MachineStatus(BaseModel)
```

What a machine reported just now; with a `problem` it takes no work and the rest is unknown or partial.

<a id="interface-NoRunner"></a>

**`NoRunner`** · `src/lib/machine_sync/machines.py:91-92` · class · ×1 files · ×1 uses

```python
class NoRunner(Exception)
```

No machine can take the task; the message says why for each.

<a id="interface-Runner"></a>

**`Runner`** · `src/lib/machine_sync/machines.py:169-177` · class · ×1 files · ×1 uses

```python
class Runner(BaseModel)
```

A reserved place on a machine: the session to run the job in.

<a id="interface-RunnerRequest"></a>

**`RunnerRequest`** · `src/lib/machine_sync/machines.py:150-157` · class · ×1 files · ×1 uses

```python
class RunnerRequest(BaseModel)
```

What a job needs. `machine` is an id or an unambiguous name, and the only way to one with preference `manual`.

<a id="interface-request_runner"></a>

**`request_runner`** · `src/lib/machine_sync/machines.py:242-276` · function · ×1 files · ×1 uses

```python
async def request_runner(request: RunnerRequest) -> Runner
```

Reserve a place on the best machine for *request*. Raises `NoRunner`.

<a id="interface-Gpu"></a>

**`Gpu`** · `src/lib/machine_sync/machines.py:125-131` · class · ×0 files · ×0 uses

```python
class Gpu(BaseModel)
```

<a id="interface-IDLE_SECONDS"></a>

**`IDLE_SECONDS`** · `src/lib/machine_sync/machines.py:32` · constant · ×0 files · ×0 uses

```python
IDLE_SECONDS
```

<a id="interface-MachineUnreachable"></a>

**`MachineUnreachable`** · `src/lib/machine_sync/machines.py:95-96` · class · ×0 files · ×0 uses

```python
class MachineUnreachable(Exception)
```

The machine did not answer, or a script on it failed.

<a id="interface-Preference"></a>

**`Preference`** · `src/lib/machine_sync/machines.py:30` · constant · ×0 files · ×0 uses

```python
Preference
```

<a id="interface-Task"></a>

**`Task`** · `src/lib/machine_sync/machines.py:29` · constant · ×0 files · ×0 uses

```python
Task
```

<a id="interface-ask_host"></a>

**`ask_host`** · `src/lib/machine_sync/machines.py:327-348` · function · ×0 files · ×0 uses

```python
async def ask_host[Answer](
    client: httpx.AsyncClient,
    address: str,
    path: str,
    question: bytes,
    answer_type: TypeAdapter[Answer],
    failures: background.FailureLog,
) -> Answer | None
```

What the host at *address* answers to the JSON *question*; None, noted in *failures*, without a valid answer.

<a id="interface-exchange_forever"></a>

**`exchange_forever`** · `src/lib/machine_sync/machines.py:351-376` · function · ×0 files · ×0 uses

```python
async def exchange_forever[Answer](
    path: str,
    held: Callable[[], bytes],
    answer_type: TypeAdapter[Answer],
    take_over: Callable[[Answer], None],
    failures: background.FailureLog,
    failure_message: str,
) -> None
```

Keep telling every other host what this one has *held*, and take over what it answers.

*held* must name no secret: a machine may merely look like a host.

<a id="interface-host_addresses"></a>

**`host_addresses`** · `src/lib/machine_sync/machines.py:320-324` · function · ×0 files · ×0 uses

```python
async def host_addresses() -> tuple[str | None, list[str]]
```

This host's tailnet address, None when it is no host of a network, and those of the others.

<a id="interface-host_choices"></a>

**`host_choices`** · `src/lib/machine_sync/machines.py:226-234` · function · ×0 files · ×0 uses

```python
async def host_choices() -> list[HostChoice]
```

The hosts of the network, each asked now whether its gigachad answers.

<a id="interface-host_names"></a>

**`host_names`** · `src/lib/machine_sync/machines.py:379-386` · function · ×0 files · ×0 uses

```python
async def host_names() -> dict[str, str]
```

The machines' names by tailnet address, this one by ''. No machine is contacted.

<a id="interface-known_machines"></a>

**`known_machines`** · `src/lib/machine_sync/machines.py:204-223` · function · ×0 files · ×0 uses

```python
async def known_machines() -> list[Machine]
```

The saved machines, then the user's other Linux machines on the tailnet, which have no task until the user allows one.

A saved machine that left the tailnet is dropped, unless the tailnet cannot be read.

<a id="interface-load_machines"></a>

**`load_machines`** · `src/lib/machine_sync/machines.py:188-195` · function · ×0 files · ×0 uses

```python
def load_machines() -> list[Machine]
```

<a id="interface-machine_statuses"></a>

**`machine_statuses`** · `src/lib/machine_sync/machines.py:237-239` · function · ×0 files · ×0 uses

```python
async def machine_statuses(machines: list[Machine]) -> list[MachineStatus]
```

The state of every machine that has a task; one that does not answer has a `problem`.

<a id="interface-machines_file"></a>

**`machines_file`** · `src/lib/machine_sync/machines.py:183-185` · function · ×0 files · ×0 uses

```python
def machines_file() -> Path
```

<a id="interface-other_host_addresses"></a>

**`other_host_addresses`** · `src/lib/machine_sync/machines.py:315-317` · function · ×0 files · ×0 uses

```python
async def other_host_addresses() -> list[str]
```

The tailnet addresses of the network's other hosts.

<a id="interface-save_machines"></a>

**`save_machines`** · `src/lib/machine_sync/machines.py:198-201` · function · ×0 files · ×0 uses

```python
def save_machines(machines: list[Machine]) -> None
```

<a id="interface-tailnet_login"></a>

**`tailnet_login`** · `src/lib/machine_sync/machines.py:389-395` · function · ×0 files · ×0 uses

```python
async def tailnet_login() -> str | None
```

The user this machine belongs to on the tailnet, None without one.
