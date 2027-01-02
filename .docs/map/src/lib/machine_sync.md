# `src/lib/machine_sync`

Keeps the user's machines in step, manages the Claude accounts Pi uses and chooses a machine for a job.

The user runs the app on several hosts of one private network. This package exchanges between them what should be the same or counted together, such as logins, settings, API keys and token usage, and manages which machines' compute may be used. It also manages the owner's Claude subscriptions: when the one Pi uses reaches its limit, Pi is moved to another, and only when none has room does a call get an API key.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`__init__.py`](machine_sync/__init__.py.md)               | Empty marker that makes this folder the Python package for keeping the user's machines in step. |
| [`claude_accounts.py`](machine_sync/claude_accounts.py.md) | Switches, adds and removes the owner's Claude subscriptions, of which Pi uses one at a time. |
| [`claude_api_keys.py`](machine_sync/claude_api_keys.py.md) | Keeps the API keys of the user's Claude accounts, whose credits pay once every subscription is used up. |
| [`login_sync.py`](machine_sync/login_sync.py.md)           | Keeps Pi's sign-ins the same on all the user's machines and has a single machine renew them before they end. |
| [`machines.py`](machine_sync/machines.py.md)               | Knows the user's machines, reserves one for a heavy task and carries the exchanges with the other hosts. |
| [`pyproject.toml`](machine_sync/pyproject.toml.md)         | Manifest of the machine-sync package: declares the libraries its modules need in the Python workspace. |
| [`settings_sync.py`](machine_sync/settings_sync.py.md)     | Keeps a user's settings, model choices and system prompts the same on every host. |
| [`usage_sync.py`](machine_sync/usage_sync.py.md)           | Copies the other hosts' token usage records, so the usage dashboard counts all of the user's machines. |
| [`vault_access.py`](machine_sync/vault_access.py.md)       | Which secrets and passkeys of the owner's password managers agents may use, the same on every host. |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/foundation/`](foundation.md)
- [`src/lib/model_access/`](model_access.md)
- [`src/lib/storage/`](storage.md)

## Imported by

- [`src/backend/`](../backend.md)
- [`src/backend/routes/`](../backend/routes.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AccountRefused`](machine_sync/claude_accounts.py.md#interface-AccountRefused) | class | ×2 | ×2 | The change is not possible with the logins as they are; the text says why. | `src/lib/machine_sync/claude_accounts.py:102-103` |
| [`LoginsUnreadable`](machine_sync/login_sync.py.md#interface-LoginsUnreadable) | class | ×2 | ×2 | `auth.json` holds no JSON object right now. | `src/lib/machine_sync/login_sync.py:115-116` |
| [`MachinesFileInvalid`](machine_sync/machines.py.md#interface-MachinesFileInvalid) | class | ×2 | ×4 |  | `src/lib/machine_sync/machines.py:87-88` |
| [`AccountUnknown`](machine_sync/claude_accounts.py.md#interface-AccountUnknown) | class | ×1 | ×1 | No parked login has this name. | `src/lib/machine_sync/claude_accounts.py:98-99` |
| [`ClaudeAccounts`](machine_sync/claude_accounts.py.md#interface-ClaudeAccounts) | class | ×1 | ×1 |  | `src/lib/machine_sync/claude_accounts.py:79-81` |
| [`HostChoice`](machine_sync/machines.py.md#interface-HostChoice) | class | ×1 | ×1 | A host the composer lists. `origin` is where its gigachad answers, None while it does not. | `src/lib/machine_sync/machines.py:160-166` |
| [`Machine`](machine_sync/machines.py.md#interface-Machine) | class | ×1 | ×3 | A machine of the user. A `host` runs gigachad itself, a `workhorse` only takes jobs. | `src/lib/machine_sync/machines.py:99-122` |
| [`MachineStatus`](machine_sync/machines.py.md#interface-MachineStatus) | class | ×1 | ×1 | What a machine reported just now; with a `problem` it takes no work and the rest is unknown or partial. | `src/lib/machine_sync/machines.py:134-147` |
| [`NoRunner`](machine_sync/machines.py.md#interface-NoRunner) | class | ×1 | ×1 | No machine can take the task; the message says why for each. | `src/lib/machine_sync/machines.py:91-92` |
| [`ProfileUnavailable`](machine_sync/login_sync.py.md#interface-ProfileUnavailable) | re-export | ×1 | ×1 | from src/lib/machine_sync/login_sync.py | `src/lib/machine_sync/claude_accounts.py:34` |
| [`ProfileUnavailable`](machine_sync/login_sync.py.md#interface-ProfileUnavailable) | class | ×1 | ×1 | Anthropic did not say whose login this is. | `src/lib/machine_sync/login_sync.py:119-120` |
| [`Runner`](machine_sync/machines.py.md#interface-Runner) | class | ×1 | ×1 | A reserved place on a machine: the session to run the job in. | `src/lib/machine_sync/machines.py:169-177` |
| [`RunnerRequest`](machine_sync/machines.py.md#interface-RunnerRequest) | class | ×1 | ×1 | What a job needs. `machine` is an id or an unambiguous name, and the only way to one with preference `manual`. | `src/lib/machine_sync/machines.py:150-157` |
| [`SettingChange`](machine_sync/settings_sync.py.md#interface-SettingChange) | class | ×1 | ×2 | A value and when it was chosen; `value` is None once it was removed, a document's value is its text. | `src/lib/machine_sync/settings_sync.py:71-75` |
| [`receive`](machine_sync/settings_sync.py.md#interface-receive) | function | ×1 | ×1 | Take over what another host has newer, return what this one has newer. | `src/lib/machine_sync/settings_sync.py:273-279` |
| [`request_runner`](machine_sync/machines.py.md#interface-request_runner) | function | ×1 | ×1 | Reserve a place on the best machine for *request*. Raises `NoRunner`. | `src/lib/machine_sync/machines.py:242-276` |

**`AccountRefused`** · `src/lib/machine_sync/claude_accounts.py:102-103` · class · ×2 files · ×2 uses

```python
class AccountRefused(Exception)
```

The change is not possible with the logins as they are; the text says why.

**`LoginsUnreadable`** · `src/lib/machine_sync/login_sync.py:115-116` · class · ×2 files · ×2 uses

```python
class LoginsUnreadable(Exception)
```

`auth.json` holds no JSON object right now.

**`MachinesFileInvalid`** · `src/lib/machine_sync/machines.py:87-88` · class · ×2 files · ×4 uses

```python
class MachinesFileInvalid(Exception)
```

**`AccountUnknown`** · `src/lib/machine_sync/claude_accounts.py:98-99` · class · ×1 files · ×1 uses

```python
class AccountUnknown(Exception)
```

No parked login has this name.

**`ClaudeAccounts`** · `src/lib/machine_sync/claude_accounts.py:79-81` · class · ×1 files · ×1 uses

```python
class ClaudeAccounts(BaseModel)
```

**`HostChoice`** · `src/lib/machine_sync/machines.py:160-166` · class · ×1 files · ×1 uses

```python
class HostChoice(BaseModel)
```

A host the composer lists. `origin` is where its gigachad answers, None while it does not.

**`Machine`** · `src/lib/machine_sync/machines.py:99-122` · class · ×1 files · ×3 uses

```python
class Machine(BaseModel)
```

A machine of the user. A `host` runs gigachad itself, a `workhorse` only takes jobs.

**`MachineStatus`** · `src/lib/machine_sync/machines.py:134-147` · class · ×1 files · ×1 uses

```python
class MachineStatus(BaseModel)
```

What a machine reported just now; with a `problem` it takes no work and the rest is unknown or partial.

**`NoRunner`** · `src/lib/machine_sync/machines.py:91-92` · class · ×1 files · ×1 uses

```python
class NoRunner(Exception)
```

No machine can take the task; the message says why for each.

**`ProfileUnavailable`** · `src/lib/machine_sync/claude_accounts.py:34` · re-export · ×1 files · ×1 uses

Defined in [`src/lib/machine_sync/login_sync.py`](machine_sync/login_sync.py.md#interface-ProfileUnavailable)

**`ProfileUnavailable`** · `src/lib/machine_sync/login_sync.py:119-120` · class · ×1 files · ×1 uses

```python
class ProfileUnavailable(Exception)
```

Anthropic did not say whose login this is.

**`Runner`** · `src/lib/machine_sync/machines.py:169-177` · class · ×1 files · ×1 uses

```python
class Runner(BaseModel)
```

A reserved place on a machine: the session to run the job in.

**`RunnerRequest`** · `src/lib/machine_sync/machines.py:150-157` · class · ×1 files · ×1 uses

```python
class RunnerRequest(BaseModel)
```

What a job needs. `machine` is an id or an unambiguous name, and the only way to one with preference `manual`.

**`SettingChange`** · `src/lib/machine_sync/settings_sync.py:71-75` · class · ×1 files · ×2 uses

```python
class SettingChange(BaseModel)
```

A value and when it was chosen; `value` is None once it was removed, a document's value is its text.

**`receive`** · `src/lib/machine_sync/settings_sync.py:273-279` · function · ×1 files · ×1 uses

```python
def receive(pool: ConnectionPool, user_id: UUID, incoming: Changes) -> Changes
```

Take over what another host has newer, return what this one has newer.

**`request_runner`** · `src/lib/machine_sync/machines.py:242-276` · function · ×1 files · ×1 uses

```python
async def request_runner(request: RunnerRequest) -> Runner
```

Reserve a place on the best machine for *request*. Raises `NoRunner`.
