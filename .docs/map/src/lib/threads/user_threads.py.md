# `src/lib/threads/user_threads.py`

Creates, forks, archives and deletes a user's agent threads, in the order their records must be made and removed.

A thread consists of an engine session, an owner record, a configuration record and sometimes a factory workspace; this file is the one place that decides the order of those steps. The thread routes, the spare threads, child sessions and the workbench chats call it.

Consumes:
- The engine client, the owner, configuration, import and secret records, and the thread's factory workspace
- The performance recorder

Provides:
- Start of a thread in a folder, or in a workspace of its own when the resolved role asks for a worktree
- Forks and side questions that share the parent's record and workspace
- A deletion that changes nothing when the engine would refuse the thread or one of its side questions
- The user's thread list and search, and marking a running thread that asks for a secret as `waiting`
- Performance records of the time to open a worktree and to create the engine session

Facts:
- Starting waits in sequence for: place resolution, opening the workspace, engine thread creation, owner registration, config record, workspace binding
- Only the start in a workspace undoes something on failure: the workspace is released
- Archiving or deleting the thread a workspace was opened for releases the workspace first; a refused release fails the call
- A delete asks the engine before it removes anything; a thread the engine lost, or an engine too old to be asked, passes that check
- A `spare_place` argument registers the thread as a hidden spare of that place and marks its performance records `for_spare`
- Callers check ownership and announce what changed

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/factory_client/factory_supervisors.py`](../factory_client/factory_supervisors.py.md)
- [`src/lib/foundation/perf.py`](../foundation/perf.py.md)
- [`src/lib/threads/engine.py`](engine.py.md)
- [`src/lib/threads/thread_configs.py`](thread_configs.py.md)
- [`src/lib/threads/thread_imports.py`](thread_imports.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)
- [`src/lib/threads/thread_secrets.py`](thread_secrets.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)

## Imported by

- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/lib/threads/child_sessions.py`](child_sessions.py.md)
- [`src/lib/threads/spare_threads.py`](spare_threads.py.md)
- [`src/lib/threads/workbench_chats.py`](workbench_chats.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`delete`](#interface-delete) | function | ×0 | ×0 | Delete the thread and its side questions; when the engine would refuse one of them, nothing changes. | `src/lib/threads/user_threads.py:173-191` |
| [`fork`](#interface-fork) | function | ×0 | ×0 | A new thread from the checkpoint, with a copy of the parent's record and in its workspace, if any. | `src/lib/threads/user_threads.py:114-122` |
| [`list_threads`](#interface-list_threads) | function | ×0 | ×0 | The user's threads but side questions, newest registered first; those of *only* when given. | `src/lib/threads/user_threads.py:214-229` |
| [`search`](#interface-search) | function | ×0 | ×0 | The threads `list_threads` shows that match *query*. | `src/lib/threads/user_threads.py:232-235` |
| [`set_archived`](#interface-set_archived) | function | ×0 | ×0 | Archive or unarchive the thread; whether the caller has to announce it. | `src/lib/threads/user_threads.py:157-170` |
| [`side_questions`](#interface-side_questions) | function | ×0 | ×0 | The thread's side questions, oldest first. | `src/lib/threads/user_threads.py:238-241` |
| [`start`](#interface-start) | function | ×0 | ×0 | Start a thread in *folder* itself, also where its place asks for a worktree; as a hidden spare with a *spare_place*. | `src/lib/threads/user_threads.py:31-43` |
| [`start_in_resolved_place`](#interface-start_in_resolved_place) | function | ×0 | ×0 | Start a thread in *cwd*, or in a workspace of its own when its place asks for a worktree and the repository allows one. | `src/lib/threads/user_threads.py:64-91` |
| [`start_side_question`](#interface-start_side_question) | function | ×0 | ×0 | A hidden fork of the thread at its latest checkpoint for a /btw question, with its record and in its workspace. | `src/lib/threads/user_threads.py:134-154` |
| [`with_open_secrets`](#interface-with_open_secrets) | function | ×0 | ×0 | The summaries, with `waiting` for a running thread that asks the user for a secret. | `src/lib/threads/user_threads.py:286-295` |
| [`with_record`](#interface-with_record) | function | ×0 | ×0 | The summary with the record's agent and with its role unless that is `coding`. | `src/lib/threads/user_threads.py:56-61` |
| [`with_records`](#interface-with_records) | function | ×0 | ×0 | The summaries with the role and agent of each thread's record, which the engine does not know. | `src/lib/threads/user_threads.py:253-256` |
| [`with_running_subagents`](#interface-with_running_subagents) | function | ×0 | ×0 | The user's listed threads a subagent still works for, also after their turn ended. | `src/lib/threads/user_threads.py:244-250` |
| [`with_supervisors`](#interface-with_supervisors) | function | ×0 | ×0 | The summaries, marked where the session started a factory wave. Reads files: call it in a thread. | `src/lib/threads/user_threads.py:298-306` |

<a id="interface-delete"></a>

**`delete`** · `src/lib/threads/user_threads.py:173-191` · function · ×0 files · ×0 uses

```python
async def delete(pool: ConnectionPool, owners: ThreadOwners, imports: ThreadImports, thread_id: str) -> None
```

Delete the thread and its side questions; when the engine would refuse one of them, nothing changes.

Deleting the thread a workspace was opened for ends its turn and releases the workspace first. A refused release, as
while a fork or side question works in it, fails the delete.

<a id="interface-fork"></a>

**`fork`** · `src/lib/threads/user_threads.py:114-122` · function · ×0 files · ×0 uses

```python
async def fork(
    pool: ConnectionPool, owners: ThreadOwners, configs: ThreadConfigs, thread_id: str, checkpoint_id: str
) -> engine.ThreadSummary
```

A new thread from the checkpoint, with a copy of the parent's record and in its workspace, if any.

<a id="interface-list_threads"></a>

**`list_threads`** · `src/lib/threads/user_threads.py:214-229` · function · ×0 files · ×0 uses

```python
async def list_threads(
    owners: ThreadOwners, imports: ThreadImports, secrets: ThreadSecrets, only: Collection[str] | None = None
) -> list[engine.ThreadSummary]
```

The user's threads but side questions, newest registered first; those of *only* when given.

<a id="interface-search"></a>

**`search`** · `src/lib/threads/user_threads.py:232-235` · function · ×0 files · ×0 uses

```python
async def search(owners: ThreadOwners, imports: ThreadImports, query: str) -> list[engine.ThreadSearchResult]
```

The threads `list_threads` shows that match *query*.

<a id="interface-set_archived"></a>

**`set_archived`** · `src/lib/threads/user_threads.py:157-170` · function · ×0 files · ×0 uses

```python
async def set_archived(pool: ConnectionPool, imports: ThreadImports, thread_id: str, archived: bool) -> bool
```

Archive or unarchive the thread; whether the caller has to announce it.

Archiving the thread a workspace was opened for ends its turn and releases the workspace first. A refused release, as
while a fork or side question works in it, fails the archive.

<a id="interface-side_questions"></a>

**`side_questions`** · `src/lib/threads/user_threads.py:238-241` · function · ×0 files · ×0 uses

```python
async def side_questions(owners: ThreadOwners, secrets: ThreadSecrets, thread_id: str) -> list[engine.ThreadSummary]
```

The thread's side questions, oldest first.

<a id="interface-start"></a>

**`start`** · `src/lib/threads/user_threads.py:31-43` · function · ×0 files · ×0 uses

```python
async def start(
    owners: ThreadOwners, configs: ThreadConfigs, folder: Path, config: ThreadConfig, title: str | None = None,
    spare_place: SparePlace | None = None,
) -> engine.ThreadSummary
```

Start a thread in *folder* itself, also where its place asks for a worktree; as a hidden spare with a *spare_place*.

<a id="interface-start_in_resolved_place"></a>

**`start_in_resolved_place`** · `src/lib/threads/user_threads.py:64-91` · function · ×0 files · ×0 uses

```python
async def start_in_resolved_place(
    pool: ConnectionPool,
    owners: ThreadOwners,
    configs: ThreadConfigs,
    cwd: Path,
    config: ThreadConfig,
    *,
    agent: AgentRef | None,
    title: str | None,
    workspace_owner: str,
    branch: str | None,
    spare_place: SparePlace | None = None,
) -> engine.ThreadSummary
```

Start a thread in *cwd*, or in a workspace of its own when its place asks for a worktree and the repository allows one.

- The workspace forks from and merges into *branch*, None is the repository's default branch
- The *agent* is recorded in the version the place resolves it to
- A *spare_place* starts the thread as a hidden spare of that place

<a id="interface-start_side_question"></a>

**`start_side_question`** · `src/lib/threads/user_threads.py:134-154` · function · ×0 files · ×0 uses

```python
async def start_side_question(
    pool: ConnectionPool, owners: ThreadOwners, configs: ThreadConfigs, thread_id: str
) -> engine.ThreadSummary
```

A hidden fork of the thread at its latest checkpoint for a /btw question, with its record and in its workspace.

Without a checkpoint it is a new thread that is set up like its parent.

<a id="interface-with_open_secrets"></a>

**`with_open_secrets`** · `src/lib/threads/user_threads.py:286-295` · function · ×0 files · ×0 uses

```python
async def with_open_secrets(summaries: list[engine.ThreadSummary], secrets: ThreadSecrets) -> list[engine.ThreadSummary]
```

The summaries, with `waiting` for a running thread that asks the user for a secret.

<a id="interface-with_record"></a>

**`with_record`** · `src/lib/threads/user_threads.py:56-61` · function · ×0 files · ×0 uses

```python
def with_record(summary: engine.ThreadSummary, record: ThreadIdentity | None) -> engine.ThreadSummary
```

The summary with the record's agent and with its role unless that is `coding`.

<a id="interface-with_records"></a>

**`with_records`** · `src/lib/threads/user_threads.py:253-256` · function · ×0 files · ×0 uses

```python
async def with_records(configs: ThreadConfigs, summaries: list[engine.ThreadSummary]) -> list[engine.ThreadSummary]
```

The summaries with the role and agent of each thread's record, which the engine does not know.

<a id="interface-with_running_subagents"></a>

**`with_running_subagents`** · `src/lib/threads/user_threads.py:244-250` · function · ×0 files · ×0 uses

```python
async def with_running_subagents(owners: ThreadOwners) -> list[str]
```

The user's listed threads a subagent still works for, also after their turn ended.

<a id="interface-with_supervisors"></a>

**`with_supervisors`** · `src/lib/threads/user_threads.py:298-306` · function · ×0 files · ×0 uses

```python
def with_supervisors(summaries: list[engine.ThreadSummary]) -> list[engine.ThreadSummary]
```

The summaries, marked where the session started a factory wave. Reads files: call it in a thread.
