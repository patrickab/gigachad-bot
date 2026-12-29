# `packages/agent-factory/src/agents/thread-launch.ts`

Starts a factory agent as a thread of the agent engine and records that launch, for every place that launches one.

The read-only roles, scouts and task coders all start through it, so that each launch leaves the same records; what a run then does with its thread stays with them.

Consumes:
- The agent engine and the tool server, which grants the thread its factory tools
- The finding categories committed in the repository's `factory.yaml` and the role's row in the role table

Provides:
- The context record, agent record and run facts of a launch, written before the first turn, plus the first answer's cache share
- A new hidden thread started from a role with its first turn and added to its factory session
- The thread record the tool server knows the thread by, written as its tool grant is bound
- Ending what a dead launcher left on a thread, and attaching hooks to an existing thread

Invariants:
- A thread's finding categories, factory session and hand-over contracts are fixed at its start and kept by later writes of its record, so a later release lists and checks what the agent was shown
- A failed start leaves no tool grant behind in the machine-wide tool server
- Threads are created `hidden`, which keeps them out of the owner's session lists

Facts:
- On an engine service too old for hidden threads (`outdated`) the start retries without a time limit, until cancelled: listing the thread would show it to the owner, failing would lose the run
- A release too old for the engine service (`client_outdated`) fails at once
- A finding category declared both by the repository and the role fails the start
- Whether a thread has an `afterStep` hook is fixed at its creation, so attaching falls back to hooks without it

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/rate-limit-wait.ts`](rate-limit-wait.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](thread-agent.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/pi-events.ts`](../base/pi-events.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/launch-record.ts`](../pool/launch-record.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](../plan/planner.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`endLeftRun`](#interface-endLeftRun) | function | ×3 | ×5 | Takes the thread's pending messages back, so none of them starts a turn, and ends its running turn; answers their texts. | `packages/agent-factory/src/agents/thread-launch.ts:218-222` |
| [`attachAsCreated`](#interface-attachAsCreated) | function | ×2 | ×2 | Attaches `hooks` without `afterStep` to a thread created without it: whether a session has it is fixed for good. | `packages/agent-factory/src/agents/thread-launch.ts:241-249` |
| [`recordThreadLaunch`](#interface-recordThreadLaunch) | function | ×2 | ×2 | Writes the records of `launch`; call it before the agent's first turn. | `packages/agent-factory/src/agents/thread-launch.ts:67-89` |
| [`startThread`](#interface-startThread) | function | ×2 | ×2 | Starts a new thread with its first turn and adds it to its session's, waiting while the engine service is too old for… | `packages/agent-factory/src/agents/thread-launch.ts:117-140` |
| [`writeThreadRecord`](#interface-writeThreadRecord) | function | ×2 | ×2 | Writes the thread's record; what its start alone knows (finding categories, session, contracts) stays when `record`… | `packages/agent-factory/src/agents/thread-launch.ts:211-215` |
| [`RecordedLaunch`](#interface-RecordedLaunch) | interface | ×1 | ×2 | A recorded launch: give it every event of the agent, then its exit. | `packages/agent-factory/src/agents/thread-launch.ts:60-64` |
| [`launchFindingCategories`](#interface-launchFindingCategories) | function | ×1 | ×1 | The finding categories of a factory agent of `role` working in the checkout `workspace`. | `packages/agent-factory/src/agents/thread-launch.ts:200-208` |
| [`takeBackPending`](#interface-takeBackPending) | function | ×1 | ×1 | Takes the thread's pending messages back, so none of them starts a turn; answers their texts. | `packages/agent-factory/src/agents/thread-launch.ts:225-238` |
| [`ThreadLaunch`](#interface-ThreadLaunch) | interface | ×0 | ×0 | One launch as its records tell it. | `packages/agent-factory/src/agents/thread-launch.ts:45-57` |
| [`ThreadStart`](#interface-ThreadStart) | interface | ×0 | ×0 | What a new thread starts from. | `packages/agent-factory/src/agents/thread-launch.ts:92-111` |

<a id="interface-endLeftRun"></a>

**`endLeftRun`** · `packages/agent-factory/src/agents/thread-launch.ts:218-222` · function · ×3 files · ×5 uses

```ts
export async function endLeftRun(engine: Engine, thread: SessionId): Promise<string[]>
```

Takes the thread's pending messages back, so none of them starts a turn, and ends its running turn; answers their texts.

<a id="interface-attachAsCreated"></a>

**`attachAsCreated`** · `packages/agent-factory/src/agents/thread-launch.ts:241-249` · function · ×2 files · ×2 uses

```ts
export async function attachAsCreated(engine: Engine, thread: SessionId, hooks: RunHooks): Promise<void>
```

Attaches `hooks` without `afterStep` to a thread created without it: whether a session has it is fixed for good.

<a id="interface-recordThreadLaunch"></a>

**`recordThreadLaunch`** · `packages/agent-factory/src/agents/thread-launch.ts:67-89` · function · ×2 files · ×2 uses

```ts
export async function recordThreadLaunch(launch: ThreadLaunch): Promise<RecordedLaunch>
```

Writes the records of `launch`; call it before the agent's first turn.

<a id="interface-startThread"></a>

**`startThread`** · `packages/agent-factory/src/agents/thread-launch.ts:117-140` · function · ×2 files · ×2 uses

```ts
export async function startThread(engine: Engine, start: ThreadStart): Promise<RoleRun<unknown> | null>
```

Starts a new thread with its first turn and adds it to its session's, waiting while the engine service is too old for
it; null: cancelled during that wait. Throws at once when this release is too old for the engine service.

<a id="interface-writeThreadRecord"></a>

**`writeThreadRecord`** · `packages/agent-factory/src/agents/thread-launch.ts:211-215` · function · ×2 files · ×2 uses

```ts
export async function writeThreadRecord(thread: SessionId, record: ThreadRecord): Promise<void>
```

Writes the thread's record; what its start alone knows (finding categories, session, contracts) stays when `record` does not name it.

<a id="interface-RecordedLaunch"></a>

**`RecordedLaunch`** · `packages/agent-factory/src/agents/thread-launch.ts:60-64` · interface · ×1 files · ×2 uses

```ts
export interface RecordedLaunch
```

A recorded launch: give it every event of the agent, then its exit.

<a id="interface-launchFindingCategories"></a>

**`launchFindingCategories`** · `packages/agent-factory/src/agents/thread-launch.ts:200-208` · function · ×1 files · ×1 uses

```ts
export async function launchFindingCategories(workspace: string, role: AgentRole): Promise<FindingCategories>
```

The finding categories of a factory agent of `role` working in the checkout `workspace`.

<a id="interface-takeBackPending"></a>

**`takeBackPending`** · `packages/agent-factory/src/agents/thread-launch.ts:225-238` · function · ×1 files · ×1 uses

```ts
export async function takeBackPending(engine: Engine, thread: SessionId): Promise<string[]>
```

Takes the thread's pending messages back, so none of them starts a turn; answers their texts.

<a id="interface-ThreadLaunch"></a>

**`ThreadLaunch`** · `packages/agent-factory/src/agents/thread-launch.ts:45-57` · interface · ×0 files · ×0 uses

```ts
export interface ThreadLaunch
```

One launch as its records tell it.

<a id="interface-ThreadStart"></a>

**`ThreadStart`** · `packages/agent-factory/src/agents/thread-launch.ts:92-111` · interface · ×0 files · ×0 uses

```ts
export interface ThreadStart
```

What a new thread starts from.
