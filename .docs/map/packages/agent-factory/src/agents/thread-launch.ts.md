# `packages/agent-factory/src/agents/thread-launch.ts`

Starts a factory agent as an engine thread and records its launch, for every launch point: the read-only roles and…

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](thread-agent.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/pi-events.ts`](../base/pi-events.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/launch-record.ts`](../pool/launch-record.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`RATE_LIMIT_RETRIES`](#interface-RATE_LIMIT_RETRIES) | constant | ×2 | ×4 | Runs again after a rate limit; the n-th wait is `firstWaitMs * 2 ** n`: about 31 minutes in all. | `packages/agent-factory/src/agents/thread-launch.ts:33` |
| [`attachAsCreated`](#interface-attachAsCreated) | function | ×2 | ×2 | Attaches `hooks` without `afterStep` to a thread created without it: whether a session has it is fixed for good. | `packages/agent-factory/src/agents/thread-launch.ts:216-224` |
| [`endLeftRun`](#interface-endLeftRun) | function | ×2 | ×2 | Takes the thread's pending messages back, so none of them starts a turn, and ends its running turn; answers their texts. | `packages/agent-factory/src/agents/thread-launch.ts:193-197` |
| [`rateLimitWaitMs`](#interface-rateLimitWaitMs) | constant | ×2 | ×2 | The wait before the rerun after the `retry`-th rate limit (0 first); `FACTORY_RATE_LIMIT_WAIT_MS` sets the first. | `packages/agent-factory/src/agents/thread-launch.ts:39` |
| [`recordThreadLaunch`](#interface-recordThreadLaunch) | function | ×2 | ×2 | Writes the records of `launch`; call it before the agent's first turn. | `packages/agent-factory/src/agents/thread-launch.ts:74-96` |
| [`startThread`](#interface-startThread) | function | ×2 | ×2 | Starts a new thread with its first turn and adds it to its session's; a failed start leaves no tool grant behind. | `packages/agent-factory/src/agents/thread-launch.ts:116-137` |
| [`waitUnlessCancelled`](#interface-waitUnlessCancelled) | function | ×2 | ×2 | Sleeps `ms`, ending within a second once `cancelled()`; answers whether it slept to the end. | `packages/agent-factory/src/agents/thread-launch.ts:42-49` |
| [`writeThreadRecord`](#interface-writeThreadRecord) | function | ×2 | ×2 |  | `packages/agent-factory/src/agents/thread-launch.ts:188-190` |
| [`CANCEL_POLL_MS`](#interface-CANCEL_POLL_MS) | constant | ×1 | ×1 | How often a wait looks for a cancel. | `packages/agent-factory/src/agents/thread-launch.ts:36` |
| [`RecordedLaunch`](#interface-RecordedLaunch) | interface | ×1 | ×2 | A recorded launch: give it every event of the agent, then its exit. | `packages/agent-factory/src/agents/thread-launch.ts:67-71` |
| [`takeBackPending`](#interface-takeBackPending) | function | ×1 | ×1 | Takes the thread's pending messages back, so none of them starts a turn; answers their texts. | `packages/agent-factory/src/agents/thread-launch.ts:200-213` |
| [`ThreadLaunch`](#interface-ThreadLaunch) | interface | ×0 | ×0 | One launch as its records tell it. | `packages/agent-factory/src/agents/thread-launch.ts:52-64` |
| [`ThreadStart`](#interface-ThreadStart) | interface | ×0 | ×0 | What a new thread starts from. | `packages/agent-factory/src/agents/thread-launch.ts:99-113` |

<a id="interface-RATE_LIMIT_RETRIES"></a>

**`RATE_LIMIT_RETRIES`** · `packages/agent-factory/src/agents/thread-launch.ts:33` · constant · ×2 files · ×4 uses

```ts
export const RATE_LIMIT_RETRIES
```

Runs again after a rate limit; the n-th wait is `firstWaitMs * 2 ** n`: about 31 minutes in all.

<a id="interface-attachAsCreated"></a>

**`attachAsCreated`** · `packages/agent-factory/src/agents/thread-launch.ts:216-224` · function · ×2 files · ×2 uses

```ts
export async function attachAsCreated(engine: Engine, thread: SessionId, hooks: RunHooks): Promise<void>
```

Attaches `hooks` without `afterStep` to a thread created without it: whether a session has it is fixed for good.

<a id="interface-endLeftRun"></a>

**`endLeftRun`** · `packages/agent-factory/src/agents/thread-launch.ts:193-197` · function · ×2 files · ×2 uses

```ts
export async function endLeftRun(engine: Engine, thread: SessionId): Promise<string[]>
```

Takes the thread's pending messages back, so none of them starts a turn, and ends its running turn; answers their texts.

<a id="interface-rateLimitWaitMs"></a>

**`rateLimitWaitMs`** · `packages/agent-factory/src/agents/thread-launch.ts:39` · constant · ×2 files · ×2 uses

```ts
export const rateLimitWaitMs
```

The wait before the rerun after the `retry`-th rate limit (0 first); `FACTORY_RATE_LIMIT_WAIT_MS` sets the first.

<a id="interface-recordThreadLaunch"></a>

**`recordThreadLaunch`** · `packages/agent-factory/src/agents/thread-launch.ts:74-96` · function · ×2 files · ×2 uses

```ts
export async function recordThreadLaunch(launch: ThreadLaunch): Promise<RecordedLaunch>
```

Writes the records of `launch`; call it before the agent's first turn.

<a id="interface-startThread"></a>

**`startThread`** · `packages/agent-factory/src/agents/thread-launch.ts:116-137` · function · ×2 files · ×2 uses

```ts
export async function startThread(engine: Engine, start: ThreadStart): Promise<RoleRun<unknown>>
```

Starts a new thread with its first turn and adds it to its session's; a failed start leaves no tool grant behind.

<a id="interface-waitUnlessCancelled"></a>

**`waitUnlessCancelled`** · `packages/agent-factory/src/agents/thread-launch.ts:42-49` · function · ×2 files · ×2 uses

```ts
export async function waitUnlessCancelled(ms: number, cancelled: () => boolean): Promise<boolean>
```

Sleeps `ms`, ending within a second once `cancelled()`; answers whether it slept to the end.

<a id="interface-writeThreadRecord"></a>

**`writeThreadRecord`** · `packages/agent-factory/src/agents/thread-launch.ts:188-190` · function · ×2 files · ×2 uses

```ts
export async function writeThreadRecord(thread: SessionId, record: ThreadRecord): Promise<void>
```

<a id="interface-CANCEL_POLL_MS"></a>

**`CANCEL_POLL_MS`** · `packages/agent-factory/src/agents/thread-launch.ts:36` · constant · ×1 files · ×1 uses

```ts
export const CANCEL_POLL_MS
```

How often a wait looks for a cancel.

<a id="interface-RecordedLaunch"></a>

**`RecordedLaunch`** · `packages/agent-factory/src/agents/thread-launch.ts:67-71` · interface · ×1 files · ×2 uses

```ts
export interface RecordedLaunch
```

A recorded launch: give it every event of the agent, then its exit.

<a id="interface-takeBackPending"></a>

**`takeBackPending`** · `packages/agent-factory/src/agents/thread-launch.ts:200-213` · function · ×1 files · ×1 uses

```ts
export async function takeBackPending(engine: Engine, thread: SessionId): Promise<string[]>
```

Takes the thread's pending messages back, so none of them starts a turn; answers their texts.

<a id="interface-ThreadLaunch"></a>

**`ThreadLaunch`** · `packages/agent-factory/src/agents/thread-launch.ts:52-64` · interface · ×0 files · ×0 uses

```ts
export interface ThreadLaunch
```

One launch as its records tell it.

<a id="interface-ThreadStart"></a>

**`ThreadStart`** · `packages/agent-factory/src/agents/thread-launch.ts:99-113` · interface · ×0 files · ×0 uses

```ts
export interface ThreadStart
```

What a new thread starts from.
