# `packages/agent-factory/src/pool/launch-record.ts`

Records the facts of each agent launch: what it ran on, how long it waited and ran, and provider trouble.

These run facts are what later statistics about agents are built from. The launch is recorded before the agent's first turn so that later facts of the session find their wave.

Consumes:
- The events of the agent's Pi session or engine thread
- The run-facts store (`base/run-facts.ts`) and the release or git commit of the running factory code

Provides:
- A launch record to feed with each event and close at exit
- A `launch` fact, spans for slot wait and agent runtime, and provider events (retry, abnormal stop, rate limit, overload, error, slow response)
- The shapes of an assignment to an agent and of its end

Invariants:
- The `launch` fact is written and awaited before the agent's first turn

Facts:
- Spans are recorded only for agents of a wave
- An event's own time `at` counts instead of its arrival, since engine events may arrive later
- A response over 180 seconds counts as slow; after an automatic retry the clock starts after the retry delay
- An `aborted` stop is the factory's own cancel and is not provider trouble
- Later fact writes are awaited only at exit
- The recorded release is the release folder's commit, else the checkout's HEAD, else null

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/models.ts`](../base/models.ts.md)
- [`packages/agent-factory/src/base/pi-events.ts`](../base/pi-events.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](../agents/thread-launch.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Assignment`](#interface-Assignment) | interface | ×3 | ×4 |  | `packages/agent-factory/src/pool/launch-record.ts:15-24` |
| [`SlotWait`](#interface-SlotWait) | interface | ×3 | ×4 | When a launch asked for its folder and when it got it, ISO; `folders` only for a reading role. | `packages/agent-factory/src/pool/launch-record.ts:40-44` |
| [`RunEnd`](#interface-RunEnd) | interface | ×1 | ×10 |  | `packages/agent-factory/src/pool/launch-record.ts:26-29` |
| [`recordLaunch`](#interface-recordLaunch) | function | ×1 | ×1 | Records the `launch` fact of `assignment` (awaited: call it before the agent's first turn) and the slot wait before it;… | `packages/agent-factory/src/pool/launch-record.ts:98-130` |
| [`LaunchRecord`](#interface-LaunchRecord) | interface | ×0 | ×0 | A recorded launch: give it every event of the agent, then its exit. | `packages/agent-factory/src/pool/launch-record.ts:47-50` |
| [`LaunchSubject`](#interface-LaunchSubject) | interface | ×0 | ×0 | Whom a launch works for, as its run facts name it; `agent` is its `&lt;type>:&lt;id>` handle. | `packages/agent-factory/src/pool/launch-record.ts:32-37` |

<a id="interface-Assignment"></a>

**`Assignment`** · `packages/agent-factory/src/pool/launch-record.ts:15-24` · interface · ×3 files · ×4 uses

```ts
export interface Assignment
```

<a id="interface-SlotWait"></a>

**`SlotWait`** · `packages/agent-factory/src/pool/launch-record.ts:40-44` · interface · ×3 files · ×4 uses

```ts
export interface SlotWait
```

When a launch asked for its folder and when it got it, ISO; `folders` only for a reading role.

<a id="interface-RunEnd"></a>

**`RunEnd`** · `packages/agent-factory/src/pool/launch-record.ts:26-29` · interface · ×1 files · ×10 uses

```ts
export interface RunEnd
```

<a id="interface-recordLaunch"></a>

**`recordLaunch`** · `packages/agent-factory/src/pool/launch-record.ts:98-130` · function · ×1 files · ×1 uses

```ts
export async function recordLaunch(subject: LaunchSubject, assignment: Assignment, parts: PromptPart[], slotWait: SlotWait | null): Promise<LaunchRecord>
```

Records the `launch` fact of `assignment` (awaited: call it before the agent's first turn) and the slot wait before it;
the answer records the provider events of the agent's events and, at its exit, its agent span. Never throws.

<a id="interface-LaunchRecord"></a>

**`LaunchRecord`** · `packages/agent-factory/src/pool/launch-record.ts:47-50` · interface · ×0 files · ×0 uses

```ts
export interface LaunchRecord
```

A recorded launch: give it every event of the agent, then its exit.

<a id="interface-LaunchSubject"></a>

**`LaunchSubject`** · `packages/agent-factory/src/pool/launch-record.ts:32-37` · interface · ×0 files · ×0 uses

```ts
export interface LaunchSubject
```

Whom a launch works for, as its run facts name it; `agent` is its `<type>:<id>` handle.
