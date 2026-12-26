# `packages/agent-factory/src/pool/launch-record.ts`

What one launch of an agent is made of and records.

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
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
| [`Assignment`](#interface-Assignment) | interface | ×3 | ×4 |  | `packages/agent-factory/src/pool/launch-record.ts:14-23` |
| [`SlotWait`](#interface-SlotWait) | interface | ×3 | ×4 | When a launch asked for its folder and when it got it, ISO; `folders` only for a reading role. | `packages/agent-factory/src/pool/launch-record.ts:39-43` |
| [`RunEnd`](#interface-RunEnd) | interface | ×1 | ×3 |  | `packages/agent-factory/src/pool/launch-record.ts:25-28` |
| [`recordLaunch`](#interface-recordLaunch) | function | ×1 | ×1 | Records the `launch` fact of `assignment` (awaited: call it before the agent's first turn) and the slot wait before it;… | `packages/agent-factory/src/pool/launch-record.ts:97-132` |
| [`LaunchRecord`](#interface-LaunchRecord) | interface | ×0 | ×0 | A recorded launch: give it every event of the agent, then its exit. | `packages/agent-factory/src/pool/launch-record.ts:46-49` |
| [`LaunchSubject`](#interface-LaunchSubject) | interface | ×0 | ×0 | Whom a launch works for, as its run facts name it; `agent` is its `&lt;type>:&lt;id>` handle. | `packages/agent-factory/src/pool/launch-record.ts:31-36` |

<a id="interface-Assignment"></a>

**`Assignment`** · `packages/agent-factory/src/pool/launch-record.ts:14-23` · interface · ×3 files · ×4 uses

```ts
export interface Assignment
```

<a id="interface-SlotWait"></a>

**`SlotWait`** · `packages/agent-factory/src/pool/launch-record.ts:39-43` · interface · ×3 files · ×4 uses

```ts
export interface SlotWait
```

When a launch asked for its folder and when it got it, ISO; `folders` only for a reading role.

<a id="interface-RunEnd"></a>

**`RunEnd`** · `packages/agent-factory/src/pool/launch-record.ts:25-28` · interface · ×1 files · ×3 uses

```ts
export interface RunEnd
```

<a id="interface-recordLaunch"></a>

**`recordLaunch`** · `packages/agent-factory/src/pool/launch-record.ts:97-132` · function · ×1 files · ×1 uses

```ts
export async function recordLaunch(subject: LaunchSubject, assignment: Assignment, parts: PromptPartInput[], slotWait: SlotWait | null): Promise<LaunchRecord>
```

Records the `launch` fact of `assignment` (awaited: call it before the agent's first turn) and the slot wait before it;
the answer records the provider events of the agent's events and, at its exit, its agent span. Never throws.

<a id="interface-LaunchRecord"></a>

**`LaunchRecord`** · `packages/agent-factory/src/pool/launch-record.ts:46-49` · interface · ×0 files · ×0 uses

```ts
export interface LaunchRecord
```

A recorded launch: give it every event of the agent, then its exit.

<a id="interface-LaunchSubject"></a>

**`LaunchSubject`** · `packages/agent-factory/src/pool/launch-record.ts:31-36` · interface · ×0 files · ×0 uses

```ts
export interface LaunchSubject
```

Whom a launch works for, as its run facts name it; `agent` is its `<type>:<id>` handle.
