# `packages/agent-factory/src/pool/launch-record.ts`

What one launch of an agent is made of and records.

## Directory

- [`packages/agent-factory/src/pool/`](../pool.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)

## Imported by

- [`packages/agent-factory/scripts/compare-ways.ts`](../../scripts/compare-ways.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](agent-usage.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](../task/commit-writer.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiEvent`](#interface-PiEvent) | type | ×7 | ×23 |  | `packages/agent-factory/src/pool/launch-record.ts:24` |
| [`isAssistantEnd`](#interface-isAssistantEnd) | constant | ×5 | ×6 |  | `packages/agent-factory/src/pool/launch-record.ts:95` |
| [`Assignment`](#interface-Assignment) | interface | ×2 | ×3 |  | `packages/agent-factory/src/pool/launch-record.ts:13-22` |
| [`SlotWait`](#interface-SlotWait) | interface | ×2 | ×3 | When a launch asked for its folder and when it got it, ISO; `folders` only for a reading role. | `packages/agent-factory/src/pool/launch-record.ts:40-44` |
| [`recordLaunch`](#interface-recordLaunch) | function | ×2 | ×2 | Records the `launch` fact of `assignment` (awaited: call it before the agent's first turn) and the slot wait before it;… | `packages/agent-factory/src/pool/launch-record.ts:101-136` |
| [`LaunchRecord`](#interface-LaunchRecord) | interface | ×1 | ×2 | A recorded launch: give it every event of the agent, then its exit. | `packages/agent-factory/src/pool/launch-record.ts:47-50` |
| [`RATE_LIMIT_PATTERN`](#interface-RATE_LIMIT_PATTERN) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pool/launch-record.ts:54` |
| [`RunEnd`](#interface-RunEnd) | interface | ×1 | ×3 |  | `packages/agent-factory/src/pool/launch-record.ts:26-29` |
| [`LaunchSubject`](#interface-LaunchSubject) | interface | ×0 | ×0 | Whom a launch works for, as its run facts name it; `agent` is its `&lt;type>:&lt;id>` handle. | `packages/agent-factory/src/pool/launch-record.ts:32-37` |

<a id="interface-PiEvent"></a>

**`PiEvent`** · `packages/agent-factory/src/pool/launch-record.ts:24` · type · ×7 files · ×23 uses

```ts
export type PiEvent
```

<a id="interface-isAssistantEnd"></a>

**`isAssistantEnd`** · `packages/agent-factory/src/pool/launch-record.ts:95` · constant · ×5 files · ×6 uses

```ts
export const isAssistantEnd
```

<a id="interface-Assignment"></a>

**`Assignment`** · `packages/agent-factory/src/pool/launch-record.ts:13-22` · interface · ×2 files · ×3 uses

```ts
export interface Assignment
```

<a id="interface-SlotWait"></a>

**`SlotWait`** · `packages/agent-factory/src/pool/launch-record.ts:40-44` · interface · ×2 files · ×3 uses

```ts
export interface SlotWait
```

When a launch asked for its folder and when it got it, ISO; `folders` only for a reading role.

<a id="interface-recordLaunch"></a>

**`recordLaunch`** · `packages/agent-factory/src/pool/launch-record.ts:101-136` · function · ×2 files · ×2 uses

```ts
export async function recordLaunch(subject: LaunchSubject, assignment: Assignment, parts: PromptPartInput[], slotWait: SlotWait | null): Promise<LaunchRecord>
```

Records the `launch` fact of `assignment` (awaited: call it before the agent's first turn) and the slot wait before it;
the answer records the provider events of the agent's events and, at its exit, its agent span. Never throws.

<a id="interface-LaunchRecord"></a>

**`LaunchRecord`** · `packages/agent-factory/src/pool/launch-record.ts:47-50` · interface · ×1 files · ×2 uses

```ts
export interface LaunchRecord
```

A recorded launch: give it every event of the agent, then its exit.

<a id="interface-RATE_LIMIT_PATTERN"></a>

**`RATE_LIMIT_PATTERN`** · `packages/agent-factory/src/pool/launch-record.ts:54` · constant · ×1 files · ×1 uses

```ts
export const RATE_LIMIT_PATTERN
```

<a id="interface-RunEnd"></a>

**`RunEnd`** · `packages/agent-factory/src/pool/launch-record.ts:26-29` · interface · ×1 files · ×3 uses

```ts
export interface RunEnd
```

<a id="interface-LaunchSubject"></a>

**`LaunchSubject`** · `packages/agent-factory/src/pool/launch-record.ts:32-37` · interface · ×0 files · ×0 uses

```ts
export interface LaunchSubject
```

Whom a launch works for, as its run facts name it; `agent` is its `<type>:<id>` handle.
