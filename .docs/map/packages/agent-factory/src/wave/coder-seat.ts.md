# `packages/agent-factory/src/wave/coder-seat.ts`

Where a task's coder sits in the message pools: its pool, its address and its partner's (contract coder-build).

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/coder-kind.ts`](../plan/coder-kind.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](../plan/run-kinds.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`coderSeat`](#interface-coderSeat) | function | ×5 | ×6 | Of a started task, lone or of a wave; null: its wave was removed. | `packages/agent-factory/src/wave/coder-seat.ts:31-39` |
| [`waveCoderSeat`](#interface-waveCoderSeat) | function | ×3 | ×5 | Of a task of `fold`, started or not. | `packages/agent-factory/src/wave/coder-seat.ts:22-28` |
| [`CoderSeat`](#interface-CoderSeat) | interface | ×2 | ×8 |  | `packages/agent-factory/src/wave/coder-seat.ts:14-19` |
| [`loneCoderSeat`](#interface-loneCoderSeat) | function | ×1 | ×1 |  | `packages/agent-factory/src/wave/coder-seat.ts:41-44` |

<a id="interface-coderSeat"></a>

**`coderSeat`** · `packages/agent-factory/src/wave/coder-seat.ts:31-39` · function · ×5 files · ×6 uses

```ts
export async function coderSeat(record: Pick<TaskRecord, "id" | "wave">): Promise<CoderSeat | null>
```

Of a started task, lone or of a wave; null: its wave was removed.

<a id="interface-waveCoderSeat"></a>

**`waveCoderSeat`** · `packages/agent-factory/src/wave/coder-seat.ts:22-28` · function · ×3 files · ×5 uses

```ts
export function waveCoderSeat(fold: WaveFold, key: string): CoderSeat
```

Of a task of `fold`, started or not.

<a id="interface-CoderSeat"></a>

**`CoderSeat`** · `packages/agent-factory/src/wave/coder-seat.ts:14-19` · interface · ×2 files · ×8 uses

```ts
export interface CoderSeat
```

<a id="interface-loneCoderSeat"></a>

**`loneCoderSeat`** · `packages/agent-factory/src/wave/coder-seat.ts:41-44` · function · ×1 files · ×1 uses

```ts
export function loneCoderSeat(task: string): CoderSeat
```
