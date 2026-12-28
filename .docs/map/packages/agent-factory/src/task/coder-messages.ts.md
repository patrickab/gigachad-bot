# `packages/agent-factory/src/task/coder-messages.ts`

What a pool message does to the task of its coder (contracts coder-pools and coder-build), pure and without I/O.

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/src/task/coder-inbox.ts`](coder-inbox.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`takesUp`](#interface-takesUp) | function | ×2 | ×2 | Whether `message` waiting for the coder of a task AT REST starts a run now. | `packages/agent-factory/src/task/coder-messages.ts:20-28` |

<a id="interface-takesUp"></a>

**`takesUp`** · `packages/agent-factory/src/task/coder-messages.ts:20-28` · function · ×2 files · ×2 uses

```ts
export function takesUp(task: { state: State | null; stateAt: string | null; questionMessage?: string; isWaveTask: boolean }, message: PoolMessage): boolean
```

Whether `message` waiting for the coder of a task AT REST starts a run now.
- `state` null: the task has not started, the message waits for its start. `running`: its runner died
- `stateAt`: when the task got its state (`Snapshot.at`). A message from before a cancel does not undo it; it is given
  with the next run
- `questionMessage` absent while `waiting_answer`: the question was asked before the pools, any message answers it
- A message of the wave's pool, from another coder or a reviewer, starts nothing: only the coder's partner does
- Whether the task's wave still takes work is the caller's to check
