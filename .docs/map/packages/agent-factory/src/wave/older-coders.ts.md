# `packages/agent-factory/src/wave/older-coders.ts`

The switch to the message pools for coders whose runner is of a release that fetches no pool message (contract…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](../agents/message-host.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](../task/tool-outbox.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/coder-delivery.ts`](coder-delivery.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handOverToOlderCoder`](#interface-handOverToOlderCoder) | function | ×1 | ×1 | Hands what waits at `post` to the task's older runner. A live one gets every message, but none while the task merges. A… | `packages/agent-factory/src/wave/older-coders.ts:41-54` |
| [`hasOlderRunner`](#interface-hasOlderRunner) | function | ×1 | ×2 | Whether the task's live runner, or without one the next to start, is of a release that fetches no pool message. | `packages/agent-factory/src/wave/older-coders.ts:31-34` |

<a id="interface-handOverToOlderCoder"></a>

**`handOverToOlderCoder`** · `packages/agent-factory/src/wave/older-coders.ts:41-54` · function · ×1 files · ×1 uses

```ts
export async function handOverToOlderCoder(
  record: TaskRecord,
  post: PostAddress,
  findStarting: (waiting: readonly PendingMessage[]) => Promise<PendingMessage | undefined>,
  env: RunnerEnv | undefined,
): Promise<void>
```

Hands what waits at `post` to the task's older runner. A live one gets every message, but none while the task merges.
A task at rest gets them only when one takes it up (`findStarting`), which then goes first: that runner takes its
argument as the answer the task waits for.

<a id="interface-hasOlderRunner"></a>

**`hasOlderRunner`** · `packages/agent-factory/src/wave/older-coders.ts:31-34` · function · ×1 files · ×2 uses

```ts
export async function hasOlderRunner(record: TaskRecord): Promise<boolean>
```

Whether the task's live runner, or without one the next to start, is of a release that fetches no pool message.
