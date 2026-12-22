# `packages/agent-factory/src/task/commit-writer.ts`

The committer child: a read-only agent that writes the conventional commit message of a change no factory coder made (a…

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](reviewer.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)

## Imported by

- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`writeCommitMessage`](#interface-writeCommitMessage) | function | ×1 | ×1 | One run of the committer on `input.diff`: its message, the launch it ran with and the usage of its messages. | `packages/agent-factory/src/task/commit-writer.ts:50-73` |
| [`CommitWriterLaunch`](#interface-CommitWriterLaunch) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/commit-writer.ts:28-40` |
| [`CommitWriterRun`](#interface-CommitWriterRun) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/commit-writer.ts:42-47` |

<a id="interface-writeCommitMessage"></a>

**`writeCommitMessage`** · `packages/agent-factory/src/task/commit-writer.ts:50-73` · function · ×1 files · ×1 uses

```ts
export async function writeCommitMessage(input: CommitWriterLaunch): Promise<CommitWriterRun>
```

One run of the committer on `input.diff`: its message, the launch it ran with and the usage of its messages.

<a id="interface-CommitWriterLaunch"></a>

**`CommitWriterLaunch`** · `packages/agent-factory/src/task/commit-writer.ts:28-40` · interface · ×0 files · ×0 uses

```ts
export interface CommitWriterLaunch
```

<a id="interface-CommitWriterRun"></a>

**`CommitWriterRun`** · `packages/agent-factory/src/task/commit-writer.ts:42-47` · interface · ×0 files · ×0 uses

```ts
export interface CommitWriterRun
```
