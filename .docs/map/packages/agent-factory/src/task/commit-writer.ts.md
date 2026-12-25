# `packages/agent-factory/src/task/commit-writer.ts`

Runs a read-only agent that writes the commit message for a change no factory coder made, from its diff.

When a workspace (a long-lived branch and folder for an agent outside the factory) lands, there is no factory coder to ask for a commit message. Where the user agreed to no message, or a changelog entry is missing, and the workspace's own thread gave none, this starts one fresh committer agent on the diff and returns its message, or nothing when the run did not end clean, in which case the caller falls back to a plain title.

Consumes:
- A reading folder (a leased folder for read-only agents) the caller holds, already at a detached checkout of the change
- The repository's resolved model settings: the committer runs on the scout role's tier, it has no setting of its own
- The role-child runner for the agent record, the rerun after a rate limit and the thread revoke
- The caller's fallback title, used when the answer holds no valid commit message
- What the wave the caller works for declared about its way, or null for no wave, from the caller

Provides:
- One committer run per call: a commit message or null, plus the launch and usage for cost accounting
- The message carries the change's changelog entry when the agent wrote one below it, also when the message itself was invalid and the fallback title stands in

Invariants:
- A message is returned only from a run that settled, was not cancelled, edited no file and did not end on a rate limit

Facts:
- The diff in the prompt is cut at 100,000 characters, so the message for a larger change rests on part of it
- The answer comes from the thread's handoff when there is one, else from the last non-empty assistant text
- A null message is a normal outcome, not an error: usage is still reported, but only that of the last run after rate-limit reruns, and none when cancelled during the wait for a rerun

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](reviewer.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`lastAssistantText`](#interface-lastAssistantText) | function | ×1 | ×1 | The last text an assistant message of a run holds, "" for none. | `packages/agent-factory/src/task/commit-writer.ts:89-92` |
| [`writeCommitMessage`](#interface-writeCommitMessage) | function | ×1 | ×1 | One run of the committer on `input.diff`: its message, the launch it ran with and the usage of its messages. | `packages/agent-factory/src/task/commit-writer.ts:56-80` |
| [`CommitWriterLaunch`](#interface-CommitWriterLaunch) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/commit-writer.ts:30-46` |
| [`CommitWriterRun`](#interface-CommitWriterRun) | interface | ×0 | ×0 |  | `packages/agent-factory/src/task/commit-writer.ts:48-53` |

<a id="interface-lastAssistantText"></a>

**`lastAssistantText`** · `packages/agent-factory/src/task/commit-writer.ts:89-92` · function · ×1 files · ×1 uses

```ts
export function lastAssistantText(events: readonly PiEvent[]): string
```

The last text an assistant message of a run holds, "" for none.

<a id="interface-writeCommitMessage"></a>

**`writeCommitMessage`** · `packages/agent-factory/src/task/commit-writer.ts:56-80` · function · ×1 files · ×1 uses

```ts
export async function writeCommitMessage(input: CommitWriterLaunch): Promise<CommitWriterRun>
```

One run of the committer on `input.diff`: its message, the launch it ran with and the usage of its messages.

<a id="interface-CommitWriterLaunch"></a>

**`CommitWriterLaunch`** · `packages/agent-factory/src/task/commit-writer.ts:30-46` · interface · ×0 files · ×0 uses

```ts
export interface CommitWriterLaunch
```

<a id="interface-CommitWriterRun"></a>

**`CommitWriterRun`** · `packages/agent-factory/src/task/commit-writer.ts:48-53` · interface · ×0 files · ×0 uses

```ts
export interface CommitWriterRun
```
