# `packages/agent-factory/src/task/coder-hand-over.ts`

Follows how a coder or documenter hands over each round's result and commit message, and logs accepted ones.

Both kinds of host of a coder use it. A turn is opened before its message goes out and names the hand-over it expects (`coder_done` or `commit_message`); a missing one is asked for once.

Consumes:
- The hand-over store of the agent's context session and the contracts `coder_done` and `commit_message`
- The host's task snapshot, task record, wave and task log

Provides:
- The check of `coder_done`: each answered finding was given and is named once, and a stopped round says what is unfinished
- An accepted `coder_done` written into the task log once, and a run fact per finished turn
- Whether the coder has nothing left but to end its run, so a run that then breaks off counts as ended

State:
- The opened turn and the last-step flags live in the process; accepted hand-overs live in the context session and the task log

Facts:
- A coder thread of an older release lacks the tools and reports in prose: `coder_done` is then not expected, and a commit message comes as text
- `open` does nothing while the open turn has the same round and kind, and it first logs the previous turn's accepted hand-over
- A hand-over left by a process that died is logged with a run fact written then
- A message steered into a running step means that step's hand-over call does not end the coder's work

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/hand-over.ts`](../agents/hand-over.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](task-views.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HAND_OVER_ASK_TYPE`](#interface-HAND_OVER_ASK_TYPE) | constant | ×3 | ×3 | The type of the message that asks a coder for the hand-over its round ended without. | `packages/agent-factory/src/task/coder-hand-over.ts:16` |
| [`createCoderHandOver`](#interface-createCoderHandOver) | function | ×2 | ×2 | The hand-overs of the task in `host`. | `packages/agent-factory/src/task/coder-hand-over.ts:91-192` |
| [`CoderHandOver`](#interface-CoderHandOver) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/coder-hand-over.ts:53-76` |
| [`checkCoderDone`](#interface-checkCoderDone) | constant | ×1 | ×1 | Each answered finding is one the task was given, answered once; a stopped round says what is unfinished. | `packages/agent-factory/src/task/coder-hand-over.ts:22-33` |
| [`takeCoderHandOver`](#interface-takeCoderHandOver) | function | ×1 | ×2 | Takes what the coder hands over without the tool server: its own Pi's call, or its answer outside the conversation. | `packages/agent-factory/src/task/coder-hand-over.ts:38-41` |
| [`CoderDoneGiven`](#interface-CoderDoneGiven) | type | ×0 | ×0 | What a turn that expects `coder_done` gives its check: the ids of the points and review findings the coder may answer,… | `packages/agent-factory/src/task/coder-hand-over.ts:19` |
| [`CoderHandOverHost`](#interface-CoderHandOverHost) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/coder-hand-over.ts:43-48` |
| [`CoderTurn`](#interface-CoderTurn) | type | ×0 | ×0 | What the coder's next message asks of it; neither: its round's work. | `packages/agent-factory/src/task/coder-hand-over.ts:51` |

<a id="interface-HAND_OVER_ASK_TYPE"></a>

**`HAND_OVER_ASK_TYPE`** · `packages/agent-factory/src/task/coder-hand-over.ts:16` · constant · ×3 files · ×3 uses

```ts
export const HAND_OVER_ASK_TYPE
```

The type of the message that asks a coder for the hand-over its round ended without.

<a id="interface-createCoderHandOver"></a>

**`createCoderHandOver`** · `packages/agent-factory/src/task/coder-hand-over.ts:91-192` · function · ×2 files · ×2 uses

```ts
export function createCoderHandOver(host: CoderHandOverHost): CoderHandOver
```

The hand-overs of the task in `host`.

<a id="interface-CoderHandOver"></a>

**`CoderHandOver`** · `packages/agent-factory/src/task/coder-hand-over.ts:53-76` · interface · ×1 files · ×2 uses

```ts
export interface CoderHandOver
```

<a id="interface-checkCoderDone"></a>

**`checkCoderDone`** · `packages/agent-factory/src/task/coder-hand-over.ts:22-33` · constant · ×1 files · ×1 uses

```ts
export const checkCoderDone
```

Each answered finding is one the task was given, answered once; a stopped round says what is unfinished.

<a id="interface-takeCoderHandOver"></a>

**`takeCoderHandOver`** · `packages/agent-factory/src/task/coder-hand-over.ts:38-41` · function · ×1 files · ×2 uses

```ts
export function takeCoderHandOver(session: AgentSession, contract: typeof CODER_DONE | typeof COMMIT_MESSAGE, value: unknown): ReturnType<typeof takeHandOver>
```

Takes what the coder hands over without the tool server: its own Pi's call, or its answer outside the conversation.

<a id="interface-CoderDoneGiven"></a>

**`CoderDoneGiven`** · `packages/agent-factory/src/task/coder-hand-over.ts:19` · type · ×0 files · ×0 uses

```ts
export type CoderDoneGiven
```

What a turn that expects `coder_done` gives its check: the ids of the points and review findings the coder may answer, and whether its round was stopped at the output limit.

<a id="interface-CoderHandOverHost"></a>

**`CoderHandOverHost`** · `packages/agent-factory/src/task/coder-hand-over.ts:43-48` · type · ×0 files · ×0 uses

```ts
export type CoderHandOverHost
```

<a id="interface-CoderTurn"></a>

**`CoderTurn`** · `packages/agent-factory/src/task/coder-hand-over.ts:51` · type · ×0 files · ×0 uses

```ts
export type CoderTurn
```

What the coder's next message asks of it; neither: its round's work.
