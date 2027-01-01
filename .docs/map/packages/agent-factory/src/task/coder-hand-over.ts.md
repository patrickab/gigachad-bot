# `packages/agent-factory/src/task/coder-hand-over.ts`

Follows how a coder or documenter hands over each round's result and commit message, and logs accepted ones.

Both kinds of host of a coder use it. A turn is opened before its message goes out and expects `coder_done`, which carries the work report and the parts of the task's commit message; a missing one is asked for once.

Consumes:
- The hand-over store of the agent's context session and the contract `coder_done`
- The host's task snapshot with the task's request, task record, wave, task log, the contract the coder's tool was made of and whether the repository keeps a changelog
- The rules for a commit title and its bullets (`commitmsg.ts`)
- The rule by which a text names findings by number (`agents/context-map.ts`)

Provides:
- The check of `coder_done`: each answered finding was given or is named in the task's request, and is named once; a stopped round says what is unfinished; a round that ends the work gives `changes`, `[]` when nothing changed
- With changes, the check also refuses faulty bullets or title, a missing title where the commit has none yet, and a missing changelog entry for a task outside a wave in a repository that keeps one
- An accepted `coder_done` written once into the task log and snapshot, and a run fact per finished turn
- Whether the coder has nothing left but to end its run, so a run that then breaks off counts as ended

State:
- The opened turn and the last-step flags live in the process; accepted hand-overs live in the context session and the task log

Facts:
- A finding the request names is answered as `finding-7` or `7`; a review finding's id of 8 hex characters must stand in the request as a whole word
- A turn that an earlier release opened gives no request, so it accepts only the given finding ids
- The refusal of an unknown finding lists only the given ids, not those the request names
- A coder thread of an older release lacks the tool and reports in prose: `coder_done` is then not expected
- A thread whose `coder_done` takes no `changes` is asked for nothing of the commit
- `open` does nothing while the open turn has the same round and the same output-stop state, and it first logs the previous turn's accepted hand-over
- A hand-over left by a process that died is logged with a run fact written then
- A message steered into a running step means that step's hand-over call does not end the coder's work

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/hand-over.ts`](../agents/hand-over.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](commitmsg.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](task-views.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HAND_OVER_ASK_TYPE`](#interface-HAND_OVER_ASK_TYPE) | constant | ×3 | ×3 | The type of the message that asks a coder for the hand-over its round ended without. | `packages/agent-factory/src/task/coder-hand-over.ts:18` |
| [`createCoderHandOver`](#interface-createCoderHandOver) | function | ×2 | ×2 | The hand-overs of the task in `host`. | `packages/agent-factory/src/task/coder-hand-over.ts:119-208` |
| [`CoderHandOver`](#interface-CoderHandOver) | interface | ×1 | ×2 |  | `packages/agent-factory/src/task/coder-hand-over.ts:86-105` |
| [`checkCoderDone`](#interface-checkCoderDone) | constant | ×1 | ×1 | Each answered finding is one the task was given or its request names, answered once; a round that ends the work gives… | `packages/agent-factory/src/task/coder-hand-over.ts:56-70` |
| [`takeCoderHandOver`](#interface-takeCoderHandOver) | function | ×1 | ×2 | Takes what a coder in its own Pi hands over, which has no tool server. | `packages/agent-factory/src/task/coder-hand-over.ts:73-75` |
| [`CoderDoneGiven`](#interface-CoderDoneGiven) | type | ×0 | ×0 | What a turn that expects `coder_done` gives its check. | `packages/agent-factory/src/task/coder-hand-over.ts:24-33` |
| [`CoderHandOverHost`](#interface-CoderHandOverHost) | type | ×0 | ×0 |  | `packages/agent-factory/src/task/coder-hand-over.ts:77-84` |

<a id="interface-HAND_OVER_ASK_TYPE"></a>

**`HAND_OVER_ASK_TYPE`** · `packages/agent-factory/src/task/coder-hand-over.ts:18` · constant · ×3 files · ×3 uses

```ts
export const HAND_OVER_ASK_TYPE
```

The type of the message that asks a coder for the hand-over its round ended without.

<a id="interface-createCoderHandOver"></a>

**`createCoderHandOver`** · `packages/agent-factory/src/task/coder-hand-over.ts:119-208` · function · ×2 files · ×2 uses

```ts
export function createCoderHandOver(host: CoderHandOverHost): CoderHandOver
```

The hand-overs of the task in `host`.

<a id="interface-CoderHandOver"></a>

**`CoderHandOver`** · `packages/agent-factory/src/task/coder-hand-over.ts:86-105` · interface · ×1 files · ×2 uses

```ts
export interface CoderHandOver
```

<a id="interface-checkCoderDone"></a>

**`checkCoderDone`** · `packages/agent-factory/src/task/coder-hand-over.ts:56-70` · constant · ×1 files · ×1 uses

```ts
export const checkCoderDone
```

Each answered finding is one the task was given or its request names, answered once; a round that ends the work gives its commit's message, a stopped one says what is unfinished.

<a id="interface-takeCoderHandOver"></a>

**`takeCoderHandOver`** · `packages/agent-factory/src/task/coder-hand-over.ts:73-75` · function · ×1 files · ×2 uses

```ts
export function takeCoderHandOver(session: AgentSession, value: unknown): ReturnType<typeof takeHandOver>
```

Takes what a coder in its own Pi hands over, which has no tool server.

<a id="interface-CoderDoneGiven"></a>

**`CoderDoneGiven`** · `packages/agent-factory/src/task/coder-hand-over.ts:24-33` · type · ×0 files · ×0 uses

```ts
export type CoderDoneGiven
```

What a turn that expects `coder_done` gives its check.

<a id="interface-CoderHandOverHost"></a>

**`CoderHandOverHost`** · `packages/agent-factory/src/task/coder-hand-over.ts:77-84` · type · ×0 files · ×0 uses

```ts
export type CoderHandOverHost
```
