# `packages/agent-factory/src/task/tool-outbox.ts`

Hands a thread coder's notes and questions to the task runner through a file, and checks both.

The tools of a coder thread run in another process than the task runner, but only the runner may write the task's log. The tools append to an outbox file that the runner looks at between steps for a question and drains at each run's end. The checks of a note or question also serve the Pi coder.

Consumes:
- The task's snapshot and record, for the checks
- The offset file format of the task inbox

Provides:
- Each complete outbox line is answered once, oldest first
- Whether a question waits, without draining
- One decision per call: a refusal, a note to record, a handover to another task, or a question to ask
- Why an accepted question could not end the turn: other calls in its message or a queued message

Invariants:
- One append per line, so concurrent writers never tear a line
- Only the coder of a running task may ask

State:
- `<sessionId>.outbox.jsonl` beside the task log, with the drained byte count in its `.read` file

Facts:
- The offset moves before the lines are returned, so a crash right after a drain loses them instead of repeating them
- A note of kind `left` must name a point that appears as `[id]` in the task's request
- A handover is not a note: it needs a wave and a receiving task and is carried out by the host
- The order of the checks decides which refusal the coder reads and is the same for both hosts

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/decision-ask.ts`](../base/decision-ask.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`askTurnRefusal`](#interface-askTurnRefusal) | function | ×2 | ×2 | Why an ask that is otherwise fine could not end the turn; null when it can. `callCount`: the calls of its message. | `packages/agent-factory/src/task/tool-outbox.ts:65-69` |
| [`decideAsk`](#interface-decideAsk) | function | ×2 | ×2 | Checks a coder's ask against its task's state: only a running task's coder asks, a structured ask must be valid. | `packages/agent-factory/src/task/tool-outbox.ts:53-62` |
| [`decideNote`](#interface-decideNote) | function | ×2 | ×2 | Checks a coder's note against its task's state (`snapshot`) and record (`task`, used by a handover only). | `packages/agent-factory/src/task/tool-outbox.ts:36-50` |
| [`appendOutbox`](#interface-appendOutbox) | function | ×1 | ×2 |  | `packages/agent-factory/src/task/tool-outbox.ts:73-76` |
| [`drainOutbox`](#interface-drainOutbox) | function | ×1 | ×1 | The lines appended since the last drain, oldest first; each line is answered once. | `packages/agent-factory/src/task/tool-outbox.ts:95-101` |
| [`hasUndrainedAsk`](#interface-hasUndrainedAsk) | function | ×1 | ×1 | Whether an ask waits for the next drain; drains nothing. | `packages/agent-factory/src/task/tool-outbox.ts:89-92` |
| [`AskOutcome`](#interface-AskOutcome) | type | ×0 | ×0 | What a `factory_ask_supervisor` call amounts to: its refusal, or the question text to ask with its structured ask. | `packages/agent-factory/src/task/tool-outbox.ts:31` |
| [`NoteOutcome`](#interface-NoteOutcome) | type | ×0 | ×0 | What a `factory_note` call amounts to: its refusal, the note to record, or the handover to make. | `packages/agent-factory/src/task/tool-outbox.ts:28` |
| [`OutboxLine`](#interface-OutboxLine) | type | ×0 | ×0 | `question`: the rendered text, as Pi's `factory_ask_supervisor` records it; `ask`: the structured ask, if any. | `packages/agent-factory/src/task/tool-outbox.ts:25` |

<a id="interface-askTurnRefusal"></a>

**`askTurnRefusal`** · `packages/agent-factory/src/task/tool-outbox.ts:65-69` · function · ×2 files · ×2 uses

```ts
export function askTurnRefusal(callCount: number, hasPendingMessages: boolean): string | null
```

Why an ask that is otherwise fine could not end the turn; null when it can. `callCount`: the calls of its message.

<a id="interface-decideAsk"></a>

**`decideAsk`** · `packages/agent-factory/src/task/tool-outbox.ts:53-62` · function · ×2 files · ×2 uses

```ts
export function decideAsk(params: AskParams, snapshot: Snapshot | undefined): AskOutcome
```

Checks a coder's ask against its task's state: only a running task's coder asks, a structured ask must be valid.

<a id="interface-decideNote"></a>

**`decideNote`** · `packages/agent-factory/src/task/tool-outbox.ts:36-50` · function · ×2 files · ×2 uses

```ts
export function decideNote({ kind, text, task: receiver, point }: NoteData, snapshot: Snapshot | undefined, task: Pick<TaskRecord, "id" | "wave"> | undefined): NoteOutcome
```

Checks a coder's note against its task's state (`snapshot`) and record (`task`, used by a handover only).

<a id="interface-appendOutbox"></a>

**`appendOutbox`** · `packages/agent-factory/src/task/tool-outbox.ts:73-76` · function · ×1 files · ×2 uses

```ts
export async function appendOutbox(session: AgentSession, line: OutboxLine): Promise<void>
```

<a id="interface-drainOutbox"></a>

**`drainOutbox`** · `packages/agent-factory/src/task/tool-outbox.ts:95-101` · function · ×1 files · ×1 uses

```ts
export async function drainOutbox(session: AgentSession): Promise<OutboxLine[]>
```

The lines appended since the last drain, oldest first; each line is answered once.

<a id="interface-hasUndrainedAsk"></a>

**`hasUndrainedAsk`** · `packages/agent-factory/src/task/tool-outbox.ts:89-92` · function · ×1 files · ×1 uses

```ts
export async function hasUndrainedAsk(session: AgentSession): Promise<boolean>
```

Whether an ask waits for the next drain; drains nothing.

<a id="interface-AskOutcome"></a>

**`AskOutcome`** · `packages/agent-factory/src/task/tool-outbox.ts:31` · type · ×0 files · ×0 uses

```ts
export type AskOutcome
```

What a `factory_ask_supervisor` call amounts to: its refusal, or the question text to ask with its structured ask.

<a id="interface-NoteOutcome"></a>

**`NoteOutcome`** · `packages/agent-factory/src/task/tool-outbox.ts:28` · type · ×0 files · ×0 uses

```ts
export type NoteOutcome
```

What a `factory_note` call amounts to: its refusal, the note to record, or the handover to make.

<a id="interface-OutboxLine"></a>

**`OutboxLine`** · `packages/agent-factory/src/task/tool-outbox.ts:25` · type · ×0 files · ×0 uses

```ts
export type OutboxLine
```

`question`: the rendered text, as Pi's `factory_ask_supervisor` records it; `ask`: the structured ask, if any.
