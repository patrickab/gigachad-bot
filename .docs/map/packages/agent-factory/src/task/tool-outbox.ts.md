# `packages/agent-factory/src/task/tool-outbox.ts`

A thread coder's tool outbox: what its tools (`pi/agent-tools.ts`, in the tool server's process) hand to the task…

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

- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`decideAsk`](#interface-decideAsk) | function | ×2 | ×2 | Checks a coder's ask against its task's state: only a running task's coder asks, a structured ask must be valid. | `packages/agent-factory/src/task/tool-outbox.ts:50-59` |
| [`decideNote`](#interface-decideNote) | function | ×2 | ×2 | Checks a coder's note against its task's state (`snapshot`) and record (`task`, used by a handover only). | `packages/agent-factory/src/task/tool-outbox.ts:33-47` |
| [`appendOutbox`](#interface-appendOutbox) | function | ×1 | ×2 |  | `packages/agent-factory/src/task/tool-outbox.ts:63-66` |
| [`drainOutbox`](#interface-drainOutbox) | function | ×1 | ×1 | The lines appended since the last drain, oldest first; each line is answered once. | `packages/agent-factory/src/task/tool-outbox.ts:69-78` |
| [`AskOutcome`](#interface-AskOutcome) | type | ×0 | ×0 | What a `factory_ask_supervisor` call amounts to: its refusal, or the question text to ask with its structured ask. | `packages/agent-factory/src/task/tool-outbox.ts:28` |
| [`NoteOutcome`](#interface-NoteOutcome) | type | ×0 | ×0 | What a `factory_note` call amounts to: its refusal, the note to record, or the handover to make. | `packages/agent-factory/src/task/tool-outbox.ts:25` |
| [`OutboxLine`](#interface-OutboxLine) | type | ×0 | ×0 | `question`: the rendered text, as Pi's `factory_ask_supervisor` records it; `ask`: the structured ask, if any. | `packages/agent-factory/src/task/tool-outbox.ts:22` |

<a id="interface-decideAsk"></a>

**`decideAsk`** · `packages/agent-factory/src/task/tool-outbox.ts:50-59` · function · ×2 files · ×2 uses

```ts
export function decideAsk(params: AskParams, snapshot: Snapshot | undefined): AskOutcome
```

Checks a coder's ask against its task's state: only a running task's coder asks, a structured ask must be valid.

<a id="interface-decideNote"></a>

**`decideNote`** · `packages/agent-factory/src/task/tool-outbox.ts:33-47` · function · ×2 files · ×2 uses

```ts
export function decideNote({ kind, text, task: receiver, point }: NoteData, snapshot: Snapshot | undefined, task: Pick<TaskRecord, "id" | "wave"> | undefined): NoteOutcome
```

Checks a coder's note against its task's state (`snapshot`) and record (`task`, used by a handover only).

<a id="interface-appendOutbox"></a>

**`appendOutbox`** · `packages/agent-factory/src/task/tool-outbox.ts:63-66` · function · ×1 files · ×2 uses

```ts
export async function appendOutbox(session: AgentSession, line: OutboxLine): Promise<void>
```

<a id="interface-drainOutbox"></a>

**`drainOutbox`** · `packages/agent-factory/src/task/tool-outbox.ts:69-78` · function · ×1 files · ×1 uses

```ts
export async function drainOutbox(session: AgentSession): Promise<OutboxLine[]>
```

The lines appended since the last drain, oldest first; each line is answered once.

<a id="interface-AskOutcome"></a>

**`AskOutcome`** · `packages/agent-factory/src/task/tool-outbox.ts:28` · type · ×0 files · ×0 uses

```ts
export type AskOutcome
```

What a `factory_ask_supervisor` call amounts to: its refusal, or the question text to ask with its structured ask.

<a id="interface-NoteOutcome"></a>

**`NoteOutcome`** · `packages/agent-factory/src/task/tool-outbox.ts:25` · type · ×0 files · ×0 uses

```ts
export type NoteOutcome
```

What a `factory_note` call amounts to: its refusal, the note to record, or the handover to make.

<a id="interface-OutboxLine"></a>

**`OutboxLine`** · `packages/agent-factory/src/task/tool-outbox.ts:22` · type · ×0 files · ×0 uses

```ts
export type OutboxLine
```

`question`: the rendered text, as Pi's `factory_ask_supervisor` records it; `ask`: the structured ask, if any.
