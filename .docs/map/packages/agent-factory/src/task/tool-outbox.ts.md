# `packages/agent-factory/src/task/tool-outbox.ts`

Posts what older releases wrote for or by a coder into the message pools, and checks old ask and note calls.

Coder threads from before the message pools hand questions and notes to the task runner through an outbox file, and older releases put messages for a coder into the runner's inbox. The runner posts both into the coder's pool here, so that one path handles them.

Consumes:
- The task's snapshot and record, for the checks
- The offset file format of the task inbox
- The coder's addresses, which the host hands in because the wave area lies above this one, and the client of the message pools

Provides:
- Each complete outbox line is answered once, oldest first, unless taking it failed: then it comes again
- Whether an old question waits, without draining
- One decision per call: a refusal, a note, or a question to ask
- Why an accepted question could not end the turn: other calls in its message or a queued message
- A repeated takeover of an outbox or inbox line stores no message twice: ids are derived from the task and the line's byte offset
- The post of an old note to the coder's partner, and the one home of the lines by which older releases name a sender, with their reader

Invariants:
- One append per line, so concurrent writers never tear a line
- Only the coder of a running task may ask

State:
- `<sessionId>.outbox.jsonl` beside the task log, with the drained byte count in its `.read` file

Facts:
- The offset moves past a line only once it was posted or recorded, so a crash repeats that line; a `left` note can reach its recorder twice
- An older message answers the question its task waits on; when the pools do not know that question, it stays a plain message, so that it answers no other one
- A runner's argument with a sender line has no offset, so its post is not protected against repetition
- A note of kind `left` must name a point that appears as `[id]` in the task's request
- A handover needs a wave and a receiving task; the tool posts it to the coder's partner itself, as the task's runner may be of a release that reads none from the outbox
- The order of the checks decides which refusal the coder reads

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/decision-ask.ts`](../base/decision-ask.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/task/coder-inbox.ts`](coder-inbox.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/wave/older-coders.ts`](../wave/older-coders.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](../wave/wave-task-start.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OlderMessage`](#interface-OlderMessage) | interface | ×3 | ×5 | A message to a coder in the form of older releases. | `packages/agent-factory/src/task/tool-outbox.ts:148-153` |
| [`olderMessage`](#interface-olderMessage) | function | ×3 | ×4 | The message in `text` when it opens with a sender line, else null: the factory's own words. | `packages/agent-factory/src/task/tool-outbox.ts:156-161` |
| [`CoderAddresses`](#interface-CoderAddresses) | interface | ×1 | ×3 | Where a coder writes: what `coderSeat` of the wave area, which lies above this one, answers its host. | `packages/agent-factory/src/task/tool-outbox.ts:111-115` |
| [`SENDER_LINES`](#interface-SENDER_LINES) | constant | ×1 | ×1 | The lines by which older releases name a message's sender, above its text. | `packages/agent-factory/src/task/tool-outbox.ts:145` |
| [`appendOutbox`](#interface-appendOutbox) | function | ×1 | ×2 |  | `packages/agent-factory/src/task/tool-outbox.ts:80-83` |
| [`askTurnRefusal`](#interface-askTurnRefusal) | function | ×1 | ×1 | Why an ask that is otherwise fine could not end the turn; null when it can. `callCount`: the calls of its message. | `packages/agent-factory/src/task/tool-outbox.ts:72-76` |
| [`decideAsk`](#interface-decideAsk) | function | ×1 | ×1 | Checks a coder's ask against its task's state: only a running task's coder asks, a structured ask must be valid. | `packages/agent-factory/src/task/tool-outbox.ts:60-69` |
| [`decideNote`](#interface-decideNote) | function | ×1 | ×1 | Checks a coder's note against its task's state (`snapshot`) and record (`task`, used by a handover only). | `packages/agent-factory/src/task/tool-outbox.ts:43-57` |
| [`hasUndrainedAsk`](#interface-hasUndrainedAsk) | function | ×1 | ×1 | Whether an ask waits for the next drain; drains nothing. | `packages/agent-factory/src/task/tool-outbox.ts:88-91` |
| [`postNote`](#interface-postNote) | function | ×1 | ×1 | Posts a note of the old tool to the coder's partner; a `left` note is the task's own. | `packages/agent-factory/src/task/tool-outbox.ts:138-142` |
| [`takeOverMessage`](#interface-takeOverMessage) | function | ×1 | ×1 | Says `message` in the coder's pool; it answers the question the task waits on. | `packages/agent-factory/src/task/tool-outbox.ts:164-181` |
| [`takeOverOutbox`](#interface-takeOverOutbox) | function | ×1 | ×1 | Posts the old tools' ask and notes to the coder's partner; a `left` note goes to `recordLeft`, which may get it twice. | `packages/agent-factory/src/task/tool-outbox.ts:124-135` |
| [`AskOutcome`](#interface-AskOutcome) | type | ×0 | ×0 | What a `factory_ask_supervisor` call amounts to: its refusal, or the question text to ask with its structured ask. | `packages/agent-factory/src/task/tool-outbox.ts:38` |
| [`NoteOutcome`](#interface-NoteOutcome) | type | ×0 | ×0 | What a `factory_note` call amounts to: its refusal or the note. | `packages/agent-factory/src/task/tool-outbox.ts:35` |
| [`OutboxLine`](#interface-OutboxLine) | type | ×0 | ×0 | `question`: the rendered text; `ask`: the structured ask, if any. | `packages/agent-factory/src/task/tool-outbox.ts:32` |
| [`drainOutbox`](#interface-drainOutbox) | function | ×0 | ×0 | The lines appended since the last drain, oldest first; each line is answered once. `take` gets each with its offset… | `packages/agent-factory/src/task/tool-outbox.ts:97-108` |

<a id="interface-OlderMessage"></a>

**`OlderMessage`** · `packages/agent-factory/src/task/tool-outbox.ts:148-153` · interface · ×3 files · ×5 uses

```ts
export interface OlderMessage
```

A message to a coder in the form of older releases.

<a id="interface-olderMessage"></a>

**`olderMessage`** · `packages/agent-factory/src/task/tool-outbox.ts:156-161` · function · ×3 files · ×4 uses

```ts
export function olderMessage(text: string): Omit<OlderMessage, "offset"> | null
```

The message in `text` when it opens with a sender line, else null: the factory's own words.

<a id="interface-CoderAddresses"></a>

**`CoderAddresses`** · `packages/agent-factory/src/task/tool-outbox.ts:111-115` · interface · ×1 files · ×3 uses

```ts
export interface CoderAddresses
```

Where a coder writes: what `coderSeat` of the wave area, which lies above this one, answers its host.

<a id="interface-SENDER_LINES"></a>

**`SENDER_LINES`** · `packages/agent-factory/src/task/tool-outbox.ts:145` · constant · ×1 files · ×1 uses

```ts
export const SENDER_LINES
```

The lines by which older releases name a message's sender, above its text.

<a id="interface-appendOutbox"></a>

**`appendOutbox`** · `packages/agent-factory/src/task/tool-outbox.ts:80-83` · function · ×1 files · ×2 uses

```ts
export async function appendOutbox(session: AgentSession, line: OutboxLine): Promise<void>
```

<a id="interface-askTurnRefusal"></a>

**`askTurnRefusal`** · `packages/agent-factory/src/task/tool-outbox.ts:72-76` · function · ×1 files · ×1 uses

```ts
export function askTurnRefusal(callCount: number, hasPendingMessages: boolean): string | null
```

Why an ask that is otherwise fine could not end the turn; null when it can. `callCount`: the calls of its message.

<a id="interface-decideAsk"></a>

**`decideAsk`** · `packages/agent-factory/src/task/tool-outbox.ts:60-69` · function · ×1 files · ×1 uses

```ts
export function decideAsk(params: AskParams, snapshot: Snapshot | undefined): AskOutcome
```

Checks a coder's ask against its task's state: only a running task's coder asks, a structured ask must be valid.

<a id="interface-decideNote"></a>

**`decideNote`** · `packages/agent-factory/src/task/tool-outbox.ts:43-57` · function · ×1 files · ×1 uses

```ts
export function decideNote({ kind, text, task: receiver, point }: NoteData, snapshot: Snapshot | undefined, task: Pick<TaskRecord, "wave"> | undefined): NoteOutcome
```

Checks a coder's note against its task's state (`snapshot`) and record (`task`, used by a handover only).

<a id="interface-hasUndrainedAsk"></a>

**`hasUndrainedAsk`** · `packages/agent-factory/src/task/tool-outbox.ts:88-91` · function · ×1 files · ×1 uses

```ts
export async function hasUndrainedAsk(session: AgentSession): Promise<boolean>
```

Whether an ask waits for the next drain; drains nothing.

<a id="interface-postNote"></a>

**`postNote`** · `packages/agent-factory/src/task/tool-outbox.ts:138-142` · function · ×1 files · ×1 uses

```ts
export async function postNote({ kind, text, task: receiver }: NoteData, { pool, post, partner }: CoderAddresses, id?: MessageId): Promise<void>
```

Posts a note of the old tool to the coder's partner; a `left` note is the task's own.

<a id="interface-takeOverMessage"></a>

**`takeOverMessage`** · `packages/agent-factory/src/task/tool-outbox.ts:164-181` · function · ×1 files · ×1 uses

```ts
export async function takeOverMessage(message: OlderMessage, taskId: string, seat: CoderAddresses, snapshot: Pick<Snapshot, "state" | "questionMessage"> | undefined): Promise<void>
```

Says `message` in the coder's pool; it answers the question the task waits on.

<a id="interface-takeOverOutbox"></a>

**`takeOverOutbox`** · `packages/agent-factory/src/task/tool-outbox.ts:124-135` · function · ×1 files · ×1 uses

```ts
export async function takeOverOutbox(session: AgentSession, taskId: string, seat: CoderAddresses, recordLeft: (note: NoteData) => void): Promise<void>
```

Posts the old tools' ask and notes to the coder's partner; a `left` note goes to `recordLeft`, which may get it twice.

<a id="interface-AskOutcome"></a>

**`AskOutcome`** · `packages/agent-factory/src/task/tool-outbox.ts:38` · type · ×0 files · ×0 uses

```ts
export type AskOutcome
```

What a `factory_ask_supervisor` call amounts to: its refusal, or the question text to ask with its structured ask.

<a id="interface-NoteOutcome"></a>

**`NoteOutcome`** · `packages/agent-factory/src/task/tool-outbox.ts:35` · type · ×0 files · ×0 uses

```ts
export type NoteOutcome
```

What a `factory_note` call amounts to: its refusal or the note.

<a id="interface-OutboxLine"></a>

**`OutboxLine`** · `packages/agent-factory/src/task/tool-outbox.ts:32` · type · ×0 files · ×0 uses

```ts
export type OutboxLine
```

`question`: the rendered text; `ask`: the structured ask, if any.

<a id="interface-drainOutbox"></a>

**`drainOutbox`** · `packages/agent-factory/src/task/tool-outbox.ts:97-108` · function · ×0 files · ×0 uses

```ts
export async function drainOutbox(session: AgentSession, take: (line: OutboxLine, offset: number) => Promise<void> = async () => {}): Promise<OutboxLine[]>
```

The lines appended since the last drain, oldest first; each line is answered once. `take` gets each with its offset
before the drain moves past it: a line it fails on comes again.
