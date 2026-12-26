# `packages/agent-factory/src/task/session-inbox.ts`

Reads a task's session log from outside and keeps the file queue of messages waiting for its agent.

Other processes need a task's state while its agent runs, and need to send it messages without talking to it directly. They read the session file for the state and append lines to the task's inbox, which the task's runner forwards to the agent.

Consumes:
- Session entries as read by `agents/agent-runs.ts`, in which the factory's entries have type `custom`
- Inbox files with one `{"text": ...}` object per line

Provides:
- The latest task state and the target branch without loading the agent
- Reading, taking and withdrawing unsent inbox messages by byte offset

Invariants:
- The offset in `<inbox>.read` counts bytes and is written atomically
- The offsets of existing inbox lines never change: a withdrawn line is overwritten with spaces, not removed
- Only complete lines, ended by a newline, are read

State:
- `<inbox>.read` beside each inbox holds how many of its bytes were sent

Facts:
- A missing or invalid offset file counts as 0, so every line is unsent again
- Withdrawing takes back only the caller's own last matching line, and does nothing once it was sent
- A broken inbox line is logged and passed over; one with no valid line after it stays unsent when a line is taken for a new runner's prompt, so a later read logs it again
- The tool outbox of thread coders uses the same offset file format

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-values.ts`](../actions/agent-values.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](task-steps.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](tool-outbox.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TASK_SESSION_ENV`](#interface-TASK_SESSION_ENV) | constant | ×5 | ×5 | Set to `1` in the agent values of a runner's agent: it holds a task's session (`actions/factory-call.ts` reads it). | `packages/agent-factory/src/task/session-inbox.ts:15` |
| [`lastFactoryState`](#interface-lastFactoryState) | function | ×5 | ×7 | The data of the last `factory-state` entry of the session file, `undefined` before the first. | `packages/agent-factory/src/task/session-inbox.ts:29-31` |
| [`readFactoryStates`](#interface-readFactoryStates) | function | ×4 | ×6 | The `factory-state` entries of the session file so far: how many, and the data of the last one. | `packages/agent-factory/src/task/session-inbox.ts:18-21` |
| [`readInboxOffset`](#interface-readInboxOffset) | function | ×3 | ×4 |  | `packages/agent-factory/src/task/session-inbox.ts:38-42` |
| [`writeInboxOffset`](#interface-writeInboxOffset) | function | ×2 | ×2 | Atomic: a reader never sees a torn offset. | `packages/agent-factory/src/task/session-inbox.ts:45-47` |
| [`inboxReadPath`](#interface-inboxReadPath) | function | ×1 | ×1 | The sidecar of an inbox that holds how many of its bytes have been sent to Pi (`&lt;inbox>.read`). | `packages/agent-factory/src/task/session-inbox.ts:34-36` |
| [`takeInboxLine`](#interface-takeInboxLine) | function | ×1 | ×1 | The first unsent message of the inbox, marked sent (`&lt;inbox>.read` moved past it), for the next runner's prompt;… | `packages/agent-factory/src/task/session-inbox.ts:80-92` |
| [`taskMainBranch`](#interface-taskMainBranch) | function | ×1 | ×1 | The branch the task merges into (`Task.mainBranch`), `undefined` before its `factory-task` entry is written. | `packages/agent-factory/src/task/session-inbox.ts:24-26` |
| [`unreadInboxLines`](#interface-unreadInboxLines) | function | ×1 | ×1 | The complete lines of the inbox after `offset` (a line still being written stays), and the offset after them. | `packages/agent-factory/src/task/session-inbox.ts:50-61` |
| [`withdrawInboxLine`](#interface-withdrawInboxLine) | function | ×1 | ×1 | Takes back the caller's own `line` (as appended, newline included) while it is unsent: blanked in place, so the offsets… | `packages/agent-factory/src/task/session-inbox.ts:98-108` |

<a id="interface-TASK_SESSION_ENV"></a>

**`TASK_SESSION_ENV`** · `packages/agent-factory/src/task/session-inbox.ts:15` · constant · ×5 files · ×5 uses

```ts
export const TASK_SESSION_ENV
```

Set to `1` in the agent values of a runner's agent: it holds a task's session (`actions/factory-call.ts` reads it).

<a id="interface-lastFactoryState"></a>

**`lastFactoryState`** · `packages/agent-factory/src/task/session-inbox.ts:29-31` · function · ×5 files · ×7 uses

```ts
export async function lastFactoryState(sessionDir: string, sessionId: string): Promise<StateData | undefined>
```

The data of the last `factory-state` entry of the session file, `undefined` before the first.

<a id="interface-readFactoryStates"></a>

**`readFactoryStates`** · `packages/agent-factory/src/task/session-inbox.ts:18-21` · function · ×4 files · ×6 uses

```ts
export async function readFactoryStates(sessionDir: string, sessionId: string): Promise<{ count: number; last: StateData | undefined }>
```

The `factory-state` entries of the session file so far: how many, and the data of the last one.

<a id="interface-readInboxOffset"></a>

**`readInboxOffset`** · `packages/agent-factory/src/task/session-inbox.ts:38-42` · function · ×3 files · ×4 uses

```ts
export async function readInboxOffset(inboxPath: string): Promise<number>
```

<a id="interface-writeInboxOffset"></a>

**`writeInboxOffset`** · `packages/agent-factory/src/task/session-inbox.ts:45-47` · function · ×2 files · ×2 uses

```ts
export async function writeInboxOffset(inboxPath: string, offset: number): Promise<void>
```

Atomic: a reader never sees a torn offset.

<a id="interface-inboxReadPath"></a>

**`inboxReadPath`** · `packages/agent-factory/src/task/session-inbox.ts:34-36` · function · ×1 files · ×1 uses

```ts
export function inboxReadPath(inboxPath: string): string
```

The sidecar of an inbox that holds how many of its bytes have been sent to Pi (`<inbox>.read`).

<a id="interface-takeInboxLine"></a>

**`takeInboxLine`** · `packages/agent-factory/src/task/session-inbox.ts:80-92` · function · ×1 files · ×1 uses

```ts
export async function takeInboxLine(inboxPath: string): Promise<string | undefined>
```

The first unsent message of the inbox, marked sent (`<inbox>.read` moved past it), for the next runner's prompt;
undefined when every line was sent. A broken line before it is passed over.

<a id="interface-taskMainBranch"></a>

**`taskMainBranch`** · `packages/agent-factory/src/task/session-inbox.ts:24-26` · function · ×1 files · ×1 uses

```ts
export async function taskMainBranch(sessionDir: string, sessionId: string): Promise<string | undefined>
```

The branch the task merges into (`Task.mainBranch`), `undefined` before its `factory-task` entry is written.

<a id="interface-unreadInboxLines"></a>

**`unreadInboxLines`** · `packages/agent-factory/src/task/session-inbox.ts:50-61` · function · ×1 files · ×1 uses

```ts
export async function unreadInboxLines(inboxPath: string, offset: number): Promise<{ texts: string[]; next: number }>
```

The complete lines of the inbox after `offset` (a line still being written stays), and the offset after them.

<a id="interface-withdrawInboxLine"></a>

**`withdrawInboxLine`** · `packages/agent-factory/src/task/session-inbox.ts:98-108` · function · ×1 files · ×1 uses

```ts
export async function withdrawInboxLine(inboxPath: string, line: string): Promise<void>
```

Takes back the caller's own `line` (as appended, newline included) while it is unsent: blanked in place, so the
offsets of the lines around it hold and every reader passes over it. An earlier sender's unsent line stays.
