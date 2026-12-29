# `packages/agent-factory/src/task/session-inbox.ts`

Reads a task's session log from outside and keeps the file queue of factory commands for its runner.

Other processes need a task's state while its agent runs, and need to give its runner commands without talking to it directly. They read the session file for the state and append lines to the task's inbox, which the runner carries out or forwards.

Consumes:
- Session entries as read by `agents/agent-runs.ts`, in which the factory's entries have type `custom`
- Inbox files with one `{"text": ...}` object per line

Provides:
- The latest task state, the task as its session records it and its target branch without loading the agent
- Reading, taking and withdrawing unsent inbox messages by byte offset
- Complete lines of an offset-tracked file with the byte where each ends, for a thread coder's reading of its inbox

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

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/plan/coder-kind.ts`](../plan/coder-kind.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](../plan/run-kinds.ts.md)
- [`packages/agent-factory/src/task/core-test-kit.ts`](core-test-kit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](launch.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](prepare-branch.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](runner.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](task-steps.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`lastFactoryState`](#interface-lastFactoryState) | function | ×7 | ×9 | The data of the last `factory-state` entry of the session file, `undefined` before the first. | `packages/agent-factory/src/task/session-inbox.ts:31-34` |
| [`readFactoryStates`](#interface-readFactoryStates) | function | ×5 | ×6 | The `factory-state` entries of the session file so far: how many, and the data of the last one. | `packages/agent-factory/src/task/session-inbox.ts:15-18` |
| [`readInboxOffset`](#interface-readInboxOffset) | function | ×2 | ×3 |  | `packages/agent-factory/src/task/session-inbox.ts:41-45` |
| [`recordedTask`](#interface-recordedTask) | function | ×2 | ×3 | The task as its session records it, `undefined` before its `factory-task` entry is written. | `packages/agent-factory/src/task/session-inbox.ts:21-23` |
| [`FileLine`](#interface-FileLine) | interface | ×1 | ×1 | A complete line of a file read by offsets: `end` is the byte after its newline. | `packages/agent-factory/src/task/session-inbox.ts:53-56` |
| [`completeLines`](#interface-completeLines) | function | ×1 | ×1 | The complete lines of the file at `path` after `offset`; a line still being written stays. | `packages/agent-factory/src/task/session-inbox.ts:59-69` |
| [`inboxLineText`](#interface-inboxLineText) | function | ×1 | ×1 | The message of an inbox line; a line that is no `{"text": ...}` is reported and has none. | `packages/agent-factory/src/task/session-inbox.ts:72-82` |
| [`inboxReadPath`](#interface-inboxReadPath) | function | ×1 | ×1 | The sidecar of an inbox that holds how many of its bytes have been sent to Pi (`&lt;inbox>.read`). | `packages/agent-factory/src/task/session-inbox.ts:37-39` |
| [`takeInboxLine`](#interface-takeInboxLine) | function | ×1 | ×1 | The first unsent message of the inbox, marked sent (`&lt;inbox>.read` moved past it), for the next runner's prompt;… | `packages/agent-factory/src/task/session-inbox.ts:88-100` |
| [`taskMainBranch`](#interface-taskMainBranch) | function | ×1 | ×1 | The branch the task merges into (`Task.mainBranch`), `undefined` before its `factory-task` entry is written. | `packages/agent-factory/src/task/session-inbox.ts:26-28` |
| [`withdrawInboxLine`](#interface-withdrawInboxLine) | function | ×1 | ×2 | Takes back the caller's own `line` (as appended, newline included) while it is unsent: blanked in place, so the offsets… | `packages/agent-factory/src/task/session-inbox.ts:106-116` |
| [`writeInboxOffset`](#interface-writeInboxOffset) | function | ×1 | ×1 | Atomic: a reader never sees a torn offset. | `packages/agent-factory/src/task/session-inbox.ts:48-50` |

<a id="interface-lastFactoryState"></a>

**`lastFactoryState`** · `packages/agent-factory/src/task/session-inbox.ts:31-34` · function · ×7 files · ×9 uses

```ts
export async function lastFactoryState(sessionDir: string, sessionId: string): Promise<StateData | undefined>
```

The data of the last `factory-state` entry of the session file, `undefined` before the first.

<a id="interface-readFactoryStates"></a>

**`readFactoryStates`** · `packages/agent-factory/src/task/session-inbox.ts:15-18` · function · ×5 files · ×6 uses

```ts
export async function readFactoryStates(sessionDir: string, sessionId: string): Promise<{ count: number; last: StateData | undefined }>
```

The `factory-state` entries of the session file so far: how many, and the data of the last one.

<a id="interface-readInboxOffset"></a>

**`readInboxOffset`** · `packages/agent-factory/src/task/session-inbox.ts:41-45` · function · ×2 files · ×3 uses

```ts
export async function readInboxOffset(inboxPath: string): Promise<number>
```

<a id="interface-recordedTask"></a>

**`recordedTask`** · `packages/agent-factory/src/task/session-inbox.ts:21-23` · function · ×2 files · ×3 uses

```ts
export async function recordedTask(sessionDir: string, sessionId: string): Promise<Task | undefined>
```

The task as its session records it, `undefined` before its `factory-task` entry is written.

<a id="interface-FileLine"></a>

**`FileLine`** · `packages/agent-factory/src/task/session-inbox.ts:53-56` · interface · ×1 files · ×1 uses

```ts
export interface FileLine
```

A complete line of a file read by offsets: `end` is the byte after its newline.

<a id="interface-completeLines"></a>

**`completeLines`** · `packages/agent-factory/src/task/session-inbox.ts:59-69` · function · ×1 files · ×1 uses

```ts
export async function completeLines(path: string, offset: number): Promise<FileLine[]>
```

The complete lines of the file at `path` after `offset`; a line still being written stays.

<a id="interface-inboxLineText"></a>

**`inboxLineText`** · `packages/agent-factory/src/task/session-inbox.ts:72-82` · function · ×1 files · ×1 uses

```ts
export function inboxLineText(line: string): string | undefined
```

The message of an inbox line; a line that is no `{"text": ...}` is reported and has none.

<a id="interface-inboxReadPath"></a>

**`inboxReadPath`** · `packages/agent-factory/src/task/session-inbox.ts:37-39` · function · ×1 files · ×1 uses

```ts
export function inboxReadPath(inboxPath: string): string
```

The sidecar of an inbox that holds how many of its bytes have been sent to Pi (`<inbox>.read`).

<a id="interface-takeInboxLine"></a>

**`takeInboxLine`** · `packages/agent-factory/src/task/session-inbox.ts:88-100` · function · ×1 files · ×1 uses

```ts
export async function takeInboxLine(inboxPath: string): Promise<string | undefined>
```

The first unsent message of the inbox, marked sent (`<inbox>.read` moved past it), for the next runner's prompt;
undefined when every line was sent. A broken line before it is passed over.

<a id="interface-taskMainBranch"></a>

**`taskMainBranch`** · `packages/agent-factory/src/task/session-inbox.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function taskMainBranch(sessionDir: string, sessionId: string): Promise<string | undefined>
```

The branch the task merges into (`Task.mainBranch`), `undefined` before its `factory-task` entry is written.

<a id="interface-withdrawInboxLine"></a>

**`withdrawInboxLine`** · `packages/agent-factory/src/task/session-inbox.ts:106-116` · function · ×1 files · ×2 uses

```ts
export async function withdrawInboxLine(inboxPath: string, line: string): Promise<void>
```

Takes back the caller's own `line` (as appended, newline included) while it is unsent: blanked in place, so the
offsets of the lines around it hold and every reader passes over it. An earlier sender's unsent line stays.

<a id="interface-writeInboxOffset"></a>

**`writeInboxOffset`** · `packages/agent-factory/src/task/session-inbox.ts:48-50` · function · ×1 files · ×1 uses

```ts
export async function writeInboxOffset(inboxPath: string, offset: number): Promise<void>
```

Atomic: a reader never sees a torn offset.
