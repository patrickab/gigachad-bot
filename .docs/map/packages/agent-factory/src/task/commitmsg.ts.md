# `packages/agent-factory/src/task/commitmsg.ts`

The commit message of a task's merge commit, without Pi, git or I/O.

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](commit-writer.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](../wave/wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CommitMessage`](#interface-CommitMessage) | interface | ×4 | ×5 |  | `packages/agent-factory/src/task/commitmsg.ts:25-29` |
| [`commitMessageFallback`](#interface-commitMessageFallback) | function | ×4 | ×5 | The message of a task whose title is used as it is: a conventional title, or the fallback of an invalid answer. | `packages/agent-factory/src/task/commitmsg.ts:41-43` |
| [`requireConventionalTitle`](#interface-requireConventionalTitle) | function | ×4 | ×4 | Refuses a wave or task title that is no conventional commit subject; `what` names it in the refusal. | `packages/agent-factory/src/task/commitmsg.ts:36-38` |
| [`parseCommitMessage`](#interface-parseCommitMessage) | function | ×3 | ×3 | The coder's answer as a commit message, or null when it is not one: a title matching `COMMIT_TITLE_RE` of at most… | `packages/agent-factory/src/task/commitmsg.ts:60-71` |
| [`agreedCommitMessage`](#interface-agreedCommitMessage) | function | ×2 | ×2 | The message a user agreed to: a title of any form, then optionally a blank line and a body of any form. Trailing… | `packages/agent-factory/src/task/commitmsg.ts:77-88` |
| [`commitText`](#interface-commitText) | function | ×2 | ×2 | The message as `git commit -m` takes it. | `packages/agent-factory/src/task/commitmsg.ts:91-93` |
| [`isConventionalTitle`](#interface-isConventionalTitle) | function | ×2 | ×3 |  | `packages/agent-factory/src/task/commitmsg.ts:31-33` |
| [`COMMIT_BODY_MAX_CHARS`](#interface-COMMIT_BODY_MAX_CHARS) | constant | ×1 | ×1 | The longest commit body taken from any of them: it goes to `git commit -m` as one argument. | `packages/agent-factory/src/task/commitmsg.ts:20` |
| [`COMMIT_BODY_MAX_LINES`](#interface-COMMIT_BODY_MAX_LINES) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:21` |
| [`COMMIT_MESSAGE_FORMAT`](#interface-COMMIT_MESSAGE_FORMAT) | constant | ×1 | ×1 | The message format `parseCommitMessage` reads, as a model is asked for it: the coder and the committer role. | `packages/agent-factory/src/task/commitmsg.ts:46-49` |
| [`COMMIT_MESSAGE_PROMPT`](#interface-COMMIT_MESSAGE_PROMPT) | constant | ×1 | ×1 | What the coder is asked for once the last round passed, when the task title is not a conventional commit title. | `packages/agent-factory/src/task/commitmsg.ts:52` |
| [`COMMIT_TITLE_MAX_CHARS`](#interface-COMMIT_TITLE_MAX_CHARS) | constant | ×1 | ×1 | The longest commit title taken from a coder, the committer or an agreed message. | `packages/agent-factory/src/task/commitmsg.ts:18` |
| [`COMMIT_TITLE_RE`](#interface-COMMIT_TITLE_RE) | constant | ×0 | ×0 | A conventional commit title. | `packages/agent-factory/src/task/commitmsg.ts:16` |

<a id="interface-CommitMessage"></a>

**`CommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:25-29` · interface · ×4 files · ×5 uses

```ts
export interface CommitMessage
```

<a id="interface-commitMessageFallback"></a>

**`commitMessageFallback`** · `packages/agent-factory/src/task/commitmsg.ts:41-43` · function · ×4 files · ×5 uses

```ts
export function commitMessageFallback(taskTitle: string): CommitMessage
```

The message of a task whose title is used as it is: a conventional title, or the fallback of an invalid answer.

<a id="interface-requireConventionalTitle"></a>

**`requireConventionalTitle`** · `packages/agent-factory/src/task/commitmsg.ts:36-38` · function · ×4 files · ×4 uses

```ts
export function requireConventionalTitle(what: string, title: string): void
```

Refuses a wave or task title that is no conventional commit subject; `what` names it in the refusal.

<a id="interface-parseCommitMessage"></a>

**`parseCommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:60-71` · function · ×3 files · ×3 uses

```ts
export function parseCommitMessage(answer: string): CommitMessage | null
```

The coder's answer as a commit message, or null when it is not one: a title matching `COMMIT_TITLE_RE` of at most
`COMMIT_TITLE_MAX_CHARS` characters, a blank line, and one or more lines each starting with `- `, at most
`COMMIT_BODY_MAX_LINES` lines and `COMMIT_BODY_MAX_CHARS` characters, no control character but the newline. A
surrounding code fence is dropped.

<a id="interface-agreedCommitMessage"></a>

**`agreedCommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:77-88` · function · ×2 files · ×2 uses

```ts
export function agreedCommitMessage(text: string): CommitMessage
```

The message a user agreed to: a title of any form, then optionally a blank line and a body of any form. Trailing
whitespace is dropped, the rest stays as given. Refused as `invalid` when a commit could not carry it as it is.

<a id="interface-commitText"></a>

**`commitText`** · `packages/agent-factory/src/task/commitmsg.ts:91-93` · function · ×2 files · ×2 uses

```ts
export function commitText(message: CommitMessage): string
```

The message as `git commit -m` takes it.

<a id="interface-isConventionalTitle"></a>

**`isConventionalTitle`** · `packages/agent-factory/src/task/commitmsg.ts:31-33` · function · ×2 files · ×3 uses

```ts
export function isConventionalTitle(title: string): boolean
```

<a id="interface-COMMIT_BODY_MAX_CHARS"></a>

**`COMMIT_BODY_MAX_CHARS`** · `packages/agent-factory/src/task/commitmsg.ts:20` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_BODY_MAX_CHARS
```

The longest commit body taken from any of them: it goes to `git commit -m` as one argument.

<a id="interface-COMMIT_BODY_MAX_LINES"></a>

**`COMMIT_BODY_MAX_LINES`** · `packages/agent-factory/src/task/commitmsg.ts:21` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_BODY_MAX_LINES
```

<a id="interface-COMMIT_MESSAGE_FORMAT"></a>

**`COMMIT_MESSAGE_FORMAT`** · `packages/agent-factory/src/task/commitmsg.ts:46-49` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_MESSAGE_FORMAT
```

The message format `parseCommitMessage` reads, as a model is asked for it: the coder and the committer role.

<a id="interface-COMMIT_MESSAGE_PROMPT"></a>

**`COMMIT_MESSAGE_PROMPT`** · `packages/agent-factory/src/task/commitmsg.ts:52` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_MESSAGE_PROMPT
```

What the coder is asked for once the last round passed, when the task title is not a conventional commit title.

<a id="interface-COMMIT_TITLE_MAX_CHARS"></a>

**`COMMIT_TITLE_MAX_CHARS`** · `packages/agent-factory/src/task/commitmsg.ts:18` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_TITLE_MAX_CHARS
```

The longest commit title taken from a coder, the committer or an agreed message.

<a id="interface-COMMIT_TITLE_RE"></a>

**`COMMIT_TITLE_RE`** · `packages/agent-factory/src/task/commitmsg.ts:16` · constant · ×0 files · ×0 uses

```ts
export const COMMIT_TITLE_RE
```

A conventional commit title.
