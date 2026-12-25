# `packages/agent-factory/src/task/commitmsg.ts`

Defines the rules for the factory's commit messages and changelog entries: format, limits, prompts, parsing, fallback.

Task merges, wave and task declarations and workspace landings all need the same idea of a valid commit message. Messages a model writes are held to a strict conventional format and carry the change's changelog entry below them; a message the user agreed to is only checked for what a commit can carry. The file is pure: no git, no agent, no I/O.

Consumes:
- The title pattern from the published answers module, which clients check titles with too
- memory-store's changelog text cleanup, which decides whether an entry is empty
- The factory's error type, to refuse a bad title or agreed message as `invalid`

Provides:
- The format text given to the coder and the committer agent, matching what the parser accepts
- The one description of what a changelog entry holds, for every agent that writes one
- A parser that answers null for a model's invalid message, so the caller can fall back to the task title
- A check of user-agreed messages that refuses with the exact reason instead of altering them, but for trailing whitespace, which it drops

Invariants:
- The format text asked of models and the parser must describe the same format
- In a model's or an agreed message: title at most 72 characters; body at most 50 lines and 4096 characters, since it goes to `git commit -m` as one argument
- In a model's message the changelog entry is split off at the `## Changelog` line and never becomes part of the commit text

Facts:
- The list of commit types stands twice, in the title pattern in src/answers.ts and in the format text here: change both
- A model's message needs a body of `- ` bullets: a title-only answer is rejected
- An invalid message of a task's coder still yields its changelog entry: the fallback to the task title keeps it; a workspace landing reads its answers with the parser alone and loses the entry
- Without a written entry the commit body serves as the changelog text
- An agreed message is not split at `## Changelog`: such a section would be committed as body
- Only a code fence around the whole answer is dropped, since a changelog entry may hold a fence of its own
- The control-character check covers tabs and carriage returns too, so an agreed message with a tab is refused
- The conventional-title check has no length limit; only the parser and the agreed-message check enforce one

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/central/land.ts`](../central/land.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](../plan/plan-startable.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](commit-writer.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](pipeline.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](thread-task.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](../wave/wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CommitMessage`](#interface-CommitMessage) | interface | ×5 | ×8 |  | `packages/agent-factory/src/task/commitmsg.ts:28-34` |
| [`requireConventionalTitle`](#interface-requireConventionalTitle) | function | ×4 | ×4 | Refuses a wave or task title that is no conventional commit subject; `what` names it in the refusal. | `packages/agent-factory/src/task/commitmsg.ts:41-43` |
| [`commitMessageFallback`](#interface-commitMessageFallback) | function | ×3 | ×4 | The message of a task whose title is used as it is: a conventional title, or the fallback of an invalid answer. | `packages/agent-factory/src/task/commitmsg.ts:46-48` |
| [`isConventionalTitle`](#interface-isConventionalTitle) | function | ×3 | ×4 |  | `packages/agent-factory/src/task/commitmsg.ts:36-38` |
| [`parseCommitMessage`](#interface-parseCommitMessage) | function | ×3 | ×3 | The coder's answer as a commit message, or null when it is not one: a title matching `COMMIT_TITLE_RE` of at most… | `packages/agent-factory/src/task/commitmsg.ts:100-109` |
| [`CHANGELOG_FORMAT`](#interface-CHANGELOG_FORMAT) | constant | ×2 | ×2 | What a changelog entry holds, for every writer of one: the coder, the committer, the wave's orchestrator and a… | `packages/agent-factory/src/task/commitmsg.ts:54-58` |
| [`COMMIT_MESSAGE_FORMAT`](#interface-COMMIT_MESSAGE_FORMAT) | constant | ×2 | ×2 | The message format `parseCommitMessage` reads, as a model is asked for it: the coder and the committer role. | `packages/agent-factory/src/task/commitmsg.ts:61-65` |
| [`COMMIT_MESSAGE_PROMPT`](#interface-COMMIT_MESSAGE_PROMPT) | constant | ×2 | ×2 | What the coder is asked for once the last round of a task passed that lands by itself or whose title is no conventional… | `packages/agent-factory/src/task/commitmsg.ts:68` |
| [`agreedCommitMessage`](#interface-agreedCommitMessage) | function | ×2 | ×2 | The message a user agreed to: a title of any form, then optionally a blank line and a body of any form. Trailing… | `packages/agent-factory/src/task/commitmsg.ts:115-126` |
| [`changelogText`](#interface-changelogText) | function | ×2 | ×2 | The changelog entry of a change committed with `message`: the one written for it, else its body. | `packages/agent-factory/src/task/commitmsg.ts:90-92` |
| [`commitText`](#interface-commitText) | function | ×2 | ×2 | The message as `git commit -m` takes it. | `packages/agent-factory/src/task/commitmsg.ts:129-131` |
| [`COMMIT_BODY_MAX_CHARS`](#interface-COMMIT_BODY_MAX_CHARS) | constant | ×1 | ×1 | The longest commit body taken from any of them: it goes to `git commit -m` as one argument. | `packages/agent-factory/src/task/commitmsg.ts:23` |
| [`COMMIT_BODY_MAX_LINES`](#interface-COMMIT_BODY_MAX_LINES) | constant | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:24` |
| [`COMMIT_TITLE_MAX_CHARS`](#interface-COMMIT_TITLE_MAX_CHARS) | constant | ×1 | ×1 | The longest commit title taken from a coder, the committer or an agreed message. | `packages/agent-factory/src/task/commitmsg.ts:21` |
| [`commitAnswerMessage`](#interface-commitAnswerMessage) | function | ×1 | ×1 | The message of an answer that holds no valid one: `taskTitle`, with the answer's changelog entry when it has one. | `packages/agent-factory/src/task/commitmsg.ts:84-87` |
| [`COMMIT_TITLE_RE`](#interface-COMMIT_TITLE_RE) | constant | ×0 | ×0 | A conventional commit title. | `packages/agent-factory/src/task/commitmsg.ts:19` |

<a id="interface-CommitMessage"></a>

**`CommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:28-34` · interface · ×5 files · ×8 uses

```ts
export interface CommitMessage
```

<a id="interface-requireConventionalTitle"></a>

**`requireConventionalTitle`** · `packages/agent-factory/src/task/commitmsg.ts:41-43` · function · ×4 files · ×4 uses

```ts
export function requireConventionalTitle(what: string, title: string): void
```

Refuses a wave or task title that is no conventional commit subject; `what` names it in the refusal.

<a id="interface-commitMessageFallback"></a>

**`commitMessageFallback`** · `packages/agent-factory/src/task/commitmsg.ts:46-48` · function · ×3 files · ×4 uses

```ts
export function commitMessageFallback(taskTitle: string): CommitMessage
```

The message of a task whose title is used as it is: a conventional title, or the fallback of an invalid answer.

<a id="interface-isConventionalTitle"></a>

**`isConventionalTitle`** · `packages/agent-factory/src/task/commitmsg.ts:36-38` · function · ×3 files · ×4 uses

```ts
export function isConventionalTitle(title: string): boolean
```

<a id="interface-parseCommitMessage"></a>

**`parseCommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:100-109` · function · ×3 files · ×3 uses

```ts
export function parseCommitMessage(answer: string): CommitMessage | null
```

The coder's answer as a commit message, or null when it is not one: a title matching `COMMIT_TITLE_RE` of at most
`COMMIT_TITLE_MAX_CHARS` characters, a blank line, and one or more lines each starting with `- `, at most
`COMMIT_BODY_MAX_LINES` lines and `COMMIT_BODY_MAX_CHARS` characters, no control character but the newline. A
surrounding code fence is dropped, the changelog entry below it split off.

<a id="interface-CHANGELOG_FORMAT"></a>

**`CHANGELOG_FORMAT`** · `packages/agent-factory/src/task/commitmsg.ts:54-58` · constant · ×2 files · ×2 uses

```ts
export const CHANGELOG_FORMAT
```

What a changelog entry holds, for every writer of one: the coder, the committer, the wave's orchestrator and a workspace's agent.

<a id="interface-COMMIT_MESSAGE_FORMAT"></a>

**`COMMIT_MESSAGE_FORMAT`** · `packages/agent-factory/src/task/commitmsg.ts:61-65` · constant · ×2 files · ×2 uses

```ts
export const COMMIT_MESSAGE_FORMAT
```

The message format `parseCommitMessage` reads, as a model is asked for it: the coder and the committer role.

<a id="interface-COMMIT_MESSAGE_PROMPT"></a>

**`COMMIT_MESSAGE_PROMPT`** · `packages/agent-factory/src/task/commitmsg.ts:68` · constant · ×2 files · ×2 uses

```ts
export const COMMIT_MESSAGE_PROMPT
```

What the coder is asked for once the last round of a task passed that lands by itself or whose title is no conventional commit title.

<a id="interface-agreedCommitMessage"></a>

**`agreedCommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:115-126` · function · ×2 files · ×2 uses

```ts
export function agreedCommitMessage(text: string): CommitMessage
```

The message a user agreed to: a title of any form, then optionally a blank line and a body of any form. Trailing
whitespace is dropped, the rest stays as given. Refused as `invalid` when a commit could not carry it as it is.

<a id="interface-changelogText"></a>

**`changelogText`** · `packages/agent-factory/src/task/commitmsg.ts:90-92` · function · ×2 files · ×2 uses

```ts
export function changelogText(message: CommitMessage): string
```

The changelog entry of a change committed with `message`: the one written for it, else its body.

<a id="interface-commitText"></a>

**`commitText`** · `packages/agent-factory/src/task/commitmsg.ts:129-131` · function · ×2 files · ×2 uses

```ts
export function commitText(message: CommitMessage): string
```

The message as `git commit -m` takes it.

<a id="interface-COMMIT_BODY_MAX_CHARS"></a>

**`COMMIT_BODY_MAX_CHARS`** · `packages/agent-factory/src/task/commitmsg.ts:23` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_BODY_MAX_CHARS
```

The longest commit body taken from any of them: it goes to `git commit -m` as one argument.

<a id="interface-COMMIT_BODY_MAX_LINES"></a>

**`COMMIT_BODY_MAX_LINES`** · `packages/agent-factory/src/task/commitmsg.ts:24` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_BODY_MAX_LINES
```

<a id="interface-COMMIT_TITLE_MAX_CHARS"></a>

**`COMMIT_TITLE_MAX_CHARS`** · `packages/agent-factory/src/task/commitmsg.ts:21` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_TITLE_MAX_CHARS
```

The longest commit title taken from a coder, the committer or an agreed message.

<a id="interface-commitAnswerMessage"></a>

**`commitAnswerMessage`** · `packages/agent-factory/src/task/commitmsg.ts:84-87` · function · ×1 files · ×1 uses

```ts
export function commitAnswerMessage(answer: string, taskTitle: string): CommitMessage
```

The message of an answer that holds no valid one: `taskTitle`, with the answer's changelog entry when it has one.

<a id="interface-COMMIT_TITLE_RE"></a>

**`COMMIT_TITLE_RE`** · `packages/agent-factory/src/task/commitmsg.ts:19` · constant · ×0 files · ×0 uses

```ts
export const COMMIT_TITLE_RE
```

A conventional commit title.
