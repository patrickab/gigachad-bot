# `packages/agent-factory/src/task/commitmsg.ts`

Defines the rules for the factory's commit messages and changelog entries: limits, checks, prompts and fallback.

Task merges, wave and task declarations and workspace landings all need the same idea of a valid commit message. Messages a model hands over are held to a strict conventional format, with the change's changelog entry as a field of its own; a message the user agreed to is only checked for what a commit can carry. The file is pure: no git, no agent, no I/O.

Consumes:
- The `commit_message` contract of `agents/contracts`: the message's shape, its length limits and what a changelog entry holds, which this file passes on
- memory-store's changelog text cleanup, which decides whether an entry is empty
- The factory's error type, to refuse a bad title or message as `invalid`

Provides:
- The question that asks a coder for the message, outside its conversation or in a turn
- A check of a model's handed-over message that refuses it naming every fault
- A check of user-agreed messages that refuses with the exact reason instead of altering them, but for trailing whitespace, which it drops
- The fallback message of a title alone, and the changelog text of a message

Invariants:
- In a model's or an agreed message: title at most 72 characters; body at most 50 lines and 4096 characters, since it goes to `git commit -m` as one argument
- The changelog entry never becomes part of the commit text

Facts:
- The list of commit types stands in the title pattern (`answers.ts`) and in the contract's description of the title: change both
- A model's body may be empty; else every line must be a `- ` bullet with text, so blank lines are refused
- Without a written entry the commit body serves as the changelog text
- The control-character check covers tabs and carriage returns too, so an agreed message with a tab is refused
- The conventional-title check has no length limit; the checks of a whole message enforce one

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)
- [`packages/agent-factory/src/central-worktree/land.ts`](../central-worktree/land.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](../plan/plan-startable.ts.md)
- [`packages/agent-factory/src/task/coder-hand-over.ts`](coder-hand-over.ts.md)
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
| [`CommitMessage`](#interface-CommitMessage) | unknown | ×7 | ×11 |  | `packages/agent-factory/src/task/commitmsg.ts:21` |
| [`commitMessageFallback`](#interface-commitMessageFallback) | function | ×4 | ×5 | The message of a task whose title is used as it is: a conventional title, or the fallback without an accepted one. | `packages/agent-factory/src/task/commitmsg.ts:36-38` |
| [`requireConventionalTitle`](#interface-requireConventionalTitle) | function | ×4 | ×4 | Refuses a wave or task title that is no conventional commit subject; `what` names it in the refusal. | `packages/agent-factory/src/task/commitmsg.ts:31-33` |
| [`handedOverMessage`](#interface-handedOverMessage) | function | ×3 | ×3 | A handed-over message as it is passed on: its changelog entry normalised like every entry, an empty one dropped. | `packages/agent-factory/src/task/commitmsg.ts:47-50` |
| [`isConventionalTitle`](#interface-isConventionalTitle) | function | ×3 | ×4 |  | `packages/agent-factory/src/task/commitmsg.ts:26-28` |
| [`requireCommitMessage`](#interface-requireCommitMessage) | function | ×3 | ×3 | Refuses a handed-over message that a commit may not carry, naming every fault. | `packages/agent-factory/src/task/commitmsg.ts:73-79` |
| [`CHANGELOG_FORMAT`](#interface-CHANGELOG_FORMAT) | unknown | ×2 | ×3 |  | `packages/agent-factory/src/task/commitmsg.ts:21` |
| [`agreedCommitMessage`](#interface-agreedCommitMessage) | function | ×2 | ×2 | The message a user agreed to: a title of any form, then optionally a blank line and a body of any form. Trailing… | `packages/agent-factory/src/task/commitmsg.ts:85-94` |
| [`changelogText`](#interface-changelogText) | function | ×2 | ×2 | The changelog entry of a change committed with `message`: the one written for it, else its body. | `packages/agent-factory/src/task/commitmsg.ts:53-55` |
| [`commitText`](#interface-commitText) | function | ×2 | ×3 | The message as `git commit -m` takes it. | `packages/agent-factory/src/task/commitmsg.ts:97-99` |
| [`COMMIT_BODY_MAX_CHARS`](#interface-COMMIT_BODY_MAX_CHARS) | unknown | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:21` |
| [`COMMIT_BODY_MAX_LINES`](#interface-COMMIT_BODY_MAX_LINES) | unknown | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:21` |
| [`COMMIT_MESSAGE_PROMPT`](#interface-COMMIT_MESSAGE_PROMPT) | constant | ×1 | ×1 | The same in a turn of the conversation. | `packages/agent-factory/src/task/commitmsg.ts:44` |
| [`COMMIT_MESSAGE_QUESTION`](#interface-COMMIT_MESSAGE_QUESTION) | constant | ×1 | ×1 | What the coder is asked outside its conversation once the last round of a task passed that lands by itself or whose… | `packages/agent-factory/src/task/commitmsg.ts:41` |
| [`COMMIT_TITLE_MAX_CHARS`](#interface-COMMIT_TITLE_MAX_CHARS) | unknown | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:21` |

<a id="interface-CommitMessage"></a>

**`CommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:21` · unknown · ×7 files · ×11 uses

<a id="interface-commitMessageFallback"></a>

**`commitMessageFallback`** · `packages/agent-factory/src/task/commitmsg.ts:36-38` · function · ×4 files · ×5 uses

```ts
export function commitMessageFallback(taskTitle: string): CommitMessage
```

The message of a task whose title is used as it is: a conventional title, or the fallback without an accepted one.

<a id="interface-requireConventionalTitle"></a>

**`requireConventionalTitle`** · `packages/agent-factory/src/task/commitmsg.ts:31-33` · function · ×4 files · ×4 uses

```ts
export function requireConventionalTitle(what: string, title: string): void
```

Refuses a wave or task title that is no conventional commit subject; `what` names it in the refusal.

<a id="interface-handedOverMessage"></a>

**`handedOverMessage`** · `packages/agent-factory/src/task/commitmsg.ts:47-50` · function · ×3 files · ×3 uses

```ts
export function handedOverMessage({ changelog, ...message }: CommitMessage): CommitMessage
```

A handed-over message as it is passed on: its changelog entry normalised like every entry, an empty one dropped.

<a id="interface-isConventionalTitle"></a>

**`isConventionalTitle`** · `packages/agent-factory/src/task/commitmsg.ts:26-28` · function · ×3 files · ×4 uses

```ts
export function isConventionalTitle(title: string): boolean
```

<a id="interface-requireCommitMessage"></a>

**`requireCommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:73-79` · function · ×3 files · ×3 uses

```ts
export function requireCommitMessage({ title, body }: CommitMessage): void
```

Refuses a handed-over message that a commit may not carry, naming every fault.

<a id="interface-CHANGELOG_FORMAT"></a>

**`CHANGELOG_FORMAT`** · `packages/agent-factory/src/task/commitmsg.ts:21` · unknown · ×2 files · ×3 uses

<a id="interface-agreedCommitMessage"></a>

**`agreedCommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:85-94` · function · ×2 files · ×2 uses

```ts
export function agreedCommitMessage(text: string): CommitMessage
```

The message a user agreed to: a title of any form, then optionally a blank line and a body of any form. Trailing
whitespace is dropped, the rest stays as given. Refused as `invalid` when a commit could not carry it as it is.

<a id="interface-changelogText"></a>

**`changelogText`** · `packages/agent-factory/src/task/commitmsg.ts:53-55` · function · ×2 files · ×2 uses

```ts
export function changelogText(message: CommitMessage): string
```

The changelog entry of a change committed with `message`: the one written for it, else its body.

<a id="interface-commitText"></a>

**`commitText`** · `packages/agent-factory/src/task/commitmsg.ts:97-99` · function · ×2 files · ×3 uses

```ts
export function commitText(message: CommitMessage): string
```

The message as `git commit -m` takes it.

<a id="interface-COMMIT_BODY_MAX_CHARS"></a>

**`COMMIT_BODY_MAX_CHARS`** · `packages/agent-factory/src/task/commitmsg.ts:21` · unknown · ×1 files · ×1 uses

<a id="interface-COMMIT_BODY_MAX_LINES"></a>

**`COMMIT_BODY_MAX_LINES`** · `packages/agent-factory/src/task/commitmsg.ts:21` · unknown · ×1 files · ×1 uses

<a id="interface-COMMIT_MESSAGE_PROMPT"></a>

**`COMMIT_MESSAGE_PROMPT`** · `packages/agent-factory/src/task/commitmsg.ts:44` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_MESSAGE_PROMPT
```

The same in a turn of the conversation.

<a id="interface-COMMIT_MESSAGE_QUESTION"></a>

**`COMMIT_MESSAGE_QUESTION`** · `packages/agent-factory/src/task/commitmsg.ts:41` · constant · ×1 files · ×1 uses

```ts
export const COMMIT_MESSAGE_QUESTION
```

What the coder is asked outside its conversation once the last round of a task passed that lands by itself or whose title is no conventional commit title.

<a id="interface-COMMIT_TITLE_MAX_CHARS"></a>

**`COMMIT_TITLE_MAX_CHARS`** · `packages/agent-factory/src/task/commitmsg.ts:21` · unknown · ×1 files · ×1 uses
