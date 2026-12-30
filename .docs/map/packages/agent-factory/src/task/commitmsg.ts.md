# `packages/agent-factory/src/task/commitmsg.ts`

Builds the commit messages of tasks, goals, plans and workspaces and refuses what a commit may not carry

Hand-overs of coders, orchestrators and architects, wave and task declarations and workspace landings all need the same idea of a valid commit message. What an agent hands over for a task, goal or plan must have a conventional title and name no factory ID; a workspace's message may have a title of any form but no factory ID either. The file is pure: no git, no agent, no I/O.

Consumes:
- The message shapes, length limits and changelog format of `agents/contracts`
- memory-store's changelog text cleanup, which normalises an entry and decides whether it is empty
- The checks of a commit title, of factory IDs and of title length in `answers.ts`, shared with the clients' forms
- The factory's error type, to refuse a bad title or message as `invalid`

Provides:
- Fault lists for a coder's commit title and change bullets, which the `coder_done` check reports
- A task's message composed from its title and one `- ` line per change; this step refuses nothing
- The check of a goal's or plan's message: a commit title and a body of sentences without bullet lines
- A check of a workspace's message that refuses with the reason instead of altering it, but for trailing whitespace, which it drops
- The check of a declared wave or task title: the conventional form alone
- The fallback message of a title alone, and the changelog text of a message

Invariants:
- The checks of a whole message hold the title to 72 characters and the body to 50 lines and 4096 characters, since it goes to `git commit -m` as one argument
- The changelog entry never becomes part of the commit text

Facts:
- Composing a task's message and the title-only fallback check nothing, so their title is as long as the text given
- The conventional-form check of a declared title looks at neither length nor factory IDs
- The list of commit types stands in the title pattern (`answers.ts`) and in the contract's title rule: change both
- Without a written entry the commit body serves as the changelog text
- The control-character check covers tabs and carriage returns too, so a workspace message with a tab is refused

## Directory

- [`packages/agent-factory/src/task/`](../task.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/central-worktree/land.ts`](../central-worktree/land.ts.md)
- [`packages/agent-factory/src/plan/architecture-result.ts`](../plan/architecture-result.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](../plan/plan-startable.ts.md)
- [`packages/agent-factory/src/task/coder-hand-over.ts`](coder-hand-over.ts.md)
- [`packages/agent-factory/src/task/landing-commit.ts`](landing-commit.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](ops.ts.md)
- [`packages/agent-factory/src/task/state.ts`](state.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](../wave/wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CommitMessage`](#interface-CommitMessage) | unknown | ×7 | ×16 |  | `packages/agent-factory/src/task/commitmsg.ts:19` |
| [`commitText`](#interface-commitText) | function | ×4 | ×6 | The message as `git commit -m` takes it. | `packages/agent-factory/src/task/commitmsg.ts:130-132` |
| [`requireCommitTitle`](#interface-requireCommitTitle) | function | ×4 | ×4 | Throws `invalid`; `what` names the field. | `packages/agent-factory/src/task/commitmsg.ts:44-46` |
| [`requireLandingCommit`](#interface-requireLandingCommit) | function | ×3 | ×3 | Throws `invalid` for a goal's or plan's message a commit may not carry; `where` names the field, e.g. `commit`. | `packages/agent-factory/src/task/commitmsg.ts:70-75` |
| [`CHANGELOG_FORMAT`](#interface-CHANGELOG_FORMAT) | unknown | ×2 | ×3 |  | `packages/agent-factory/src/task/commitmsg.ts:19` |
| [`agreedCommitMessage`](#interface-agreedCommitMessage) | function | ×2 | ×3 | The message of a workspace's landing: a title of any form, then optionally a blank line and a body of any form.… | `packages/agent-factory/src/task/commitmsg.ts:118-127` |
| [`changelogText`](#interface-changelogText) | function | ×2 | ×2 | The changelog entry of a change committed with `message`: the one written for it, else its body. | `packages/agent-factory/src/task/commitmsg.ts:89-91` |
| [`COMMIT_BODY_MAX_CHARS`](#interface-COMMIT_BODY_MAX_CHARS) | unknown | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:19` |
| [`COMMIT_BODY_MAX_LINES`](#interface-COMMIT_BODY_MAX_LINES) | unknown | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:19` |
| [`COMMIT_TITLE_MAX_CHARS`](#interface-COMMIT_TITLE_MAX_CHARS) | unknown | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:19` |
| [`LandingCommit`](#interface-LandingCommit) | unknown | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:19` |
| [`changesFaults`](#interface-changesFaults) | function | ×1 | ×1 | Every fault of the bullets a coder gives, [] for none, naming the faulty one. | `packages/agent-factory/src/task/commitmsg.ts:59-62` |
| [`commitMessageFallback`](#interface-commitMessageFallback) | function | ×1 | ×1 | The message of a task whose title is used as it is: a conventional title, or the fallback without an accepted one. | `packages/agent-factory/src/task/commitmsg.ts:78-80` |
| [`commitTitleFaults`](../answers.ts.md#interface-commitTitleFaults) | re-export | ×1 | ×1 | from packages/agent-factory/src/answers.ts | `packages/agent-factory/src/task/commitmsg.ts:18` |
| [`handedOverMessage`](#interface-handedOverMessage) | function | ×1 | ×1 | A handed-over message as it is passed on: its changelog entry normalised like every entry, an empty one dropped. | `packages/agent-factory/src/task/commitmsg.ts:83-86` |
| [`isCommitTitle`](#interface-isCommitTitle) | function | ×1 | ×2 |  | `packages/agent-factory/src/task/commitmsg.ts:39-41` |
| [`isConventionalTitle`](#interface-isConventionalTitle) | function | ×1 | ×1 |  | `packages/agent-factory/src/task/commitmsg.ts:24-26` |
| [`requireConventionalTitle`](#interface-requireConventionalTitle) | function | ×1 | ×1 | Refuses a wave or task title that is no conventional commit subject; `what` names it in the refusal. | `packages/agent-factory/src/task/commitmsg.ts:29-31` |
| [`storedCommitMessage`](#interface-storedCommitMessage) | function | ×1 | ×1 | A task's message: its title and one `- ` line per change. Refuses nothing: a hand-over is checked when it is accepted. | `packages/agent-factory/src/task/commitmsg.ts:65-67` |

<a id="interface-CommitMessage"></a>

**`CommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:19` · unknown · ×7 files · ×16 uses

<a id="interface-commitText"></a>

**`commitText`** · `packages/agent-factory/src/task/commitmsg.ts:130-132` · function · ×4 files · ×6 uses

```ts
export function commitText(message: CommitMessage): string
```

The message as `git commit -m` takes it.

<a id="interface-requireCommitTitle"></a>

**`requireCommitTitle`** · `packages/agent-factory/src/task/commitmsg.ts:44-46` · function · ×4 files · ×4 uses

```ts
export function requireCommitTitle(what: string, title: string): void
```

Throws `invalid`; `what` names the field.

<a id="interface-requireLandingCommit"></a>

**`requireLandingCommit`** · `packages/agent-factory/src/task/commitmsg.ts:70-75` · function · ×3 files · ×3 uses

```ts
export function requireLandingCommit(where: string, { title, body }: LandingCommit): void
```

Throws `invalid` for a goal's or plan's message a commit may not carry; `where` names the field, e.g. `commit`.

<a id="interface-CHANGELOG_FORMAT"></a>

**`CHANGELOG_FORMAT`** · `packages/agent-factory/src/task/commitmsg.ts:19` · unknown · ×2 files · ×3 uses

<a id="interface-agreedCommitMessage"></a>

**`agreedCommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:118-127` · function · ×2 files · ×3 uses

```ts
export function agreedCommitMessage(text: string): CommitMessage
```

The message of a workspace's landing: a title of any form, then optionally a blank line and a body of any form. Trailing
whitespace is dropped, the rest stays as given. Refused as `invalid` when a commit could not carry it as it is.

<a id="interface-changelogText"></a>

**`changelogText`** · `packages/agent-factory/src/task/commitmsg.ts:89-91` · function · ×2 files · ×2 uses

```ts
export function changelogText(message: CommitMessage): string
```

The changelog entry of a change committed with `message`: the one written for it, else its body.

<a id="interface-COMMIT_BODY_MAX_CHARS"></a>

**`COMMIT_BODY_MAX_CHARS`** · `packages/agent-factory/src/task/commitmsg.ts:19` · unknown · ×1 files · ×1 uses

<a id="interface-COMMIT_BODY_MAX_LINES"></a>

**`COMMIT_BODY_MAX_LINES`** · `packages/agent-factory/src/task/commitmsg.ts:19` · unknown · ×1 files · ×1 uses

<a id="interface-COMMIT_TITLE_MAX_CHARS"></a>

**`COMMIT_TITLE_MAX_CHARS`** · `packages/agent-factory/src/task/commitmsg.ts:19` · unknown · ×1 files · ×1 uses

<a id="interface-LandingCommit"></a>

**`LandingCommit`** · `packages/agent-factory/src/task/commitmsg.ts:19` · unknown · ×1 files · ×1 uses

<a id="interface-changesFaults"></a>

**`changesFaults`** · `packages/agent-factory/src/task/commitmsg.ts:59-62` · function · ×1 files · ×1 uses

```ts
export function changesFaults(changes: readonly string[]): string[]
```

Every fault of the bullets a coder gives, [] for none, naming the faulty one.

<a id="interface-commitMessageFallback"></a>

**`commitMessageFallback`** · `packages/agent-factory/src/task/commitmsg.ts:78-80` · function · ×1 files · ×1 uses

```ts
export function commitMessageFallback(taskTitle: string): CommitMessage
```

The message of a task whose title is used as it is: a conventional title, or the fallback without an accepted one.

<a id="interface-commitTitleFaults"></a>

**`commitTitleFaults`** · `packages/agent-factory/src/task/commitmsg.ts:18` · re-export · ×1 files · ×1 uses

Defined in [`packages/agent-factory/src/answers.ts`](../answers.ts.md#interface-commitTitleFaults)

<a id="interface-handedOverMessage"></a>

**`handedOverMessage`** · `packages/agent-factory/src/task/commitmsg.ts:83-86` · function · ×1 files · ×1 uses

```ts
export function handedOverMessage({ changelog, ...message }: CommitMessage): CommitMessage
```

A handed-over message as it is passed on: its changelog entry normalised like every entry, an empty one dropped.

<a id="interface-isCommitTitle"></a>

**`isCommitTitle`** · `packages/agent-factory/src/task/commitmsg.ts:39-41` · function · ×1 files · ×2 uses

```ts
export function isCommitTitle(title: string): boolean
```

<a id="interface-isConventionalTitle"></a>

**`isConventionalTitle`** · `packages/agent-factory/src/task/commitmsg.ts:24-26` · function · ×1 files · ×1 uses

```ts
export function isConventionalTitle(title: string): boolean
```

<a id="interface-requireConventionalTitle"></a>

**`requireConventionalTitle`** · `packages/agent-factory/src/task/commitmsg.ts:29-31` · function · ×1 files · ×1 uses

```ts
export function requireConventionalTitle(what: string, title: string): void
```

Refuses a wave or task title that is no conventional commit subject; `what` names it in the refusal.

<a id="interface-storedCommitMessage"></a>

**`storedCommitMessage`** · `packages/agent-factory/src/task/commitmsg.ts:65-67` · function · ×1 files · ×1 uses

```ts
export function storedCommitMessage(title: string, changes: readonly string[], changelog = ""): CommitMessage
```

A task's message: its title and one `- ` line per change. Refuses nothing: a hand-over is checked when it is accepted.
