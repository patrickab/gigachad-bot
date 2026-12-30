# `agents/contracts/commit-message.ts`

Defines what agents are told about writing commit messages and changelog entries, with their shapes and size limits.

Each writer of a commit gets the same rules from here: a task's coder, a goal's orchestrator, a plan's architect and a chat's thread at its landing. It defines the message that lands a goal or a plan and the one a chat's thread answers.

Consumes:
- The hand-over contract type

Provides:
- One wording of what makes a commit title and of the voice of history texts, for every writer
- The shape of a goal's or a plan's landing commit: title and 2 to 5 sentences without bullets
- The `commit_message` shape: title, body of sentences then bullets, and an optional changelog entry that is not committed with the message
- The title and body limits for whoever receives a message
- One changelog entry format for every writer of an entry

Facts:
- The schema enforces no length or format: the limits stand in descriptions and exported constants for the receiver to check
- The body limit exists because the body goes to `git commit -m` as one argument
- No agent is given a `commit_message` tool; the contract stays for older threads that hold it

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/contract.ts`](contract.ts.md)

## Imported by

- [`agents/contracts/architect-done.ts`](architect-done.ts.md)
- [`agents/contracts/coder-done.ts`](coder-done.ts.md)
- [`agents/contracts/index.ts`](index.ts.md)
- [`agents/contracts/wave-changelog.ts`](wave-changelog.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LANDING_COMMIT`](#interface-LANDING_COMMIT) | constant | ×3 | ×2 | The message of the one commit that lands a goal or a plan. | `agents/contracts/commit-message.ts:43-49` |
| [`CHANGELOG_FORMAT`](#interface-CHANGELOG_FORMAT) | constant | ×2 | ×1 | What a changelog entry holds, for every writer of one: the coder, the wave's orchestrator and a workspace's agent. | `agents/contracts/commit-message.ts:15-19` |
| [`COMMIT_TITLE_RULE`](#interface-COMMIT_TITLE_RULE) | constant | ×2 | ×1 | The instruction for everyone who writes a commit title. | `agents/contracts/commit-message.ts:22-29` |
| [`BODY_WITH_CHANGES_RULE`](#interface-BODY_WITH_CHANGES_RULE) | constant | ×1 | ×0 | The instruction for an agent that also names the single changes of its work: a chat's landing. | `agents/contracts/commit-message.ts:40` |
| [`COMMIT_BODY_MAX_CHARS`](#interface-COMMIT_BODY_MAX_CHARS) | constant | ×1 | ×0 | The body goes to `git commit -m` as one argument. | `agents/contracts/commit-message.ts:11` |
| [`COMMIT_BODY_MAX_LINES`](#interface-COMMIT_BODY_MAX_LINES) | constant | ×1 | ×0 |  | `agents/contracts/commit-message.ts:12` |
| [`COMMIT_MESSAGE`](#interface-COMMIT_MESSAGE) | constant | ×1 | ×2 | No agent is given its tool; it stays a contract for the older threads that hold it. | `agents/contracts/commit-message.ts:66-70` |
| [`COMMIT_TITLE_MAX_CHARS`](#interface-COMMIT_TITLE_MAX_CHARS) | constant | ×1 | ×0 |  | `agents/contracts/commit-message.ts:9` |
| [`CommitMessage`](#interface-CommitMessage) | type | ×1 | ×0 |  | `agents/contracts/commit-message.ts:63` |
| [`HISTORY_VOICE`](#interface-HISTORY_VOICE) | constant | ×1 | ×2 | For every text of a message that lands in a repository's history. | `agents/contracts/commit-message.ts:32` |
| [`LANDING_BODY_RULE`](#interface-LANDING_BODY_RULE) | constant | ×1 | ×0 | The instruction for everyone who writes the text of a goal's or a plan's commit. | `agents/contracts/commit-message.ts:37` |
| [`LandingCommit`](#interface-LandingCommit) | type | ×1 | ×0 |  | `agents/contracts/commit-message.ts:51` |

<a id="interface-LANDING_COMMIT"></a>

**`LANDING_COMMIT`** · `agents/contracts/commit-message.ts:43-49` · constant · ×3 files · ×2 uses

```ts
export const LANDING_COMMIT
```

The message of the one commit that lands a goal or a plan.

<a id="interface-CHANGELOG_FORMAT"></a>

**`CHANGELOG_FORMAT`** · `agents/contracts/commit-message.ts:15-19` · constant · ×2 files · ×1 uses

```ts
export const CHANGELOG_FORMAT
```

What a changelog entry holds, for every writer of one: the coder, the wave's orchestrator and a workspace's agent.

<a id="interface-COMMIT_TITLE_RULE"></a>

**`COMMIT_TITLE_RULE`** · `agents/contracts/commit-message.ts:22-29` · constant · ×2 files · ×1 uses

```ts
export const COMMIT_TITLE_RULE
```

The instruction for everyone who writes a commit title.

<a id="interface-BODY_WITH_CHANGES_RULE"></a>

**`BODY_WITH_CHANGES_RULE`** · `agents/contracts/commit-message.ts:40` · constant · ×1 files · ×0 uses

```ts
export const BODY_WITH_CHANGES_RULE
```

The instruction for an agent that also names the single changes of its work: a chat's landing.

<a id="interface-COMMIT_BODY_MAX_CHARS"></a>

**`COMMIT_BODY_MAX_CHARS`** · `agents/contracts/commit-message.ts:11` · constant · ×1 files · ×0 uses

```ts
export const COMMIT_BODY_MAX_CHARS
```

The body goes to `git commit -m` as one argument.

<a id="interface-COMMIT_BODY_MAX_LINES"></a>

**`COMMIT_BODY_MAX_LINES`** · `agents/contracts/commit-message.ts:12` · constant · ×1 files · ×0 uses

```ts
export const COMMIT_BODY_MAX_LINES
```

<a id="interface-COMMIT_MESSAGE"></a>

**`COMMIT_MESSAGE`** · `agents/contracts/commit-message.ts:66-70` · constant · ×1 files · ×2 uses

```ts
export const COMMIT_MESSAGE: AgentContract<CommitMessage>
```

No agent is given its tool; it stays a contract for the older threads that hold it.

<a id="interface-COMMIT_TITLE_MAX_CHARS"></a>

**`COMMIT_TITLE_MAX_CHARS`** · `agents/contracts/commit-message.ts:9` · constant · ×1 files · ×0 uses

```ts
export const COMMIT_TITLE_MAX_CHARS
```

<a id="interface-CommitMessage"></a>

**`CommitMessage`** · `agents/contracts/commit-message.ts:63` · type · ×1 files · ×0 uses

```ts
export type CommitMessage
```

<a id="interface-HISTORY_VOICE"></a>

**`HISTORY_VOICE`** · `agents/contracts/commit-message.ts:32` · constant · ×1 files · ×2 uses

```ts
export const HISTORY_VOICE
```

For every text of a message that lands in a repository's history.

<a id="interface-LANDING_BODY_RULE"></a>

**`LANDING_BODY_RULE`** · `agents/contracts/commit-message.ts:37` · constant · ×1 files · ×0 uses

```ts
export const LANDING_BODY_RULE
```

The instruction for everyone who writes the text of a goal's or a plan's commit.

<a id="interface-LandingCommit"></a>

**`LandingCommit`** · `agents/contracts/commit-message.ts:51` · type · ×1 files · ×0 uses

```ts
export type LandingCommit
```
