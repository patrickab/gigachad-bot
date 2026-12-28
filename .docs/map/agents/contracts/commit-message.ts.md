# `agents/contracts/commit-message.ts`

The commit message of a change, as its coder or a committer hands it over, with the limits its receiver holds it to.

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/contract.ts`](contract.ts.md)

## Imported by

- [`agents/contracts/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CHANGELOG_FORMAT`](#interface-CHANGELOG_FORMAT) | constant | ×1 | ×0 | What a changelog entry holds, for every writer of one: the coder, the committer, the wave's orchestrator and a… | `agents/contracts/commit-message.ts:11-15` |
| [`COMMIT_BODY_MAX_CHARS`](#interface-COMMIT_BODY_MAX_CHARS) | constant | ×1 | ×0 | The body goes to `git commit -m` as one argument. | `agents/contracts/commit-message.ts:7` |
| [`COMMIT_BODY_MAX_LINES`](#interface-COMMIT_BODY_MAX_LINES) | constant | ×1 | ×0 |  | `agents/contracts/commit-message.ts:8` |
| [`COMMIT_MESSAGE`](#interface-COMMIT_MESSAGE) | constant | ×1 | ×2 |  | `agents/contracts/commit-message.ts:33-37` |
| [`COMMIT_TITLE_MAX_CHARS`](#interface-COMMIT_TITLE_MAX_CHARS) | constant | ×1 | ×0 |  | `agents/contracts/commit-message.ts:5` |
| [`CommitMessage`](#interface-CommitMessage) | type | ×1 | ×0 |  | `agents/contracts/commit-message.ts:31` |

<a id="interface-CHANGELOG_FORMAT"></a>

**`CHANGELOG_FORMAT`** · `agents/contracts/commit-message.ts:11-15` · constant · ×1 files · ×0 uses

```ts
export const CHANGELOG_FORMAT
```

What a changelog entry holds, for every writer of one: the coder, the committer, the wave's orchestrator and a workspace's agent.

<a id="interface-COMMIT_BODY_MAX_CHARS"></a>

**`COMMIT_BODY_MAX_CHARS`** · `agents/contracts/commit-message.ts:7` · constant · ×1 files · ×0 uses

```ts
export const COMMIT_BODY_MAX_CHARS
```

The body goes to `git commit -m` as one argument.

<a id="interface-COMMIT_BODY_MAX_LINES"></a>

**`COMMIT_BODY_MAX_LINES`** · `agents/contracts/commit-message.ts:8` · constant · ×1 files · ×0 uses

```ts
export const COMMIT_BODY_MAX_LINES
```

<a id="interface-COMMIT_MESSAGE"></a>

**`COMMIT_MESSAGE`** · `agents/contracts/commit-message.ts:33-37` · constant · ×1 files · ×2 uses

```ts
export const COMMIT_MESSAGE: AgentContract<CommitMessage>
```

<a id="interface-COMMIT_TITLE_MAX_CHARS"></a>

**`COMMIT_TITLE_MAX_CHARS`** · `agents/contracts/commit-message.ts:5` · constant · ×1 files · ×0 uses

```ts
export const COMMIT_TITLE_MAX_CHARS
```

<a id="interface-CommitMessage"></a>

**`CommitMessage`** · `agents/contracts/commit-message.ts:31` · type · ×1 files · ×0 uses

```ts
export type CommitMessage
```
