# `packages/agent-factory/src/views/agent-view.ts`

Cleans paths and long ids out of text shown to agents and words factory errors with a way out.

The text of factory tool answers, notices and failed factory calls passes through here, which shortens full ids and drops most machine paths; a path under a home stays readable as `~/…`. `repos.*` answers and the files a card or notice names for the agent to open keep their paths. A failed factory call reaches the agent as one line that names the error and the next action to try.

Consumes:
- Factory error codes (`invalid`, `not_found`, `busy`, `refused`) and the wording of error messages: both choose the suggested next action

Provides:
- Scrubbed text: a home directory becomes `~`, any other absolute path of two or more parts `<path>` unless the caller keeps paths, a uuid its first 8 characters unless it is inside a kept path
- Scrubbing around single files, which stay as kept paths while the rest of the text is scrubbed
- One-line errors in the form `code: message · next: way out`; a thrown value that is no factory error reads as `failed`

Invariants:
- Pure: no I/O
- Hints name factory actions as shell commands: the `factory` tool of some roles, or of all, answers them with unknown action

Facts:
- The way out of `not_found` and `refused` is picked by matching words in the message (repository, branch, model, wave), so rewording an error elsewhere can change the hint
- The `invalid` hint names `factory actions {name}` and the forced `refused` hint names no action
- Files are kept by substring match: a longer path that starts with a kept one keeps its uuids too
- With `keepPaths` a uuid counts as inside a path when a `/` stands before it in the same word, and stays full: scout and proof files lie in folders named by uuids, so a shortened one names no file
- Without `keepPaths` a path under a home reads `~/…` with its uuids shortened, so it cannot always be opened
- With `keepPaths` a repository path under a home reads `~/…`, which the actions' `repo` param does not expand
- A refusal whose detail carries `force: true` tells the agent to repeat the call with force

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-messages.ts`](../actions/actions-messages.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](cards.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](view-rows.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryToolError`](#interface-factoryToolError) | function | ×3 | ×4 | A failed tool call as the agent's one line; an error that is not a `FactoryError` is `failed`. | `packages/agent-factory/src/views/agent-view.ts:68-71` |
| [`scrub`](#interface-scrub) | function | ×3 | ×7 | A home directory as `~`, any other absolute path as `&lt;path>`, a uuid (task, wave, session) as its short id. With… | `packages/agent-factory/src/views/agent-view.ts:23-27` |
| [`agentError`](#interface-agentError) | function | ×2 | ×2 | An error as one line: `code: message · next: the way out`. | `packages/agent-factory/src/views/agent-view.ts:63-65` |
| [`scrubAround`](#interface-scrubAround) | function | ×1 | ×1 | `scrub`, keeping the path of each of `files` (a path, maybe with words around it) as `keepPaths` does. | `packages/agent-factory/src/views/agent-view.ts:30-37` |

<a id="interface-factoryToolError"></a>

**`factoryToolError`** · `packages/agent-factory/src/views/agent-view.ts:68-71` · function · ×3 files · ×4 uses

```ts
export function factoryToolError(error: unknown): string
```

A failed tool call as the agent's one line; an error that is not a `FactoryError` is `failed`.

<a id="interface-scrub"></a>

**`scrub`** · `packages/agent-factory/src/views/agent-view.ts:23-27` · function · ×3 files · ×7 uses

```ts
export function scrub(text: string, keepPaths = false): string
```

A home directory as `~`, any other absolute path as `<path>`, a uuid (task, wave, session) as its short id. With
`keepPaths` (the `repos.*` answers, whose repository paths are the handles an agent passes back, and the file a notice
points to) only a path's home goes: a uuid inside it stays full.

<a id="interface-agentError"></a>

**`agentError`** · `packages/agent-factory/src/views/agent-view.ts:63-65` · function · ×2 files · ×2 uses

```ts
export function agentError(error: { code: string; message: string; detail?: { force?: boolean } }): string
```

An error as one line: `code: message · next: the way out`.

<a id="interface-scrubAround"></a>

**`scrubAround`** · `packages/agent-factory/src/views/agent-view.ts:30-37` · function · ×1 files · ×1 uses

```ts
export function scrubAround(text: string, files: readonly string[]): string
```

`scrub`, keeping the path of each of `files` (a path, maybe with words around it) as `keepPaths` does.
