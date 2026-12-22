# `packages/agent-factory/src/views/agent-view.ts`

The agent's text beside the cards (`cards.ts`): what holds for every text an agent reads, and its errors. Pure: no I/O.…

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/pi/agent-tools.ts`](../pi/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](../pi/reviewer-tool.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](../pi/tool.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](cards.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](view-rows.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`factoryToolError`](#interface-factoryToolError) | function | ×4 | ×5 | A failed tool call as the agent's one line; an error that is not a `FactoryError` is `failed`. | `packages/agent-factory/src/views/agent-view.ts:52-55` |
| [`agentError`](#interface-agentError) | function | ×3 | ×3 | An error as one line: `code: message · next: the way out`. | `packages/agent-factory/src/views/agent-view.ts:47-49` |
| [`scrub`](#interface-scrub) | function | ×2 | ×6 | A home directory as `~`, any other absolute path as `&lt;path>`, a uuid (task, wave, session) as its short id. With… | `packages/agent-factory/src/views/agent-view.ts:18-21` |

<a id="interface-factoryToolError"></a>

**`factoryToolError`** · `packages/agent-factory/src/views/agent-view.ts:52-55` · function · ×4 files · ×5 uses

```ts
export function factoryToolError(error: unknown): string
```

A failed tool call as the agent's one line; an error that is not a `FactoryError` is `failed`.

<a id="interface-agentError"></a>

**`agentError`** · `packages/agent-factory/src/views/agent-view.ts:47-49` · function · ×3 files · ×3 uses

```ts
export function agentError(error: { code: string; message: string; detail?: { force?: boolean } }): string
```

An error as one line: `code: message · next: the way out`.

<a id="interface-scrub"></a>

**`scrub`** · `packages/agent-factory/src/views/agent-view.ts:18-21` · function · ×2 files · ×6 uses

```ts
export function scrub(text: string, keepPaths = false): string
```

A home directory as `~`, any other absolute path as `<path>`, a uuid (task, wave, session) as its short id. With
`keepPaths` (the `repos.*` answers, whose repository paths are the handles an agent passes back) only the home goes.
