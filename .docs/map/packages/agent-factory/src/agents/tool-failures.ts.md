# `packages/agent-factory/src/agents/tool-failures.ts`

Tool calls that ended in an error, recorded by `recordToolFailure` for an engine thread by its follower…

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/session-figures.ts`](session-figures.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/thread-transcript.ts`](thread-transcript.ts.md)
- [`packages/agent-factory/src/pi/tool-failures.ts`](../pi/tool-failures.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](../stats/insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights-summary.ts`](../stats/insights-summary.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolFailure`](#interface-ToolFailure) | type | ×5 | ×14 |  | `packages/agent-factory/src/agents/tool-failures.ts:23` |
| [`readToolFailures`](#interface-readToolFailures) | function | ×2 | ×4 | The failures of `store`'s log, or with null of the factory home's, oldest first. | `packages/agent-factory/src/agents/tool-failures.ts:47-52` |
| [`recordToolFailure`](#interface-recordToolFailure) | function | ×2 | ×2 | Records the call if it failed, attributed to the role and plan `attribute` names (null: nothing is recorded). | `packages/agent-factory/src/agents/tool-failures.ts:26-44` |
| [`MAX_ERROR_CHARS`](#interface-MAX_ERROR_CHARS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/agents/tool-failures.ts:21` |

<a id="interface-ToolFailure"></a>

**`ToolFailure`** · `packages/agent-factory/src/agents/tool-failures.ts:23` · type · ×5 files · ×14 uses

```ts
export type ToolFailure
```

<a id="interface-readToolFailures"></a>

**`readToolFailures`** · `packages/agent-factory/src/agents/tool-failures.ts:47-52` · function · ×2 files · ×4 uses

```ts
export async function readToolFailures(store: string | null): Promise<ToolFailure[]>
```

The failures of `store`'s log, or with null of the factory home's, oldest first.

<a id="interface-recordToolFailure"></a>

**`recordToolFailure`** · `packages/agent-factory/src/agents/tool-failures.ts:26-44` · function · ×2 files · ×2 uses

```ts
export async function recordToolFailure(
  call: { tool: string; args: unknown; result: unknown; agent: string },
  attribute: () => Promise<{ role: string; plan: string | null } | null>,
): Promise<void>
```

Records the call if it failed, attributed to the role and plan `attribute` names (null: nothing is recorded).

<a id="interface-MAX_ERROR_CHARS"></a>

**`MAX_ERROR_CHARS`** · `packages/agent-factory/src/agents/tool-failures.ts:21` · constant · ×0 files · ×0 uses

```ts
export const MAX_ERROR_CHARS
```
