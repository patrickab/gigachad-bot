# `packages/agent-factory/src/stats/tool-failures.ts`

Tool calls that ended in an error, recorded by every agent's pi (`recordToolFailures`: `pi/factory-agent.ts` for the…

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/factory-agent.ts`](../pi/factory-agent.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/stats/insights-errors.ts`](insights-errors.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](plan-report.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolFailure`](#interface-ToolFailure) | type | ×4 | ×10 |  | `packages/agent-factory/src/stats/tool-failures.ts:22` |
| [`readToolFailures`](#interface-readToolFailures) | function | ×2 | ×4 | The failures of `store`'s log, or with null of the factory home's, oldest first. | `packages/agent-factory/src/stats/tool-failures.ts:59-64` |
| [`recordToolFailures`](#interface-recordToolFailures) | function | ×2 | ×2 | Records every failed tool call of `pi`, attributed to the role and plan `attribute` names at its end (null: nothing is… | `packages/agent-factory/src/stats/tool-failures.ts:30-56` |
| [`MAX_ERROR_CHARS`](#interface-MAX_ERROR_CHARS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/stats/tool-failures.ts:20` |

<a id="interface-ToolFailure"></a>

**`ToolFailure`** · `packages/agent-factory/src/stats/tool-failures.ts:22` · type · ×4 files · ×10 uses

```ts
export type ToolFailure
```

<a id="interface-readToolFailures"></a>

**`readToolFailures`** · `packages/agent-factory/src/stats/tool-failures.ts:59-64` · function · ×2 files · ×4 uses

```ts
export async function readToolFailures(store: string | null): Promise<ToolFailure[]>
```

The failures of `store`'s log, or with null of the factory home's, oldest first.

<a id="interface-recordToolFailures"></a>

**`recordToolFailures`** · `packages/agent-factory/src/stats/tool-failures.ts:30-56` · function · ×2 files · ×2 uses

```ts
export function recordToolFailures(
  pi: ExtensionAPI,
  attribute: (ctx: ExtensionContext) => Promise<{ role: string; plan: string | null } | null>,
): void
```

Records every failed tool call of `pi`, attributed to the role and plan `attribute` names at its end (null: nothing is recorded).

<a id="interface-MAX_ERROR_CHARS"></a>

**`MAX_ERROR_CHARS`** · `packages/agent-factory/src/stats/tool-failures.ts:20` · constant · ×0 files · ×0 uses

```ts
export const MAX_ERROR_CHARS
```
