# `packages/agent-factory/src/stats/insights-errors.ts`

The `insights` answer's failure sections (contract insights-sections): failed tool calls per tool from the tool-failure…

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)
- [`packages/agent-factory/src/stats/tool-failures.ts`](tool-failures.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`errorsOf`](#interface-errorsOf) | function | ×1 | ×1 | The scope's provider events, oldest first, with counts; null when no scope wave is covered. Scope all lists every event. | `packages/agent-factory/src/stats/insights-errors.ts:53-70` |
| [`failuresOf`](#interface-failuresOf) | function | ×1 | ×1 | Failed calls per tool split by role, probes left out, most failures first; null: no log covers the scope. | `packages/agent-factory/src/stats/insights-errors.ts:40-44` |
| [`probesOf`](#interface-probesOf) | function | ×1 | ×1 | Probes per tool split by role, most first; null: no log covers the scope. | `packages/agent-factory/src/stats/insights-errors.ts:47-50` |

<a id="interface-errorsOf"></a>

**`errorsOf`** · `packages/agent-factory/src/stats/insights-errors.ts:53-70` · function · ×1 files · ×1 uses

```ts
export function errorsOf(waves: readonly InsightWave[], facts: RunFacts, scope: "all" | "wave"): ErrorLog | null
```

The scope's provider events, oldest first, with counts; null when no scope wave is covered. Scope all lists every event.

<a id="interface-failuresOf"></a>

**`failuresOf`** · `packages/agent-factory/src/stats/insights-errors.ts:40-44` · function · ×1 files · ×1 uses

```ts
export function failuresOf(entries: readonly ToolFailure[] | null): ToolFailures[] | null
```

Failed calls per tool split by role, probes left out, most failures first; null: no log covers the scope.

<a id="interface-probesOf"></a>

**`probesOf`** · `packages/agent-factory/src/stats/insights-errors.ts:47-50` · function · ×1 files · ×1 uses

```ts
export function probesOf(entries: readonly ToolFailure[] | null): ToolProbes[] | null
```

Probes per tool split by role, most first; null: no log covers the scope.
