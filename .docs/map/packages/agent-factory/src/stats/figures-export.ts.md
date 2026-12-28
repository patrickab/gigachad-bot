# `packages/agent-factory/src/stats/figures-export.ts`

The `figures.export` answer (contract factory-figures-answer): one row per finished wave, its tasks, agents and…

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/stats/insights-comparison.ts`](insights-comparison.ts.md)
- [`packages/agent-factory/src/stats/insights-roles.ts`](insights-roles.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/insights-task-times.ts`](insights-task-times.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-figures.ts`](../actions/actions-figures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`figuresExport`](#interface-figuresExport) | function | ×1 | ×1 | `from`: ISO; only the waves and gate runs that ended at or after it, by default all. | `packages/agent-factory/src/stats/figures-export.ts:23-41` |

<a id="interface-figuresExport"></a>

**`figuresExport`** · `packages/agent-factory/src/stats/figures-export.ts:23-41` · function · ×1 files · ×1 uses

```ts
export async function figuresExport({ from }: { from?: string } = {}): Promise<FiguresExport>
```

`from`: ISO; only the waves and gate runs that ended at or after it, by default all.
