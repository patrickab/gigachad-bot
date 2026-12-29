# `packages/agent-factory/src/stats/insights-test-kit.ts`

Test builders of empty waves, run facts and agent launches for the tests of the insights sections.

A test names only the fields its case is about.

Consumes:
- The empty wave table of the view fixtures

Provides:
- Defaults with the given fields overridden: a running, resting wave of no plan; run facts without any fact; a coder's launch with unknown model, release and usage

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NO_CHARS`](#interface-NO_CHARS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/stats/insights-test-kit.ts:12` |
| [`insightWave`](#interface-insightWave) | function | ×0 | ×0 | A running wave of no plan, without agents or tasks, tagged `tag/&lt;id>`. | `packages/agent-factory/src/stats/insights-test-kit.ts:15-21` |
| [`launchFact`](#interface-launchFact) | function | ×0 | ×0 | A coder's launch for no wave or plan, its model, release and usage unknown. | `packages/agent-factory/src/stats/insights-test-kit.ts:32-38` |
| [`runFacts`](#interface-runFacts) | function | ×0 | ×0 |  | `packages/agent-factory/src/stats/insights-test-kit.ts:23-29` |

<a id="interface-NO_CHARS"></a>

**`NO_CHARS`** · `packages/agent-factory/src/stats/insights-test-kit.ts:12` · constant · ×0 files · ×0 uses

```ts
export const NO_CHARS: Record<ContextPartKind, number>
```

<a id="interface-insightWave"></a>

**`insightWave`** · `packages/agent-factory/src/stats/insights-test-kit.ts:15-21` · function · ×0 files · ×0 uses

```ts
export function insightWave(id: string, parts: Partial<InsightWave> = {}): InsightWave
```

A running wave of no plan, without agents or tasks, tagged `tag/<id>`.

<a id="interface-launchFact"></a>

**`launchFact`** · `packages/agent-factory/src/stats/insights-test-kit.ts:32-38` · function · ×0 files · ×0 uses

```ts
export function launchFact(parts: Partial<LaunchFact> = {}): LaunchFact
```

A coder's launch for no wave or plan, its model, release and usage unknown.

<a id="interface-runFacts"></a>

**`runFacts`** · `packages/agent-factory/src/stats/insights-test-kit.ts:23-29` · function · ×0 files · ×0 uses

```ts
export function runFacts(parts: Partial<RunFacts> = {}): RunFacts
```
