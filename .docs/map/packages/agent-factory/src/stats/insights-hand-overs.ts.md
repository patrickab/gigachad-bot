# `packages/agent-factory/src/stats/insights-hand-overs.ts`

Counts how well agents handed over their results, per role and per way of handing over (tool call or text).

Consumes:
- The recorded hand-over turns of the run facts

Provides:
- Per role and path: turns expected, accepted, missing, malformed, refused and failed; null for a path without a turn

Facts:
- A turn of an agent that works for no wave counts only in the scope of all waves
- `failed` counts turns that required a hand-over and did not end accepted

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)

## Imported by

- [`packages/agent-factory/scripts/quality-baseline.ts`](../../scripts/quality-baseline.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`handOversOf`](#interface-handOversOf) | function | ×2 | ×2 | The counts of the scope's turns; a turn of an agent that works for no wave belongs to the scope of all waves alone. | `packages/agent-factory/src/stats/insights-hand-overs.ts:6-11` |

<a id="interface-handOversOf"></a>

**`handOversOf`** · `packages/agent-factory/src/stats/insights-hand-overs.ts:6-11` · function · ×2 files · ×2 uses

```ts
export function handOversOf(waves: readonly { id: string }[], facts: RunFacts, scope: "all" | "wave"): NonNullable<Insights["handOvers"]>
```

The counts of the scope's turns; a turn of an agent that works for no wave belongs to the scope of all waves alone.
