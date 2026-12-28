# `packages/agent-factory/src/stats/insights-hand-overs.ts`

The `handOvers` section of `insights`: the recorded hand-over turns of a scope counted per role and path (contract…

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
