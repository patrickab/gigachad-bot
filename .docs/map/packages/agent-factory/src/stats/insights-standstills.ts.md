# `packages/agent-factory/src/stats/insights-standstills.ts`

The `standstills` section of the `insights` answer (contract standstill): how often and how long waves stood still, per…

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](../wave/wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveRests`](#interface-WaveRests) | type | ×1 | ×2 | What a wave's log says of the times nothing of it runs; times ISO. | `packages/agent-factory/src/stats/insights-standstills.ts:29-39` |
| [`restsOf`](#interface-restsOf) | function | ×1 | ×1 |  | `packages/agent-factory/src/stats/insights-standstills.ts:44-46` |
| [`standstillsOf`](#interface-standstillsOf) | function | ×1 | ×1 | The `StandstillInsight` of `waves`, the longest figure first; a live wave is measured to `at`. | `packages/agent-factory/src/stats/insights-standstills.ts:86-103` |
| [`Standing`](#interface-Standing) | type | ×0 | ×0 | A stretch in which the wave stood still. | `packages/agent-factory/src/stats/insights-standstills.ts:42` |
| [`standingsByWave`](#interface-standingsByWave) | function | ×0 | ×0 | The standstills of each of `waves`, which the facts cover, in order. | `packages/agent-factory/src/stats/insights-standstills.ts:106-113` |

<a id="interface-WaveRests"></a>

**`WaveRests`** · `packages/agent-factory/src/stats/insights-standstills.ts:29-39` · type · ×1 files · ×2 uses

```ts
export type WaveRests
```

What a wave's log says of the times nothing of it runs; times ISO.

<a id="interface-restsOf"></a>

**`restsOf`** · `packages/agent-factory/src/stats/insights-standstills.ts:44-46` · function · ×1 files · ×1 uses

```ts
export function restsOf({ declaration, events }: Pick<WaveFile, "declaration" | "events">, isAtRest: boolean): WaveRests
```

<a id="interface-standstillsOf"></a>

**`standstillsOf`** · `packages/agent-factory/src/stats/insights-standstills.ts:86-103` · function · ×1 files · ×1 uses

```ts
export function standstillsOf(waves: readonly InsightWave[], facts: RunFacts, at: string): StandstillInsight
```

The `StandstillInsight` of `waves`, the longest figure first; a live wave is measured to `at`.

<a id="interface-Standing"></a>

**`Standing`** · `packages/agent-factory/src/stats/insights-standstills.ts:42` · type · ×0 files · ×0 uses

```ts
export type Standing
```

A stretch in which the wave stood still.

<a id="interface-standingsByWave"></a>

**`standingsByWave`** · `packages/agent-factory/src/stats/insights-standstills.ts:106-113` · function · ×0 files · ×0 uses

```ts
export function standingsByWave(waves: readonly InsightWave[], facts: RunFacts, at: string): { wave: InsightWave; standings: Standing[] }[]
```

The standstills of each of `waves`, which the facts cover, in order.
