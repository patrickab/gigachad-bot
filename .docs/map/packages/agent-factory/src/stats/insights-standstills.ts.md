# `packages/agent-factory/src/stats/insights-standstills.ts`

Measures how often and how long waves stood still without meaning to, per plan, week and cause.

It computes from a wave's event log and the recorded work spans and gate runs, never from a recorded duration, so waves of every release are measured alike.

Consumes:
- A wave's declaration and events, for its stages and open questions
- The spans and gate runs of the run facts

Provides:
- The standstills section of the insights answer, the longest figure first, with counts of waves the run facts cover and do not cover
- The standstill stretches of each covered wave, and what a wave's log says of its rests

Invariants:
- A standstill is at least 5 minutes without a span or gate and without a rest on purpose: queued, merge hold, reviewing, merging, an open question, or the wait for the gate proof of its base
- The gate-proof wait ends at the first gate or non-orchestrator span after it

Facts:
- A stretch takes the cause in force for most of it, not the one at its start: the runner writes the cause just after the last work ended
- A coder's question passed to the supervisor has no answer in the log: the coder's next span closes it
- The last stretch of a live wave counts only when the wave is known to rest, since a span or gate is recorded only when it ends
- Weeks are named by their Monday in UTC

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
