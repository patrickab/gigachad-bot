# `packages/agent-factory/src/wave/wave-links.ts`

Looks up which waves a wave or plan waits for and which wait for it, and how far each of them is.

A wave (a group of tasks built together) can need the result of other waves, its upstreams: those of the goals its goals link to, or those it names in `after`. Views, the wave runner, plans and removal ask here; what follows from the answer is decided by the rules in wave-graph/.

Consumes:
- Specification records of the brainstorm and plan states
- Waves of the plan stores, read through wave-store.ts
- Git: whether a target branch or a plan's landing holds a wave's merge

Provides:
- The upstreams of a wave or plan with their states, or without states and so without git
- The open waves that have a wave as an upstream, chains of waits across plans, and what keeps a wave from being removed
- Whether the factory's git takes a landed wave's own commits for merged by its merge
- Reads only: nothing is written and nobody is woken

Invariants:
- A goal's upstream wave is its current wave in the plan the goal belongs to now
- Without a list of waves an unreadable wave or missing plan throws; with one it is shown as open or as no upstream

State:
- A per-process WeakMap keyed on the identity of the waves array: calls handed the same array share every plan, goal and wave read

Facts:
- The optional `waves` argument also selects the mode: passing it makes the call a view that tolerates unreadable records
- A removed wave named in `after` counts as merged for a started dependent and as deleted otherwise, relying on removalBlockers
- A deleted goal counts as of the dependent's own repository
- A wave of another plan merged on the dependent's target counts as merged when the factory's git takes its own commits for merged, which the one commit of a clean landing does; a mere copy, as an earlier release landed, stays `open` until the dependent's target holds it
- That answer needs the factory's replace refs: git run without them sees the clean history

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/message-kinds.ts`](../plan/message-kinds.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](../plan/plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](../plan/plan-startable.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-map-update.ts`](wave-map-update.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveUpstream`](#interface-WaveUpstream) | type | ×12 | ×31 |  | `packages/agent-factory/src/wave/wave-links.ts:32` |
| [`waveUpstreams`](#interface-waveUpstreams) | function | ×9 | ×12 | The upstreams of the wave, in stored order. `waves`: the waves a view read already; a missing one is read. | `packages/agent-factory/src/wave/wave-links.ts:184-191` |
| [`wavesLinkedTo`](#interface-wavesLinkedTo) | function | ×5 | ×5 | The waves not final that have `fold` as an upstream, also of other plans. `waves`: every open wave the caller read. | `packages/agent-factory/src/wave/wave-links.ts:212-221` |
| [`planUpstreams`](#interface-planUpstreams) | function | ×3 | ×3 | The upstreams of every goal the plan has in the repository of its store, each goal's own and one entry per upstream. | `packages/agent-factory/src/wave/wave-links.ts:199-209` |
| [`namedUpstreams`](#interface-namedUpstreams) | function | ×2 | ×4 | `waveUpstreams` without their states, which run git to judge. | `packages/agent-factory/src/wave/wave-links.ts:194-196` |
| [`removalBlockers`](#interface-removalBlockers) | function | ×2 | ×2 | What keeps the wave from being removed, each as a person reads it; empty: it may go. `waves`: every open wave the… | `packages/agent-factory/src/wave/wave-links.ts:255-263` |
| [`hasGoalUpstreams`](#interface-hasGoalUpstreams) | function | ×1 | ×1 | Whether a wave serving `goalIds` has upstreams, so is declared queued. | `packages/agent-factory/src/wave/wave-links.ts:103-106` |
| [`isMergedWithHistory`](#interface-isMergedWithHistory) | function | ×1 | ×1 | Whether the factory's git takes the wave's own commits for merged by its merge; not known without its ref, so no. | `packages/agent-factory/src/wave/wave-links.ts:147-150` |
| [`openWaveChains`](#interface-openWaveChains) | function | ×1 | ×3 | What the waves `waveIds` wait for and what waits for them, through whole chains of links, also of other plans. | `packages/agent-factory/src/wave/wave-links.ts:228-237` |

<a id="interface-WaveUpstream"></a>

**`WaveUpstream`** · `packages/agent-factory/src/wave/wave-links.ts:32` · type · ×12 files · ×31 uses

```ts
export type WaveUpstream
```

<a id="interface-waveUpstreams"></a>

**`waveUpstreams`** · `packages/agent-factory/src/wave/wave-links.ts:184-191` · function · ×9 files · ×12 uses

```ts
export async function waveUpstreams(fold: WaveFold, waves?: readonly WaveDigest[]): Promise<WaveUpstream[]>
```

The upstreams of the wave, in stored order. `waves`: the waves a view read already; a missing one is read.

<a id="interface-wavesLinkedTo"></a>

**`wavesLinkedTo`** · `packages/agent-factory/src/wave/wave-links.ts:212-221` · function · ×5 files · ×5 uses

```ts
export async function wavesLinkedTo(fold: WaveFold, waves: readonly WaveDigest[]): Promise<WaveFold[]>
```

The waves not final that have `fold` as an upstream, also of other plans. `waves`: every open wave the caller read.

<a id="interface-planUpstreams"></a>

**`planUpstreams`** · `packages/agent-factory/src/wave/wave-links.ts:199-209` · function · ×3 files · ×3 uses

```ts
export async function planUpstreams(plan: PlanState): Promise<WaveUpstream[]>
```

The upstreams of every goal the plan has in the repository of its store, each goal's own and one entry per upstream.

<a id="interface-namedUpstreams"></a>

**`namedUpstreams`** · `packages/agent-factory/src/wave/wave-links.ts:194-196` · function · ×2 files · ×4 uses

```ts
export async function namedUpstreams(fold: WaveDigest["fold"], waves?: readonly WaveDigest[]): Promise<Pick<WaveUpstream, "link" | "wave">[]>
```

`waveUpstreams` without their states, which run git to judge.

<a id="interface-removalBlockers"></a>

**`removalBlockers`** · `packages/agent-factory/src/wave/wave-links.ts:255-263` · function · ×2 files · ×2 uses

```ts
export async function removalBlockers(fold: WaveFold, waves: readonly WaveDigest[]): Promise<string[]>
```

What keeps the wave from being removed, each as a person reads it; empty: it may go. `waves`: every open wave the caller read.

<a id="interface-hasGoalUpstreams"></a>

**`hasGoalUpstreams`** · `packages/agent-factory/src/wave/wave-links.ts:103-106` · function · ×1 files · ×1 uses

```ts
export async function hasGoalUpstreams(brainstormRepo: string, goalIds: readonly string[]): Promise<boolean>
```

Whether a wave serving `goalIds` has upstreams, so is declared queued.

<a id="interface-isMergedWithHistory"></a>

**`isMergedWithHistory`** · `packages/agent-factory/src/wave/wave-links.ts:147-150` · function · ×1 files · ×1 uses

```ts
export async function isMergedWithHistory(repo: string, merge: Pick<WaveMerge, "to" | "ref"> | null): Promise<boolean>
```

Whether the factory's git takes the wave's own commits for merged by its merge; not known without its ref, so no.

<a id="interface-openWaveChains"></a>

**`openWaveChains`** · `packages/agent-factory/src/wave/wave-links.ts:228-237` · function · ×1 files · ×3 uses

```ts
export function openWaveChains(waveIds: readonly string[], openWaves: readonly WaveFold[], specifications: readonly Item[]): LinkChains
```

What the waves `waveIds` wait for and what waits for them, through whole chains of links, also of other plans.
- An id is an open wave's, or a goal's that no open wave serves: a chain goes on through it
- `specifications` and `openWaves`: all of one brainstorm, since the ids of goals are unique in it only
