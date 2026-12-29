# `packages/agent-factory/src/wave-graph/waiting.ts`

Rules that decide whether a wave, task or started plan reads as waiting or stuck, and word why.

Waiting and stuck spread along what each node of the work graph waits for: behind something that will not go on by itself a dependent reads stuck, otherwise waiting. The caller says what holds a node back and judges a node by itself first.

Consumes:
- Upstreams and their lost, standing-still and wording rules
- Each node's own judgement and the nodes or obstacles it awaits, from the caller

Provides:
- Cause precedence `dependency_lost`, then `dependency_stuck`, then `dependency`; only the last reads waiting, the others stuck
- A node with no own judgement and nothing awaited reads waiting with cause `start_pending`
- A plan's root upstreams: its own waves and goals that are merely held back are left out unless nothing else remains
- A held plan's sentence names only the upstreams standing still when there are any, while its waited-for waves list all
- The sentences for why a wave waits to start or merge, and what a supervisor is told of a lost upstream with the way out

Invariants:
- Every awaited node is itself among the dependents handed in

Facts:
- A lost upstream is a plain obstacle even when its wave is a node, so that node's own judgement does not decide
- A cycle ends the walk with a provisional `start_pending` judgement; the code states that only a hand-edited log holds one
- The way out named for a lost upstream differs: `graph.apply` for a wave that serves goals, `waves.update` or `waves.cancel` otherwise

## Directory

- [`packages/agent-factory/src/wave-graph/`](../wave-graph.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](upstreams.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](../plan/work-graph.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](../wave/wave-queue.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`unheld`](#interface-unheld) | constant | ×3 | ×12 | The judgement of a node that nothing holds back. | `packages/agent-factory/src/wave-graph/waiting.ts:25` |
| [`stuckBy`](#interface-stuckBy) | constant | ×2 | ×11 |  | `packages/agent-factory/src/wave-graph/waiting.ts:27` |
| [`AwaitedNode`](#interface-AwaitedNode) | type | ×1 | ×1 | An obstacle that is a node itself, whose own judgement tells whether it goes on. | `packages/agent-factory/src/wave-graph/waiting.ts:20` |
| [`Judgement`](#interface-Judgement) | type | ×1 | ×3 |  | `packages/agent-factory/src/wave-graph/waiting.ts:13` |
| [`Obstacle`](#interface-Obstacle) | type | ×1 | ×1 | Something that holds a node back, as `why` names it; `nodeId` null: it is no node of the graph. | `packages/agent-factory/src/wave-graph/waiting.ts:18` |
| [`PlanJudgement`](#interface-PlanJudgement) | type | ×1 | ×5 |  | `packages/agent-factory/src/wave-graph/waiting.ts:12` |
| [`awaitedUpstream`](#interface-awaitedUpstream) | function | ×1 | ×1 | What the upstream holds back with; `nodeIds`: the waves that are nodes. | `packages/agent-factory/src/wave-graph/waiting.ts:74-82` |
| [`judgeDependents`](#interface-judgeDependents) | function | ×1 | ×2 | The judgement of each dependent by id, those without one of their own along what they wait for. | `packages/agent-factory/src/wave-graph/waiting.ts:45-66` |
| [`judgeHeldPlan`](#interface-judgeHeldPlan) | function | ×1 | ×2 | The judgement of a started plan that the upstreams `holding`, at least one, alone hold back. `why` names those standing… | `packages/agent-factory/src/wave-graph/waiting.ts:99-103` |
| [`lostUpstreamText`](#interface-lostUpstreamText) | function | ×1 | ×1 | What the supervisor of `wave` is told of a lost upstream. It names the upstream wave by its id too: a second wave of… | `packages/agent-factory/src/wave-graph/waiting.ts:113-118` |
| [`rootUpstreams`](#interface-rootUpstreams) | function | ×1 | ×1 | Of the upstreams that hold back the steps of the plan `planName`, those it waits for in the end: a wave or goal of the… | `packages/agent-factory/src/wave-graph/waiting.ts:88-93` |
| [`waveWaitText`](#interface-waveWaitText) | function | ×1 | ×1 | Why a wave waits whose next step, its start or its merge, the upstreams `holding` hold back, as a sentence; null… | `packages/agent-factory/src/wave-graph/waiting.ts:106-110` |
| [`Dependent`](#interface-Dependent) | type | ×0 | ×0 | A wave or task. `own`: its judgement by itself; null while what it waits for decides. | `packages/agent-factory/src/wave-graph/waiting.ts:22` |

<a id="interface-unheld"></a>

**`unheld`** · `packages/agent-factory/src/wave-graph/waiting.ts:25` · constant · ×3 files · ×12 uses

```ts
export const unheld
```

The judgement of a node that nothing holds back.

<a id="interface-stuckBy"></a>

**`stuckBy`** · `packages/agent-factory/src/wave-graph/waiting.ts:27` · constant · ×2 files · ×11 uses

```ts
export const stuckBy
```

<a id="interface-AwaitedNode"></a>

**`AwaitedNode`** · `packages/agent-factory/src/wave-graph/waiting.ts:20` · type · ×1 files · ×1 uses

```ts
export type AwaitedNode
```

An obstacle that is a node itself, whose own judgement tells whether it goes on.

<a id="interface-Judgement"></a>

**`Judgement`** · `packages/agent-factory/src/wave-graph/waiting.ts:13` · type · ×1 files · ×3 uses

```ts
export type Judgement
```

<a id="interface-Obstacle"></a>

**`Obstacle`** · `packages/agent-factory/src/wave-graph/waiting.ts:18` · type · ×1 files · ×1 uses

```ts
export type Obstacle
```

Something that holds a node back, as `why` names it; `nodeId` null: it is no node of the graph.

<a id="interface-PlanJudgement"></a>

**`PlanJudgement`** · `packages/agent-factory/src/wave-graph/waiting.ts:12` · type · ×1 files · ×5 uses

```ts
export type PlanJudgement
```

<a id="interface-awaitedUpstream"></a>

**`awaitedUpstream`** · `packages/agent-factory/src/wave-graph/waiting.ts:74-82` · function · ×1 files · ×1 uses

```ts
export function awaitedUpstream(upstream: Upstream, nodeIds: ReadonlySet<string>): AwaitedNode | Obstacle
```

What the upstream holds back with; `nodeIds`: the waves that are nodes.

<a id="interface-judgeDependents"></a>

**`judgeDependents`** · `packages/agent-factory/src/wave-graph/waiting.ts:45-66` · function · ×1 files · ×2 uses

```ts
export function judgeDependents(dependents: readonly Dependent[]): Map<string, Judgement>
```

The judgement of each dependent by id, those without one of their own along what they wait for.

<a id="interface-judgeHeldPlan"></a>

**`judgeHeldPlan`** · `packages/agent-factory/src/wave-graph/waiting.ts:99-103` · function · ×1 files · ×2 uses

```ts
export function judgeHeldPlan(holding: readonly Upstream[]): PlanJudgement
```

The judgement of a started plan that the upstreams `holding`, at least one, alone hold back. `why` names those standing
still alone, `waitsFor` the waves of all, also ones that are no node of the graph.

<a id="interface-lostUpstreamText"></a>

**`lostUpstreamText`** · `packages/agent-factory/src/wave-graph/waiting.ts:113-118` · function · ×1 files · ×1 uses

```ts
export function lostUpstreamText(wave: { tag: string; specifications?: readonly string[] }, upstream: Upstream): string
```

What the supervisor of `wave` is told of a lost upstream. It names the upstream wave by its id too: a second wave of the goal that is cancelled is told again.

<a id="interface-rootUpstreams"></a>

**`rootUpstreams`** · `packages/agent-factory/src/wave-graph/waiting.ts:88-93` · function · ×1 files · ×1 uses

```ts
export function rootUpstreams<Wave extends UpstreamWave>(planName: string, holding: readonly Upstream<Wave>[]): Upstream<Wave>[]
```

Of the upstreams that hold back the steps of the plan `planName`, those it waits for in the end: a wave or goal of the
plan itself that goes on by itself is held back too, by what is named beside it. All when there is no other.

<a id="interface-waveWaitText"></a>

**`waveWaitText`** · `packages/agent-factory/src/wave-graph/waiting.ts:106-110` · function · ×1 files · ×1 uses

```ts
export function waveWaitText(step: "start" | "merge", holding: readonly Upstream[]): string | null
```

Why a wave waits whose next step, its start or its merge, the upstreams `holding` hold back, as a sentence; null without any.

<a id="interface-Dependent"></a>

**`Dependent`** · `packages/agent-factory/src/wave-graph/waiting.ts:22` · type · ×0 files · ×0 uses

```ts
export type Dependent
```

A wave or task. `own`: its judgement by itself; null while what it waits for decides.
