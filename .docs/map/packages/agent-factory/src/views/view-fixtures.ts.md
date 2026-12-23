# `packages/agent-factory/src/views/view-fixtures.ts`

Fixture views for the tests of the agent view and the cards: one full view per action, as `callAction` answers it.

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](../plan/brainstorm-graph.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/tool-failures.ts`](../stats/tool-failures.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](plan-answer.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](view-rows.ts.md)
- [`packages/agent-factory/src/wave/gates-prove.ts`](../wave/gates-prove.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/scripts/answer-samples.ts`](../../scripts/answer-samples.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AnswerShapes`](#interface-AnswerShapes) | type | ×1 | ×1 | The shape file `answer-shapes.json`: one shape per action. | `packages/agent-factory/src/views/view-fixtures.ts:513` |
| [`answerSamples`](#interface-answerSamples) | function | ×1 | ×1 | One full answer of each published action, over one fixture brainstorm, plan, waves and workspaces. | `packages/agent-factory/src/views/view-fixtures.ts:498-508` |
| [`regeneratedShapes`](#interface-regeneratedShapes) | function | ×1 | ×1 | The shape file after regenerating it from the samples' shapes (contract `answer-version`): | `packages/agent-factory/src/views/view-fixtures.ts:544-552` |
| [`sampleShapes`](#interface-sampleShapes) | function | ×1 | ×1 | The shape of each published sample, as JSON carries it; a `workspaces.get` view carries no version of its own. | `packages/agent-factory/src/views/view-fixtures.ts:532-536` |
| [`AnswerShape`](#interface-AnswerShape) | type | ×0 | ×0 | An answer's shape: its version and each key path (`waves[].tasks[].key`) to the JSON types seen there, sorted and… | `packages/agent-factory/src/views/view-fixtures.ts:511` |
| [`EMPTY_TABLE`](#interface-EMPTY_TABLE) | constant | ×0 | ×0 | A kept wave's table without agents, for fixtures whose readers ignore it. | `packages/agent-factory/src/views/view-fixtures.ts:25` |
| [`FINDINGS`](#interface-FINDINGS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:186-189` |
| [`NOW`](#interface-NOW) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:216` |
| [`PLAN`](#interface-PLAN) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:215` |
| [`SESSION`](#interface-SESSION) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:23` |
| [`TASK_ID`](#interface-TASK_ID) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:21` |
| [`WAVE_ID`](#interface-WAVE_ID) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:22` |
| [`agent`](#interface-agent) | function | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:218-239` |
| [`answerPaths`](#interface-answerPaths) | function | ×0 | ×0 | Every key path of a JSON answer to its types; the elements of an array merge into one shape under `[]`. | `packages/agent-factory/src/views/view-fixtures.ts:520-529` |
| [`planView`](#interface-planView) | function | ×0 | ×0 | A plan whose architect's one turn ended done; `usage` holds the architect's cost. | `packages/agent-factory/src/views/view-fixtures.ts:264-275` |
| [`proof`](#interface-proof) | function | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:193-213` |
| [`review`](#interface-review) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:174-184` |
| [`task`](#interface-task) | function | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:27-65` |
| [`wave`](#interface-wave) | function | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:86-125` |
| [`waveFold`](#interface-waveFold) | function | ×0 | ×0 | An ended wave as its fold keeps it: merged at `spent.since`, with its kept record of one done task and its coder. | `packages/agent-factory/src/views/view-fixtures.ts:130-172` |
| [`waveLook`](#interface-waveLook) | function | ×0 | ×0 | A wave's look as the tree reads it: the default wave with an agent of each type (orchestrator, reviewer, a coder per… | `packages/agent-factory/src/views/view-fixtures.ts:242-261` |
| [`waveTask`](#interface-waveTask) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:68-84` |
| [`workspace`](#interface-workspace) | function | ×0 | ×0 | An open workspace refused at its gates, its fields apart from `over`. | `packages/agent-factory/src/views/view-fixtures.ts:461-463` |

<a id="interface-AnswerShapes"></a>

**`AnswerShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:513` · type · ×1 files · ×1 uses

```ts
export type AnswerShapes
```

The shape file `answer-shapes.json`: one shape per action.

<a id="interface-answerSamples"></a>

**`answerSamples`** · `packages/agent-factory/src/views/view-fixtures.ts:498-508` · function · ×1 files · ×1 uses

```ts
export function answerSamples(): AnswerSamples
```

One full answer of each published action, over one fixture brainstorm, plan, waves and workspaces.

<a id="interface-regeneratedShapes"></a>

**`regeneratedShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:544-552` · function · ×1 files · ×1 uses

```ts
export function regeneratedShapes(committed: AnswerShapes, fresh: AnswerShapes): AnswerShapes
```

The shape file after regenerating it from the samples' shapes (contract `answer-version`):
- Same version: the committed paths stay as they are, so a removed or retyped path keeps failing the check; new paths are added
- Raised version, or an action not committed yet: the samples' shape replaces the entry
- Lowered version: refused

<a id="interface-sampleShapes"></a>

**`sampleShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:532-536` · function · ×1 files · ×1 uses

```ts
export function sampleShapes(samples: AnswerSamples): AnswerShapes
```

The shape of each published sample, as JSON carries it; a `workspaces.get` view carries no version of its own.

<a id="interface-AnswerShape"></a>

**`AnswerShape`** · `packages/agent-factory/src/views/view-fixtures.ts:511` · type · ×0 files · ×0 uses

```ts
export type AnswerShape
```

An answer's shape: its version and each key path (`waves[].tasks[].key`) to the JSON types seen there, sorted and joined by `|`.

<a id="interface-EMPTY_TABLE"></a>

**`EMPTY_TABLE`** · `packages/agent-factory/src/views/view-fixtures.ts:25` · constant · ×0 files · ×0 uses

```ts
export const EMPTY_TABLE: WaveTable
```

A kept wave's table without agents, for fixtures whose readers ignore it.

<a id="interface-FINDINGS"></a>

**`FINDINGS`** · `packages/agent-factory/src/views/view-fixtures.ts:186-189` · constant · ×0 files · ×0 uses

```ts
export const FINDINGS: WaveView["reviews"][number]["findings"]
```

<a id="interface-NOW"></a>

**`NOW`** · `packages/agent-factory/src/views/view-fixtures.ts:216` · constant · ×0 files · ×0 uses

```ts
export const NOW
```

<a id="interface-PLAN"></a>

**`PLAN`** · `packages/agent-factory/src/views/view-fixtures.ts:215` · constant · ×0 files · ×0 uses

```ts
export const PLAN
```

<a id="interface-SESSION"></a>

**`SESSION`** · `packages/agent-factory/src/views/view-fixtures.ts:23` · constant · ×0 files · ×0 uses

```ts
export const SESSION
```

<a id="interface-TASK_ID"></a>

**`TASK_ID`** · `packages/agent-factory/src/views/view-fixtures.ts:21` · constant · ×0 files · ×0 uses

```ts
export const TASK_ID
```

<a id="interface-WAVE_ID"></a>

**`WAVE_ID`** · `packages/agent-factory/src/views/view-fixtures.ts:22` · constant · ×0 files · ×0 uses

```ts
export const WAVE_ID
```

<a id="interface-agent"></a>

**`agent`** · `packages/agent-factory/src/views/view-fixtures.ts:218-239` · function · ×0 files · ×0 uses

```ts
export function agent(over: Partial<AgentRow> & Pick<AgentRow, "id" | "type">): AgentRow
```

<a id="interface-answerPaths"></a>

**`answerPaths`** · `packages/agent-factory/src/views/view-fixtures.ts:520-529` · function · ×0 files · ×0 uses

```ts
export function answerPaths(answer: unknown): Record<string, string>
```

Every key path of a JSON answer to its types; the elements of an array merge into one shape under `[]`.

<a id="interface-planView"></a>

**`planView`** · `packages/agent-factory/src/views/view-fixtures.ts:264-275` · function · ×0 files · ×0 uses

```ts
export function planView(over: Partial<PlanView> = {}): PlanView
```

A plan whose architect's one turn ended done; `usage` holds the architect's cost.

<a id="interface-proof"></a>

**`proof`** · `packages/agent-factory/src/views/view-fixtures.ts:193-213` · function · ×0 files · ×0 uses

```ts
export function proof(over: Partial<ProofView> = {}): ProofView
```

<a id="interface-review"></a>

**`review`** · `packages/agent-factory/src/views/view-fixtures.ts:174-184` · constant · ×0 files · ×0 uses

```ts
export const review
```

<a id="interface-task"></a>

**`task`** · `packages/agent-factory/src/views/view-fixtures.ts:27-65` · function · ×0 files · ×0 uses

```ts
export function task(over: Partial<TaskView> = {}): TaskView
```

<a id="interface-wave"></a>

**`wave`** · `packages/agent-factory/src/views/view-fixtures.ts:86-125` · function · ×0 files · ×0 uses

```ts
export function wave(over: Partial<WaveView> = {}): WaveView
```

<a id="interface-waveFold"></a>

**`waveFold`** · `packages/agent-factory/src/views/view-fixtures.ts:130-172` · function · ×0 files · ×0 uses

```ts
export function waveFold(over: Partial<EndedFold> = {}): EndedFold
```

An ended wave as its fold keeps it: merged at `spent.since`, with its kept record of one done task and its coder.

<a id="interface-waveLook"></a>

**`waveLook`** · `packages/agent-factory/src/views/view-fixtures.ts:242-261` · function · ×0 files · ×0 uses

```ts
export function waveLook(over: Partial<TreeWave> = {}): TreeWave
```

A wave's look as the tree reads it: the default wave with an agent of each type (orchestrator, reviewer, a coder per started task, a scout).

<a id="interface-waveTask"></a>

**`waveTask`** · `packages/agent-factory/src/views/view-fixtures.ts:68-84` · constant · ×0 files · ×0 uses

```ts
export const waveTask
```

<a id="interface-workspace"></a>

**`workspace`** · `packages/agent-factory/src/views/view-fixtures.ts:461-463` · function · ×0 files · ×0 uses

```ts
export function workspace(over: Partial<WorkspaceView> = {}): WorkspaceView
```

An open workspace refused at its gates, its fields apart from `over`.
