# `packages/agent-factory/src/views/view-fixtures.ts`

Ready-made example data for the factory's tests, and the sample answers that guard its published answer format.

Tests take tasks, waves, plans, agents, proofs and workspaces from here. The same fixtures make one full sample answer for each of ten published actions, and a second one of the slim brainstorm. From these a shape file is derived that catches a breaking change of an answer whose version was not raised.

Consumes:
- The factory's own pure builders (agents table, brainstorm and work graphs, insights), so most samples match real answers
- The answer versions
- For the factory tree of a session: the state files of the test that asks for it

Provides:
- Default views with overridable fields for tests
- The factory tree of a session as its Pi panel draws it, also over all its waves
- One sample each of the wave list, brainstorm (whole and slim), brainstorm details, plan, insights, one workspace, the workspace list, the figures export and the two review exports; the other published answers, `map.agentView` among them, have none
- The rule that regenerates the shape file

Invariants:
- Samples are deterministic (fixed ids and clock) and JSON-safe
- With an unchanged version the committed key paths and types stay and new ones are added, so a removed or retyped path keeps failing; only a raised version replaces them, a lowered one is refused

Facts:
- After a change here run `scripts/answer-samples.ts`: it writes `answer-samples.ts`, `answer-shapes.json` and the JSON samples of the figures and review exports
- The samples of workspaces, `figures.export` and the review exports are typed by hand, so no builder keeps them like real answers
- Sample values fix the committed types: a workspace's `releasesAt` is a string here although the factory answers null
- Agents, commands and optional objects in the samples carry known figures on purpose: a path sampled only as null is committed as null, and a value there later counts as retyped
- The figures export sample pairs a merged, covered wave where the figures are known with a cancelled, uncovered one where those that may be unknown are null
- The review export samples use the review ids of the figures export sample, among them its workspace reviews, and include a review with no recorded text
- Only the first wave of the insights sample has wake-ups, machine facts and kept task times; the second shows how a wave kept before them reads, with one launch by an earlier release so that the sample's comparison has a wave on both sides
- A wave that stands still is in the wave list's `waves` alone, not in its plan
- The insights sample's standstill figure is written in by hand, since neither of its waves stood still and its key paths would be missing from the shape
- A single workspace answer carries no version field; its version is taken from the version table
- The slim and the details sample come from the brainstorm sample with its building plan marked done, since the whole sample has no ended plan; its plan nodes there wait for nothing, else the slim answer would keep a wave of the ended plan and its committed shape hold more than plans
- That launch lies before the sample's machine window on purpose: its unmeasured usage would commit machine figures as null

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/agents/tool-failures.ts`](../agents/tool-failures.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](../plan/brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](../plan/work-graph.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/views/brainstorm-settled.ts`](brainstorm-settled.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](plan-answer.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](view-rows.ts.md)
- [`packages/agent-factory/src/wave-graph/waiting.ts`](../wave-graph/waiting.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/scripts/answer-samples.ts`](../../scripts/answer-samples.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AnswerShapes`](#interface-AnswerShapes) | type | ×1 | ×1 | The shape file `answer-shapes.json`: one shape per action. | `packages/agent-factory/src/views/view-fixtures.ts:1006` |
| [`answerSamples`](#interface-answerSamples) | function | ×1 | ×1 | One full answer of each published action, and a slim `brainstorm.get`, over one fixture brainstorm, plan, waves and… | `packages/agent-factory/src/views/view-fixtures.ts:985-1001` |
| [`regeneratedShapes`](#interface-regeneratedShapes) | function | ×1 | ×1 | The shape file after regenerating it from the samples' shapes (contract `answer-version`): | `packages/agent-factory/src/views/view-fixtures.ts:1037-1045` |
| [`sampleShapes`](#interface-sampleShapes) | function | ×1 | ×1 | The shape of each published sample, as JSON carries it; a `workspaces.get` view carries no version of its own. | `packages/agent-factory/src/views/view-fixtures.ts:1025-1029` |
| [`AnswerShape`](#interface-AnswerShape) | type | ×0 | ×0 | An answer's shape: its version and each key path (`waves[].tasks[].key`) to the JSON types seen there, sorted and… | `packages/agent-factory/src/views/view-fixtures.ts:1004` |
| [`EMPTY_TABLE`](#interface-EMPTY_TABLE) | constant | ×0 | ×0 | A kept wave's table without agents, for fixtures whose readers ignore it. | `packages/agent-factory/src/views/view-fixtures.ts:32` |
| [`FINDINGS`](#interface-FINDINGS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:202` |
| [`NOW`](#interface-NOW) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:229` |
| [`PLAN`](#interface-PLAN) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:228` |
| [`SESSION`](#interface-SESSION) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:30` |
| [`TASK_ID`](#interface-TASK_ID) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:28` |
| [`WAVE_ID`](#interface-WAVE_ID) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:29` |
| [`agent`](#interface-agent) | function | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:231-252` |
| [`answerPaths`](#interface-answerPaths) | function | ×0 | ×0 | Every key path of a JSON answer to its types; the elements of an array merge into one shape under `[]`. | `packages/agent-factory/src/views/view-fixtures.ts:1013-1022` |
| [`planView`](#interface-planView) | function | ×0 | ×0 | A plan whose architect's one turn ended done; `usage` holds the architect's cost. | `packages/agent-factory/src/views/view-fixtures.ts:277-288` |
| [`proof`](#interface-proof) | function | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:206-226` |
| [`review`](#interface-review) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:186-196` |
| [`task`](#interface-task) | function | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:34-72` |
| [`wave`](#interface-wave) | function | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:93-134` |
| [`waveFold`](#interface-waveFold) | function | ×0 | ×0 | An ended wave as its fold keeps it: merged at `spent.since`, with its kept record of one done task and its coder. | `packages/agent-factory/src/views/view-fixtures.ts:139-184` |
| [`waveLook`](#interface-waveLook) | function | ×0 | ×0 | A wave's look as the tree reads it: the default wave with an agent of each type (orchestrator, reviewer, a coder per… | `packages/agent-factory/src/views/view-fixtures.ts:255-274` |
| [`waveTask`](#interface-waveTask) | constant | ×0 | ×0 |  | `packages/agent-factory/src/views/view-fixtures.ts:75-91` |
| [`workspace`](#interface-workspace) | function | ×0 | ×0 | An open workspace refused at its gates, its fields apart from `over`. | `packages/agent-factory/src/views/view-fixtures.ts:637-639` |

<a id="interface-AnswerShapes"></a>

**`AnswerShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:1006` · type · ×1 files · ×1 uses

```ts
export type AnswerShapes
```

The shape file `answer-shapes.json`: one shape per action.

<a id="interface-answerSamples"></a>

**`answerSamples`** · `packages/agent-factory/src/views/view-fixtures.ts:985-1001` · function · ×1 files · ×1 uses

```ts
export function answerSamples(): AnswerSamples
```

One full answer of each published action, and a slim `brainstorm.get`, over one fixture brainstorm, plan, waves and workspaces.

<a id="interface-regeneratedShapes"></a>

**`regeneratedShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:1037-1045` · function · ×1 files · ×1 uses

```ts
export function regeneratedShapes(committed: AnswerShapes, fresh: AnswerShapes): AnswerShapes
```

The shape file after regenerating it from the samples' shapes (contract `answer-version`):
- Same version: the committed paths stay as they are, so a removed or retyped path keeps failing the check; new paths are added
- Raised version, or an action not committed yet: the samples' shape replaces the entry
- Lowered version: refused

<a id="interface-sampleShapes"></a>

**`sampleShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:1025-1029` · function · ×1 files · ×1 uses

```ts
export function sampleShapes(samples: AnswerSamples): AnswerShapes
```

The shape of each published sample, as JSON carries it; a `workspaces.get` view carries no version of its own.

<a id="interface-AnswerShape"></a>

**`AnswerShape`** · `packages/agent-factory/src/views/view-fixtures.ts:1004` · type · ×0 files · ×0 uses

```ts
export type AnswerShape
```

An answer's shape: its version and each key path (`waves[].tasks[].key`) to the JSON types seen there, sorted and joined by `|`.

<a id="interface-EMPTY_TABLE"></a>

**`EMPTY_TABLE`** · `packages/agent-factory/src/views/view-fixtures.ts:32` · constant · ×0 files · ×0 uses

```ts
export const EMPTY_TABLE: WaveTable
```

A kept wave's table without agents, for fixtures whose readers ignore it.

<a id="interface-FINDINGS"></a>

**`FINDINGS`** · `packages/agent-factory/src/views/view-fixtures.ts:202` · constant · ×0 files · ×0 uses

```ts
export const FINDINGS
```

<a id="interface-NOW"></a>

**`NOW`** · `packages/agent-factory/src/views/view-fixtures.ts:229` · constant · ×0 files · ×0 uses

```ts
export const NOW
```

<a id="interface-PLAN"></a>

**`PLAN`** · `packages/agent-factory/src/views/view-fixtures.ts:228` · constant · ×0 files · ×0 uses

```ts
export const PLAN
```

<a id="interface-SESSION"></a>

**`SESSION`** · `packages/agent-factory/src/views/view-fixtures.ts:30` · constant · ×0 files · ×0 uses

```ts
export const SESSION
```

<a id="interface-TASK_ID"></a>

**`TASK_ID`** · `packages/agent-factory/src/views/view-fixtures.ts:28` · constant · ×0 files · ×0 uses

```ts
export const TASK_ID
```

<a id="interface-WAVE_ID"></a>

**`WAVE_ID`** · `packages/agent-factory/src/views/view-fixtures.ts:29` · constant · ×0 files · ×0 uses

```ts
export const WAVE_ID
```

<a id="interface-agent"></a>

**`agent`** · `packages/agent-factory/src/views/view-fixtures.ts:231-252` · function · ×0 files · ×0 uses

```ts
export function agent(over: Partial<AgentRow> & Pick<AgentRow, "id" | "type">): AgentRow
```

<a id="interface-answerPaths"></a>

**`answerPaths`** · `packages/agent-factory/src/views/view-fixtures.ts:1013-1022` · function · ×0 files · ×0 uses

```ts
export function answerPaths(answer: unknown): Record<string, string>
```

Every key path of a JSON answer to its types; the elements of an array merge into one shape under `[]`.

<a id="interface-planView"></a>

**`planView`** · `packages/agent-factory/src/views/view-fixtures.ts:277-288` · function · ×0 files · ×0 uses

```ts
export function planView(over: Partial<PlanView> = {}): PlanView
```

A plan whose architect's one turn ended done; `usage` holds the architect's cost.

<a id="interface-proof"></a>

**`proof`** · `packages/agent-factory/src/views/view-fixtures.ts:206-226` · function · ×0 files · ×0 uses

```ts
export function proof(over: Partial<ProofView> = {}): ProofView
```

<a id="interface-review"></a>

**`review`** · `packages/agent-factory/src/views/view-fixtures.ts:186-196` · constant · ×0 files · ×0 uses

```ts
export const review
```

<a id="interface-task"></a>

**`task`** · `packages/agent-factory/src/views/view-fixtures.ts:34-72` · function · ×0 files · ×0 uses

```ts
export function task(over: Partial<TaskView> = {}): TaskView
```

<a id="interface-wave"></a>

**`wave`** · `packages/agent-factory/src/views/view-fixtures.ts:93-134` · function · ×0 files · ×0 uses

```ts
export function wave(over: Partial<WaveView> = {}): WaveView
```

<a id="interface-waveFold"></a>

**`waveFold`** · `packages/agent-factory/src/views/view-fixtures.ts:139-184` · function · ×0 files · ×0 uses

```ts
export function waveFold(over: Partial<EndedFold> = {}): EndedFold
```

An ended wave as its fold keeps it: merged at `spent.since`, with its kept record of one done task and its coder.

<a id="interface-waveLook"></a>

**`waveLook`** · `packages/agent-factory/src/views/view-fixtures.ts:255-274` · function · ×0 files · ×0 uses

```ts
export function waveLook(over: Partial<TreeWave> = {}): TreeWave
```

A wave's look as the tree reads it: the default wave with an agent of each type (orchestrator, reviewer, a coder per started task, a scout).

<a id="interface-waveTask"></a>

**`waveTask`** · `packages/agent-factory/src/views/view-fixtures.ts:75-91` · constant · ×0 files · ×0 uses

```ts
export const waveTask
```

<a id="interface-workspace"></a>

**`workspace`** · `packages/agent-factory/src/views/view-fixtures.ts:637-639` · function · ×0 files · ×0 uses

```ts
export function workspace(over: Partial<WorkspaceView> = {}): WorkspaceView
```

An open workspace refused at its gates, its fields apart from `over`.
