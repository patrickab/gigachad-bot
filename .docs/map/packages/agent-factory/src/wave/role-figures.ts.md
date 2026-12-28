# `packages/agent-factory/src/wave/role-figures.ts`

Computes per agent role how a wave went: lines changed, review time, tasks cut, review findings, tokens per report.

These figures fill the role columns of a wave's agent table, which compares what coders, orchestrator, reviewer and scouts achieved. They are computed from the wave's records and git when the table is assembled in wave-table.ts, which adds the figures that need session data.

Consumes:
- The wave's log and record: tasks, reviews and what each orchestrator turn worked on
- The orchestrator's session turns with their tool calls
- A task's state spans, as the table's assembly rebuilt them
- Git trees and merged commits in the repository, for line counts and changed files
- The agents' contracts for the severities of findings and which of them reject

Provides:
- One set of figures per role: coder or documenter, orchestrator, reviewer and scout
- How long a task waited for its reviews and was under review

Invariants:
- Nothing is stored here: every figure must be derivable from existing records and git
- A figure whose git objects are gone is null, never zero

Facts:
- A finding carried over into a later review is counted only in the review that found it
- Review time ends at the round's verdict: a task stays in its reviewing state while an approval is held for the tasks it is stacked on
- A relay turn counts as having changed the plan when it made any factory or contract_write call, whatever the call did or whether it was refused
- A critical or high finding that a rejected task review found counts as leading to a change when the tree of the task's next review differs in the finding's file, whatever the change was
- One missing tree makes the led-to-change figure null for the whole wave, while the total of findings still counts
- The longest chain counts only waits between tasks the orchestrator itself added

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/wave-flow.ts`](../agents/wave-flow.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/wave-table.ts`](wave-table.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`coderFigures`](#interface-coderFigures) | function | ×1 | ×1 | A coder's (or documenter's) lines changed by its merged commit and its rounds after the first. | `packages/agent-factory/src/wave/role-figures.ts:30-37` |
| [`orchestratorFigures`](#interface-orchestratorFigures) | function | ×1 | ×1 | The orchestrator's tasks cut by its `waves.add` calls, their longest `after` chain and its relay turns by outcome. | `packages/agent-factory/src/wave/role-figures.ts:51-57` |
| [`reviewMs`](#interface-reviewMs) | function | ×1 | ×1 | The ms from each `reviewing` span's start to the first of its task's `verdicts` (reviews and passes) after it, else to… | `packages/agent-factory/src/wave/role-figures.ts:40-48` |
| [`reviewerFigures`](#interface-reviewerFigures) | function | ×1 | ×1 | The reviewer's findings, each counted in the review that found it, verdicts and tokens over the wave's task and wave… | `packages/agent-factory/src/wave/role-figures.ts:75-86` |
| [`scoutFigures`](#interface-scoutFigures) | function | ×1 | ×1 | A scout's tokens for its one report; null without a report or a known usage. | `packages/agent-factory/src/wave/role-figures.ts:110-113` |

<a id="interface-coderFigures"></a>

**`coderFigures`** · `packages/agent-factory/src/wave/role-figures.ts:30-37` · function · ×1 files · ×1 uses

```ts
export async function coderFigures(task: Pick<TaskView, "repo" | "merged" | "rounds">): Promise<Pick<CoderFigures, "linesChanged" | "rounds">>
```

A coder's (or documenter's) lines changed by its merged commit and its rounds after the first.

<a id="interface-orchestratorFigures"></a>

**`orchestratorFigures`** · `packages/agent-factory/src/wave/role-figures.ts:51-57` · function · ×1 files · ×1 uses

```ts
export function orchestratorFigures(wave: Pick<WaveFile, "fold" | "events">, turns: WaveOrchestrator["turns"]): Pick<OrchestratorFigures, "tasksCut" | "longestChain" | "relays">
```

The orchestrator's tasks cut by its `waves.add` calls, their longest `after` chain and its relay turns by outcome.

<a id="interface-reviewMs"></a>

**`reviewMs`** · `packages/agent-factory/src/wave/role-figures.ts:40-48` · function · ×1 files · ×1 uses

```ts
export function reviewMs(states: FlowTask["states"], verdicts: readonly { at: string }[]): number
```

The ms from each `reviewing` span's start to the first of its task's `verdicts` (reviews and passes) after it, else to the span's end.

<a id="interface-reviewerFigures"></a>

**`reviewerFigures`** · `packages/agent-factory/src/wave/role-figures.ts:75-86` · function · ×1 files · ×1 uses

```ts
export async function reviewerFigures(repo: string, fold: Pick<WaveFold, "reviews" | "taskReviews">): Promise<ReviewerFigures>
```

The reviewer's findings, each counted in the review that found it, verdicts and tokens over the wave's task and wave reviews; `repo` holds their trees.

<a id="interface-scoutFigures"></a>

**`scoutFigures`** · `packages/agent-factory/src/wave/role-figures.ts:110-113` · function · ×1 files · ×1 uses

```ts
export function scoutFigures(scout: Pick<ScoutView, "report" | "usage">): ScoutFigures
```

A scout's tokens for its one report; null without a report or a known usage.
