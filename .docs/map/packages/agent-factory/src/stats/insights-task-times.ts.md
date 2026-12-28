# `packages/agent-factory/src/stats/insights-task-times.ts`

Computes where each task's time went (queue, model, tools, tests, review) and how much of its work was discarded.

A task runs in rounds: the coder works, then checks or a review accept the result or send it back. This part of the factory's statistics splits a task's processor use and cost over those rounds, so that rework becomes visible. The statistics answer `insights` includes the result as its `taskTimes` section.

Consumes:
- The task's row in its wave's table (kept, or computed live for a wave without a kept one), for model, tool and review time and the round boundaries
- Run facts: slot waits, gate runs (checks before a merge), measured commands, launches, and agent readings ordered oldest first

Provides:
- One entry per asked task, in the order given, with its rounds and the sum of its discarded ones

Invariants:
- A command that started within a gate run of its task belongs to the gate and is not counted again
- Readings count from the launch's start, so a round's use of a launch is the difference of two readings, or the whole last reading when the launch has none before the round
- Every asked task belongs to one of the given waves; an unknown wave throws
- Times are compared as text, so all facts need the same ISO format

Facts:
- The first round is open at its start and the last at its end: the agent launches before the first round is written, and merge gates run after the last one's work
- The gate match goes by time alone: a coder's own test run that starts during a gate run counts as the gate's
- A round is discarded when the next one was triggered by gates, tests, a review or protected files; all rounds are when the task was cancelled or its wave ended without it done
- A wave kept before task times were recorded still lists its rounds, with times and costs null
- Tool time excludes the agent's own test runs and their wait for cores, and never goes below 0
- A command's wait for cores that overlaps its gate's queue time counts once
- A round without a command shows 0 processor time only when the task has measured commands and no gate ran in it, else null

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Imported by

- [`packages/agent-factory/src/stats/figures-export.ts`](figures-export.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`taskTimesOf`](#interface-taskTimesOf) | function | ×2 | ×2 |  | `packages/agent-factory/src/stats/insights-task-times.ts:39-43` |

<a id="interface-taskTimesOf"></a>

**`taskTimesOf`** · `packages/agent-factory/src/stats/insights-task-times.ts:39-43` · function · ×2 files · ×2 uses

```ts
export function taskTimesOf(tasks: readonly InsightTask[], waves: readonly InsightWave[], facts: RunFacts): TaskTime[]
```
