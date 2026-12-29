# `packages/agent-factory/src/notify/planner-report.ts`

Tells supervising sessions how a planner run changed the goals of their plans, why and how to object.

The planner is an agent run that rearranges the goal graph across plans, so each affected supervisor has to hear of it. After a run, this file sends each one a message of the repository's pool from the planner's address.

Consumes:
- The specification log alone: writes by `planner` whose reason ends with the run's mark, as `plan/graph-apply.ts` writes them
- Who supervises each live plan, and the link rules of `wave-graph/goal-links.ts`
- The factory's message client to post into the pool

Provides:
- One message per supervisor with the net changes of its plans and their reasons
- What cannot be told is logged and keeps nothing else from being told

Invariants:
- A change is the net difference the run's own writes made: what it changed back, and what others wrote, is none
- Writes with consecutive seqs are compared as one, so a batch is judged on its end state
- A message's id is derived from run and supervisor, so a repeated report stores none twice

Facts:
- Only moves between plans and changes of links are told; a goal that a group of writes adds or removes gets no line from that group
- A moved goal is told to both plans
- Plan names are not unique, so the latest live plan of a name is told; a plan without a supervising session is only logged

## Directory

- [`packages/agent-factory/src/notify/`](../notify.md)

## Imports

- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](../plan/plan-supervisors.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/planner-runner.ts`](../plan/planner-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reportPlannerChanges`](#interface-reportPlannerChanges) | function | ×1 | ×1 | Tells each supervisor of the plans run `run` changed what changed there and why; none changed: tells nobody. `log`: the… | `packages/agent-factory/src/notify/planner-report.ts:157-177` |

<a id="interface-reportPlannerChanges"></a>

**`reportPlannerChanges`** · `packages/agent-factory/src/notify/planner-report.ts:157-177` · function · ×1 files · ×1 uses

```ts
export async function reportPlannerChanges(repo: string, run: string, log: (text: string) => void): Promise<void>
```

Tells each supervisor of the plans run `run` changed what changed there and why; none changed: tells nobody. `log`: the runner's log.
