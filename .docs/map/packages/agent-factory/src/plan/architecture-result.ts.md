# `packages/agent-factory/src/plan/architecture-result.ts`

Checks what a plan's architect hands over: decisions, contracts, the plan's commit message, paths and goal conflicts.

The shape of the hand-over is the `architect_done` contract in `agents/contracts`; this check adds what a schema cannot express. It runs when the architect calls the tool, so the architect can still correct a refused call.

Consumes:
- The `architect_done` contract of `agent-definitions/contracts`
- The thread's `architectPlan` value, which names the plan store whose contracts, central branch and brainstorm are looked up
- The check of a goal's or plan's commit message (`task/commitmsg.ts`)
- The specifications of the repository's brainstorm, for the goals a conflict names

Provides:
- A refusal for a blank decision or reason, a contract name the store lacks, a missing commit message or one no commit may carry, a blank or repeated path in a specification's `reads` and a goal conflict that names no specification of the brainstorm
- For an accepted call, a note naming the paths of `reads` that the plan's central branch lacks, which count as new

Facts:
- The commit message is optional in the schema, for stored records, and demanded only here; the runner relies on that
- The specification ids of the `specifications` list are not checked here; only those of `goal_conflicts` are
- The proposals are not checked
- A path of `reads` that does not exist is accepted, not refused

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/agents/hand-over.ts`](../agents/hand-over.ts.md)
- [`packages/agent-factory/src/agents/reads.ts`](../agents/reads.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestration-closing.ts`](../wave/orchestration-closing.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`checkArchitectDone`](#interface-checkArchitectDone) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/architecture-result.ts:19-33` |

<a id="interface-checkArchitectDone"></a>

**`checkArchitectDone`** · `packages/agent-factory/src/plan/architecture-result.ts:19-33` · constant · ×1 files · ×1 uses

```ts
export const checkArchitectDone
```
