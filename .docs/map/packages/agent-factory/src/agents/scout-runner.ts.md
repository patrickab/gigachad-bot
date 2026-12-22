# `packages/agent-factory/src/agents/scout-runner.ts`

`bun scout-runner.ts <scout dir>`: one scout's detached runner (`scouts.ts` spawns it).

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](context-map.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](map-use.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](prompts.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](scouts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/pi-slot-host.ts`](../pool/pi-slot-host.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`scoutBrief`](#interface-scoutBrief) | function | ×0 | ×0 | The scout's brief: the declaration's parts, filled with the map of the directories it may write (the index of… | `packages/agent-factory/src/agents/scout-runner.ts:69-77` |

<a id="interface-scoutBrief"></a>

**`scoutBrief`** · `packages/agent-factory/src/agents/scout-runner.ts:69-77` · function · ×0 files · ×0 uses

```ts
export async function scoutBrief(declaration: ScoutDeclaration, root: string): Promise<ComposedPrompt & { delivered: DeliveredOverview[] }>
```

The scout's brief: the declaration's parts, filled with the map of the directories it may write (the index of
directories and their description views at its declaration's commit), concern, numbered questions and the report
budget of its length; and the overviews it delivered.
