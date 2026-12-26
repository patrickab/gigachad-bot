# `packages/agent-factory/src/plan/link-changes.ts`

What follows a change of links between goals, or of the plan a goal belongs to (contract wave-links): the factory acts…

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/plan/graph-apply.ts`](graph-apply.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`withLinksChanged`](#interface-withLinksChanged) | function | ×3 | ×3 | Runs `write`, one write of the brainstorm, then `linksChanged` for the goals whose links or plan it changed, also when… | `packages/agent-factory/src/plan/link-changes.ts:45-58` |
| [`linksChanged`](#interface-linksChanged) | function | ×0 | ×0 | Lets the factory act on changed links or plan names of these goals. Called after the write; safe to repeat. | `packages/agent-factory/src/plan/link-changes.ts:33-39` |

<a id="interface-withLinksChanged"></a>

**`withLinksChanged`** · `packages/agent-factory/src/plan/link-changes.ts:45-58` · function · ×3 files · ×3 uses

```ts
export async function withLinksChanged<Answer>(brainstorm: Brainstorm, context: LinkContext, write: () => Promise<Answer>): Promise<{ answer: Answer; notes: string[] }>
```

Runs `write`, one write of the brainstorm, then `linksChanged` for the goals whose links or plan it changed, also when
it throws after writing. `notes`: what the writer has to know of the links it removed.

<a id="interface-linksChanged"></a>

**`linksChanged`** · `packages/agent-factory/src/plan/link-changes.ts:33-39` · function · ×0 files · ×0 uses

```ts
export async function linksChanged(brainstormRepo: string, goalIds: readonly string[], { env }: LinkContext): Promise<void>
```

Lets the factory act on changed links or plan names of these goals. Called after the write; safe to repeat.
