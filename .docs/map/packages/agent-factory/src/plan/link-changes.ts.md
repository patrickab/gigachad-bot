# `packages/agent-factory/src/plan/link-changes.ts`

Makes the factory act at once when goal links, a goal's plan or a plan's missing commit message change.

Without it, a freed or newly blocked wave, or a landing that waited for its plan's commit message, would only be noticed at the next sweep of due plans. It wraps writes of the brainstorm, wakes the runners and due plans concerned, and tells writer and supervisor about code that still lands or a plan that can no longer land.

Consumes:
- The specification and plan records before and after a write
- Waves of plan stores, plan states and git ancestry of merged commits
- The due plans (`plan-due.ts`) and wave runners to wake

Provides:
- `withLinksChanged`: runs a write, then acts on the goals whose links or plan changed, also when the write throws after writing; returns notes for the writer
- The same wrapper runs the due plans when a plan that had no commit message has one now
- `linksChanged`: wakes the runners of the goals' open waves and the due plans; safe to repeat

Invariants:
- Nothing here undoes or fails the write: failures are recorded as tool failures of the factory
- `linksChanged` only wakes what decides for itself, so a lost call is made up for by the sweep

Facts:
- In a sandbox call the open waves are not woken, only the due plans
- A removed link from a merged wave takes no code back out: the branch is not rewritten, and the note names the code that still lands with the plan
- That note is only given when the unlinked goal is of another plan and its merged code is in this wave's merge but not yet in the plan's target
- A deleted goal that another goal links to holds that plan back; after its wave merged, no runner reports it, so it is told here with an attention card
- If acting on the changes fails, the writer gets no notes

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
| [`withLinksChanged`](#interface-withLinksChanged) | function | ×2 | ×2 | Runs `write`, one write of the brainstorm, then `linksChanged` for the goals whose links or plan it changed, and wakes… | `packages/agent-factory/src/plan/link-changes.ts:46-61` |
| [`linksChanged`](#interface-linksChanged) | function | ×0 | ×0 | Lets the factory act on changed links or plan names of these goals. Called after the write; safe to repeat. | `packages/agent-factory/src/plan/link-changes.ts:34-40` |

<a id="interface-withLinksChanged"></a>

**`withLinksChanged`** · `packages/agent-factory/src/plan/link-changes.ts:46-61` · function · ×2 files · ×2 uses

```ts
export async function withLinksChanged<Answer>(brainstorm: Brainstorm, context: LinkContext, write: () => Promise<Answer>): Promise<{ answer: Answer; notes: string[] }>
```

Runs `write`, one write of the brainstorm, then `linksChanged` for the goals whose links or plan it changed, and wakes
a landing it gave a commit message, both also when it throws after writing. `notes`: what the writer has to know of the links it removed.

<a id="interface-linksChanged"></a>

**`linksChanged`** · `packages/agent-factory/src/plan/link-changes.ts:34-40` · function · ×0 files · ×0 uses

```ts
export async function linksChanged(brainstormRepo: string, goalIds: readonly string[], { env }: LinkContext): Promise<void>
```

Lets the factory act on changed links or plan names of these goals. Called after the write; safe to repeat.
