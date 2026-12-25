# `packages/agent-factory/src/views/wave-answers.ts`

Builds the answers to "list the waves" and "show this wave", with plans, agents, tree and brainstorm joined in.

A wave is a group of tasks built, reviewed and merged together. The listing is the factory's main overview for programs and surfaces, whole or only in the parts a caller names; the detail answer adds one wave's requests, contracts, task reviews and agent feedback.

Consumes:
- Wave looks and folded wave logs
- The tree input, or for agents and cost alone its smaller runs input, the tree and table builders and the brainstorm answer
- The orchestrator's session, from whose tool calls its written contracts and tasks are read

Provides:
- The answers of `waves.get` and `waves.list`
- The filters of a listing: repository, tag, origin session, plan, one id, open only, all, brief, parts
- With `parts` only the parts named, each as in the full answer; three short parts (wave rows, active agents, cost) come only by name

Invariants:
- Workspaces in the answer are those of the tree input when the tree is asked, so answer and tree agree
- A listed wave removed before its look is left out, and an ended wave whose kept record cannot be computed is reported as unknown; another error than an unreadable wave fails the call, also a wave of the embedded brainstorm removed before its look
- Each part and each source is computed on first use, so a part not asked for is neither built nor able to fail the call

Facts:
- A listing narrowed by id, plan or tag still reads the default wave scope, because what waits on a listed wave would be missed otherwise
- Every part about waves, agents or cost still looks at each listed wave, which is where the time goes: parts make the answer smaller, hardly cheaper
- The tree without `brief` computes the brainstorm answer even when that part is not asked, because an unreadable wave decides whether its row shows
- Only a listing by origin without id or plan adds the session's ended waves outside the window
- `brief` leaves the brainstorm's content out and names only its repository and store, so the brainstorm answer is not built
- An orchestrator appears only for a wave with a plan and after its first turn
- A wave this release cannot read is left out and named in the tree's unknown list, so an answer without the tree does not name it; when it belongs to a plan of the session's brainstorm the answer holds no brainstorm, only its reference, because a plan judged without the wave could look finished

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](../plan/feedback.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](tree-input.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](view-rows.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`listWaveAnswer`](#interface-listWaveAnswer) | function | ×1 | ×1 | `waves.list`'s answer: the full one, or with `listing.parts` only the parts it names, any other absent. | `packages/agent-factory/src/views/wave-answers.ts:56` |
| [`waveDetail`](#interface-waveDetail) | function | ×1 | ×1 | `waves.get`'s answer: the wave's view with its contracts, feedback, task reviews and each task's request and files, its… | `packages/agent-factory/src/views/wave-answers.ts:22-32` |
| [`WaveListing`](#interface-WaveListing) | interface | ×0 | ×0 | What `waves.list` narrows its listing by; `repo` a primary checkout. | `packages/agent-factory/src/views/wave-answers.ts:35-47` |

<a id="interface-listWaveAnswer"></a>

**`listWaveAnswer`** · `packages/agent-factory/src/views/wave-answers.ts:56` · function · ×1 files · ×1 uses

```ts
export function listWaveAnswer(listing: Omit<WaveListing, "parts">): Promise<WavesListAnswer>
```

`waves.list`'s answer: the full one, or with `listing.parts` only the parts it names, any other absent.

<a id="interface-waveDetail"></a>

**`waveDetail`** · `packages/agent-factory/src/views/wave-answers.ts:22-32` · function · ×1 files · ×1 uses

```ts
export async function waveDetail(id: string)
```

`waves.get`'s answer: the wave's view with its contracts, feedback, task reviews and each task's request and files, its agents and what their numbers could not know.

<a id="interface-WaveListing"></a>

**`WaveListing`** · `packages/agent-factory/src/views/wave-answers.ts:35-47` · interface · ×0 files · ×0 uses

```ts
export interface WaveListing
```

What `waves.list` narrows its listing by; `repo` a primary checkout.
