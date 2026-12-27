# `packages/agent-factory/src/views/wave-answers.ts`

Builds the answers to "list the waves" and "show this wave", with plans, agents, tree and brainstorm joined in.

A wave is a group of tasks built, reviewed and merged together. The listing is the factory's main overview for programs and surfaces, whole or only in the parts a caller names; the detail answer adds one wave's requests, contracts, task reviews and reported findings.

Consumes:
- Wave looks and folded wave logs
- The tree input, or for agents and cost alone its smaller runs input, the tree and table builders and the brainstorm answer
- The orchestrator's session, from whose tool calls its written contracts and tasks are read
- The log of reported findings of the wave's repository (memory-store exploration)

Provides:
- The answers of `waves.get` and `waves.list`
- A wave's reported findings, also to the plan report
- The filters of a listing: repository, tag, origin session, plan, one id, open only, all, brief, parts
- With `parts` only the parts named, each as in the full answer; three short parts (wave rows, active agents, cost) come only by name

Invariants:
- Workspaces in the answer are those of the tree input when the tree is asked, so answer and tree agree
- A listed wave removed before its look is left out, and an ended wave whose kept record cannot be computed is reported as unknown; another error than an unreadable wave fails the call, also a wave of the embedded brainstorm removed before its look
- Each part and each source is computed on first use, so a part not asked for is neither built nor able to fail the call

Facts:
- The findings log is named by the folder name of the wave's primary checkout, taken without git, so `waves.get` works for a wave whose repository is gone
- A finding belongs to the wave of its first report; later sightings from other waves do not add it to theirs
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
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](tree-input.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](view-rows.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`waveDetail`](#interface-waveDetail) | function | ×2 | ×2 | `waves.get`'s answer: the wave's view with its contracts, findings, task reviews and each task's request and files, its… | `packages/agent-factory/src/views/wave-answers.ts:34-44` |
| [`listWaveAnswer`](#interface-listWaveAnswer) | function | ×1 | ×1 | `waves.list`'s answer: the full one, or with `listing.parts` only the parts it names, any other absent. | `packages/agent-factory/src/views/wave-answers.ts:68` |
| [`waveFindings`](#interface-waveFindings) | function | ×1 | ×1 | The findings reported for a wave, out of the log of its repository. `repo` is the wave's primary checkout: its folder… | `packages/agent-factory/src/views/wave-answers.ts:26-31` |
| [`WaveListing`](#interface-WaveListing) | interface | ×0 | ×0 | What `waves.list` narrows its listing by; `repo` a primary checkout. | `packages/agent-factory/src/views/wave-answers.ts:47-59` |

<a id="interface-waveDetail"></a>

**`waveDetail`** · `packages/agent-factory/src/views/wave-answers.ts:34-44` · function · ×2 files · ×2 uses

```ts
export async function waveDetail(id: string)
```

`waves.get`'s answer: the wave's view with its contracts, findings, task reviews and each task's request and files, its agents and what their numbers could not know.

<a id="interface-listWaveAnswer"></a>

**`listWaveAnswer`** · `packages/agent-factory/src/views/wave-answers.ts:68` · function · ×1 files · ×1 uses

```ts
export function listWaveAnswer(listing: Omit<WaveListing, "parts">): Promise<WavesListAnswer>
```

`waves.list`'s answer: the full one, or with `listing.parts` only the parts it names, any other absent.

<a id="interface-waveFindings"></a>

**`waveFindings`** · `packages/agent-factory/src/views/wave-answers.ts:26-31` · function · ×1 files · ×1 uses

```ts
export async function waveFindings({ id, repo }: { id: string; repo: string }): Promise<WaveFinding[]>
```

The findings reported for a wave, out of the log of its repository. `repo` is the wave's primary checkout: its folder
name is the log's, without asking git, so a wave whose repository is gone still shows.

<a id="interface-WaveListing"></a>

**`WaveListing`** · `packages/agent-factory/src/views/wave-answers.ts:47-59` · interface · ×0 files · ×0 uses

```ts
export interface WaveListing
```

What `waves.list` narrows its listing by; `repo` a primary checkout.
