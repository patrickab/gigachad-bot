# `packages/agent-factory/src/wave/wave-review.ts`

The wave runner's stages reviewing and merging: the wave review, its gates and suites, the merge as one commit. The…

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](review-preview.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](wave-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`merge`](#interface-merge) | function | ×1 | ×1 | `merging`: the merge queue, merge gates and the fast-forward of the target to the wave's one commit. The merge gates… | `packages/agent-factory/src/wave/wave-review.ts:287-365` |
| [`review`](#interface-review) | function | ×1 | ×1 | `reviewing`: rebase, `merge_gates` (the full suite, once per wave: its tasks ran only what they reach; a failure… | `packages/agent-factory/src/wave/wave-review.ts:115-186` |
| [`suiteRulingDetail`](#interface-suiteRulingDetail) | function | ×1 | ×1 | The ruling detail on failed suites: how it failed, the failing tests' names, the file with the whole output. | `packages/agent-factory/src/wave/wave-review.ts:82-88` |
| [`waveCommitsRef`](#interface-waveCommitsRef) | function | ×1 | ×1 | `refs/factory/waves/&lt;tag with "/" as "-">-&lt;first 8 of the id>`: where a wave keeps its task commits. | `packages/agent-factory/src/wave/wave-review.ts:237-239` |
| [`ClosingMinorsTask`](#interface-ClosingMinorsTask) | type | ×0 | ×0 | The closing minors task of the wave, its plan's last wave about to merge: the task's key and the events adding it; null… | `packages/agent-factory/src/wave/wave-review.ts:106` |
| [`RecordPoints`](#interface-RecordPoints) | type | ×0 | ×0 | A merged wave's points appended to its plan's list (`recordWavePoints`), answering their counts. | `packages/agent-factory/src/wave/wave-review.ts:281` |
| [`squashMessage`](#interface-squashMessage) | function | ×0 | ×0 | A wave's commit message: its title, one `- &lt;subject>` per commit, its tag and the ref of its commits. | `packages/agent-factory/src/wave/wave-review.ts:242-244` |

<a id="interface-merge"></a>

**`merge`** · `packages/agent-factory/src/wave/wave-review.ts:287-365` · function · ×1 files · ×1 uses

```ts
export async function merge(fold: WaveFold, recordPoints: RecordPoints): Promise<Chooser | null>
```

`merging`: the merge queue, merge gates and the fast-forward of the target to the wave's one commit. The merge gates
are skipped on the commit they passed on before the review (`gatedCommit`): they run again only when the target moved since.

<a id="interface-review"></a>

**`review`** · `packages/agent-factory/src/wave/wave-review.ts:115-186` · function · ×1 files · ×1 uses

```ts
export async function review(fold: WaveFold, closingMinorsTask: ClosingMinorsTask): Promise<Chooser | null>
```

`reviewing`: rebase, `merge_gates` (the full suite, once per wave: its tasks ran only what they reach; a failure
blocks, `gates`, before any reviewer starts; an orchestrated wave's orchestrator rules on it, `suiteFailed`), reviewer (the fit
pass with the wave's UI check, only when `isFitPassWanted`; without it no review event), then the stage the verdict asks for: an approved wave
builds its closing minors task or merges (`closingOrMerging`). The gate event names the commit they passed on: the
merge runs them again only on another one.

<a id="interface-suiteRulingDetail"></a>

**`suiteRulingDetail`** · `packages/agent-factory/src/wave/wave-review.ts:82-88` · function · ×1 files · ×1 uses

```ts
export async function suiteRulingDetail(fold: WaveFold): Promise<string>
```

The ruling detail on failed suites: how it failed, the failing tests' names, the file with the whole output.

<a id="interface-waveCommitsRef"></a>

**`waveCommitsRef`** · `packages/agent-factory/src/wave/wave-review.ts:237-239` · function · ×1 files · ×1 uses

```ts
export function waveCommitsRef(declaration: Pick<WaveDeclaration, "id" | "tag">): string
```

`refs/factory/waves/<tag with "/" as "-">-<first 8 of the id>`: where a wave keeps its task commits.

<a id="interface-ClosingMinorsTask"></a>

**`ClosingMinorsTask`** · `packages/agent-factory/src/wave/wave-review.ts:106` · type · ×0 files · ×0 uses

```ts
export type ClosingMinorsTask
```

The closing minors task of the wave, its plan's last wave about to merge: the task's key and the events adding it;
null when its plan wants none. Built from the wave as it stands, without its log lock; `pending`: the events the
stage choice appends with it (the approving `review`), whose minor findings the task includes.

<a id="interface-RecordPoints"></a>

**`RecordPoints`** · `packages/agent-factory/src/wave/wave-review.ts:281` · type · ×0 files · ×0 uses

```ts
export type RecordPoints
```

A merged wave's points appended to its plan's list (`recordWavePoints`), answering their counts.

<a id="interface-squashMessage"></a>

**`squashMessage`** · `packages/agent-factory/src/wave/wave-review.ts:242-244` · function · ×0 files · ×0 uses

```ts
export function squashMessage(declaration: Pick<WaveDeclaration, "id" | "tag" | "title">, subjects: readonly string[]): string
```

A wave's commit message: its title, one `- <subject>` per commit, its tag and the ref of its commits.
