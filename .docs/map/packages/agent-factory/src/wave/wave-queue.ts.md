# `packages/agent-factory/src/wave/wave-queue.ts`

Handles what a wave waits for and builds on: when it leaves the queue, whose commits it takes in, who is told

A wave (a group of coding tasks sharing one branch) can need the result of other waves, its upstreams, also of other plans. This file starts a queued wave once they are built, that is their tasks are all merged into their own branches, words why a wave waits, tells its supervisor of an upstream that was cancelled or deleted, and wakes the waves linked to one that moves on. Which waves are upstreams and how far they are is looked up elsewhere (`wave-links.ts`) and handed in.

Consumes:
- The upstreams of the wave with their states, looked up once per look by the caller
- The goals of the wave's plan in the brainstorm, to find served goals that left it
- The gate proof of the base a wave starts on
- The tips of the target and of the waves' branches in git

Provides:
- The start of a queued wave on its target's tip, proven unless known green; on a tip known red it is blocked by `gates` with its start
- The sources of a wave's branch: each built upstream of its repository, by its branch while open and by the ref of its last commit once merged
- The sentence on why a wave waits (goals that left its plan, else its upstreams), computed for the view and stored nowhere
- The served goals that are no longer in the wave's plan
- One supervisor note per cancelled or deleted upstream, and pokes for the open waves linked to one that moved
- Moving a still empty central branch to a new base, also used to prove a base again
- Resolution of the names in `after`: by id, id prefix or tag, refusing the wave itself, cycles and cancelled waves

Invariants:
- This file never moves a wave's central branch holding commits of its own
- A queued wave starts only when no upstream holds its start; an upstream of another repository has to be merged there
- Names in `after` resolve only among waves on the same target and of the same plan (or of no plan)
- A wave starts on a commit of its target; a base off the target marks a wave an earlier release started on a stack commit
- The `start` event of a wave that serves goals is appended under the plan-records lock, after a look under it that its goals are in its plan and no link holds the start; cutting the branch and the proof stay outside that lock

Facts:
- A cancelled or deleted upstream holds the wave back like one not built: the wave keeps its work and stays queued or building
- The note on a lost upstream is told once by its text, which names the upstream wave's id, so a second cancelled wave of the same goal is told again
- A queued wave nothing holds back, with its goals in its plan and no runner of it or of its upstreams alive, counts as stalled: a runner died before its poke
- A queued wave whose goal left its plan or was purged stays queued without a note and is not stalled; its view's detail names the goal and `waves.cancel`
- A tag resolves to the newest wave carrying it that is not cancelled
- A wave on a stack commit lists no sources, and an upstream that landed squashed is never one: their original commits would conflict with the copies the branch gets already
- Commits of any other wave of the repository and git's own conflict-free merges are no commits of the wave's own when its branch is cut anew, since a removed link is recorded nowhere; a wave whose refs are gone or whose log cannot be read does not count, and the cut is refused
- A wait for the plan-records lock that the stopping runner aborts rejects with `busy` and leaves the wave queued

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave-graph/waiting.ts`](../wave-graph/waiting.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-map-update.ts`](wave-map-update.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`centralWithSources`](#interface-centralWithSources) | function | ×3 | ×4 | The wave's central branch with its sources, as a sync or a look at its own change takes it. | `packages/agent-factory/src/wave/wave-queue.ts:207-209` |
| [`isOnStackCommit`](#interface-isOnStackCommit) | function | ×2 | ×2 | Whether the wave's branch was cut from a stack commit of an earlier release: a commit off its target, or one git… | `packages/agent-factory/src/wave/wave-queue.ts:167-170` |
| [`resolveAfter`](#interface-resolveAfter) | function | ×2 | ×2 | The ids of the waves `after` names among `waves` (the repository's) on `wave.target` and of the wave's own plan… | `packages/agent-factory/src/wave/wave-queue.ts:240-270` |
| [`cutCentralBranch`](#interface-cutCentralBranch) | function | ×1 | ×1 | Moves the wave's central branch to the target's tip and resolves with that commit. Throws when the branch holds commits… | `packages/agent-factory/src/wave/wave-queue.ts:124-134` |
| [`goalsGoneFromPlan`](#interface-goalsGoneFromPlan) | function | ×1 | ×1 | The goals the wave serves that are no longer in its plan. | `packages/agent-factory/src/wave/wave-queue.ts:112-118` |
| [`noteLostUpstreams`](#interface-noteLostUpstreams) | function | ×1 | ×1 | Tells the wave's supervisor of each upstream that was cancelled or deleted, once each: the wave waits for it and… | `packages/agent-factory/src/wave/wave-queue.ts:64-70` |
| [`pokeLinkedWaves`](#interface-pokeLinkedWaves) | function | ×1 | ×1 | Pokes every wave not final that has `fold` as an upstream, of any plan: a queued one that waited for this one last… | `packages/agent-factory/src/wave/wave-queue.ts:215-221` |
| [`queueStalled`](#interface-queueStalled) | function | ×1 | ×1 | A queued wave that can start and that nothing starts: no upstream holds its start, and neither its runner nor one of… | `packages/agent-factory/src/wave/wave-queue.ts:40-44` |
| [`startQueuedWave`](#interface-startQueuedWave) | function | ×1 | ×1 | The wave's runner on a queued wave: when no upstream holds its start it starts (its central branch moved to the… | `packages/agent-factory/src/wave/wave-queue.ts:79-95` |
| [`tellOfLostUpstream`](#interface-tellOfLostUpstream) | function | ×1 | ×1 | After an upstream of the wave `id` was cancelled: its live runner looks and notes that itself, for a wave without one… | `packages/agent-factory/src/wave/wave-queue.ts:224-231` |
| [`waveWaitDetail`](#interface-waveWaitDetail) | function | ×1 | ×1 | Why the wave waits now, as a sentence: the goals of a queued wave that left its plan, else the upstreams that hold back… | `packages/agent-factory/src/wave/wave-queue.ts:50-58` |
| [`waveSources`](#interface-waveSources) | function | ×0 | ×0 | The upstreams whose branches the wave's branch follows beside its target: every built one of its repository, of any… | `packages/agent-factory/src/wave/wave-queue.ts:183-192` |

<a id="interface-centralWithSources"></a>

**`centralWithSources`** · `packages/agent-factory/src/wave/wave-queue.ts:207-209` · function · ×3 files · ×4 uses

```ts
export async function centralWithSources(fold: WaveFold, upstreams?: readonly WaveUpstream[]): Promise<CentralBranch>
```

The wave's central branch with its sources, as a sync or a look at its own change takes it.

<a id="interface-isOnStackCommit"></a>

**`isOnStackCommit`** · `packages/agent-factory/src/wave/wave-queue.ts:167-170` · function · ×2 files · ×2 uses

```ts
export async function isOnStackCommit({ repo, base, target }: WaveFold): Promise<boolean>
```

Whether the wave's branch was cut from a stack commit of an earlier release: a commit off its target, or one git dropped since.

<a id="interface-resolveAfter"></a>

**`resolveAfter`** · `packages/agent-factory/src/wave/wave-queue.ts:240-270` · function · ×2 files · ×2 uses

```ts
export function resolveAfter(raw: string[] | undefined, waves: readonly WaveFile[], wave: Pick<WaveFold, "id" | "tag" | "plan" | "target">, action: string): string[]
```

The ids of the waves `after` names among `waves` (the repository's) on `wave.target` and of the wave's own plan (without
one: of none), so that no loop between plans gets past the check of the goals' links: an id or a unique prefix of one, or
a tag (the newest wave carrying it that is not cancelled). `wave`: the wave that waits (`id: ""` for one being declared).
The wave itself, a wave waiting for it (a cycle), a name no such wave carries, a cancelled wave: `invalid`, the text
starting with `action`.

<a id="interface-cutCentralBranch"></a>

**`cutCentralBranch`** · `packages/agent-factory/src/wave/wave-queue.ts:124-134` · function · ×1 files · ×1 uses

```ts
export async function cutCentralBranch(fold: WaveFold): Promise<string>
```

Moves the wave's central branch to the target's tip and resolves with that commit. Throws when the branch holds commits
of its own, beyond its base, the target and the upstreams merged into it (`holdsOnlyUpstreams`), or the move fails.

<a id="interface-goalsGoneFromPlan"></a>

**`goalsGoneFromPlan`** · `packages/agent-factory/src/wave/wave-queue.ts:112-118` · function · ×1 files · ×1 uses

```ts
export async function goalsGoneFromPlan(fold: WaveFold): Promise<string[]>
```

The goals the wave serves that are no longer in its plan.

<a id="interface-noteLostUpstreams"></a>

**`noteLostUpstreams`** · `packages/agent-factory/src/wave/wave-queue.ts:64-70` · function · ×1 files · ×1 uses

```ts
export async function noteLostUpstreams({ fold, events }: WaveFile, upstreams: readonly WaveUpstream[]): Promise<void>
```

Tells the wave's supervisor of each upstream that was cancelled or deleted, once each: the wave waits for it and nothing
the factory does lets it go on.

<a id="interface-pokeLinkedWaves"></a>

**`pokeLinkedWaves`** · `packages/agent-factory/src/wave/wave-queue.ts:215-221` · function · ×1 files · ×1 uses

```ts
export async function pokeLinkedWaves(fold: WaveFold, env?: RunnerEnv): Promise<string[]>
```

Pokes every wave not final that has `fold` as an upstream, of any plan: a queued one that waited for this one last
starts. A poke that fails is left to the next one (`waves.retry`); the error is returned for the runner's log.

<a id="interface-queueStalled"></a>

**`queueStalled`** · `packages/agent-factory/src/wave/wave-queue.ts:40-44` · function · ×1 files · ×1 uses

```ts
export async function queueStalled(fold: WaveFold, upstreams: readonly WaveUpstream[], running: boolean): Promise<boolean>
```

A queued wave that can start and that nothing starts: no upstream holds its start, and neither its runner nor one of
theirs lives (a built wave's runner died before it poked), and its goals are still in its plan. It counts as
interrupted; `waves.retry` pokes it.

<a id="interface-startQueuedWave"></a>

**`startQueuedWave`** · `packages/agent-factory/src/wave/wave-queue.ts:79-95` · function · ×1 files · ×1 uses

```ts
export async function startQueuedWave(fold: WaveFold, upstreams: readonly WaveUpstream[], isPlanLanding: LandedCommits["isPlanLanding"], stop?: AbortSignal): Promise<boolean>
```

The wave's runner on a queued wave: when no upstream holds its start it starts (its central branch moved to the target's
tip, that tip proven unless known green, then a `start` event with it as `base`), else it rests, also when one of its
goals left the plan. Its central branch holding commits of its own, or the move failing: `blocked`. Resolves with
whether the wave moved on (look again); rejects with `busy`, the wave still queued, when `stop` aborts the wait for the
plan-records lock.

<a id="interface-tellOfLostUpstream"></a>

**`tellOfLostUpstream`** · `packages/agent-factory/src/wave/wave-queue.ts:224-231` · function · ×1 files · ×1 uses

```ts
export async function tellOfLostUpstream(id: string, env: RunnerEnv | undefined): Promise<void>
```

After an upstream of the wave `id` was cancelled: its live runner looks and notes that itself, for a wave without one it is noted here.

<a id="interface-waveWaitDetail"></a>

**`waveWaitDetail`** · `packages/agent-factory/src/wave/wave-queue.ts:50-58` · function · ×1 files · ×1 uses

```ts
export async function waveWaitDetail(fold: WaveFold, upstreams: readonly WaveUpstream[], isWorkDone: boolean): Promise<string | null>
```

Why the wave waits now, as a sentence: the goals of a queued wave that left its plan, else the upstreams that hold back
its next step; null when neither does. `isWorkDone`: all its tasks are merged.

<a id="interface-waveSources"></a>

**`waveSources`** · `packages/agent-factory/src/wave/wave-queue.ts:183-192` · function · ×0 files · ×0 uses

```ts
export async function waveSources(fold: WaveFold, upstreams?: readonly WaveUpstream[]): Promise<CentralSource[]>
```

The upstreams whose branches the wave's branch follows beside its target: every built one of its repository, of any plan,
by its central branch while it is open and by the ref that keeps its last commit once it merged. `upstreams`: those of
the caller's look, else they are read. One that is not built, cancelled or removed, that landed squashed or whose ref is
gone is left out.
