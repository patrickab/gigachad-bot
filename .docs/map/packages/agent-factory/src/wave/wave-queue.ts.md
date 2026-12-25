# `packages/agent-factory/src/wave/wave-queue.ts`

Runs the queue of waves that wait for other waves: when each may start, on which commit, and why one never can

A wave (a group of coding tasks sharing one branch) can be declared to come after others. This file resolves the names it waits for, starts it once their tasks are all merged into their own branches, and wakes the waiting waves when one moves on. A wave can start before the earlier ones have landed: its branch is then cut on a commit that stacks their changes on the target.

Consumes:
- The logs of the named waves: their stage, branch and base
- The target's and the waves' branch tips in git

Provides:
- Name resolution for after: by id, id prefix or tag, refusing itself, cycles and cancelled waves
- One look at the waves ahead: still waiting for, stacked on, or never able to start
- The start of a queued wave, and pokes for the waves behind one that moved
- Moving a still empty central branch to a new base, also used to prove a base again

Invariants:
- This file never moves a wave's central branch holding commits of its own; resolving a wave's conflict with its target does (`wave-fixes.ts`)
- A queued wave starts only when every wave it names has all its tasks merged into its branch
- Names resolve only among waves on the same target branch

Facts:
- A stack that cannot be built (a conflict, or a branch deleted by its landing) is no error: the wave rests until the next poke
- A removed wave counts as merged for a wave that started, but means a queued one can never start
- A wave that can never start stays queued, with the reason as its detail, rather than blocked
- A queued wave whose named waves all merged while no runner lives counts as stalled: a runner died before its poke
- A tag resolves to the newest wave carrying it that is not cancelled
- A named wave whose log this release cannot fold counts as not merged only for a caller that passes the waves it has read (views); without them the look throws, so the runner starts nothing on it

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`afterLook`](#interface-afterLook) | function | ×3 | ×3 | One walk over the waves `fold` names, in `after` order. `waiting`: those that keep a wave not started from starting… | `packages/agent-factory/src/wave/wave-queue.ts:38-69` |
| [`resolveAfter`](#interface-resolveAfter) | function | ×2 | ×2 | The ids of the waves `after` names among `waves` (the repository's) on `wave.target`: an id or a unique prefix of one,… | `packages/agent-factory/src/wave/wave-queue.ts:156-185` |
| [`cutCentralBranch`](#interface-cutCentralBranch) | function | ×1 | ×1 | Moves the wave's still empty central branch (at its base, or on the target) to the target's tip, or to a stack commit… | `packages/agent-factory/src/wave/wave-queue.ts:110-121` |
| [`pokeQueuedAfter`](#interface-pokeQueuedAfter) | function | ×1 | ×1 | Pokes every wave not final that names the wave `id`: a queued one whose last named wave this was starts. A poke that… | `packages/agent-factory/src/wave/wave-queue.ts:142-148` |
| [`queueStalled`](#interface-queueStalled) | function | ×1 | ×1 | A queued wave that can start and that nothing starts: every wave it names is merged, and neither its runner nor one of… | `packages/agent-factory/src/wave/wave-queue.ts:24-29` |
| [`recordNeverStart`](#interface-recordNeverStart) | function | ×1 | ×1 | Records why the queued wave can never start (one `stage` event, still `queued`, once). True when it never can. | `packages/agent-factory/src/wave/wave-queue.ts:72-77` |
| [`startQueuedWave`](#interface-startQueuedWave) | function | ×1 | ×1 | The wave's runner on a queued wave: when every wave it names has its tasks merged it starts (its central branch moved… | `packages/agent-factory/src/wave/wave-queue.ts:86-103` |

<a id="interface-afterLook"></a>

**`afterLook`** · `packages/agent-factory/src/wave/wave-queue.ts:38-69` · function · ×3 files · ×3 uses

```ts
export async function afterLook(fold: WaveFold, all?: readonly WaveFile[]): Promise<AfterLook>
```

One walk over the waves `fold` names, in `after` order. `waiting`: those that keep a wave not started from starting
(tasks not merged); `stackedOn`: those it would start on, or for a started wave every one not merged (its stack);
`never`: why it can never start or merge (a named wave cancelled, or removed before it started), else null. A
removed wave counts as merged for a started wave: the removal guard lets only a merged wave go under it. `all`: the
waves a view read already (else each is read); only with it an unreadable named wave counts as not merged, else it throws.

<a id="interface-resolveAfter"></a>

**`resolveAfter`** · `packages/agent-factory/src/wave/wave-queue.ts:156-185` · function · ×2 files · ×2 uses

```ts
export function resolveAfter(raw: string[] | undefined, waves: readonly WaveFile[], wave: { id: string; tag: string; target: string }, action: string): string[]
```

The ids of the waves `after` names among `waves` (the repository's) on `wave.target`: an id or a unique prefix of
one, or a tag (the newest wave carrying it that is not cancelled). `wave`: the wave that waits (`id: ""` for one
being declared). The wave itself, a wave waiting for it (a cycle), a name no wave of the target carries, a
cancelled wave: `invalid`, the text starting with `action`.

<a id="interface-cutCentralBranch"></a>

**`cutCentralBranch`** · `packages/agent-factory/src/wave/wave-queue.ts:110-121` · function · ×1 files · ×1 uses

```ts
export async function cutCentralBranch(fold: WaveFold, stackedOn: readonly string[]): Promise<string | null>
```

Moves the wave's still empty central branch (at its base, or on the target) to the target's tip, or to a stack commit of
the changes of the waves `stackedOn` on it; resolves with that commit, null when the stack cannot be built yet.
Throws when the central branch holds commits of its own or the move fails.

<a id="interface-pokeQueuedAfter"></a>

**`pokeQueuedAfter`** · `packages/agent-factory/src/wave/wave-queue.ts:142-148` · function · ×1 files · ×1 uses

```ts
export async function pokeQueuedAfter(id: string, env?: RunnerEnv): Promise<string[]>
```

Pokes every wave not final that names the wave `id`: a queued one whose last named wave this was starts. A poke
that fails is left to the next one (`waves.retry`); the error is returned for the runner's log.

<a id="interface-queueStalled"></a>

**`queueStalled`** · `packages/agent-factory/src/wave/wave-queue.ts:24-29` · function · ×1 files · ×1 uses

```ts
export async function queueStalled(fold: WaveFold, look: AfterLook, running: boolean): Promise<boolean>
```

A queued wave that can start and that nothing starts: every wave it names is merged, and neither its
runner nor one of theirs lives (a merged wave's runner died before it poked). It counts as interrupted; `waves.retry`
pokes it. One it would stack on waits for that wave's runner, which pokes it (a stack that conflicts waits for the merge).

<a id="interface-recordNeverStart"></a>

**`recordNeverStart`** · `packages/agent-factory/src/wave/wave-queue.ts:72-77` · function · ×1 files · ×1 uses

```ts
export async function recordNeverStart(fold: WaveFold): Promise<boolean>
```

Records why the queued wave can never start (one `stage` event, still `queued`, once). True when it never can.

<a id="interface-startQueuedWave"></a>

**`startQueuedWave`** · `packages/agent-factory/src/wave/wave-queue.ts:86-103` · function · ×1 files · ×1 uses

```ts
export async function startQueuedWave(id: string): Promise<boolean>
```

The wave's runner on a queued wave: when every wave it names has its tasks merged it starts (its central branch moved to the
target's tip, or to a stack commit of the changes of the waves not merged yet, then a `start` event with that commit
as `base`), else it rests, recording why when it never can. Its central branch holding commits of its own, or the move
failing: `blocked`. A stack that cannot be built (a conflict, a stacked wave's central branch gone) rests until the next poke.
Resolves with whether the wave moved on (look again).
