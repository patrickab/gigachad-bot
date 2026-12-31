# `src/frontend/lib/client/streams/pacedRuns.ts`

Paces a repeated read that change notices trigger: never two at once, and a rest between them.

The backend announces changes of the agent factory's state and of agent threads, and each notice makes views read again. This helper keeps a burst of notices from becoming a burst of reads.

Consumes:
- A run function that answers a promise when it started work, and undefined when it started none

Provides:
- Any number of asks during a run become one more run after it and its rest
- An ask that skips the rest, for a change nothing announced; during a run it makes the next one follow at once
- Stopping drops the run that waits and starts none afterwards
- The 2 s rest that readers of factory state share

Invariants:
- Two runs of one paced function never overlap

State:
- Per paced function: whether it runs, whether another run was asked for, whether the rest is skipped, when the last one ended, and the waiting timer

Facts:
- A run that answers undefined counts as no work and takes no rest
- The rest is asked anew for each wait, so it can change between runs
- An ask answers a promise only for a run it started itself; an ask that waits answers undefined

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](../state/factoryReads.ts.md)
- [`src/frontend/lib/client/state/threadChanges.ts`](../state/threadChanges.ts.md)
- [`src/frontend/lib/client/streams/factoryChanges.ts`](factoryChanges.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pacedRuns`](#interface-pacedRuns) | function | ×5 | ×5 | `run` with at least `restMs` between the end of a run and the next one. A run that answers undefined did nothing and… | `src/frontend/lib/client/streams/pacedRuns.ts:16-58` |
| [`NOTICE_REST_MS`](#interface-NOTICE_REST_MS) | constant | ×3 | ×3 | The rest between two reads of factory state: each takes seconds and starts a process on the host. | `src/frontend/lib/client/streams/pacedRuns.ts:4` |
| [`PacedRuns`](#interface-PacedRuns) | interface | ×3 | ×5 |  | `src/frontend/lib/client/streams/pacedRuns.ts:6-13` |

<a id="interface-pacedRuns"></a>

**`pacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:16-58` · function · ×5 files · ×5 uses

```ts
export function pacedRuns(run: () => unknown, restMs: () => number): PacedRuns
```

`run` with at least `restMs` between the end of a run and the next one. A run that answers undefined did nothing and takes no rest.

<a id="interface-NOTICE_REST_MS"></a>

**`NOTICE_REST_MS`** · `src/frontend/lib/client/streams/pacedRuns.ts:4` · constant · ×3 files · ×3 uses

```ts
export const NOTICE_REST_MS
```

The rest between two reads of factory state: each takes seconds and starts a process on the host.

<a id="interface-PacedRuns"></a>

**`PacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:6-13` · interface · ×3 files · ×5 uses

```ts
export interface PacedRuns
```
