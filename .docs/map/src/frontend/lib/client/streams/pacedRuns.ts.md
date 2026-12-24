# `src/frontend/lib/client/streams/pacedRuns.ts`

Paces a repeated read that change notices trigger: never two at once, and a rest between them.

The backend sends a notice when the agent factory's state changes, up to twice a second, and each notice makes views read again. This helper keeps a burst of notices from becoming a burst of reads; the factory notice stream and the shared factory reads both use it.

Consumes:
- A run function that answers a promise when it started work, and undefined when it started none

Provides:
- Any number of asks during a run become one more run after it and its rest
- Stopping drops the run that waits and starts none afterwards

Invariants:
- Two runs of one function never overlap

State:
- Per paced function: whether it runs, whether another run was asked for, when the last one ended, and the waiting timer

Facts:
- A run that answers undefined counts as no work and takes no rest
- The rest is asked anew for each wait, so it can change between runs
- An ask answers a promise only for a run it started itself; an ask that waits answers undefined

## Directory

- [`src/frontend/lib/client/streams/`](../streams.md)

## Imported by

- [`src/frontend/lib/client/state/factoryReads.ts`](../state/factoryReads.ts.md)
- [`src/frontend/lib/client/streams/factoryChanges.ts`](factoryChanges.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pacedRuns`](#interface-pacedRuns) | function | ×2 | ×2 | `run` paced by `restMs`, the least time between the end of a run and the next one, asked anew for each wait. | `src/frontend/lib/client/streams/pacedRuns.ts:13-49` |
| [`PacedRuns`](#interface-PacedRuns) | interface | ×0 | ×0 | Asks for runs of one function, never two at a time and at least a rest apart. | `src/frontend/lib/client/streams/pacedRuns.ts:5-10` |

<a id="interface-pacedRuns"></a>

**`pacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:13-49` · function · ×2 files · ×2 uses

```ts
export function pacedRuns(run: () => unknown, restMs: () => number): PacedRuns
```

`run` paced by `restMs`, the least time between the end of a run and the next one, asked anew for each wait.

<a id="interface-PacedRuns"></a>

**`PacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:5-10` · interface · ×0 files · ×0 uses

```ts
export interface PacedRuns
```

Asks for runs of one function, never two at a time and at least a rest apart.
