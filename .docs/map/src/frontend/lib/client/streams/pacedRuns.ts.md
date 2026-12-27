# `src/frontend/lib/client/streams/pacedRuns.ts`

Paces a repeated read that change notices trigger: never two at once, and a rest between them.

The backend sends a notice when the agent factory's state changes, up to twice a second, and each notice makes views read again. This helper keeps a burst of notices from becoming a burst of reads; the factory notice stream, the shared factory reads and the hook for a view's own factory read use it.

Consumes:
- A run function that answers a promise when it started work, and undefined when it started none

Provides:
- Any number of asks during a run become one more run after it and its rest
- Stopping drops the run that waits and starts none afterwards
- The rest of 2 s that the notice stream and the notice hook share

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

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/factoryReads.ts`](../state/factoryReads.ts.md)
- [`src/frontend/lib/client/streams/factoryChanges.ts`](factoryChanges.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`pacedRuns`](#interface-pacedRuns) | function | ×4 | ×4 | `run` paced by `restMs`, the least time between the end of a run and the next one, asked anew for each wait. | `src/frontend/lib/client/streams/pacedRuns.ts:16-52` |
| [`NOTICE_REST_MS`](#interface-NOTICE_REST_MS) | constant | ×3 | ×3 | The least time between the end of a read and the next one a factory notice causes. | `src/frontend/lib/client/streams/pacedRuns.ts:5` |
| [`PacedRuns`](#interface-PacedRuns) | interface | ×1 | ×1 | Asks for runs of one function, never two at a time and at least a rest apart. | `src/frontend/lib/client/streams/pacedRuns.ts:8-13` |

<a id="interface-pacedRuns"></a>

**`pacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:16-52` · function · ×4 files · ×4 uses

```ts
export function pacedRuns(run: () => unknown, restMs: () => number): PacedRuns
```

`run` paced by `restMs`, the least time between the end of a run and the next one, asked anew for each wait.

<a id="interface-NOTICE_REST_MS"></a>

**`NOTICE_REST_MS`** · `src/frontend/lib/client/streams/pacedRuns.ts:5` · constant · ×3 files · ×3 uses

```ts
export const NOTICE_REST_MS
```

The least time between the end of a read and the next one a factory notice causes.

<a id="interface-PacedRuns"></a>

**`PacedRuns`** · `src/frontend/lib/client/streams/pacedRuns.ts:8-13` · interface · ×1 files · ×1 uses

```ts
export interface PacedRuns
```

Asks for runs of one function, never two at a time and at least a rest apart.
