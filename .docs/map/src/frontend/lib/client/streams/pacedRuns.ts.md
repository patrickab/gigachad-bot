# `src/frontend/lib/client/streams/pacedRuns.ts`

Pacing of a repeated read that notices trigger, for the factory notice stream and the shared factory reads.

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
