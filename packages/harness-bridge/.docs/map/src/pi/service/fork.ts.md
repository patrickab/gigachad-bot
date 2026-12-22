# `src/pi/service/fork.ts`

Operation group of `fork`: writes a session's fork as a new Pi session file cut at a turn's end and announces it.

Fills the `fork` capability of `pi-bare` without Pi's own RPC fork, which cannot cut at a turn's end and would switch the source's Pi process. The file it writes has the shape Pi's fork writes, so the terminal Pi opens it as a fork and the catalogue answers the source as `parent`.

Consumes:
- checkpoints.ts checkpointsOf / cutOfCheckpoint: the cut of a checkpoint on the source's active branch, the running turn excluded
- Sessions: sessionOnDisk, runningTurnOf, setupOf / storeSetup, sessionFileAdded
- ServiceApi.withSessionWriter: on the source (its outside-Pi check) and on the new session around the setup and file write

Provides:
- service method `sessions.fork` (ForkInput { id, checkpoint? }) answering the fork's SessionSummary; declares capability `fork`

Invariants:
- the source's file is only read: no entry appended, no leaf moved, its Pi process untouched; no Pi process is started
- a source held by a Pi outside the service rejects conflict / open_elsewhere through the source's writer lock; skipped while a turn runs here, since that turn holds the lock until it ends
- the fork file lies in the source file's directory, header `parentSession` = the source's file path as the catalogue holds it
- copied entries are the source's active-branch entries unchanged (ids, parentIds, timestamps, turn markers), so turn keys carry over
- without a checkpoint the cut is the last ended turn's end; with no ended turn, the entries before the first turn start (marker or user message)

Facts:
- the fork's model and thinking level are those its copied change entries name, i.e. at the cut; no model_change is appended
- not copied: the source's marks (keyed by session id) and its tool gate, so a fork of a gated session is not gated

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/catalogue.ts`](../catalogue.ts.md)
- [`src/pi/service/checkpoints.ts`](checkpoints.ts.md)
- [`src/pi/service/server.ts`](server.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)
- [`src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`src/pi/transcriptItems.ts`](../transcriptItems.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FORK_METHODS`](#interface-FORK_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `src/pi/service/fork.ts:30-32` |
| [`ForkInput`](#interface-ForkInput) | type | ×1 | ×1 | Without `checkpoint` the fork is of the whole session. | `src/pi/service/fork.ts:35` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/fork.ts:45` |

<a id="interface-FORK_METHODS"></a>

**`FORK_METHODS`** · `src/pi/service/fork.ts:30-32` · constant · ×1 files · ×1 uses

```ts
export const FORK_METHODS
```

The service method of the `Engine` operation of the same name.

<a id="interface-ForkInput"></a>

**`ForkInput`** · `src/pi/service/fork.ts:35` · type · ×1 files · ×1 uses

```ts
export type ForkInput
```

Without `checkpoint` the fork is of the whole session.

<a id="interface-default"></a>

**`default`** · `src/pi/service/fork.ts:45` · unknown · ×1 files · ×1 uses
