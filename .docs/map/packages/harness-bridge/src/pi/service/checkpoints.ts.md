# `packages/harness-bridge/src/pi/service/checkpoints.ts`

Lists a session's checkpoints and cuts its conversation back to one, or to before a chosen turn.

A checkpoint is the point right after an ended turn to which a conversation can be rewound. Nothing is stored for them: they are derived from the session file each time. A rewind only moves Pi's position in its conversation tree, so abandoned turns stay in the file.

Consumes:
- The session file's active branch, never a live conversation: only the file carries the entry ids a cut needs
- The engine extension's rewind command inside the session's Pi process, which moves the leaf and appends a rewind record
- Writing through the idle session's Pi process, which takes the writer lock and refuses a session open in another Pi

Provides:
- One checkpoint per ended turn of the active branch, oldest first; the turn running in this service has none
- Rewind and turn removal that are confirmed from the file before they answer, then announced as a session update
- A dry run of turn removal that answers the turns that would go, whatever it says about restoring files
- The cut of a checkpoint, which forking reuses

Invariants:
- Entries between two turns belong to the earlier turn and stay with it on a rewind
- The target is checked before the Pi process starts and again under the writer lock
- Rewind and removal are refused while a turn of the session runs

Facts:
- Pi's tree navigation cannot rest on a user or custom message entry, it stops at the parent: such a cut end is reached by targeting the entry after it
- When an idle injection ends a turn and a turn marker follows, the injection cannot stay and the leaf ends on its parent
- Restoring files is unsupported: a request that leaves the restore option out is rejected, it must be explicitly false
- A turn without an end that this service does not run counts as ended, so a terminal Pi's turn in progress gets a checkpoint too

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piExtension.ts`](../piExtension.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](fork.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CHECKPOINT_METHODS`](#interface-CHECKPOINT_METHODS) | constant | ×1 | ×3 | The service methods of the `Engine` operations of the same name. | `packages/harness-bridge/src/pi/service/checkpoints.ts:35-39` |
| [`CheckpointsInput`](#interface-CheckpointsInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:41` |
| [`RemoveTurnInput`](#interface-RemoveTurnInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:45` |
| [`RewindInput`](#interface-RewindInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:43` |
| [`checkpointsOf`](#interface-checkpointsOf) | function | ×1 | ×1 | The checkpoints of the session's active branch `branch`, oldest first; the running turn `runningTurnKey` has none. | `packages/harness-bridge/src/pi/service/checkpoints.ts:185-187` |
| [`cutOfCheckpoint`](#interface-cutOfCheckpoint) | function | ×1 | ×1 | The cut of `checkpoint` on the session's active branch `branch`. Rejects `not_found` for an id these functions did not… | `packages/harness-bridge/src/pi/service/checkpoints.ts:193-206` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:76` |
| [`CheckpointCut`](#interface-CheckpointCut) | type | ×0 | ×0 | Where a checkpoint cuts its session's conversation: `conversation` is the active branch from the root to the cut. | `packages/harness-bridge/src/pi/service/checkpoints.ts:48-52` |
| [`resolveCheckpointCut`](#interface-resolveCheckpointCut) | function | ×0 | ×0 | The cut of `checkpoint` in the session `id` as its file reads now; `not_found` as `cutOfCheckpoint`. | `packages/harness-bridge/src/pi/service/checkpoints.ts:175-182` |

<a id="interface-CHECKPOINT_METHODS"></a>

**`CHECKPOINT_METHODS`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:35-39` · constant · ×1 files · ×3 uses

```ts
export const CHECKPOINT_METHODS
```

The service methods of the `Engine` operations of the same name.

<a id="interface-CheckpointsInput"></a>

**`CheckpointsInput`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:41` · type · ×1 files · ×1 uses

```ts
export type CheckpointsInput
```

<a id="interface-RemoveTurnInput"></a>

**`RemoveTurnInput`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:45` · type · ×1 files · ×1 uses

```ts
export type RemoveTurnInput
```

<a id="interface-RewindInput"></a>

**`RewindInput`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:43` · type · ×1 files · ×1 uses

```ts
export type RewindInput
```

<a id="interface-checkpointsOf"></a>

**`checkpointsOf`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:185-187` · function · ×1 files · ×1 uses

```ts
export function checkpointsOf(session: SessionId, branch: readonly PiEntry[], runningTurnKey?: string): Checkpoint[]
```

The checkpoints of the session's active branch `branch`, oldest first; the running turn `runningTurnKey` has none.

<a id="interface-cutOfCheckpoint"></a>

**`cutOfCheckpoint`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:193-206` · function · ×1 files · ×1 uses

```ts
export function cutOfCheckpoint(
  session: SessionId,
  branch: readonly PiEntry[],
  checkpoint: CheckpointId,
  runningTurnKey?: string,
): CheckpointCut
```

The cut of `checkpoint` on the session's active branch `branch`. Rejects `not_found` for an id these functions did
not make, another session's checkpoint, and a turn that is not an ended turn of the branch.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:76` · unknown · ×1 files · ×1 uses

<a id="interface-CheckpointCut"></a>

**`CheckpointCut`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:48-52` · type · ×0 files · ×0 uses

```ts
export type CheckpointCut
```

Where a checkpoint cuts its session's conversation: `conversation` is the active branch from the root to the cut.

<a id="interface-resolveCheckpointCut"></a>

**`resolveCheckpointCut`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:175-182` · function · ×0 files · ×0 uses

```ts
export async function resolveCheckpointCut(
  sessions: Sessions,
  id: SessionId,
  checkpoint: CheckpointId,
): Promise<CheckpointCut>
```

The cut of `checkpoint` in the session `id` as its file reads now; `not_found` as `cutOfCheckpoint`.
