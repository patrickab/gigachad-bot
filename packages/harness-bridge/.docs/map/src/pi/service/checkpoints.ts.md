# `src/pi/service/checkpoints.ts`

Operation group of checkpoints, rewind and removeTurn: checkpoints come from the file, rewinds move the leaf in Pi.

Checkpoints (one per ended turn) are computed from the file, nothing stored. Rewind and removeTurn run the engine extension's REWIND_COMMAND in the session's own Pi process (navigateTree plus a rewind record) because the leaf lives only in the last line Pi appends.

Consumes:
- sessionFile.ts parse and activeBranch
- transcriptItems.ts readConversation and TURN_MARKER_TYPE
- piExtension.ts REWIND_COMMAND / REWIND_RECORD_TYPE
- Sessions.writeThroughPi, sessionOnDisk, runningTurnOf, announceSession

Provides:
- service methods checkpoints.list, checkpoints.rewind, checkpoints.removeTurn; capability checkpoints
- checkpointsOf, cutOfCheckpoint, resolveCheckpointCut (the cut also used by fork.ts)

Invariants:
- no line of the file is removed or rewritten: a rewind appends only
- the running turn has no checkpoint
- restoreFiles true or omitted rejects unsupported (fileRestore)
- a running turn rejects conflict / running
- navigateTree to a user or custom_message entry leaves the leaf at its parent, so the move targets the following entry where needed

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/ids.ts`](../ids.ts.md)
- [`src/pi/piExtension.ts`](../piExtension.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)
- [`src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`src/pi/transcriptItems.ts`](../transcriptItems.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/fork.ts`](fork.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CHECKPOINT_METHODS`](#interface-CHECKPOINT_METHODS) | constant | ×1 | ×3 | The service methods of the `Engine` operations of the same name. | `src/pi/service/checkpoints.ts:36-40` |
| [`CheckpointsInput`](#interface-CheckpointsInput) | type | ×1 | ×1 |  | `src/pi/service/checkpoints.ts:42` |
| [`RemoveTurnInput`](#interface-RemoveTurnInput) | type | ×1 | ×1 |  | `src/pi/service/checkpoints.ts:46` |
| [`RewindInput`](#interface-RewindInput) | type | ×1 | ×1 |  | `src/pi/service/checkpoints.ts:44` |
| [`checkpointsOf`](#interface-checkpointsOf) | function | ×1 | ×1 | The checkpoints of the session's active branch `branch`, oldest first; the running turn `runningTurnKey` has none. | `src/pi/service/checkpoints.ts:186-188` |
| [`cutOfCheckpoint`](#interface-cutOfCheckpoint) | function | ×1 | ×1 | The cut of `checkpoint` on the session's active branch `branch`. Rejects `not_found` for an id these functions did not… | `src/pi/service/checkpoints.ts:194-207` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/checkpoints.ts:77` |
| [`CheckpointCut`](#interface-CheckpointCut) | type | ×0 | ×0 | Where a checkpoint cuts its session's conversation: `conversation` is the active branch from the root to the cut. | `src/pi/service/checkpoints.ts:49-53` |
| [`resolveCheckpointCut`](#interface-resolveCheckpointCut) | function | ×0 | ×0 | The cut of `checkpoint` in the session `id` as its file reads now; `not_found` as `cutOfCheckpoint`. | `src/pi/service/checkpoints.ts:176-183` |

<a id="interface-CHECKPOINT_METHODS"></a>

**`CHECKPOINT_METHODS`** · `src/pi/service/checkpoints.ts:36-40` · constant · ×1 files · ×3 uses

```ts
export const CHECKPOINT_METHODS
```

The service methods of the `Engine` operations of the same name.

<a id="interface-CheckpointsInput"></a>

**`CheckpointsInput`** · `src/pi/service/checkpoints.ts:42` · type · ×1 files · ×1 uses

```ts
export type CheckpointsInput
```

<a id="interface-RemoveTurnInput"></a>

**`RemoveTurnInput`** · `src/pi/service/checkpoints.ts:46` · type · ×1 files · ×1 uses

```ts
export type RemoveTurnInput
```

<a id="interface-RewindInput"></a>

**`RewindInput`** · `src/pi/service/checkpoints.ts:44` · type · ×1 files · ×1 uses

```ts
export type RewindInput
```

<a id="interface-checkpointsOf"></a>

**`checkpointsOf`** · `src/pi/service/checkpoints.ts:186-188` · function · ×1 files · ×1 uses

```ts
export function checkpointsOf(session: SessionId, branch: readonly PiEntry[], runningTurnKey?: string): Checkpoint[]
```

The checkpoints of the session's active branch `branch`, oldest first; the running turn `runningTurnKey` has none.

<a id="interface-cutOfCheckpoint"></a>

**`cutOfCheckpoint`** · `src/pi/service/checkpoints.ts:194-207` · function · ×1 files · ×1 uses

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

**`default`** · `src/pi/service/checkpoints.ts:77` · unknown · ×1 files · ×1 uses

<a id="interface-CheckpointCut"></a>

**`CheckpointCut`** · `src/pi/service/checkpoints.ts:49-53` · type · ×0 files · ×0 uses

```ts
export type CheckpointCut
```

Where a checkpoint cuts its session's conversation: `conversation` is the active branch from the root to the cut.

<a id="interface-resolveCheckpointCut"></a>

**`resolveCheckpointCut`** · `src/pi/service/checkpoints.ts:176-183` · function · ×0 files · ×0 uses

```ts
export async function resolveCheckpointCut(
  sessions: Sessions,
  id: SessionId,
  checkpoint: CheckpointId,
): Promise<CheckpointCut>
```

The cut of `checkpoint` in the session `id` as its file reads now; `not_found` as `cutOfCheckpoint`.
