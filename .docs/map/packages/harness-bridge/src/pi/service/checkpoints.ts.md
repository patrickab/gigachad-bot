# `packages/harness-bridge/src/pi/service/checkpoints.ts`

Operation group of `checkpoints`, `rewind` and `removeTurn` (capability `checkpoints`, contract `pi-session-tree`).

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
| [`CHECKPOINT_METHODS`](#interface-CHECKPOINT_METHODS) | constant | ×1 | ×3 | The service methods of the `Engine` operations of the same name. | `packages/harness-bridge/src/pi/service/checkpoints.ts:37-41` |
| [`CheckpointsInput`](#interface-CheckpointsInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:43` |
| [`RemoveTurnInput`](#interface-RemoveTurnInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:47` |
| [`RewindInput`](#interface-RewindInput) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:45` |
| [`checkpointsOf`](#interface-checkpointsOf) | function | ×1 | ×1 | The checkpoints of the session's active branch `branch`, oldest first; the running turn `runningTurnKey` has none. | `packages/harness-bridge/src/pi/service/checkpoints.ts:187-189` |
| [`cutOfCheckpoint`](#interface-cutOfCheckpoint) | function | ×1 | ×1 | The cut of `checkpoint` on the session's active branch `branch`. Rejects `not_found` for an id these functions did not… | `packages/harness-bridge/src/pi/service/checkpoints.ts:195-208` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:78` |
| [`CheckpointCut`](#interface-CheckpointCut) | type | ×0 | ×0 | Where a checkpoint cuts its session's conversation: `conversation` is the active branch from the root to the cut. | `packages/harness-bridge/src/pi/service/checkpoints.ts:50-54` |
| [`resolveCheckpointCut`](#interface-resolveCheckpointCut) | function | ×0 | ×0 | The cut of `checkpoint` in the session `id` as its file reads now; `not_found` as `cutOfCheckpoint`. | `packages/harness-bridge/src/pi/service/checkpoints.ts:177-184` |

<a id="interface-CHECKPOINT_METHODS"></a>

**`CHECKPOINT_METHODS`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:37-41` · constant · ×1 files · ×3 uses

```ts
export const CHECKPOINT_METHODS
```

The service methods of the `Engine` operations of the same name.

<a id="interface-CheckpointsInput"></a>

**`CheckpointsInput`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:43` · type · ×1 files · ×1 uses

```ts
export type CheckpointsInput
```

<a id="interface-RemoveTurnInput"></a>

**`RemoveTurnInput`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:47` · type · ×1 files · ×1 uses

```ts
export type RemoveTurnInput
```

<a id="interface-RewindInput"></a>

**`RewindInput`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:45` · type · ×1 files · ×1 uses

```ts
export type RewindInput
```

<a id="interface-checkpointsOf"></a>

**`checkpointsOf`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:187-189` · function · ×1 files · ×1 uses

```ts
export function checkpointsOf(session: SessionId, branch: readonly PiEntry[], runningTurnKey?: string): Checkpoint[]
```

The checkpoints of the session's active branch `branch`, oldest first; the running turn `runningTurnKey` has none.

<a id="interface-cutOfCheckpoint"></a>

**`cutOfCheckpoint`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:195-208` · function · ×1 files · ×1 uses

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

**`default`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:78` · unknown · ×1 files · ×1 uses

<a id="interface-CheckpointCut"></a>

**`CheckpointCut`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:50-54` · type · ×0 files · ×0 uses

```ts
export type CheckpointCut
```

Where a checkpoint cuts its session's conversation: `conversation` is the active branch from the root to the cut.

<a id="interface-resolveCheckpointCut"></a>

**`resolveCheckpointCut`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:177-184` · function · ×0 files · ×0 uses

```ts
export async function resolveCheckpointCut(
  sessions: Sessions,
  id: SessionId,
  checkpoint: CheckpointId,
): Promise<CheckpointCut>
```

The cut of `checkpoint` in the session `id` as its file reads now; `not_found` as `cutOfCheckpoint`.
