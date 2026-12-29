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
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/fork.ts`](fork.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`checkpointsOf`](#interface-checkpointsOf) | function | ×1 | ×1 | Oldest first; the running turn has none. | `packages/harness-bridge/src/pi/service/checkpoints.ts:123-125` |
| [`conversationUpTo`](#interface-conversationUpTo) | function | ×1 | ×1 | `branch` up to the last entry of the checkpoint's turn; throws `not_found` unless it ends a turn of `branch`. | `packages/harness-bridge/src/pi/service/checkpoints.ts:128-141` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/checkpoints.ts:34` |

<a id="interface-checkpointsOf"></a>

**`checkpointsOf`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:123-125` · function · ×1 files · ×1 uses

```ts
export function checkpointsOf(session: SessionId, branch: readonly PiEntry[], runningTurnKey?: string): Checkpoint[]
```

Oldest first; the running turn has none.

<a id="interface-conversationUpTo"></a>

**`conversationUpTo`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:128-141` · function · ×1 files · ×1 uses

```ts
export function conversationUpTo(
  session: SessionId,
  branch: readonly PiEntry[],
  checkpoint: CheckpointId,
  runningTurnKey?: string,
): PiEntry[]
```

`branch` up to the last entry of the checkpoint's turn; throws `not_found` unless it ends a turn of `branch`.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/checkpoints.ts:34` · unknown · ×1 files · ×1 uses
