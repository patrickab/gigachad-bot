# `packages/harness-bridge/src/pi/service/fork.ts`

Creates a new session that continues a copy of an existing one, whole or up to a checkpoint.

Consumes:
- The source session's file, its active branch and its stored agent setup
- The checkpoint cut, which decides how much of the conversation is copied

Provides:
- A new session file beside the source's, naming the source as its parent, in the format Pi's own fork writes
- The fork's summary, announced like any new session

Invariants:
- The source is only read: its file, its position and its Pi process stay untouched
- Copied entries stay unchanged, ids and turn markers included, so turn keys carry over to the fork
- A fork never holds a part of the turn running in this service

Facts:
- While a turn runs here the source's writer lock is not taken: that turn holds it until it ends, and waiting would block the fork
- Otherwise the source is read under its lock only for the check that no Pi outside the service holds it
- Model and thinking level are those the copied entries record at the cut, not the source's current ones
- Archive and pin marks are not copied, because they are keyed by session id
- Without any ended turn the fork holds only the entries before the first turn

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FORK_METHODS`](#interface-FORK_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `packages/harness-bridge/src/pi/service/fork.ts:30-32` |
| [`ForkInput`](#interface-ForkInput) | type | ×1 | ×1 | Without `checkpoint` the fork is of the whole session. | `packages/harness-bridge/src/pi/service/fork.ts:35` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/fork.ts:45` |

<a id="interface-FORK_METHODS"></a>

**`FORK_METHODS`** · `packages/harness-bridge/src/pi/service/fork.ts:30-32` · constant · ×1 files · ×1 uses

```ts
export const FORK_METHODS
```

The service method of the `Engine` operation of the same name.

<a id="interface-ForkInput"></a>

**`ForkInput`** · `packages/harness-bridge/src/pi/service/fork.ts:35` · type · ×1 files · ×1 uses

```ts
export type ForkInput
```

Without `checkpoint` the fork is of the whole session.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/fork.ts:45` · unknown · ×1 files · ×1 uses
