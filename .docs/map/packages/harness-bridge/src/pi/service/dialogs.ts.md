# `packages/harness-bridge/src/pi/service/dialogs.ts`

Carries the questions, status lines and notices of Pi's extensions to clients and takes back the answers.

Pi extensions can ask the user something or show a short message while they work. This module turns those requests into engine events and transcript items, and hands an answer back to the waiting extension.

Consumes:
- The extension UI requests among Pi's events of every live session
- The end of turns and of Pi processes, which leave open dialogs without an asker
- The session registry's list of notices, which stores and announces each notice raised here

Provides:
- Open dialogs per session, each ended by one event: answered, cancelled or timed out; those open when the service crashes get none
- One status item per key, updated in place; the lines set now stand after the conversation and the notices in the transcript
- One notice per extension notification, in the order raised among the service's own notices

Invariants:
- An answer that does not fit the dialog's kind is rejected and leaves the dialog open
- Two kinds of extension request look like dialogs but are skipped here: tool approvals of a gated session and the engine extension's ask for held steers
- Notices are not kept here: a second list would put them out of order with the service's own notices

State:
- Open dialogs and status lines, in the service's memory; a restart forgets them

Facts:
- Pi confirms no dialog answer, so the dialog counts as ended before the answer is written to Pi
- The service runs its own timer for a dialog's timeout, because Pi resolves the dialog itself then
- A turn's end cancels only dialogs asked during a turn; one asked between turns stays open until answered, timed out or its process ends
- A Pi process's status lines are cleared when it ends; a line since taken over by a newer process stays
- A cleared key keeps its item, so setting it again updates the same item id
- An item that arrives between turns carries an empty turn key

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DIALOG_METHODS`](#interface-DIALOG_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ requestId, answer }`. | `packages/harness-bridge/src/pi/service/dialogs.ts:43-46` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/dialogs.ts:83` |

<a id="interface-DIALOG_METHODS"></a>

**`DIALOG_METHODS`** · `packages/harness-bridge/src/pi/service/dialogs.ts:43-46` · constant · ×1 files · ×2 uses

```ts
export const DIALOG_METHODS
```

The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ requestId, answer }`.

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/dialogs.ts:83` · unknown · ×1 files · ×1 uses
