# `src/pi/service/dialogs.ts`

Turns Pi's extension_ui_request events into dialogs, status items and notices, and sends the answers back.

takePiEvent routes select/confirm/input/editor to openDialog (a dialog.requested event whose requestId is [session, Pi's request id]), setStatus to a status item and notify to a notice. The tool hook extension's approval request of a gated session is skipped (toolHooks.ts takes it). Every dialog ends with exactly one dialog.ended: answered or cancelled by answerDialog, cancelled when its turn or Pi process ends, timed_out after Pi's timeout.

Consumes:
- LiveSession.observe, LiveSession.send(extension_ui_response), LiveSession.exited
- Sessions.onLiveSessionStarted, onTurnEnded, addTranscriptItems, onSessionDeleted
- toolHooks.ts isToolApprovalRequest

Provides:
- pendingDialogs, answerDialog
- status and notice items after the conversation's items in transcript

State:
- openDialogs, statusLinesBySession, noticesBySession in memory only; a service restart forgets them
- a deleted session's status lines and notices are dropped (onSessionDeleted); its open dialogs end with its Pi process

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/ids.ts`](../ids.ts.md)
- [`src/pi/piProcess.ts`](../piProcess.ts.md)
- [`src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`src/pi/service/server.ts`](server.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`src/pi/service/sessions.ts`](sessions.ts.md)
- [`src/pi/service/toolHooks.ts`](toolHooks.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DIALOG_METHODS`](#interface-DIALOG_METHODS) | constant | ×1 | ×2 | The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ requestId, answer }`. | `src/pi/service/dialogs.ts:42-45` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/dialogs.ts:82` |

<a id="interface-DIALOG_METHODS"></a>

**`DIALOG_METHODS`** · `src/pi/service/dialogs.ts:42-45` · constant · ×1 files · ×2 uses

```ts
export const DIALOG_METHODS
```

The service methods of the `Engine` operations of the same name; inputs `{ id }` and `{ requestId, answer }`.

<a id="interface-default"></a>

**`default`** · `src/pi/service/dialogs.ts:82` · unknown · ×1 files · ×1 uses
