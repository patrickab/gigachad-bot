# `src/pi/service/sessionDeletion.ts`

Operation group of `deleteSession` (capability `delete`): the only operation that removes a Pi session file.

Interrupts the running turn, then under the session's writer lock (session on disk, so a Pi outside the service refuses open_elsewhere) removes the session through Sessions.removeSession, forgets its marks and appends `session.deleted` last.

Consumes:
- TurnControl.interrupt (drops pending messages, ends the running turn interrupted)
- Sessions.sessionOnDisk, removeSession
- ServiceApi.withSessionWriter, appendEvent
- marks.ts forgetMarks

Provides:
- service method `sessions.delete` with input DeleteSessionInput { id }
- capability `delete`

Invariants:
- session.deleted is the session's last event: appended inside the lock after everything is removed
- the session is looked up again inside the lock, so a second deletion waiting behind the first rejects not_found

Facts:
- the interrupt runs before the open_elsewhere refusal: a service turn running while a terminal Pi also holds the file ends interrupted and the session stays

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/marks.ts`](../marks.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DeleteSessionInput`](#interface-DeleteSessionInput) | type | ×1 | ×1 |  | `src/pi/service/sessionDeletion.ts:24` |
| [`SESSION_DELETION_METHODS`](#interface-SESSION_DELETION_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name. | `src/pi/service/sessionDeletion.ts:20-22` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/sessionDeletion.ts:43` |

<a id="interface-DeleteSessionInput"></a>

**`DeleteSessionInput`** · `src/pi/service/sessionDeletion.ts:24` · type · ×1 files · ×1 uses

```ts
export type DeleteSessionInput
```

<a id="interface-SESSION_DELETION_METHODS"></a>

**`SESSION_DELETION_METHODS`** · `src/pi/service/sessionDeletion.ts:20-22` · constant · ×1 files · ×1 uses

```ts
export const SESSION_DELETION_METHODS
```

The service method of the `Engine` operation of the same name.

<a id="interface-default"></a>

**`default`** · `src/pi/service/sessionDeletion.ts:43` · unknown · ×1 files · ×1 uses
