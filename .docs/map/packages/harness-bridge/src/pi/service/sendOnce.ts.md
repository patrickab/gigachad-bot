# `packages/harness-bridge/src/pi/service/sendOnce.ts`

Sends a message to a Pi session at most once per caller's key, and answers which turn holds a key.

A caller whose send got no answer cannot tell whether the agent got the message, and a plain send repeated could give it twice. With a key of its own for the message (`sendOnce`), the caller can repeat the call, and `sentTurn` asks for the key's turn without sending anything.

Consumes:
- The session file's active branch: the turn marker that carries the message key, and what follows that marker
- The shared session state, which starts the turn under the session's writer lock
- A live Pi's user `message_end` event, and its answer to a later `get_state` as proof that the message was appended

Provides:
- A key is held when, after the last marker with it on the active branch, a user message or a turn-handled record (an extension command) comes before any other marker; a marker alone, as a refused or cancelled prompt leaves, holds nothing
- A repeat is a call with a held key, or one made while the first call with that key is under way, in the same session; it sends nothing and answers that turn with `isRepeat: true`, whatever its text or images
- The same text under another key is another message
- A new key starts a turn as a plain send does: it is refused `conflict` while another turn runs, and is never steered or queued
- `sendOnce` answers once the session file holds the message or the handled record, without waiting for the turn's end
- A turn that ends without storing the message rejects `unavailable`, asking to repeat the call; the key then holds nothing
- A repeat that waited for a first call which rejected gets the same rejection
- `sentTurn` answers the turn of a held key or `null`, and changes nothing
- An empty key rejects `invalid_input`

Invariants:
- The session file is the only lasting record of a key, so a repeat is recognised after a service restart, and a rewind past the message frees the key
- The key is asked again under the writer lock right before Pi gets the prompt: a Pi left behind by a killed service may have stored the message meanwhile, and the new turn then ends interrupted while the call answers the stored one
- The calls under way are recorded without an await between the lookup and the record, else two calls with one key would both send

State:
- The first calls under way by session and key, and the waits for a turn's first user message, both in memory

Facts:
- Pi emits a message right before it appends it, so the file is read again only after Pi answered a further request
- A handled command is recorded by the time the turn is accepted, while a run it started may go on without a user message, so the call does not wait for one then

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/piExtension.ts`](../piExtension.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/sendOnce.ts:26` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/sendOnce.ts:26` · unknown · ×1 files · ×1 uses
