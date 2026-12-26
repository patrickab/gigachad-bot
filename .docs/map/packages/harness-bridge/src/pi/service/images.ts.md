# `packages/harness-bridge/src/pi/service/images.ts`

Returns an image of a session's conversation by its id, and declares image support for messages.

Consumes:
- The session's conversation, the only place the image bytes are kept: the live one while a turn runs, else its file

Provides:
- An image's bytes by id
- The images capability, which tells clients that messages may hold images; the engine does not check it when it sends one

Facts:
- An image id names its session, so there is no index and nothing is stored beside the session file
- Sending images is not done here: they reach Pi inline with the prompt through turn control

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/wire/operations.ts`](../wire/operations.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/images.ts:23` |

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/images.ts:23` · unknown · ×1 files · ×1 uses
