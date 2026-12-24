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

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`IMAGE_METHODS`](#interface-IMAGE_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id }` (the `ImageId`). | `packages/harness-bridge/src/pi/service/images.ts:14-16` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `packages/harness-bridge/src/pi/service/images.ts:30` |

<a id="interface-IMAGE_METHODS"></a>

**`IMAGE_METHODS`** · `packages/harness-bridge/src/pi/service/images.ts:14-16` · constant · ×1 files · ×1 uses

```ts
export const IMAGE_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id }` (the `ImageId`).

<a id="interface-default"></a>

**`default`** · `packages/harness-bridge/src/pi/service/images.ts:30` · unknown · ×1 files · ×1 uses
