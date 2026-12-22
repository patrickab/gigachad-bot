# `src/pi/service/images.ts`

Operation group answering image(ImageId) from the session's conversation.

Image bytes live only inline in the session file's entries; the group decodes the ImageId to its session and asks the conversation (live, else from the file).

Consumes:
- ids.ts decodeImageId
- Sessions.conversationOf

Provides:
- service method sessions.image; capability images

Invariants:
- nothing is stored beside the session file
- a malformed or unknown ImageId rejects not_found

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/ids.ts`](../ids.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Imported by

- [`src/pi/engine.ts`](../engine.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`IMAGE_METHODS`](#interface-IMAGE_METHODS) | constant | ×1 | ×1 | The service method of the `Engine` operation of the same name; input `{ id }` (the `ImageId`). | `src/pi/service/images.ts:14-16` |
| [`default`](#interface-default) | unknown | ×1 | ×1 |  | `src/pi/service/images.ts:30` |

<a id="interface-IMAGE_METHODS"></a>

**`IMAGE_METHODS`** · `src/pi/service/images.ts:14-16` · constant · ×1 files · ×1 uses

```ts
export const IMAGE_METHODS
```

The service method of the `Engine` operation of the same name; input `{ id }` (the `ImageId`).

<a id="interface-default"></a>

**`default`** · `src/pi/service/images.ts:30` · unknown · ×1 files · ×1 uses
