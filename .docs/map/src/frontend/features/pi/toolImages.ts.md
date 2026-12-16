# `src/frontend/features/pi/toolImages.ts`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/lib/backend/urls.ts`](../../lib/backend/urls.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/pi/HeldMessages.tsx`](HeldMessages.tsx.md)
- [`src/frontend/features/pi/PiTranscript.tsx`](PiTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`toolImageAttachments`](#interface-toolImageAttachments) | function | ×2 | ×2 | The images of `toolName`'s result as chat image attachments: a stored image links `/api/pi/media/&lt;hash>` with its… | `src/frontend/features/pi/toolImages.ts:17-35` |
| [`toolImagesOf`](#interface-toolImagesOf) | function | ×1 | ×1 | The image blocks of a tool run's result, in order. | `src/frontend/features/pi/toolImages.ts:8-10` |
| [`userImageAttachments`](#interface-userImageAttachments) | function | ×1 | ×2 | The image blocks of a user message as chat image attachments (none for a plain-text message). | `src/frontend/features/pi/toolImages.ts:38-41` |

<a id="interface-toolImageAttachments"></a>

**`toolImageAttachments`** · `src/frontend/features/pi/toolImages.ts:17-35` · function · ×2 files · ×2 uses

```ts
export function toolImageAttachments(toolName: string, images: ToolImage[]): Attachment[]
```

The images of `toolName`'s result as chat image attachments: a stored image links `/api/pi/media/<hash>` with its thumbnail,
an inline one (pi-host could not store it) its data URL. Names are unique per image (the attachment's identity), so the
same image twice shows once.

<a id="interface-toolImagesOf"></a>

**`toolImagesOf`** · `src/frontend/features/pi/toolImages.ts:8-10` · function · ×1 files · ×1 uses

```ts
export function toolImagesOf(run: ToolRun | undefined): ToolImage[]
```

The image blocks of a tool run's result, in order.

<a id="interface-userImageAttachments"></a>

**`userImageAttachments`** · `src/frontend/features/pi/toolImages.ts:38-41` · function · ×1 files · ×2 uses

```ts
export function userImageAttachments(content: unknown): Attachment[]
```

The image blocks of a user message as chat image attachments (none for a plain-text message).
