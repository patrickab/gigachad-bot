# `src/frontend/features/chat/composer/useDraftAttachments.ts`

The composer's draft attachments: uploads in flight, intake of files and references, removal and preview.

## Directory

- [`src/frontend/features/chat/composer/`](../composer.md)

## Imports

- [`src/frontend/features/chat/attachments.ts`](../attachments.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/chat/composer/ChatInput.tsx`](ChatInput.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDraftAttachments`](#interface-useDraftAttachments) | function | ×1 | ×1 | The composer's draft attachments: uploads in flight, intake, removal, and the full preview of one of them. | `src/frontend/features/chat/composer/useDraftAttachments.ts:10-83` |

<a id="interface-useDraftAttachments"></a>

**`useDraftAttachments`** · `src/frontend/features/chat/composer/useDraftAttachments.ts:10-83` · function · ×1 files · ×1 uses

```ts
export function useDraftAttachments(chatId: string, slug: string | null)
```

The composer's draft attachments: uploads in flight, intake, removal, and the full preview of one of them.
