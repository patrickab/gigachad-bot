# `src/frontend/features/chat/composer/useDraftAttachments.ts`

The composer's draft attachments: uploads in flight, intake of files and references, removal and preview.

## Directory

- [`src/frontend/features/chat/composer/`](../composer.md)

## Imports

- [`src/frontend/features/chat/attachments.ts`](../attachments.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/composer/ChatInput.tsx`](ChatInput.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StoreFile`](#interface-StoreFile) | type | ×1 | ×1 | Stores a file and resolves to its attachment. | `src/frontend/features/chat/composer/useDraftAttachments.ts:11` |
| [`useDraftAttachments`](#interface-useDraftAttachments) | function | ×1 | ×1 | The composer's draft attachments: uploads in flight, intake, removal, and the full preview of one of them. | `src/frontend/features/chat/composer/useDraftAttachments.ts:20-112` |
| [`PendingUpload`](#interface-PendingUpload) | interface | ×0 | ×0 | A file on its way to the backend, shown from the local file until its attachment replaces it. | `src/frontend/features/chat/composer/useDraftAttachments.ts:14-17` |

<a id="interface-StoreFile"></a>

**`StoreFile`** · `src/frontend/features/chat/composer/useDraftAttachments.ts:11` · type · ×1 files · ×1 uses

```ts
export type StoreFile
```

Stores a file and resolves to its attachment.

<a id="interface-useDraftAttachments"></a>

**`useDraftAttachments`** · `src/frontend/features/chat/composer/useDraftAttachments.ts:20-112` · function · ×1 files · ×1 uses

```ts
export function useDraftAttachments(chatId: string, slug: string | null)
```

The composer's draft attachments: uploads in flight, intake, removal, and the full preview of one of them.

<a id="interface-PendingUpload"></a>

**`PendingUpload`** · `src/frontend/features/chat/composer/useDraftAttachments.ts:14-17` · interface · ×0 files · ×0 uses

```ts
export interface PendingUpload
```

A file on its way to the backend, shown from the local file until its attachment replaces it.
