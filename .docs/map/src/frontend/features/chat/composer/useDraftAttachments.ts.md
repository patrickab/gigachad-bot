# `src/frontend/features/chat/composer/useDraftAttachments.ts`

Manages the attachments of a message not yet sent: uploading, removing, previewing and editing them.

Consumes:
- The chat and project uploads are stored under, or a storage function of the caller

Provides:
- The draft's attachments, uploads in progress and the last upload error
- Unique names among the draft's attachments, whichever way they came in
- The question whether an uploaded PDF's text is to be extracted
- Preview and editing of one attachment

Invariants:
- No two draft attachments share a name: removal, preview and the chips' keys tell them apart by it
- An upload next to a file reference of the same name keeps its stored name, by which the chat backend finds it; the reference is renamed

State:
- In the message box only: unlike text and chips, draft attachments do not survive a reload

Facts:
- Upload names are numbered per conversation, so an attachment returned from another conversation often has the name of a new upload; the later one then gets a number before its extension
- Adding the same file (same URL) again replaces the draft's copy, which keeps its name
- Removing a running upload does not abort it: its result is dropped on arrival
- Declining extraction means the model gets no text of the PDF; accepting extracts it at send
- A reference is re-read before its preview opens, so Neovim starts from the current file; when that read fails, the preview opens with the copy the draft holds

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
| [`StoreFile`](#interface-StoreFile) | type | ×1 | ×1 | Stores a file and resolves to its attachment. | `src/frontend/features/chat/composer/useDraftAttachments.ts:13` |
| [`useDraftAttachments`](#interface-useDraftAttachments) | function | ×1 | ×1 | The composer's draft attachments: uploads in flight, intake, removal, and the full preview of one of them. | `src/frontend/features/chat/composer/useDraftAttachments.ts:41-132` |
| [`PendingUpload`](#interface-PendingUpload) | interface | ×0 | ×0 | A file on its way to the backend, shown from the local file until its attachment replaces it. | `src/frontend/features/chat/composer/useDraftAttachments.ts:16-19` |

<a id="interface-StoreFile"></a>

**`StoreFile`** · `src/frontend/features/chat/composer/useDraftAttachments.ts:13` · type · ×1 files · ×1 uses

```ts
export type StoreFile
```

Stores a file and resolves to its attachment.

<a id="interface-useDraftAttachments"></a>

**`useDraftAttachments`** · `src/frontend/features/chat/composer/useDraftAttachments.ts:41-132` · function · ×1 files · ×1 uses

```ts
export function useDraftAttachments(chatId: string, slug: string | null)
```

The composer's draft attachments: uploads in flight, intake, removal, and the full preview of one of them.

<a id="interface-PendingUpload"></a>

**`PendingUpload`** · `src/frontend/features/chat/composer/useDraftAttachments.ts:16-19` · interface · ×0 files · ×0 uses

```ts
export interface PendingUpload
```

A file on its way to the backend, shown from the local file until its attachment replaces it.
