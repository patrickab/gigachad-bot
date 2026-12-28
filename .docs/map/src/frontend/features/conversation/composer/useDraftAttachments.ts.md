# `src/frontend/features/conversation/composer/useDraftAttachments.ts`

Keeps the files a composer sends along: uploads, references and previews, stored with the conversation's draft.

Consumes:
- The draft store, under the `gigachad:attachments:` prefix
- The backend's upload and reference calls

Provides:
- Attachments, running uploads and their cancel, the MinerU choice for uploaded PDFs and the preview

Invariants:
- Chips, removal and preview tell attachments apart by name, so every intake must keep names unique

State:
- Attachments per draft key in `localStorage`; running uploads in the component and lost on unmount

Facts:
- An upload that finishes after the draft's key changed lands under the new key

## Directory

- [`src/frontend/features/conversation/composer/`](../composer.md)

## Imports

- [`src/frontend/features/conversation/attachments.ts`](../attachments.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/conversation/composer/ChatInput.tsx`](ChatInput.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](useComposerDraft.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`StoreFile`](#interface-StoreFile) | type | ×1 | ×1 | Stores a file and resolves to its attachment. | `src/frontend/features/conversation/composer/useDraftAttachments.ts:16` |
| [`clearDraftAttachments`](#interface-clearDraftAttachments) | function | ×1 | ×1 | Drop every draft attachment of `draftKey`. | `src/frontend/features/conversation/composer/useDraftAttachments.ts:112-114` |
| [`moveDraftAttachments`](#interface-moveDraftAttachments) | function | ×1 | ×1 | Move the draft attachments of `from` behind those of `to`, dropping what `fitting` leaves out. | `src/frontend/features/conversation/composer/useDraftAttachments.ts:117-126` |
| [`useDraftAttachments`](#interface-useDraftAttachments) | function | ×1 | ×1 | The composer's draft attachments: uploads in flight, intake, removal, and the full preview of one of them. `draftKey`… | `src/frontend/features/conversation/composer/useDraftAttachments.ts:129-231` |
| [`PendingUpload`](#interface-PendingUpload) | interface | ×0 | ×0 | A file on its way to the backend, shown from the local file until its attachment replaces it. | `src/frontend/features/conversation/composer/useDraftAttachments.ts:19-22` |

<a id="interface-StoreFile"></a>

**`StoreFile`** · `src/frontend/features/conversation/composer/useDraftAttachments.ts:16` · type · ×1 files · ×1 uses

```ts
export type StoreFile
```

Stores a file and resolves to its attachment.

<a id="interface-clearDraftAttachments"></a>

**`clearDraftAttachments`** · `src/frontend/features/conversation/composer/useDraftAttachments.ts:112-114` · function · ×1 files · ×1 uses

```ts
export function clearDraftAttachments(draftKey: string): void
```

Drop every draft attachment of `draftKey`.

<a id="interface-moveDraftAttachments"></a>

**`moveDraftAttachments`** · `src/frontend/features/conversation/composer/useDraftAttachments.ts:117-126` · function · ×1 files · ×1 uses

```ts
export function moveDraftAttachments(from: string, to: string, fitting: (attachments: Attachment[]) => Attachment[] = (all) => all): void
```

Move the draft attachments of `from` behind those of `to`, dropping what `fitting` leaves out.

<a id="interface-useDraftAttachments"></a>

**`useDraftAttachments`** · `src/frontend/features/conversation/composer/useDraftAttachments.ts:129-231` · function · ×1 files · ×1 uses

```ts
export function useDraftAttachments(chatId: string, slug: string | null, draftKey: string | null)
```

The composer's draft attachments: uploads in flight, intake, removal, and the full preview of one of them. `draftKey` is the one of `useComposerDraft`, null keeps them in memory only.

<a id="interface-PendingUpload"></a>

**`PendingUpload`** · `src/frontend/features/conversation/composer/useDraftAttachments.ts:19-22` · interface · ×0 files · ×0 uses

```ts
export interface PendingUpload
```

A file on its way to the backend, shown from the local file until its attachment replaces it.
