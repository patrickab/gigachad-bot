# `src/frontend/features/conversation/attachments.ts`

Refreshes attachments that point at a source file and saves edits made to an attachment's text.

An attachment with a `vaultPath` is a reference: it stands for a file that can change or be deleted after it was attached.

Consumes:
- The backend's write of a referenced file, whose answer is the stored text
- HTTP 404 as a missing source and 409 as a conflicting edit

Provides:
- Only active references that were not missing are re-read for a send
- A missing source keeps the last content and marks the attachment `missing`; any other failed read leaves it unchanged
- Saving a reference writes its source and takes over what the source stored; a 409 becomes an error telling the user to open the file again
- An edit changes `parsedMd` when the attachment has it, else `content`

Invariants:
- A missing reference is never saved, since that would recreate the deleted file

Facts:
- The edit's `base` is the text the edit started from, which can be older than the attachment's
- A missing PDF's URL is pointed at `PDFs/<name>` in the file viewer

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/ChatPair.tsx`](../chat/ChatPair.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](../chat/attachments.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../chat/useChatTurns.ts.md)
- [`src/frontend/features/conversation/MessageAttachments.tsx`](MessageAttachments.tsx.md)
- [`src/frontend/features/conversation/composer/useDraftAttachments.ts`](composer/useDraftAttachments.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isImageAttachment`](#interface-isImageAttachment) | function | ×5 | ×8 |  | `src/frontend/features/conversation/attachments.ts:5-7` |
| [`withReferenceRead`](#interface-withReferenceRead) | function | ×3 | ×3 | `attachment` updated from the read of its source; a missing source keeps the last content and is marked `missing`. | `src/frontend/features/conversation/attachments.ts:27-35` |
| [`attachmentText`](#interface-attachmentText) | function | ×2 | ×2 | The text an edit changes. | `src/frontend/features/conversation/attachments.ts:38-40` |
| [`liveReferencePaths`](#interface-liveReferencePaths) | function | ×2 | ×2 | Paths a send re-reads: active references that were not missing last time. | `src/frontend/features/conversation/attachments.ts:15-17` |
| [`readReferences`](#interface-readReferences) | function | ×2 | ×3 |  | `src/frontend/features/conversation/attachments.ts:19-24` |
| [`saveAttachmentEdit`](#interface-saveAttachmentEdit) | function | ×2 | ×2 | `attachment` holding `text`, or what its source stored for it when it is a reference. `base` is the text the edit was… | `src/frontend/features/conversation/attachments.ts:56-61` |
| [`ReferenceReads`](#interface-ReferenceReads) | type | ×1 | ×1 | Per path the fresh attachment, `"missing"` for a 404, null for any other failure. | `src/frontend/features/conversation/attachments.ts:12` |
| [`AttachReference`](#interface-AttachReference) | type | ×0 | ×0 |  | `src/frontend/features/conversation/attachments.ts:9` |

<a id="interface-isImageAttachment"></a>

**`isImageAttachment`** · `src/frontend/features/conversation/attachments.ts:5-7` · function · ×5 files · ×8 uses

```ts
export function isImageAttachment(a: Attachment): boolean
```

<a id="interface-withReferenceRead"></a>

**`withReferenceRead`** · `src/frontend/features/conversation/attachments.ts:27-35` · function · ×3 files · ×3 uses

```ts
export function withReferenceRead(attachment: Attachment, reads: ReferenceReads): Attachment
```

`attachment` updated from the read of its source; a missing source keeps the last content and is marked `missing`.

<a id="interface-attachmentText"></a>

**`attachmentText`** · `src/frontend/features/conversation/attachments.ts:38-40` · function · ×2 files · ×2 uses

```ts
export function attachmentText(attachment: Attachment): string | undefined
```

The text an edit changes.

<a id="interface-liveReferencePaths"></a>

**`liveReferencePaths`** · `src/frontend/features/conversation/attachments.ts:15-17` · function · ×2 files · ×2 uses

```ts
export function liveReferencePaths(attachments: Attachment[]): string[]
```

Paths a send re-reads: active references that were not missing last time.

<a id="interface-readReferences"></a>

**`readReferences`** · `src/frontend/features/conversation/attachments.ts:19-24` · function · ×2 files · ×3 uses

```ts
export async function readReferences(paths: string[], attachReference: AttachReference): Promise<ReferenceReads>
```

<a id="interface-saveAttachmentEdit"></a>

**`saveAttachmentEdit`** · `src/frontend/features/conversation/attachments.ts:56-61` · function · ×2 files · ×2 uses

```ts
export async function saveAttachmentEdit(attachment: Attachment, text: string, base = attachmentText(attachment)): Promise<Attachment>
```

`attachment` holding `text`, or what its source stored for it when it is a reference.
`base` is the text the edit was made from, which can be older than the attachment's.

<a id="interface-ReferenceReads"></a>

**`ReferenceReads`** · `src/frontend/features/conversation/attachments.ts:12` · type · ×1 files · ×1 uses

```ts
export type ReferenceReads
```

Per path the fresh attachment, `"missing"` for a 404, null for any other failure.

<a id="interface-AttachReference"></a>

**`AttachReference`** · `src/frontend/features/conversation/attachments.ts:9` · type · ×0 files · ×0 uses

```ts
export type AttachReference
```
