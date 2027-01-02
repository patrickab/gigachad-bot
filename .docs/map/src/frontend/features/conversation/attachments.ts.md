# `src/frontend/features/conversation/attachments.ts`

Attachment handling shared by chats and agent threads: re-reading source files, saving edits, finding uploads.

An attachment with a `vaultPath` is a reference: it stands for a file that can change or be deleted after it was attached. Any other attachment can be a stored upload, whose owning chat and storage place its URL names.

Consumes:
- The backend's write of a referenced file, whose answer is the stored text
- HTTP 404 on a re-read as a missing source
- The file-saving hook's rule for which 409 of a write is a conflicting edit: every one but code `file_gone`
- The storage key in an upload's `/api/assets/attachment/…` URL

Provides:
- Only active references that were not missing are re-read for a send
- A missing source keeps the last content and marks the attachment `missing`; any other failed read leaves it unchanged
- Saving a reference writes its source and takes over what the source stored; a conflict becomes an error telling the user to open the file again, any other failure (`file_gone` included) passes on unchanged
- An edit changes `parsedMd` when the attachment has it, else `content`
- The chat, name and project an upload is stored under, none for a URL that names no upload
- Background deletion of the upload behind an attachment dropped from an agent thread's draft, which may lie under another conversation

Invariants:
- A missing reference is never saved, since that would recreate the deleted file

Facts:
- A failed delete of a draft's upload is not shown: the leftover only takes storage
- The edit's `base` is the text the edit started from, which can be older than the attachment's
- A missing PDF's URL is pointed at `PDFs/<name>` in the file viewer

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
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
- [`src/frontend/features/pi/PiComposer.tsx`](../pi/PiComposer.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isImageAttachment`](#interface-isImageAttachment) | function | ×5 | ×8 |  | `src/frontend/features/conversation/attachments.ts:7-9` |
| [`readReferences`](#interface-readReferences) | function | ×3 | ×3 |  | `src/frontend/features/conversation/attachments.ts:48-53` |
| [`withReferenceRead`](#interface-withReferenceRead) | function | ×3 | ×3 | `attachment` updated from the read of its source; a missing source keeps the last content and is marked `missing`. | `src/frontend/features/conversation/attachments.ts:56-64` |
| [`attachmentText`](#interface-attachmentText) | function | ×2 | ×2 | The text an edit changes. | `src/frontend/features/conversation/attachments.ts:67-69` |
| [`deleteThreadUpload`](#interface-deleteThreadUpload) | function | ×2 | ×2 | Delete the upload behind an attachment of an agent thread's draft, in the background. It may lie under another… | `src/frontend/features/conversation/attachments.ts:32-36` |
| [`liveReferencePaths`](#interface-liveReferencePaths) | function | ×2 | ×2 | Paths a send re-reads: active references that were not missing last time. | `src/frontend/features/conversation/attachments.ts:44-46` |
| [`saveAttachmentEdit`](#interface-saveAttachmentEdit) | function | ×2 | ×2 | `attachment` holding `text`, or what its source stored for it when it is a reference. `base` is the text the edit was… | `src/frontend/features/conversation/attachments.ts:85-90` |
| [`ReferenceReads`](#interface-ReferenceReads) | type | ×1 | ×2 | Per path the fresh attachment, `"missing"` for a 404, null for any other failure. | `src/frontend/features/conversation/attachments.ts:41` |
| [`storedUpload`](#interface-storedUpload) | function | ×1 | ×1 | Where the upload behind `attachment` is stored, null when its URL names none. | `src/frontend/features/conversation/attachments.ts:21-26` |
| [`uploadKey`](#interface-uploadKey) | function | ×1 | ×2 | The storage key in the attachment's URL, null when it is no upload's. | `src/frontend/features/conversation/attachments.ts:15-18` |
| [`AttachReference`](#interface-AttachReference) | type | ×0 | ×0 |  | `src/frontend/features/conversation/attachments.ts:38` |

<a id="interface-isImageAttachment"></a>

**`isImageAttachment`** · `src/frontend/features/conversation/attachments.ts:7-9` · function · ×5 files · ×8 uses

```ts
export function isImageAttachment(a: Attachment): boolean
```

<a id="interface-readReferences"></a>

**`readReferences`** · `src/frontend/features/conversation/attachments.ts:48-53` · function · ×3 files · ×3 uses

```ts
export async function readReferences(paths: string[], attachReference: AttachReference): Promise<ReferenceReads>
```

<a id="interface-withReferenceRead"></a>

**`withReferenceRead`** · `src/frontend/features/conversation/attachments.ts:56-64` · function · ×3 files · ×3 uses

```ts
export function withReferenceRead(attachment: Attachment, reads: ReferenceReads): Attachment
```

`attachment` updated from the read of its source; a missing source keeps the last content and is marked `missing`.

<a id="interface-attachmentText"></a>

**`attachmentText`** · `src/frontend/features/conversation/attachments.ts:67-69` · function · ×2 files · ×2 uses

```ts
export function attachmentText(attachment: Attachment): string | undefined
```

The text an edit changes.

<a id="interface-deleteThreadUpload"></a>

**`deleteThreadUpload`** · `src/frontend/features/conversation/attachments.ts:32-36` · function · ×2 files · ×2 uses

```ts
export function deleteThreadUpload(attachment: Attachment): void
```

Delete the upload behind an attachment of an agent thread's draft, in the background.
It may lie under another conversation than the thread's: a launcher's, or the empty chat the draft began in.

<a id="interface-liveReferencePaths"></a>

**`liveReferencePaths`** · `src/frontend/features/conversation/attachments.ts:44-46` · function · ×2 files · ×2 uses

```ts
export function liveReferencePaths(attachments: Attachment[]): string[]
```

Paths a send re-reads: active references that were not missing last time.

<a id="interface-saveAttachmentEdit"></a>

**`saveAttachmentEdit`** · `src/frontend/features/conversation/attachments.ts:85-90` · function · ×2 files · ×2 uses

```ts
export async function saveAttachmentEdit(attachment: Attachment, text: string, base = attachmentText(attachment)): Promise<Attachment>
```

`attachment` holding `text`, or what its source stored for it when it is a reference.
`base` is the text the edit was made from, which can be older than the attachment's.

<a id="interface-ReferenceReads"></a>

**`ReferenceReads`** · `src/frontend/features/conversation/attachments.ts:41` · type · ×1 files · ×2 uses

```ts
export type ReferenceReads
```

Per path the fresh attachment, `"missing"` for a 404, null for any other failure.

<a id="interface-storedUpload"></a>

**`storedUpload`** · `src/frontend/features/conversation/attachments.ts:21-26` · function · ×1 files · ×1 uses

```ts
export function storedUpload(attachment: Attachment): { chatId: string; name: string; slug: string | null } | null
```

Where the upload behind `attachment` is stored, null when its URL names none.

<a id="interface-uploadKey"></a>

**`uploadKey`** · `src/frontend/features/conversation/attachments.ts:15-18` · function · ×1 files · ×2 uses

```ts
export function uploadKey(attachment: Attachment): string | null
```

The storage key in the attachment's URL, null when it is no upload's.

<a id="interface-AttachReference"></a>

**`AttachReference`** · `src/frontend/features/conversation/attachments.ts:38` · type · ×0 files · ×0 uses

```ts
export type AttachReference
```
