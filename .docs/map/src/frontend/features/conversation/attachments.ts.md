# `src/frontend/features/conversation/attachments.ts`

What the message box and message views do with an attachment: re-reading a live reference from its source and saving…

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/chat/ChatPair.tsx`](../chat/ChatPair.tsx.md)
- [`src/frontend/features/chat/attachments.ts`](../chat/attachments.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../chat/useChatTurns.ts.md)
- [`src/frontend/features/conversation/MessageAttachments.tsx`](MessageAttachments.tsx.md)
- [`src/frontend/features/conversation/composer/useDraftAttachments.ts`](composer/useDraftAttachments.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isImageAttachment`](#interface-isImageAttachment) | function | ×3 | ×6 |  | `src/frontend/features/conversation/attachments.ts:6-8` |
| [`withReferenceRead`](#interface-withReferenceRead) | function | ×3 | ×3 | `attachment` updated from the read of its source, itself when it was not read or the read failed. | `src/frontend/features/conversation/attachments.ts:37-45` |
| [`attachmentText`](#interface-attachmentText) | function | ×2 | ×2 | The text of `attachment` that an edit changes: `parsedMd` wins over `content`. | `src/frontend/features/conversation/attachments.ts:48-50` |
| [`liveReferencePaths`](#interface-liveReferencePaths) | function | ×2 | ×2 | Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its… | `src/frontend/features/conversation/attachments.ts:17-19` |
| [`readReferences`](#interface-readReferences) | function | ×2 | ×3 | Read each distinct path in `paths` once. | `src/frontend/features/conversation/attachments.ts:22-27` |
| [`saveAttachmentEdit`](#interface-saveAttachmentEdit) | function | ×2 | ×2 | `attachment` with `text` as its edited text, saved to its source first when it is a reference, then holding what was… | `src/frontend/features/conversation/attachments.ts:68-72` |
| [`ReferenceReads`](#interface-ReferenceReads) | type | ×1 | ×1 | Result per re-read path: the fresh attachment, `"missing"` for a 404, null for any other failure (kept as is, retried… | `src/frontend/features/conversation/attachments.ts:14` |
| [`AttachReference`](#interface-AttachReference) | type | ×0 | ×0 | Re-read a document reference by its path (`attachReference` in the API module). | `src/frontend/features/conversation/attachments.ts:11` |

<a id="interface-isImageAttachment"></a>

**`isImageAttachment`** · `src/frontend/features/conversation/attachments.ts:6-8` · function · ×3 files · ×6 uses

```ts
export function isImageAttachment(a: Attachment): boolean
```

<a id="interface-withReferenceRead"></a>

**`withReferenceRead`** · `src/frontend/features/conversation/attachments.ts:37-45` · function · ×3 files · ×3 uses

```ts
export function withReferenceRead(attachment: Attachment, reads: ReferenceReads): Attachment
```

`attachment` updated from the read of its source, itself when it was not read or the read failed.

- Follows a moved file: the fresh `vaultPath` and `url` replace the old ones
- A missing source keeps the last known content and is marked `missing`. A PDF then shows its PDF-library copy
- A PDF whose extraction is still running keeps its previous extraction
- `extractionFailed` is the read's: an extraction can fail after the attach, or succeed on a later try

<a id="interface-attachmentText"></a>

**`attachmentText`** · `src/frontend/features/conversation/attachments.ts:48-50` · function · ×2 files · ×2 uses

```ts
export function attachmentText(attachment: Attachment): string | undefined
```

The text of `attachment` that an edit changes: `parsedMd` wins over `content`.

<a id="interface-liveReferencePaths"></a>

**`liveReferencePaths`** · `src/frontend/features/conversation/attachments.ts:17-19` · function · ×2 files · ×2 uses

```ts
export function liveReferencePaths(attachments: Attachment[]): string[]
```

Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its last known text.

<a id="interface-readReferences"></a>

**`readReferences`** · `src/frontend/features/conversation/attachments.ts:22-27` · function · ×2 files · ×3 uses

```ts
export async function readReferences(paths: string[], attachReference: AttachReference): Promise<ReferenceReads>
```

Read each distinct path in `paths` once.

<a id="interface-saveAttachmentEdit"></a>

**`saveAttachmentEdit`** · `src/frontend/features/conversation/attachments.ts:68-72` · function · ×2 files · ×2 uses

```ts
export async function saveAttachmentEdit(attachment: Attachment, text: string, base = attachmentText(attachment)): Promise<Attachment>
```

`attachment` with `text` as its edited text, saved to its source first when it is a reference, then holding what was stored.

- `base` is the text the edit was made from, given by an editor whose text can be older than the attachment's
- A missing reference is a read-only snapshot: saving it would recreate the deleted file

<a id="interface-ReferenceReads"></a>

**`ReferenceReads`** · `src/frontend/features/conversation/attachments.ts:14` · type · ×1 files · ×1 uses

```ts
export type ReferenceReads
```

Result per re-read path: the fresh attachment, `"missing"` for a 404, null for any other failure (kept as is, retried next time).

<a id="interface-AttachReference"></a>

**`AttachReference`** · `src/frontend/features/conversation/attachments.ts:11` · type · ×0 files · ×0 uses

```ts
export type AttachReference
```

Re-read a document reference by its path (`attachReference` in the API module).
