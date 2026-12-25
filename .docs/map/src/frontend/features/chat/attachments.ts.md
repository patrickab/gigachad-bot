# `src/frontend/features/chat/attachments.ts`

The rules for chat attachments: what the model reads of them, their URLs, refreshing referenced files, deleting uploads.

An attachment is either an upload copied into the chat or a live reference to an app document or a file on disk (it has a `vaultPath`). These functions prepare both for sending, re-read references so the model sees the current file, store edits back to the source, and delete the upload of a removed attachment.

Consumes:
- Attachment and message records of saved chats
- An injected parser that extracts text from uploaded files and marks those whose extraction failed
- Reading and writing of referenced files, and deletion of uploads, through the API client

Provides:
- The hidden text put ahead of the prompt for active text attachments
- A complete chat request with parsed files and active images, or a rejection when the parser fails, an upload's extraction is marked failed, or an active reference without text carries a failed extraction
- References updated from their source, or marked missing
- An edit saved over the base its editor names, else the attachment's text, so the source merges in changes made since; the attachment takes the stored text, a refused edit rejects
- Deletion of a removed attachment's upload, only when the open chat owns it
- Documents made from a tool call's diagram, mind map or plot

Invariants:
- A message's `hiddenContent` is rebuilt with every change to its attachments, else the model reads stale text
- Extracted text (`parsedMd`, which an edit of it replaces) wins over `content`; an attachment without it is edited in `content`
- A missing reference is never saved: writing it would recreate the deleted file
- Naming images in a request and switching the sent ones off go by the same identity
- A removal deletes no file for a live reference or for an upload whose URL names another chat: a branch shows its parent's uploads

Facts:
- A refused edit gets a message of its own: the file route's offers saving again, which would be refused again here since the attachment keeps its old text
- An uploaded image is named in a request by the storage key in its URL, as names like `img-01.png` repeat in every chat; without an upload URL it goes by its bare name
- The chat id in the URL decides who owns an upload; the project slug does not, as it goes stale with a project rename or a move of the chat
- An own upload is deleted under the URL's project first, and under the open project only after a 404: a moved chat can hold two files of one name in two projects
- An image that is a live reference is left out of the request and stays switched on: the chat route takes uploads only
- A loaded attachment of an app document takes its URL from `vaultPath`: a project rename rewrites that key but leaves the stored URL on the old one
- Uploads, files on disk and library PDFs keep their stored URL: a missing PDF's URL names its library copy while `vaultPath` still names the lost file
- Stored URLs are absolute against the origin of the upload, so only their path is trusted and rebased onto the current API
- The open chat's id and project do not locate an upload reliably: uploads stay under the chat and project that were active when sent
- Images are switched off once sent; text attachments stay active
- A 404 marks a reference missing, any other read failure leaves it as is for the next send
- An uploaded PDF without text is parsed at send unless its extraction was declined; a referenced PDF is not, so its `extractionFailed` comes from the attach or the latest re-read

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/toolCalls.ts`](../../lib/toolCalls.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](ChatContainer.tsx.md)
- [`src/frontend/features/chat/ChatPair.tsx`](ChatPair.tsx.md)
- [`src/frontend/features/chat/chatStore.ts`](chatStore.ts.md)
- [`src/frontend/features/chat/composer/useDraftAttachments.ts`](composer/useDraftAttachments.ts.md)
- [`src/frontend/features/chat/messages/MessageAttachments.tsx`](messages/MessageAttachments.tsx.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](useChatPersistence.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](useChatTurns.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../mobile/chat/useChatSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`attachmentText`](#interface-attachmentText) | function | ×2 | ×2 | The text of `attachment` that an edit changes: `parsedMd` wins over `content`. | `src/frontend/features/chat/attachments.ts:206-208` |
| [`buildAttachedSend`](#interface-buildAttachedSend) | function | ×2 | ×2 | Pure attachment-intake transform: parses unparsed non-image attachments (via injected `parse`), merges results back,… | `src/frontend/features/chat/attachments.ts:265-292` |
| [`deactivateSentImages`](#interface-deactivateSentImages) | function | ×2 | ×2 | Switch off the images a request named in its `img_paths`. | `src/frontend/features/chat/attachments.ts:295-311` |
| [`findAttachment`](#interface-findAttachment) | function | ×2 | ×4 | The attachment of `msg` named `name`, if any. | `src/frontend/features/chat/attachments.ts:96-98` |
| [`isImageAttachment`](#interface-isImageAttachment) | function | ×2 | ×2 |  | `src/frontend/features/chat/attachments.ts:39-41` |
| [`liveReferencePaths`](#interface-liveReferencePaths) | function | ×2 | ×2 | Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its… | `src/frontend/features/chat/attachments.ts:167-169` |
| [`normalizeMessageAttachments`](#interface-normalizeMessageAttachments) | function | ×2 | ×2 |  | `src/frontend/features/chat/attachments.ts:72-75` |
| [`readReferences`](#interface-readReferences) | function | ×2 | ×3 | Read each distinct path in `paths` once. | `src/frontend/features/chat/attachments.ts:172-177` |
| [`saveAttachmentEdit`](#interface-saveAttachmentEdit) | function | ×2 | ×2 | `attachment` with `text` as its edited text, saved to its source first when it is a reference, then holding what was… | `src/frontend/features/chat/attachments.ts:226-230` |
| [`withAttachments`](#interface-withAttachments) | function | ×2 | ×3 | Replace a message's attachments and rebuild the model-facing `hiddenContent` from them. | `src/frontend/features/chat/attachments.ts:91-93` |
| [`withReferenceRead`](#interface-withReferenceRead) | function | ×2 | ×2 | `attachment` updated from the read of its source, itself when it was not read or the read failed. | `src/frontend/features/chat/attachments.ts:187-195` |
| [`applyReferenceReads`](#interface-applyReferenceReads) | function | ×1 | ×2 | `messages` with every reference in `reads` updated and the text the model reads rebuilt. Untouched messages keep their… | `src/frontend/features/chat/attachments.ts:198-203` |
| [`collectActiveImagePaths`](#interface-collectActiveImagePaths) | function | ×1 | ×1 | The `img_paths` of every image switched on in `messages`. | `src/frontend/features/chat/attachments.ts:135-137` |
| [`deleteOwnUpload`](#interface-deleteOwnUpload) | function | ×1 | ×1 | Delete the stored upload of an attachment removed from chat `chatId`, if that chat owns it. | `src/frontend/features/chat/attachments.ts:242-259` |
| [`toolArtifactDocument`](#interface-toolArtifactDocument) | function | ×1 | ×1 | Turn a renderable chat-tool result into a normal document for later reuse. | `src/frontend/features/chat/attachments.ts:22-37` |
| [`withAttachment`](#interface-withAttachment) | function | ×1 | ×3 | `msg` with its attachment `name` replaced by `update(attachment)` (null drops it) and `hiddenContent` rebuilt; null… | `src/frontend/features/chat/attachments.ts:101-104` |
| [`AttachReference`](#interface-AttachReference) | type | ×0 | ×0 | Re-read a document reference by its path (`attachReference` in the API module). | `src/frontend/features/chat/attachments.ts:161` |
| [`ReferenceReads`](#interface-ReferenceReads) | type | ×0 | ×0 | Result per re-read path: the fresh attachment, `"missing"` for a 404, null for any other failure (kept as is, retried… | `src/frontend/features/chat/attachments.ts:164` |
| [`buildHiddenContent`](#interface-buildHiddenContent) | function | ×0 | ×0 |  | `src/frontend/features/chat/attachments.ts:77-88` |
| [`composeUserMessage`](#interface-composeUserMessage) | function | ×0 | ×0 | The text the model receives for a user turn: attached-file content ahead of the prompt, with a default prompt for… | `src/frontend/features/chat/attachments.ts:109-112` |
| [`normalizeAttachment`](#interface-normalizeAttachment) | function | ×0 | ×0 |  | `src/frontend/features/chat/attachments.ts:64-70` |
| [`withParsedAttachments`](#interface-withParsedAttachments) | function | ×0 | ×0 | Parse the uploaded non-image attachments that carry no text yet (PDFs, unless declined) and merge the markdown in. | `src/frontend/features/chat/attachments.ts:146-158` |

<a id="interface-attachmentText"></a>

**`attachmentText`** · `src/frontend/features/chat/attachments.ts:206-208` · function · ×2 files · ×2 uses

```ts
export function attachmentText(attachment: Attachment): string | undefined
```

The text of `attachment` that an edit changes: `parsedMd` wins over `content`.

<a id="interface-buildAttachedSend"></a>

**`buildAttachedSend`** · `src/frontend/features/chat/attachments.ts:265-292` · function · ×2 files · ×2 uses

```ts
export async function buildAttachedSend(
  opts: {
    text: string
    attachments: Attachment[] // already marked active
    priorMessages: Message[]
    chatId: string
    slug: string | null
    baseParams: Omit<ChatRequest, "chat_id" | "user_msg" | "img_paths" | "project_slug">
  },
  parse: ParseAttachments,
): Promise<{ enriched: Attachment[]; request: ChatRequest }>
```

Pure attachment-intake transform: parses unparsed non-image attachments (via injected
`parse`), merges results back, and assembles the ChatRequest with prior + new image
paths. The optimistic placeholder and post-parse patch stay in the caller. Throws if
`parse` throws or an extraction failed, and the caller renders the failure.

<a id="interface-deactivateSentImages"></a>

**`deactivateSentImages`** · `src/frontend/features/chat/attachments.ts:295-311` · function · ×2 files · ×2 uses

```ts
export function deactivateSentImages(messages: Message[], sentPaths: string[]): Message[]
```

Switch off the images a request named in its `img_paths`.

<a id="interface-findAttachment"></a>

**`findAttachment`** · `src/frontend/features/chat/attachments.ts:96-98` · function · ×2 files · ×4 uses

```ts
export function findAttachment(msg: Message | undefined, name: string): Attachment | undefined
```

The attachment of `msg` named `name`, if any.

<a id="interface-isImageAttachment"></a>

**`isImageAttachment`** · `src/frontend/features/chat/attachments.ts:39-41` · function · ×2 files · ×2 uses

```ts
export function isImageAttachment(a: Attachment): boolean
```

<a id="interface-liveReferencePaths"></a>

**`liveReferencePaths`** · `src/frontend/features/chat/attachments.ts:167-169` · function · ×2 files · ×2 uses

```ts
export function liveReferencePaths(attachments: Attachment[]): string[]
```

Paths a send re-reads: active references found last time. Inactive ones never reach the model, a missing one keeps its last known text.

<a id="interface-normalizeMessageAttachments"></a>

**`normalizeMessageAttachments`** · `src/frontend/features/chat/attachments.ts:72-75` · function · ×2 files · ×2 uses

```ts
export function normalizeMessageAttachments(msg: Message, chatId: string | null, slug: string | null): Message
```

<a id="interface-readReferences"></a>

**`readReferences`** · `src/frontend/features/chat/attachments.ts:172-177` · function · ×2 files · ×3 uses

```ts
export async function readReferences(paths: string[], attachReference: AttachReference): Promise<ReferenceReads>
```

Read each distinct path in `paths` once.

<a id="interface-saveAttachmentEdit"></a>

**`saveAttachmentEdit`** · `src/frontend/features/chat/attachments.ts:226-230` · function · ×2 files · ×2 uses

```ts
export async function saveAttachmentEdit(attachment: Attachment, text: string, base = attachmentText(attachment)): Promise<Attachment>
```

`attachment` with `text` as its edited text, saved to its source first when it is a reference, then holding what was stored.

- `base` is the text the edit was made from, given by an editor whose text can be older than the attachment's
- A missing reference is a read-only snapshot: saving it would recreate the deleted file

<a id="interface-withAttachments"></a>

**`withAttachments`** · `src/frontend/features/chat/attachments.ts:91-93` · function · ×2 files · ×3 uses

```ts
export function withAttachments(msg: Message, attachments: Attachment[]): Message
```

Replace a message's attachments and rebuild the model-facing `hiddenContent` from them.

<a id="interface-withReferenceRead"></a>

**`withReferenceRead`** · `src/frontend/features/chat/attachments.ts:187-195` · function · ×2 files · ×2 uses

```ts
export function withReferenceRead(attachment: Attachment, reads: ReferenceReads): Attachment
```

`attachment` updated from the read of its source, itself when it was not read or the read failed.

- Follows a moved file: the fresh `vaultPath` and `url` replace the old ones
- A missing source keeps the last known content and is marked `missing`. A PDF then shows its PDF-library copy
- A PDF whose extraction is still running keeps its previous extraction
- `extractionFailed` is the read's: an extraction can fail after the attach, or succeed on a later try

<a id="interface-applyReferenceReads"></a>

**`applyReferenceReads`** · `src/frontend/features/chat/attachments.ts:198-203` · function · ×1 files · ×2 uses

```ts
export function applyReferenceReads(messages: Message[], reads: ReferenceReads): Message[]
```

`messages` with every reference in `reads` updated and the text the model reads rebuilt. Untouched messages keep their identity.

<a id="interface-collectActiveImagePaths"></a>

**`collectActiveImagePaths`** · `src/frontend/features/chat/attachments.ts:135-137` · function · ×1 files · ×1 uses

```ts
export function collectActiveImagePaths(messages: Message[]): string[]
```

The `img_paths` of every image switched on in `messages`.

<a id="interface-deleteOwnUpload"></a>

**`deleteOwnUpload`** · `src/frontend/features/chat/attachments.ts:242-259` · function · ×1 files · ×1 uses

```ts
export async function deleteOwnUpload(attachment: Attachment, chatId: string, projectSlug: string | null): Promise<void>
```

Delete the stored upload of an attachment removed from chat `chatId`, if that chat owns it.

- An upload of another chat (a branch shows its parent's) and the source of a live reference stay
- Without an upload URL the attachment is the chat's own upload of that name
- The URL's project comes first: a moved chat's uploads stay there, and the open project can hold another file of that name
- A renamed project took its uploads along, so one missing under the URL's project is deleted under `projectSlug`

<a id="interface-toolArtifactDocument"></a>

**`toolArtifactDocument`** · `src/frontend/features/chat/attachments.ts:22-37` · function · ×1 files · ×1 uses

```ts
export function toolArtifactDocument(call: ToolCallRecord): ToolArtifactDocument | null
```

Turn a renderable chat-tool result into a normal document for later reuse.

<a id="interface-withAttachment"></a>

**`withAttachment`** · `src/frontend/features/chat/attachments.ts:101-104` · function · ×1 files · ×3 uses

```ts
export function withAttachment(msg: Message, name: string, update: (attachment: Attachment) => Attachment | null): Message | null
```

`msg` with its attachment `name` replaced by `update(attachment)` (null drops it) and `hiddenContent` rebuilt; null when `msg` has no attachments.

<a id="interface-AttachReference"></a>

**`AttachReference`** · `src/frontend/features/chat/attachments.ts:161` · type · ×0 files · ×0 uses

```ts
export type AttachReference
```

Re-read a document reference by its path (`attachReference` in the API module).

<a id="interface-ReferenceReads"></a>

**`ReferenceReads`** · `src/frontend/features/chat/attachments.ts:164` · type · ×0 files · ×0 uses

```ts
export type ReferenceReads
```

Result per re-read path: the fresh attachment, `"missing"` for a 404, null for any other failure (kept as is, retried next time).

<a id="interface-buildHiddenContent"></a>

**`buildHiddenContent`** · `src/frontend/features/chat/attachments.ts:77-88` · function · ×0 files · ×0 uses

```ts
export function buildHiddenContent(attachments: Attachment[]): string
```

<a id="interface-composeUserMessage"></a>

**`composeUserMessage`** · `src/frontend/features/chat/attachments.ts:109-112` · function · ×0 files · ×0 uses

```ts
export function composeUserMessage(text: string, hiddenContent = ""): string
```

The text the model receives for a user turn: attached-file content ahead of the prompt, with a default prompt for attachment-only turns.

<a id="interface-normalizeAttachment"></a>

**`normalizeAttachment`** · `src/frontend/features/chat/attachments.ts:64-70` · function · ×0 files · ×0 uses

```ts
export function normalizeAttachment(a: Attachment, chatId: string | null, slug: string | null): Attachment
```

<a id="interface-withParsedAttachments"></a>

**`withParsedAttachments`** · `src/frontend/features/chat/attachments.ts:146-158` · function · ×0 files · ×0 uses

```ts
export async function withParsedAttachments(attachments: Attachment[], chatId: string, slug: string | null, parse: ParseAttachments): Promise<Attachment[]>
```

Parse the uploaded non-image attachments that carry no text yet (PDFs, unless declined) and merge the markdown in.

- Rejects when an extraction failed, of an upload or of an active reference, which its read reports and is never parsed here
