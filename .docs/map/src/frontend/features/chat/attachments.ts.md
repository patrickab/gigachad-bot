# `src/frontend/features/chat/attachments.ts`

The chat's side of attachments: what the model reads of them, their URLs, the request and deleting uploads.

An attachment is either an upload copied into the chat or a live reference to an app document or a file on disk (it has a `vaultPath`). These functions turn a chat's attachments into the model's request, re-read its references, patch them into its messages and delete the upload of a removed one; saving an edit to a reference and finding the upload behind a URL are in `features/conversation/attachments.ts`, shared with agent threads.

Consumes:
- Attachment and message records of saved chats
- An injected parser that extracts text from uploaded files and marks those whose extraction failed
- The reading of references and of an upload's place from `features/conversation/attachments.ts`, and reference and delete calls of the API client

Provides:
- The hidden text put ahead of the prompt for active text attachments
- A complete chat request with parsed files and active images, or a rejection naming failed extractions and the backend's advice
- The re-read of all live references of a chat and its draft before a send, for the desktop and the phone
- Re-read references patched into every message that names them
- Deletion of a removed attachment's upload, only when the open chat owns it

Invariants:
- A message's `hiddenContent` is rebuilt with every change to its attachments
- Extracted text (`parsedMd`) wins over `content`
- Naming images in a request and switching the sent ones off go by the same identity
- A removal deletes no file for a live reference or for an upload whose URL names another chat

Facts:
- The backend's `chat_skills` parses the attached-files block written here
- An uploaded image is named in a request by the storage key in its URL, without one by its bare name
- The chat id in the URL decides who owns an upload; an own upload is deleted under the URL's project first, the open one only after a 404
- An image that is a live reference is left out of the request and stays switched on
- A loaded attachment of an app document takes its URL from `vaultPath`
- Stored URLs are absolute against the upload's origin, so only their path is trusted

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/features/conversation/attachments.ts`](../conversation/attachments.ts.md)
- [`src/frontend/lib/chatTurn.ts`](../../lib/chatTurn.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/app/_components/useTabChat.ts`](../../app/_components/useTabChat.ts.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](ChatContainer.tsx.md)
- [`src/frontend/features/chat/chatStore.ts`](chatStore.ts.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](useChatPersistence.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](useChatTurns.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../mobile/chat/useChatSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`applyReferenceReads`](#interface-applyReferenceReads) | function | ×2 | ×3 | Untouched messages keep their identity. | `src/frontend/features/chat/attachments.ts:107-112` |
| [`buildAttachedSend`](#interface-buildAttachedSend) | function | ×2 | ×2 | Parse what is still unparsed and build the request with prior and new image paths; rejects when the parsing fails. | `src/frontend/features/chat/attachments.ts:138-166` |
| [`deactivateSentImages`](#interface-deactivateSentImages) | function | ×2 | ×2 | Switch off the images named in `sentPaths`. | `src/frontend/features/chat/attachments.ts:169-185` |
| [`findAttachment`](#interface-findAttachment) | function | ×2 | ×4 |  | `src/frontend/features/chat/attachments.ts:57-59` |
| [`normalizeMessageAttachments`](#interface-normalizeMessageAttachments) | function | ×2 | ×2 |  | `src/frontend/features/chat/attachments.ts:34-37` |
| [`readLiveReferences`](#interface-readLiveReferences) | function | ×2 | ×2 | What the live references of the chat and of `draft` hold now: every send reads them again. | `src/frontend/features/chat/attachments.ts:102-104` |
| [`withAttachments`](#interface-withAttachments) | function | ×2 | ×3 | Replace a message's attachments and rebuild the model-facing `hiddenContent` from them. | `src/frontend/features/chat/attachments.ts:53-55` |
| [`deleteOwnUpload`](#interface-deleteOwnUpload) | function | ×1 | ×1 | Delete the stored upload of an attachment removed from chat `chatId`, if that chat owns it. The source of a live… | `src/frontend/features/chat/attachments.ts:118-135` |
| [`withAttachment`](#interface-withAttachment) | function | ×1 | ×3 | `update` answering null drops the attachment; returns null when `msg` has no attachments. | `src/frontend/features/chat/attachments.ts:62-65` |
| [`buildHiddenContent`](#interface-buildHiddenContent) | function | ×0 | ×0 |  | `src/frontend/features/chat/attachments.ts:39-50` |
| [`collectActiveImagePaths`](#interface-collectActiveImagePaths) | function | ×0 | ×0 | The `img_paths` of every image switched on in the user's messages. | `src/frontend/features/chat/attachments.ts:76-78` |
| [`normalizeAttachment`](#interface-normalizeAttachment) | function | ×0 | ×0 |  | `src/frontend/features/chat/attachments.ts:25-32` |
| [`withParsedAttachments`](#interface-withParsedAttachments) | function | ×0 | ×0 | Add the text of uploads that carry none yet; rejects when the extraction of an upload or an active reference failed. | `src/frontend/features/chat/attachments.ts:83-99` |

<a id="interface-applyReferenceReads"></a>

**`applyReferenceReads`** · `src/frontend/features/chat/attachments.ts:107-112` · function · ×2 files · ×3 uses

```ts
export function applyReferenceReads(messages: Message[], reads: ReferenceReads): Message[]
```

Untouched messages keep their identity.

<a id="interface-buildAttachedSend"></a>

**`buildAttachedSend`** · `src/frontend/features/chat/attachments.ts:138-166` · function · ×2 files · ×2 uses

```ts
export async function buildAttachedSend(
  opts: {
    text: string
    /** Already marked active. */
    attachments: Attachment[]
    priorMessages: Message[]
    chatId: string
    slug: string | null
    baseParams: Omit<ChatRequest, "chat_id" | "user_msg" | "img_paths" | "project_slug">
  },
  parse: ParseAttachments,
): Promise<{ enriched: Attachment[]; request: ChatRequest }>
```

Parse what is still unparsed and build the request with prior and new image paths; rejects when the parsing fails.

<a id="interface-deactivateSentImages"></a>

**`deactivateSentImages`** · `src/frontend/features/chat/attachments.ts:169-185` · function · ×2 files · ×2 uses

```ts
export function deactivateSentImages(messages: Message[], sentPaths: string[]): Message[]
```

Switch off the images named in `sentPaths`.

<a id="interface-findAttachment"></a>

**`findAttachment`** · `src/frontend/features/chat/attachments.ts:57-59` · function · ×2 files · ×4 uses

```ts
export function findAttachment(msg: Message | undefined, name: string): Attachment | undefined
```

<a id="interface-normalizeMessageAttachments"></a>

**`normalizeMessageAttachments`** · `src/frontend/features/chat/attachments.ts:34-37` · function · ×2 files · ×2 uses

```ts
export function normalizeMessageAttachments(msg: Message, chatId: string | null, slug: string | null): Message
```

<a id="interface-readLiveReferences"></a>

**`readLiveReferences`** · `src/frontend/features/chat/attachments.ts:102-104` · function · ×2 files · ×2 uses

```ts
export function readLiveReferences(messages: Message[], draft: Attachment[] = []): Promise<ReferenceReads>
```

What the live references of the chat and of `draft` hold now: every send reads them again.

<a id="interface-withAttachments"></a>

**`withAttachments`** · `src/frontend/features/chat/attachments.ts:53-55` · function · ×2 files · ×3 uses

```ts
export function withAttachments(msg: Message, attachments: Attachment[]): Message
```

Replace a message's attachments and rebuild the model-facing `hiddenContent` from them.

<a id="interface-deleteOwnUpload"></a>

**`deleteOwnUpload`** · `src/frontend/features/chat/attachments.ts:118-135` · function · ×1 files · ×1 uses

```ts
export async function deleteOwnUpload(attachment: Attachment, chatId: string, projectSlug: string | null): Promise<void>
```

Delete the stored upload of an attachment removed from chat `chatId`, if that chat owns it.
The source of a live reference stays, as does another chat's upload, which a branch shows.

<a id="interface-withAttachment"></a>

**`withAttachment`** · `src/frontend/features/chat/attachments.ts:62-65` · function · ×1 files · ×3 uses

```ts
export function withAttachment(msg: Message, name: string, update: (attachment: Attachment) => Attachment | null): Message | null
```

`update` answering null drops the attachment; returns null when `msg` has no attachments.

<a id="interface-buildHiddenContent"></a>

**`buildHiddenContent`** · `src/frontend/features/chat/attachments.ts:39-50` · function · ×0 files · ×0 uses

```ts
export function buildHiddenContent(attachments: Attachment[]): string
```

<a id="interface-collectActiveImagePaths"></a>

**`collectActiveImagePaths`** · `src/frontend/features/chat/attachments.ts:76-78` · function · ×0 files · ×0 uses

```ts
export function collectActiveImagePaths(messages: Message[]): string[]
```

The `img_paths` of every image switched on in the user's messages.

<a id="interface-normalizeAttachment"></a>

**`normalizeAttachment`** · `src/frontend/features/chat/attachments.ts:25-32` · function · ×0 files · ×0 uses

```ts
export function normalizeAttachment(a: Attachment, chatId: string | null, slug: string | null): Attachment
```

<a id="interface-withParsedAttachments"></a>

**`withParsedAttachments`** · `src/frontend/features/chat/attachments.ts:83-99` · function · ×0 files · ×0 uses

```ts
export async function withParsedAttachments(attachments: Attachment[], chatId: string, slug: string | null, parse: ParseAttachments): Promise<Attachment[]>
```

Add the text of uploads that carry none yet; rejects when the extraction of an upload or an active reference failed.
