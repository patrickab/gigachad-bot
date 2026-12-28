# `src/frontend/features/chat/attachments.ts`

The chat's side of attachments: what the model reads of them, their URLs, the request and deleting uploads.

An attachment is either an upload copied into the chat or a live reference to an app document or a file on disk (it has a `vaultPath`). These functions turn a chat's attachments into the model's request, patch re-read references into its messages and delete the upload of a removed one; re-reading a reference and saving an edit to it are in `features/conversation/attachments.ts`, shared with agent threads.

Consumes:
- Attachment and message records of saved chats
- An injected parser that extracts text from uploaded files and marks those whose extraction failed
- Re-read references from `features/conversation/attachments.ts`, and deletion of uploads through the API client

Provides:
- The hidden text put ahead of the prompt for active text attachments
- A complete chat request with parsed files and active images, or a rejection naming failed extractions and the backend's advice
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
| [`buildAttachedSend`](#interface-buildAttachedSend) | function | ×2 | ×2 | Parse what is still unparsed and build the request with prior and new image paths; rejects when the parsing fails. | `src/frontend/features/chat/attachments.ts:150-178` |
| [`deactivateSentImages`](#interface-deactivateSentImages) | function | ×2 | ×2 | Switch off the images named in `sentPaths`. | `src/frontend/features/chat/attachments.ts:181-197` |
| [`findAttachment`](#interface-findAttachment) | function | ×2 | ×4 |  | `src/frontend/features/chat/attachments.ts:56-58` |
| [`normalizeMessageAttachments`](#interface-normalizeMessageAttachments) | function | ×2 | ×2 |  | `src/frontend/features/chat/attachments.ts:33-36` |
| [`withAttachments`](#interface-withAttachments) | function | ×2 | ×3 | Replace a message's attachments and rebuild the model-facing `hiddenContent` from them. | `src/frontend/features/chat/attachments.ts:52-54` |
| [`applyReferenceReads`](#interface-applyReferenceReads) | function | ×1 | ×2 | Untouched messages keep their identity. | `src/frontend/features/chat/attachments.ts:115-120` |
| [`collectActiveImagePaths`](#interface-collectActiveImagePaths) | function | ×1 | ×1 | The `img_paths` of every image switched on in the user's messages. | `src/frontend/features/chat/attachments.ts:89-91` |
| [`deleteOwnUpload`](#interface-deleteOwnUpload) | function | ×1 | ×1 | Delete the stored upload of an attachment removed from chat `chatId`, if that chat owns it. The source of a live… | `src/frontend/features/chat/attachments.ts:128-147` |
| [`withAttachment`](#interface-withAttachment) | function | ×1 | ×3 | `update` answering null drops the attachment; returns null when `msg` has no attachments. | `src/frontend/features/chat/attachments.ts:61-64` |
| [`buildHiddenContent`](#interface-buildHiddenContent) | function | ×0 | ×0 |  | `src/frontend/features/chat/attachments.ts:38-49` |
| [`composeUserMessage`](#interface-composeUserMessage) | function | ×0 | ×0 |  | `src/frontend/features/chat/attachments.ts:68-71` |
| [`normalizeAttachment`](#interface-normalizeAttachment) | function | ×0 | ×0 |  | `src/frontend/features/chat/attachments.ts:24-31` |
| [`withParsedAttachments`](#interface-withParsedAttachments) | function | ×0 | ×0 | Add the text of uploads that carry none yet; rejects when the extraction of an upload or an active reference failed. | `src/frontend/features/chat/attachments.ts:96-112` |

<a id="interface-buildAttachedSend"></a>

**`buildAttachedSend`** · `src/frontend/features/chat/attachments.ts:150-178` · function · ×2 files · ×2 uses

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

**`deactivateSentImages`** · `src/frontend/features/chat/attachments.ts:181-197` · function · ×2 files · ×2 uses

```ts
export function deactivateSentImages(messages: Message[], sentPaths: string[]): Message[]
```

Switch off the images named in `sentPaths`.

<a id="interface-findAttachment"></a>

**`findAttachment`** · `src/frontend/features/chat/attachments.ts:56-58` · function · ×2 files · ×4 uses

```ts
export function findAttachment(msg: Message | undefined, name: string): Attachment | undefined
```

<a id="interface-normalizeMessageAttachments"></a>

**`normalizeMessageAttachments`** · `src/frontend/features/chat/attachments.ts:33-36` · function · ×2 files · ×2 uses

```ts
export function normalizeMessageAttachments(msg: Message, chatId: string | null, slug: string | null): Message
```

<a id="interface-withAttachments"></a>

**`withAttachments`** · `src/frontend/features/chat/attachments.ts:52-54` · function · ×2 files · ×3 uses

```ts
export function withAttachments(msg: Message, attachments: Attachment[]): Message
```

Replace a message's attachments and rebuild the model-facing `hiddenContent` from them.

<a id="interface-applyReferenceReads"></a>

**`applyReferenceReads`** · `src/frontend/features/chat/attachments.ts:115-120` · function · ×1 files · ×2 uses

```ts
export function applyReferenceReads(messages: Message[], reads: ReferenceReads): Message[]
```

Untouched messages keep their identity.

<a id="interface-collectActiveImagePaths"></a>

**`collectActiveImagePaths`** · `src/frontend/features/chat/attachments.ts:89-91` · function · ×1 files · ×1 uses

```ts
export function collectActiveImagePaths(messages: Message[]): string[]
```

The `img_paths` of every image switched on in the user's messages.

<a id="interface-deleteOwnUpload"></a>

**`deleteOwnUpload`** · `src/frontend/features/chat/attachments.ts:128-147` · function · ×1 files · ×1 uses

```ts
export async function deleteOwnUpload(attachment: Attachment, chatId: string, projectSlug: string | null): Promise<void>
```

Delete the stored upload of an attachment removed from chat `chatId`, if that chat owns it.
The source of a live reference stays, as does another chat's upload, which a branch shows.

<a id="interface-withAttachment"></a>

**`withAttachment`** · `src/frontend/features/chat/attachments.ts:61-64` · function · ×1 files · ×3 uses

```ts
export function withAttachment(msg: Message, name: string, update: (attachment: Attachment) => Attachment | null): Message | null
```

`update` answering null drops the attachment; returns null when `msg` has no attachments.

<a id="interface-buildHiddenContent"></a>

**`buildHiddenContent`** · `src/frontend/features/chat/attachments.ts:38-49` · function · ×0 files · ×0 uses

```ts
export function buildHiddenContent(attachments: Attachment[]): string
```

<a id="interface-composeUserMessage"></a>

**`composeUserMessage`** · `src/frontend/features/chat/attachments.ts:68-71` · function · ×0 files · ×0 uses

```ts
export function composeUserMessage(text: string, hiddenContent = ""): string
```

<a id="interface-normalizeAttachment"></a>

**`normalizeAttachment`** · `src/frontend/features/chat/attachments.ts:24-31` · function · ×0 files · ×0 uses

```ts
export function normalizeAttachment(a: Attachment, chatId: string | null, slug: string | null): Attachment
```

<a id="interface-withParsedAttachments"></a>

**`withParsedAttachments`** · `src/frontend/features/chat/attachments.ts:96-112` · function · ×0 files · ×0 uses

```ts
export async function withParsedAttachments(attachments: Attachment[], chatId: string, slug: string | null, parse: ParseAttachments): Promise<Attachment[]>
```

Add the text of uploads that carry none yet; rejects when the extraction of an upload or an active reference failed.
